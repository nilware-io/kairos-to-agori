// The page and its bridge: window.webkit.messageHandlers.kairos (with replies) carries the page's requests
// (store.*, audio.*, pipe.*; see canvas/web/app/src/native.ts and store.ts), and native events go back in
// order through window.__kairos.recv({ ch, id?, msg }). KAIROS_UI_URL loads the page from elsewhere
// (e.g. the vite dev server) instead of the bundled build; KAIROS_UI_QUERY is appended to the bundled
// page's URL (the web app's own switches, e.g. "auto=sample&backend=mlx"). Without a bundled build the
// page comes from the server the weights come from. MIT license.
import Foundation
import kairos
import Observation
import Synchronization
import WebKit

/// the audio engine's output, reachable from the pipeline (which may exist before the audio engine does)
final class Speaker: Sendable {
  let core = Mutex<DuplexCore?>(nil)
  func play(_ pcm: [Float]) { core.withLock { $0 }?.play(pcm) }
}

@Observable @MainActor final class Shell {
  let page: WebPage
  @ObservationIgnored let bridge: Bridge
  let hasBundledUI: Bool

  init() {
    let b = Bridge()
    var cfg = WebPage.Configuration()
    cfg.userContentController.addScriptMessageHandler(b, contentWorld: .page, name: "kairos")
    let ui = Bundle.main.url(forResource: "bundle/ui", withExtension: nil)
    hasBundledUI = ui.map { FileManager.default.fileExists(atPath: $0.appending(path: "index.html").path) } ?? false
    if let ui, let s = URLScheme(UIScheme.scheme) { cfg.urlSchemeHandlers[s] = UIScheme(root: ui) }
    cfg.applicationNameForUserAgent = "kairos-native"
    if Self.env["KAIROS_DATA_DIR"] != nil { cfg.websiteDataStore = .nonPersistent() }
    page = WebPage(configuration: cfg)
    #if DEBUG
    page.isInspectable = true
    #endif
    bridge = b
    b.page = page
  }

  static let env = ProcessInfo.processInfo.environment
  /// KAIROS_LOG=1: the bridge's traffic on stdout (levels left out)
  static let log = env["KAIROS_LOG"] != nil

  func start() async {
    bridge.run()
    let env = Self.env
    // test runs: KAIROS_QUIT_AFTER=<s> saves a snapshot of the page (KAIROS_DATA_DIR/page.png) and quits
    if let s = env["KAIROS_QUIT_AFTER"].flatMap(Double.init) {
      Task { [page] in
        try? await Task.sleep(for: .seconds(s))
        if let png = try? await page.exported(as: .image()) { try? png.write(to: dataDir.appending(path: "page.png")) }
        exit(0)
      }
    }
    var url = env["KAIROS_UI_URL"].flatMap(URL.init(string:)) ?? (hasBundledUI ? UIScheme.start : bridge.store.base)
    if let q = env["KAIROS_UI_QUERY"], var c = URLComponents(url: url, resolvingAgainstBaseURL: false) { c.query = q; url = c.url ?? url }
    do { for try await _ in page.load(URLRequest(url: url)) {} } catch { print("page load: \(error)") }
  }
}

@MainActor final class Bridge: NSObject, WKScriptMessageHandlerWithReply {
  weak var page: WebPage?
  let store = AssetStore()
  let events: AsyncStream<String>, eventsIn: AsyncStream<String>.Continuation
  let frames: AsyncStream<[Float]>, framesIn: AsyncStream<[Float]>.Continuation
  var audio: DuplexAudio?
  var pipes: [Int: NativePipeline] = [:]
  var attached: NativePipeline?
  var tasks: [Task<Void, Never>] = []
  let speaker = Speaker()

  override init() {
    (events, eventsIn) = AsyncStream.makeStream(of: String.self)
    (frames, framesIn) = AsyncStream.makeStream(of: [Float].self, bufferingPolicy: .bufferingNewest(32))
    super.init()
  }

  /// native -> page, in order
  func run() {
    guard tasks.isEmpty else { return }
    tasks.append(Task { [weak self, events] in
      for await e in events {
        guard let page = self?.page else { continue }
        do { _ = try await page.callJavaScript("window.__kairos && window.__kairos.recv(JSON.parse(s))", arguments: ["s": e]) }
        catch { if Shell.log { print("recv:", error) } }
        if Shell.log && !e.contains("\"levels\"") { print("->", e.prefix(200)) }
      }
    })
    // audio frames -> the attached pipeline
    tasks.append(Task { [weak self, frames] in
      for await f in frames {
        if let p = self?.attached { await p.feed(f) }
      }
    })
  }

  nonisolated func send(_ ch: String, id: Int? = nil, json: String) {
    eventsIn.yield("{\"ch\":\"\(ch)\"\(id.map { ",\"id\":\($0)" } ?? ""),\"msg\":\(json)}")
  }

  func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) async -> (Any?, String?) {
    guard let b = message.body as? [String: Any], let op = b["op"] as? String else { return (nil, "bad message") }
    if Shell.log { print("<-", op) }
    do { return (try await handle(op, b), nil) } catch {
      if Shell.log { print("!", op, error) }
      // coded errors go as JSON (bridge.ts turns them into a CodedError; the page picks the text)
      return (nil, (error as? EngineError).flatMap { $0.code == nil ? nil : stageJSON($0.fields) } ?? "\(error)")
    }
  }

  func handle(_ op: String, _ b: [String: Any]) async throws -> Any? {
    switch op {
    // ---- weights store (store.ts)
    case "store.manifest":
      guard let m = await store.manifest() else { return nil }
      return try JSONSerialization.jsonObject(with: JSONEncoder().encode(m))
    case "store.missing":
      return await store.missing(b["rels"] as? [String] ?? []).map { ["rel": $0.rel, "bytes": $0.bytes] }
    case "store.stored":
      let s = await store.stored()
      return ["urls": s.files.map { ["url": $0.name, "bytes": $0.bytes] }, "total": s.total]
    case "store.prune":
      return await store.prune()
    case "store.clear":
      await store.clear(); return nil
    case "store.download":
      try await store.download(b["rels"] as? [String] ?? []) { [weak self] got, total in
        self?.send("store", json: "{\"got\":\(got),\"total\":\(total)}")
      }
      return nil
    // ---- audio (pipeline.ts Audio / worklet.js)
    case "audio.ensure":
      if audio == nil {
        let fin = framesIn
        let a = DuplexAudio { fin.yield($0) }
        try a.ensure(muted: Shell.env["KAIROS_MUTE"] != nil)
        audio = a
        let core = a.core
        speaker.core.withLock { $0 = core }
        tasks.append(Task { [weak self] in
          var n = 0
          while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(50))
            self?.send("audio", json: stageJSON(core.levels()))
            n += 1
            if n % 20 == 0 { self?.send("audio", json: stageJSON(core.playStats())) }
          }
        })
      }
      return nil
    case "audio.params":
      let g = b["gateDb"]
      audio?.core.params(inGain: (b["inGain"] as? NSNumber)?.floatValue, outVol: (b["outVol"] as? NSNumber)?.floatValue,
                         gateDb: g == nil ? nil : .some((g as? NSNumber)?.floatValue))
      return nil
    case "audio.mic":
      if b["on"] as? Bool == true { try await audio?.startMic(aec: b["aec"] as? Bool ?? true) } else { audio?.stopMic() }
      return nil
    case "audio.run":
      let on = b["on"] as? Bool ?? false
      var sample: [Float]? = nil
      if on, let rel = b["sample"] as? String {
        let d = try await store.small(rel)
        sample = d.withUnsafeBytes { p in p.bindMemory(to: Int16.self).map { Float($0) / 32768 } }
      }
      audio?.core.run(on, hop: (b["hop"] as? NSNumber)?.intValue ?? 1920, sample: sample)
      return nil
    // ---- pipeline (native.ts NativePipeline)
    case "pipe.init":
      guard let id = (b["id"] as? NSNumber)?.intValue, let model = b["model"] as? String else { throw EngineError("pipe.init: no id / model") }
      let p = NativePipeline(id: id, emit: { [weak self] in self?.send("pipe", id: id, json: $0) }, speak: { [speaker] in speaker.play($0) })
      pipes[id] = p
      let backend = b["backend"] as? String ?? "mlx", keep = b["store"] as? Bool ?? true
      let coreml = Bundle.main.url(forResource: "bundle/coreml", withExtension: nil)
      let cache = dataDir.appending(path: "coreml-cache")
      let store = self.store
      Task { await p.load(model: model, backend: backend, store: store, keep: keep, coreml: coreml, cache: cache) }
      return nil
    case "pipe.attach":
      attached = (b["id"] as? NSNumber).flatMap { pipes[$0.intValue] }
      return nil
    case "pipe.send":
      guard let id = (b["id"] as? NSNumber)?.intValue, let p = pipes[id], let m = b["msg"] as? [String: Any], let cmd = Self.command(m) else { return nil }
      let kind = b["kind"] as? String ?? "all"
      await p.send(kind, cmd)
      return nil
    case "pipe.dispose":
      if let id = (b["id"] as? NSNumber)?.intValue, let p = pipes.removeValue(forKey: id) {
        if attached === p { attached = nil }
        await p.dispose()
      }
      return nil
    default:
      throw EngineError("unknown op \(op)")
    }
  }

  /// the stage workers' settings messages
  static func command(_ m: [String: Any]) -> PipeCommand? {
    let f = { (k: String) in (m[k] as? NSNumber)?.floatValue }
    switch m["type"] as? String {
    case "reset": return .reset
    case "gate_thr": return f("value").map { .gate($0) }
    case "sampling":
      return .sampling(Sampling(temp: f("temp") ?? 0.8, topK: (m["top_k"] as? NSNumber)?.intValue ?? 250,
                                tempAc: f("temp_ac") ?? 0.7, topKAc: (m["top_k_ac"] as? NSNumber)?.intValue ?? 250))
    case "mind_opts":
      guard let v = m["value"] as? [String: Any] else { return nil }
      return .mind(v.compactMapValues { ($0 as? NSNumber)?.doubleValue })
    case "bench": return .bench((m["n"] as? NSNumber)?.intValue ?? 50)
    default: return nil                         // lang, taps: nothing to do natively
    }
  }
}
