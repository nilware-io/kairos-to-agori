// The native pipeline behind the web app's NativePipeline proxy (canvas/web/app/src/native.ts): the
// three stages of stage.worker.ts (encode -> model -> decode) in one place, fed with the audio engine's
// frames, speaking the same StageMsg JSON (mark / progress / ready / canvas / stats / bench / error /
// taplist). Backends: "mlx" (everything on MLX), "coreml" (Mimi's conv stacks on Core ML, fp32 on the CPU,
// the rest on MLX) and "ane" (the same on the Neural Engine, fp16). MIT license.
import CoreML
import Foundation
import MLX

/// a settings message from the page (pipe.send), parsed on the main side
public enum PipeCommand: Sendable {
  case reset, gate(Float), sampling(Sampling), mind([String: Double]), bench(Int)
}

/// encodes a StageMsg-like dictionary (finite numbers only) to JSON text
public func stageJSON(_ m: [String: Any]) -> String {
  func clean(_ v: Any) -> Any {
    switch v {
    case let f as Float: return f.isFinite ? Double(f) : 0
    case let d as Double: return d.isFinite ? d : 0
    case let a as [Any]: return a.map(clean)
    case let o as [String: Any]: return o.mapValues(clean)
    default: return v
    }
  }
  guard let d = try? JSONSerialization.data(withJSONObject: clean(m)) else { return "{}" }
  return String(decoding: d, as: UTF8.self)
}

@MLXActor public final class NativePipeline {
  public let id: Int
  let emit: @Sendable (String) -> Void          // StageMsg JSON to the page
  let speak: @Sendable ([Float]) -> Void        // decoded PCM to the audio engine
  var enc: EncodeEngine?, model: ModelEngine?, dec: DecodeEngine?
  var queue: [[Float]] = []
  var busy = false, disposed = false
  public private(set) var hop = Mimi.frame
  static let maxBacklog = 8                     // frames; beyond this input is dropped to keep latency bounded
  struct Stat { var times: [Double] = []; var drops = 0; var frames = 0 }
  var stats: [StageKind: Stat] = [.encode: Stat(), .model: Stat(), .decode: Stat()]

  nonisolated public init(id: Int, emit: @escaping @Sendable (String) -> Void, speak: @escaping @Sendable ([Float]) -> Void) {
    self.id = id; self.emit = emit; self.speak = speak
  }

  func post(_ m: [String: Any]) { if !disposed { emit(stageJSON(m)) } }
  func error(_ k: StageKind, _ e: any Error) {
    post(["type": "error", "kind": k.rawValue].merging((e as? EngineError)?.fields ?? ["message": "\(e)"]) { a, _ in a })
  }

  /// loads the three stages (model first, then encode, decode), posting progress / ready as the workers do.
  /// keep = false ("just this time"): missing weights are fetched into a temporary folder, deleted after loading.
  /// coreml: the folder with the exported Mimi conv stacks (mimi_enc[32] / mimi_dec[32]); cache: where they compile to.
  public func load(model name: String, backend: String, store: AssetStore, keep: Bool, coreml: URL?, cache: URL) async {
    var kind = StageKind.model
    do {
      if let e = simulatorUnsupported { throw e }
      let t0 = Prof.now()
      let cfgData = try await store.small("\(name)/model.json")
      let cfg = try JSONDecoder().decode(CanvasCfg.self, from: cfgData)
      let k = cfg.rate ?? 1
      hop = Mimi.frame / k
      var tmp: URL? = nil
      defer { if let tmp { try? FileManager.default.removeItem(at: tmp) } }
      func weights(_ rel: String, _ label: String, _ kd: StageKind) async throws -> Weights {
        if await store.has(rel) {
          let b = (try? FileManager.default.attributesOfItem(atPath: await store.local(rel).path)[.size] as? Int) ?? 0
          post(["type": "progress", "kind": kd.rawValue, "label": label, "got": b, "total": b, "local": true])
          return try Weights.load(await store.local(rel))
        }
        let dir = tmp ?? FileManager.default.temporaryDirectory.appending(path: "kairos-\(UUID().uuidString)")
        tmp = dir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let emit = self.emit
        try await store.download([rel], into: dir) { got, total in
          emit(stageJSON(["type": "progress", "kind": kd.rawValue, "label": label, "got": got, "total": total, "local": false]))
        }
        let f = dir.appending(path: await store.fileName(rel))
        let w = try Weights.load(f)
        try? FileManager.default.removeItem(at: f)
        return w
      }
      // ---- model
      post(["type": "mark", "kind": "model", "step": "weights"])
      let mw = try await weights("\(name)/model.safetensors", "model", .model)
      let me = try ModelEngine(mw, cfg: cfg, seed: UInt64.random(in: 1 ... (1 << 31)), gate: 0.5)
      model = me
      post(["type": "ready", "kind": "model", "step": cfg.step ?? 0, "backend": "mlx", "info": me.info, "loadMs": Prof.now() - t0])
      post(["type": "taplist", "kind": "model", "taps": [Any]()])
      // ---- Mimi (one copy of the weights for both directions)
      kind = .encode
      var ane: MimiCoreML? = nil
      if backend == "coreml" || backend == "ane" {
        guard let coreml else { throw EngineError(code: "no_coreml", "this build has no Core ML models") }
        ane = try await MimiCoreML.load(coreml, cache: cache, units: backend == "ane" ? .cpuAndNeuralEngine : .cpuOnly, fp32: backend == "coreml")
      }
      let mimi = try await weights("mimi.safetensors", "mimi", .encode)
      let te = Prof.now()
      enc = EncodeEngine(mimi, rate: k, ane: ane?.enc)
      _ = enc!.run(.pcm([Float](repeating: 0, count: hop))); enc!.reset()          // trace + compile
      post(["type": "ready", "kind": "encode", "step": cfg.step ?? 0, "backend": backend, "info": enc!.info, "loadMs": Prof.now() - te])
      post(["type": "taplist", "kind": "encode", "taps": [Any]()])
      kind = .decode
      let td = Prof.now()
      dec = DecodeEngine(mimi, rate: k, ane: ane?.dec)
      _ = dec!.run(.codes([Int32](repeating: 0, count: cfg.n_q))); dec!.reset()
      post(["type": "ready", "kind": "decode", "step": cfg.step ?? 0, "backend": backend, "info": dec!.info, "loadMs": Prof.now() - td])
      post(["type": "taplist", "kind": "decode", "taps": [Any]()])
    } catch {
      self.error(kind, error)
    }
  }

  /// one input frame (hop samples) from the audio engine; returns at once (the frames are processed in order
  /// by one pump task, which yields between frames so that newer ones queue up: backlog / drops)
  public func feed(_ pcm: [Float]) {
    guard !disposed, enc != nil, model != nil, dec != nil else { return }
    if queue.count >= Self.maxBacklog { queue.removeFirst(); stats[.encode]!.drops += 1 }
    queue.append(pcm)
    if busy { return }
    busy = true
    Task { await self.pump() }
  }
  func pump() async {
    while !queue.isEmpty && !disposed {
      process(queue.removeFirst())
      await Task.yield()
    }
    busy = false
  }

  func process(_ x: [Float]) {
    guard let enc, let model, let dec else { return }
    var t0 = Prof.now()
    let c = enc.run(.pcm(x)); tick(.encode, Prof.now() - t0)
    t0 = Prof.now()
    let f = model.run(c); tick(.model, Prof.now() - t0)
    let r = model.report()
    var m: [String: Any] = ["type": "canvas", "gate": r.gate, "surprise": r.surprise, "slots": r.slots, "soon": r.soon]
    if let mi = r.mind {
      m["mind"] = ["heard": mi.heard.map { [$0.0, $0.1] as [Any] }, "thought": mi.thought as Any? ?? NSNull(), "gate": mi.gate,
                   "other": mi.other, "self": mi.selfTok, "events": mi.events,
                   "opts": ["blankPen": mi.opts.blankPen, "gap": mi.opts.gap, "maskThr": mi.opts.maskThr, "thoughtThr": mi.opts.thoughtThr]] as [String: Any]
    }
    post(m)
    t0 = Prof.now()
    if case .pcm(let y) = dec.run(f) { speak(y) }
    tick(.decode, Prof.now() - t0)
  }

  func tick(_ k: StageKind, _ ms: Double) {
    var s = stats[k]!
    s.times.append(ms); s.frames += 1
    if s.times.count >= 25 {
      let t = s.times.sorted()
      post(["type": "stats", "kind": k.rawValue, "mean": t.reduce(0, +) / Double(t.count), "p95": t[Int(Double(t.count) * 0.95)],
            "backlog": k == .encode ? queue.count : 0, "drops": s.drops, "frames": s.frames])
      s.times = []
    }
    stats[k] = s
  }

  public func send(_ kind: String, _ c: PipeCommand) {
    let kinds: [StageKind] = kind == "all" ? StageKind.allCases : StageKind(rawValue: kind).map { [$0] } ?? []
    switch c {
    case .reset:
      queue = []
      for k in kinds { engine(k)?.reset(); stats[k] = Stat() }
    case .gate(let v): model?.setGate(v)
    case .sampling(let s): model?.setSampling(s)
    case .mind(let o): model?.setMind(o)
    case .bench(let n):
      for k in kinds {
        guard let e = engine(k) else { continue }
        let fake: () -> Frame = {
          k == .encode ? .pcm((0 ..< self.hop).map { _ in Float.random(in: -0.01 ... 0.01) })
                       : .codes((0 ..< 12).map { _ in Int32.random(in: 0 ..< 2048) })
        }
        for _ in 0 ..< 5 { _ = e.run(fake()) }
        let t0 = Prof.now()
        for _ in 0 ..< n { _ = e.run(fake()) }
        post(["type": "bench", "kind": k.rawValue, "ms": (Prof.now() - t0) / Double(max(n, 1))])
        e.reset()
      }
    }
  }

  func engine(_ k: StageKind) -> (any StageEngine)? {
    switch k { case .encode: enc; case .model: model; case .decode: dec }
  }

  public func dispose() { disposed = true; queue = []; enc = nil; model = nil; dec = nil }
}
