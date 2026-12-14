// The weights store of the native app, the counterpart of canvas/web/app/src/store.ts: the same manifest
// (assets/manifest.json: rel -> content-addressed file name, sha256, size) from the same server, files kept
// under Application Support by their hashed names, so a new version never overwrites an old one and
// prune() drops what the manifest no longer names. Nothing is downloaded unless the page asks. MIT license.
import CryptoKit
import Foundation
import Synchronization

public struct Manifest: Codable, Sendable {
  public struct File: Codable, Sendable { public var file: String; public var sha256: String; public var bytes: Int }
  public var version: Int
  public var files: [String: File]
}

/// the app's data folder: Application Support/kairos, or KAIROS_DATA_DIR (tests: keeps everything in one place)
public let dataDir: URL = ProcessInfo.processInfo.environment["KAIROS_DATA_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
  ?? URL.applicationSupportDirectory.appending(path: "kairos", directoryHint: .isDirectory)

public actor AssetStore {
  /// the deployed web app's directory (its assets/ holds the weights); KAIROS_BASE_URL overrides
  public nonisolated let base: URL
  /// where stored weights live (Application Support/kairos/assets)
  public nonisolated let dir: URL
  var man: Manifest?
  var manLoaded = false

  public init(base: URL? = nil, dir: URL? = nil) {
    let env = ProcessInfo.processInfo.environment["KAIROS_BASE_URL"].flatMap(URL.init(string:))
    self.base = base ?? env ?? URL(string: "https://ornio.nilware.io/kairos/")!
    self.dir = dir ?? dataDir.appending(path: "assets", directoryHint: .isDirectory)
    try? FileManager.default.createDirectory(at: self.dir, withIntermediateDirectories: true)
  }

  func remote(_ rel: String) -> URL { base.appending(path: "assets/" + name(rel)) }
  /// the stored file's name: the manifest's content-addressed name, else rel with "/" -> "__"
  func name(_ rel: String) -> String { man?.files[rel]?.file ?? rel }
  /// the name a file has in the store (and in a "just this time" folder)
  public func fileName(_ rel: String) -> String { name(rel).replacingOccurrences(of: "/", with: "__") }
  public func local(_ rel: String) -> URL { dir.appending(path: fileName(rel)) }
  public func has(_ rel: String) -> Bool { FileManager.default.fileExists(atPath: local(rel).path) }

  /// the server's manifest (kept for offline starts); nil if the server has none
  public func manifest() async -> Manifest? {
    if manLoaded { return man }
    let keep = dir.appending(path: "manifest.json")
    var req = URLRequest(url: base.appending(path: "assets/manifest.json"))
    req.cachePolicy = .reloadIgnoringLocalCacheData
    if let (d, r) = try? await URLSession.shared.data(for: req), (r as? HTTPURLResponse)?.statusCode == 200,
       let m = try? JSONDecoder().decode(Manifest.self, from: d) {
      man = m; try? d.write(to: keep)
    } else if let d = try? Data(contentsOf: keep) {
      man = try? JSONDecoder().decode(Manifest.self, from: d)
    }
    manLoaded = true
    return man
  }

  public func missing(_ rels: [String]) async -> [(rel: String, bytes: Int)] {
    _ = await manifest()
    var out: [(String, Int)] = []
    for rel in rels where !has(rel) {
      var n = man?.files[rel]?.bytes ?? 0
      if n == 0 {
        var req = URLRequest(url: remote(rel)); req.httpMethod = "HEAD"
        if let (_, r) = try? await URLSession.shared.data(for: req) { n = Int(r.expectedContentLength) }
      }
      out.append((rel, max(n, 0)))
    }
    return out
  }

  public func stored() -> (files: [(name: String, bytes: Int)], total: Int) {
    let fm = FileManager.default
    let names = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasSuffix(".safetensors") }
    let files = names.map { n in (n, ((try? fm.attributesOfItem(atPath: dir.appending(path: n).path))?[.size] as? Int) ?? 0) }
    return (files, files.reduce(0) { $0 + $1.1 })
  }

  /// drop stored weights the manifest no longer names; returns bytes freed
  public func prune() async -> Int {
    guard let m = await manifest() else { return 0 }
    let keepSet = Set(m.files.values.map { $0.file.replacingOccurrences(of: "/", with: "__") })
    var freed = 0
    for (n, b) in stored().files where !keepSet.contains(n) {
      if (try? FileManager.default.removeItem(at: dir.appending(path: n))) != nil { freed += b }
    }
    return freed
  }

  public func clear() {
    for (n, _) in stored().files { try? FileManager.default.removeItem(at: dir.appending(path: n)) }
  }

  /// download each missing file once, into the store (or into `into`, for "just this time"), checking the
  /// manifest's size and sha256; progress over all files
  public func download(_ rels: [String], into: URL? = nil, progress: @escaping @Sendable (Int, Int) -> Void) async throws {
    _ = await manifest()
    let todo = rels.filter { into != nil || !has($0) }
    var total = todo.reduce(0) { $0 + (man?.files[$1]?.bytes ?? 0) }
    var done = 0
    for rel in todo {
      let want = man?.files[rel]?.bytes
      if want == nil, let n = await missing([rel]).first?.bytes { total += n }
      let base = done, tot = total
      let tracker = Progress { got in progress(base + got, tot) }
      let (tmp, resp) = try await URLSession.shared.download(from: remote(rel), delegate: tracker)
      guard let h = resp as? HTTPURLResponse, h.statusCode == 200, !(h.value(forHTTPHeaderField: "Content-Type") ?? "").contains("text/html") else {
        throw EngineError("\(rel): HTTP \((resp as? HTTPURLResponse)?.statusCode ?? 0)")
      }
      let size = ((try? FileManager.default.attributesOfItem(atPath: tmp.path))?[.size] as? Int) ?? 0
      if let want, size != want { throw EngineError("\(rel): \(size) / \(want) bytes") }
      if let sha = man?.files[rel]?.sha256, try sha256(tmp) != sha { throw EngineError("\(rel): sha256 mismatch") }
      let dst = into.map { $0.appending(path: fileName(rel)) } ?? local(rel)
      try? FileManager.default.removeItem(at: dst)
      try FileManager.default.moveItem(at: tmp, to: dst)
      done += size
      progress(done, total)
    }
  }

  /// a small file (model.json, the sample): from the store if there, else the server (then kept)
  public func small(_ rel: String) async throws -> Data {
    _ = await manifest()
    let keep = dir.appending(path: "small__" + rel.replacingOccurrences(of: "/", with: "__"))
    var req = URLRequest(url: remote(rel)); req.cachePolicy = .reloadIgnoringLocalCacheData
    if let (d, r) = try? await URLSession.shared.data(for: req), (r as? HTTPURLResponse)?.statusCode == 200 {
      try? d.write(to: keep)
      return d
    }
    if let d = try? Data(contentsOf: keep) { return d }
    throw EngineError("not found: \(rel)")
  }

  func sha256(_ url: URL) throws -> String {
    let h = try FileHandle(forReadingFrom: url)
    defer { try? h.close() }
    var d = SHA256()
    while let chunk = try h.read(upToCount: 1 << 22), !chunk.isEmpty { d.update(data: chunk) }
    return d.finalize().map { String(format: "%02x", $0) }.joined()
  }

  /// download progress (bytes written so far)
  final class Progress: NSObject, URLSessionDownloadDelegate, Sendable {
    let f: @Sendable (Int) -> Void
    let last = Mutex(0.0)
    init(_ f: @escaping @Sendable (Int) -> Void) { self.f = f }
    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didWriteData _: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite _: Int64) {
      let now = Prof.now()
      guard last.withLock({ l in if now - l < 250 { return false }; l = now; return true }) else { return }
      f(Int(totalBytesWritten))
    }
    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {}
  }
}
