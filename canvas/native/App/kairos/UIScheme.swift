// Serves the bundled web app (bundle/ui: the vite build) at kairos-app://app/ — a custom scheme rather
// than file:// so that module scripts, relative URLs and localStorage behave as on the web. The page's
// telemetry POSTs are acknowledged and dropped, or with KAIROS_TELEMETRY=1 appended as JSON lines to
// Application Support/kairos/telemetry.jsonl (on this device only). MIT license.
import Foundation
import kairos
import WebKit

struct UIScheme: URLSchemeHandler {
  static let scheme = "kairos-app"
  static let start = URL(string: "\(scheme)://app/index.html")!
  let root: URL
  static let telemetry: URL? = ProcessInfo.processInfo.environment["KAIROS_TELEMETRY"] == nil ? nil
    : dataDir.appending(path: "telemetry.jsonl")

  static let types = ["html": "text/html", "js": "text/javascript", "mjs": "text/javascript", "css": "text/css", "json": "application/json",
                      "svg": "image/svg+xml", "png": "image/png", "webmanifest": "application/manifest+json", "wasm": "application/wasm",
                      "woff2": "font/woff2", "txt": "text/plain"]

  func reply(for request: URLRequest) -> AsyncThrowingStream<URLSchemeTaskResult, any Error> {
    let root = self.root
    return AsyncThrowingStream { c in
      guard let url = request.url else { c.finish(throwing: URLError(.badURL)); return }
      func respond(_ code: Int, _ data: Data, _ type: String) {
        let h = HTTPURLResponse(url: url, statusCode: code, httpVersion: "HTTP/1.1",
                                headerFields: ["Content-Type": type, "Content-Length": "\(data.count)", "Cache-Control": "no-cache"])!
        c.yield(.response(h))
        if !data.isEmpty { c.yield(.data(data)) }
        c.finish()
      }
      var path = url.path(percentEncoded: false)
      if path.isEmpty || path.hasSuffix("/") { path += "index.html" }
      if path.hasSuffix("/telemetry") {
        if let t = Self.telemetry, let body = request.httpBody,
           let evs = try? JSONSerialization.jsonObject(with: body) as? [Any] {
          let lines = evs.compactMap { try? JSONSerialization.data(withJSONObject: $0) }.map { String(decoding: $0, as: UTF8.self) + "\n" }.joined()
          if let h = try? FileHandle(forWritingTo: t) { h.seekToEndOfFile(); h.write(Data(lines.utf8)); try? h.close() }
          else { try? Data(lines.utf8).write(to: t) }
        }
        respond(204, Data(), "text/plain"); return
      }
      let file = root.appending(path: String(path.drop { $0 == "/" })).standardizedFileURL
      guard file.path.hasPrefix(root.standardizedFileURL.path + "/"), let d = try? Data(contentsOf: file) else {
        respond(404, Data("not found".utf8), "text/plain"); return
      }
      respond(200, d, Self.types[file.pathExtension.lowercased()] ?? "application/octet-stream")
    }
  }
}
