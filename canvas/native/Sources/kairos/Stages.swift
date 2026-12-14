// The three pipeline stages as in canvas/web/app/src/stage.worker.ts: polyphase Mimi encode (k streams,
// phase p delayed by p·hop; frame i covers the 80 ms ending at (i+1)·hop and belongs to phase
// (k - (i+1) % k) % k), the model (cortex or cortex + mind) and polyphase Mimi decode with overlap-add.
// MIT license.
import CoreML
import Foundation
import MLX

public enum StageKind: String, Sendable, CaseIterable, Codable { case encode, model, decode }

/// one stage's engine: a frame in, a frame out (Float PCM or Int32 codes)
public enum Frame: Sendable {
  case pcm([Float]), codes([Int32])
  public var count: Int { switch self { case .pcm(let a): a.count; case .codes(let a): a.count } }
}

/// what the model stage reports per frame (the web app's "canvas" message)
public struct CanvasReport: Sendable { public var gate: Float, surprise: Float, slots: Int, soon: Float; public var mind: MindInfo? }

@MLXActor public protocol StageEngine: AnyObject {
  func run(_ x: Frame) -> Frame
  func reset()
  var info: [String: String] { get }
}

@MLXActor public final class EncodeEngine: StageEngine {
  let es: [MimiEncoder]
  let ane: SeanetCoreML?
  var aneState: [[MLMultiArray]]
  let k: Int, hop: Int
  var win: [Float]
  var i = 0
  public var info: [String: String] { ["rate": "\(k)", "engine": ane == nil ? "mlx" : "coreml"] }
  /// ane: SEANet on Core ML (the rest on MLX); nil: all MLX
  public init(_ W: Weights, rate: Int, ane: SeanetCoreML? = nil) {
    let g = MimiEncoderGraph(W, codebooks: Codebooks(W), seanet: ane == nil)
    k = rate; hop = Mimi.frame / rate
    es = (0 ..< rate).map { _ in MimiEncoder(g) }
    self.ane = ane
    aneState = (0 ..< rate).map { _ in ane?.zeroState() ?? [] }
    win = [Float](repeating: 0, count: Mimi.frame)
  }
  func phase(_ i: Int) -> Int { (k - ((i + 1) % k)) % k }
  public func run(_ x: Frame) -> Frame {
    guard case .pcm(let s) = x else { return .codes([]) }
    win.removeFirst(hop); win.append(contentsOf: s.count == hop ? s : Array(s.prefix(hop)) + [Float](repeating: 0, count: max(0, hop - s.count)))
    let t0 = Prof.now()
    let ph = phase(i)
    let e = es[ph]
    let c: MLXArray
    if let ane {
      guard let pre = try? ane.step(win, &aneState[ph]) else { return .codes([]) }
      c = e.step(MLXArray(pre.timeMajor(), [2, Mimi.dim]))
    } else {
      c = e.step(win)
    }
    i += 1
    let t1 = Prof.now()
    eval([c] + e.state)
    Prof.add("encode.build", t1 - t0); Prof.add("encode.eval", Prof.now() - t1)
    return .codes(c.asArray(Int32.self))
  }
  public func reset() {
    win = [Float](repeating: 0, count: Mimi.frame); i = 0; es.forEach { $0.reset() }
    aneState = (0 ..< k).map { _ in ane?.zeroState() ?? [] }
  }
}

@MLXActor public final class DecodeEngine: StageEngine {
  let ds: [MimiDecoder]
  let ane: SeanetCoreML?
  var aneState: [[MLMultiArray]]
  let k: Int, hop: Int
  var ola: [Float]
  var n = 1                                  // model frame index (frame 0 is dropped by the model stage)
  public var info: [String: String] { ["rate": "\(k)", "engine": ane == nil ? "mlx" : "coreml"] }
  public init(_ W: Weights, rate: Int, ane: SeanetCoreML? = nil) {
    let g = MimiDecoderGraph(W, codebooks: Codebooks(W), seanet: ane == nil)
    k = rate; hop = Mimi.frame / rate
    ds = (0 ..< rate).map { _ in MimiDecoder(g) }
    self.ane = ane
    aneState = (0 ..< rate).map { _ in ane?.zeroState() ?? [] }
    ola = [Float](repeating: 0, count: Mimi.frame)
  }
  func phase(_ i: Int) -> Int { (k - ((i + 1) % k)) % k }
  public func run(_ x: Frame) -> Frame {
    guard case .codes(let c) = x else { return .pcm([]) }
    var w = [Float](repeating: 0, count: Mimi.frame)
    if !c.isEmpty {
      let t0 = Prof.now()
      let ph = k == 1 ? 0 : phase(n)
      let d = ds[ph]
      let y = d.step(MLXArray(c))
      let t1 = Prof.now()
      eval([y] + d.state)
      if let ane {
        // (2, 512) time-major -> (1, 512, 2) channel-major for the conv stack
        if let p = try? ane.step(y.T.asArray(Float.self), &aneState[ph]) { w = p.timeMajor() }
      } else {
        w = y.asArray(Float.self)
      }
      Prof.add("decode.build", t1 - t0); Prof.add("decode.eval", Prof.now() - t1)
    }
    if k == 1 { return .pcm(w) }
    n += 1
    ola.removeFirst(hop); ola.append(contentsOf: [Float](repeating: 0, count: hop))
    let kk = Float(k)
    for j in 0 ..< Mimi.frame { ola[j] += w[j] / kk }
    return .pcm(Array(ola[0 ..< hop]))
  }
  public func reset() {
    ola = [Float](repeating: 0, count: Mimi.frame); n = 1; ds.forEach { $0.reset() }
    aneState = (0 ..< k).map { _ in ane?.zeroState() ?? [] }
  }
}

@MLXActor public final class ModelEngine: StageEngine {
  public let mind: CanvasMind?
  public let cortex: CanvasCortex
  public var info: [String: String] { ["engine": "mlx", "mind": mind == nil ? "no" : "yes"] }
  /// the frame of step 0 (dropped by the pipeline; kept for parity checks)
  public private(set) var frame0: [Int32] = []
  public init(_ W: Weights, cfg: CanvasCfg, seed: UInt64, sampling: Sampling = Sampling(), gate: Float = 0.5) throws {
    if cfg.mind != nil { let m = try CanvasMind(W, cfg: cfg, seed: seed); mind = m; cortex = m.cortex }
    else { mind = nil; cortex = try CanvasCortex(W, cfg: cfg, seed: seed) }
    cortex.sampling = sampling; cortex.gateThreshold = gate
    frame0 = step(nil)                       // step 0 needs no user input; its frame is dropped
  }
  func step(_ u: [Int32]?) -> [Int32] { mind?.step(u) ?? cortex.step(u) }
  public func run(_ x: Frame) -> Frame {
    guard case .codes(let c) = x, !c.isEmpty else { return .codes([]) }
    return .codes(step(c))
  }
  public func reset() { if let mind { mind.reset() } else { cortex.reset() }; frame0 = step(nil) }
  public func report() -> CanvasReport {
    CanvasReport(gate: cortex.lastGate, surprise: cortex.lastSurprise, slots: cortex.S, soon: cortex.lastSoon, mind: mind?.info())
  }
  public func setGate(_ v: Float) { cortex.gateThreshold = v }
  public func setSampling(_ s: Sampling) { cortex.sampling = s }
  public func setMind(_ o: [String: Double]) {
    guard let mind else { return }
    if let v = o["blankPen"] { mind.opts.blankPen = v }
    if let v = o["gap"] { mind.opts.gap = v }
    if let v = o["maskThr"] { mind.opts.maskThr = v }
    if let v = o["thoughtThr"] { mind.opts.thoughtThr = v }
  }
}

/// optional per-phase timings (KAIROS_PROF=1): graph construction vs evaluation
public enum Prof {
  nonisolated(unsafe) public static var on = ProcessInfo.processInfo.environment["KAIROS_PROF"] != nil
  nonisolated(unsafe) public static var sync = ProcessInfo.processInfo.environment["KAIROS_PROF_SYNC"] != nil
  nonisolated(unsafe) static var acc: [String: (Double, Int)] = [:]
  public static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
  public static func add(_ k: String, _ ms: Double) { guard on else { return }; let a = acc[k] ?? (0, 0); acc[k] = (a.0 + ms, a.1 + 1) }
  public static func report() -> String { acc.keys.sorted().map { String(format: "%@ %.2f ms", $0, acc[$0]!.0 / Double(acc[$0]!.1)) }.joined(separator: "  ") }
}
