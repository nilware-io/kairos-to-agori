// Mimi's SEANet conv stacks on Core ML (Neural Engine, fp16), exported by tools/export_coreml_mimi.py as
// mlprograms with explicit state: inputs [x, s0 … sN], outputs [y, n0 … nN], nᵢ fed back as sᵢ next
// step. The transformer, down/upsampling and RVQ stay on MLX (MimiEncoderGraph / MimiDecoderGraph with
// seanet = false). MIT license.
import CoreML
import Foundation
import MLX

/// which engine runs Mimi's conv stacks: MLX (GPU) or Core ML (prefers the Neural Engine)
public enum MimiBackend: String, Sendable, Codable, CaseIterable { case mlx, coreml }

/// one exported SEANet half and its compute units; the per-stream state lives with the caller
@MLXActor public final class SeanetCoreML {
  let model: MLModel
  let inName: String, outName: String
  let inShape: [Int]
  let stateShapes: [[Int]]
  let dtype: MLMultiArrayDataType            // fp16 (Neural Engine export) or fp32
  public let units: MLComputeUnits

  /// compiled model (.mlmodelc); input / output names as exported ("pcm" -> "pre", "x" -> "pcm")
  public init(compiled url: URL, input: String, output: String, units: MLComputeUnits = .cpuAndNeuralEngine) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    model = try MLModel(contentsOf: url, configuration: cfg)
    self.units = units
    inName = input; outName = output
    let ins = model.modelDescription.inputDescriptionsByName
    guard let ic = ins[input]?.multiArrayConstraint else { throw EngineError("Core ML model has no input \(input)") }
    inShape = ic.shape.map { $0.intValue }
    dtype = ic.dataType
    var sh: [[Int]] = []
    while let c = ins["s\(sh.count)"]?.multiArrayConstraint { sh.append(c.shape.map { $0.intValue }) }
    stateShapes = sh
  }

  /// compiles an .mlpackage once into `cache` (as <name>.mlmodelc) and returns the compiled model's URL
  public nonisolated static func compiled(_ pkg: URL, cache: URL) async throws -> URL {
    let dst = cache.appendingPathComponent(pkg.deletingPathExtension().lastPathComponent + ".mlmodelc")
    let fm = FileManager.default
    if let a = try? fm.attributesOfItem(atPath: dst.path)[.modificationDate] as? Date,
       let b = try? fm.attributesOfItem(atPath: pkg.path)[.modificationDate] as? Date, a >= b { return dst }
    let tmp = try await MLModel.compileModel(at: pkg)
    try fm.createDirectory(at: cache, withIntermediateDirectories: true)
    if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
    try fm.moveItem(at: tmp, to: dst)
    return dst
  }

  public func zeroState() -> [MLMultiArray] {
    stateShapes.map { s in
      let a = try! MLMultiArray(shape: s.map { NSNumber(value: $0) }, dataType: dtype)
      a.withUnsafeMutableBytes { p, _ in p.initializeMemory(as: UInt8.self, repeating: 0) }
      return a
    }
  }

  /// one step: x (contiguous, the input's shape) -> y; state replaced by the step's new state
  public func step(_ x: [Float], _ state: inout [MLMultiArray]) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: inShape.map { NSNumber(value: $0) }, dataType: dtype)
    if dtype == .float16 {
      #if arch(arm64)
      a.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in for i in 0 ..< x.count { p[i] = Float16(x[i]) } }
      #else
      throw EngineError("fp16 Core ML models need Apple silicon")
      #endif
    } else {
      a.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in for i in 0 ..< x.count { p[i] = x[i] } }
    }
    var feats: [String: MLFeatureValue] = [inName: MLFeatureValue(multiArray: a)]
    for (i, s) in state.enumerated() { feats["s\(i)"] = MLFeatureValue(multiArray: s) }
    let out = try model.prediction(from: try MLDictionaryFeatureProvider(dictionary: feats))
    for i in 0 ..< state.count { state[i] = out.featureValue(for: "n\(i)")!.multiArrayValue! }
    return out.featureValue(for: outName)!.multiArrayValue!
  }
}

extension MLMultiArray {
  /// (1, C, T) -> row-major (T, C) floats, honouring the array's strides (ANE outputs are often padded)
  func timeMajor() -> [Float] {
    let C = shape[1].intValue, T = shape[2].intValue
    let sc = strides[1].intValue, st = strides[2].intValue
    var y = [Float](repeating: 0, count: C * T)
    switch dataType {
    case .float16:
      #if arch(arm64)
      withUnsafeBufferPointer(ofType: Float16.self) { p in
        for c in 0 ..< C { for t in 0 ..< T { y[t * C + c] = Float(p[c * sc + t * st]) } }
      }
      #endif
    default:
      withUnsafeBufferPointer(ofType: Float.self) { p in for c in 0 ..< C { for t in 0 ..< T { y[t * C + c] = p[c * sc + t * st] } } }
    }
    return y
  }
}

/// the SEANet halves for both directions, loaded from a directory holding mimi_enc / mimi_dec (fp16, for
/// the Neural Engine) or mimi_enc32 / mimi_dec32 (fp32, for the CPU) as .mlmodelc (app bundle) or
/// .mlpackage (compiled once into `cache`)
@MLXActor public final class MimiCoreML {
  public let enc: SeanetCoreML, dec: SeanetCoreML
  public init(enc: SeanetCoreML, dec: SeanetCoreML) { self.enc = enc; self.dec = dec }
  public static func load(_ dir: URL, cache: URL, units: MLComputeUnits = .cpuAndNeuralEngine, fp32: Bool = false) async throws -> MimiCoreML {
    let sfx = fp32 ? "32" : ""
    func url(_ n: String) async throws -> URL {
      let c = dir.appendingPathComponent("\(n).mlmodelc")
      if FileManager.default.fileExists(atPath: c.path) { return c }
      let p = dir.appendingPathComponent("\(n).mlpackage")
      guard FileManager.default.fileExists(atPath: p.path) else { throw EngineError("no \(n).mlmodelc / .mlpackage in \(dir.path)") }
      return try await SeanetCoreML.compiled(p, cache: cache)
    }
    let e = try await url("mimi_enc" + sfx), d = try await url("mimi_dec" + sfx)
    return MimiCoreML(enc: try SeanetCoreML(compiled: e, input: "pcm", output: "pre", units: units),
                      dec: try SeanetCoreML(compiled: d, input: "x", output: "pcm", units: units))
  }

  /// Core ML's own placement of the ops (MLComputePlan): op count per preferred device, e.g. ["ane": 180, "cpu": 4]
  public nonisolated static func placement(_ compiled: URL, units: MLComputeUnits = .cpuAndNeuralEngine) async -> [String: Int] {
    let cfg = MLModelConfiguration(); cfg.computeUnits = units
    guard let plan = try? await MLComputePlan.load(contentsOf: compiled, configuration: cfg),
          case .program(let prog) = plan.modelStructure, let main = prog.functions["main"] else { return [:] }
    var n: [String: Int] = [:]
    func walk(_ b: MLModelStructure.Program.Block) {
      for op in b.operations {
        if let u = plan.deviceUsage(for: op) {
          let k: String
          switch u.preferred { case .neuralEngine: k = "ane"; case .gpu: k = "gpu"; case .cpu: k = "cpu"; @unknown default: k = "?" }
          n[k, default: 0] += 1
        }
        op.blocks.forEach(walk)
      }
    }
    walk(main.block)
    return n
  }
}
