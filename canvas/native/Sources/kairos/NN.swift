// Shared building blocks on MLX: weights, norms, RoPE tables computed on the host exactly as the WebGPU
// engine does (canvas/web/gpu/nn.ts), streaming conv / conv-transpose with history, and KV rings.
// All tensors are f32; activations are row-major (time, channels). MIT license.
import Foundation
import MLX

/// The actor every MLX array lives on: the stages share one GPU queue, so their work is serialized here.
@globalActor public actor MLXActor {
  public static let shared = MLXActor()
}

public struct EngineError: Error, CustomStringConvertible, Sendable {
  /// English, for logs
  public let description: String
  /// the page's error code (canvas/web/app/src/i18n.ts, ERRORS): the text is looked up when it is shown
  public let code: String?
  public let args: [String: String]
  public init(_ s: String) { description = s; code = nil; args = [:] }
  public init(code: String, args: [String: String] = [:], _ s: String) { description = s; self.code = code; self.args = args }
  /// the fields of an error StageMsg / bridge reply
  public var fields: [String: Any] {
    var f: [String: Any] = ["message": description]
    if let code { f["code"] = code; f["args"] = args }
    return f
  }
}

/// A safetensors file as f32 MLX arrays (f16/bf16 are widened exactly, as st.ts does).
@MLXActor public final class Weights {
  private var t: [String: MLXArray]
  public let prefix: String
  private init(_ t: [String: MLXArray], prefix: String) { self.t = t; self.prefix = prefix }

  /// f16 matrices stay f16 (their values are exact either way; the GEMV kernel widens them to f32 in
  /// registers, so the arithmetic is f32 as in the WebGPU engine at half the memory traffic); everything
  /// else is widened to f32 once here. Set halfMatrices = false for all-f32 storage.
  public static func load(_ url: URL, halfMatrices: Bool = true) throws -> Weights {
    var raw = try loadArrays(url: url)
    for (k, v) in raw where v.dtype != .float32 && v.dtype != .int32 && v.dtype != .uint32 {
      if halfMatrices && v.dtype == .float16 && (v.ndim == 2 || k == "dep_heads") { continue }
      raw[k] = v.asType(.float32)
    }
    for chunk in Array(raw.values).chunked(64) { eval(chunk) }
    return Weights(raw, prefix: "")
  }
  public func pp(_ p: String) -> Weights { Weights(t, prefix: prefix + p + ".") }
  public func has(_ k: String) -> Bool { t[prefix + k] != nil }
  public func callAsFunction(_ k: String) -> MLXArray {
    guard let v = t[prefix + k] else { fatalError("missing tensor \(prefix + k)") }
    return v
  }
  public func host(_ k: String) -> [Float] { self(k).asType(.float32).asArray(Float.self) }
  public var keys: [String] { t.keys.filter { $0.hasPrefix(prefix) }.map { String($0.dropFirst(prefix.count)) } }
}

extension Array {
  func chunked(_ n: Int) -> [[Element]] {
    stride(from: 0, to: count, by: n).map { Array(self[$0 ..< Swift.min($0 + n, count)]) }
  }
}

// ------------------------------------------------------------------ ops

/// y = x Wᵀ (+ b); x (..., din) f32, w (dout, din) f16 or f32. Up to 64 rows: the f32-accumulating GEMV
/// kernel below (w read in its stored precision); more rows: MLX matmul in f32.
func lin(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray? = nil) -> MLXArray {
  let din = w.dim(1), dout = w.dim(0)
  let lead = Array(x.shape.dropLast()), rows = lead.reduce(1, *)
  var y: MLXArray
  if rows <= 64 && useGemv {
    let r = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : 64
    let x2 = x.reshaped([rows, din]).asType(.float32)
    let vec = din % 4 == 0
    y = gemvKernel([x2, w], template: [("T", w.dtype), ("ROWS", r), ("NR", rows), ("DIN", din), ("DOUT", dout), ("VEC", vec)],
                   grid: (32 * dout, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[rows, dout]], outputDTypes: [.float32])[0]
      .reshaped(lead + [dout])
  } else {
    y = matmul(x, (w.dtype == .float32 ? w : w.asType(.float32)).T)
  }
  return b.map { y + $0 } ?? y
}
nonisolated(unsafe) public var useGemv = ProcessInfo.processInfo.environment["KAIROS_NO_GEMV"] == nil
/// one simdgroup per output: y[r, o] = Σ_i x[r, i] · float(w[o, i]), f32 accumulation, simd_sum reduction
let gemvKernel = MLXFast.metalKernel(
  name: "kairos_gemv", inputNames: ["x", "w"], outputNames: ["y"],
  source: """
    uint o = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_threadgroup;
    float acc[ROWS];
    for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
    if (VEC) {
      const device vec<T, 4>* w4 = (const device vec<T, 4>*)(w + o * DIN);
      for (uint i = lane; i < DIN / 4; i += 32) {
        float4 wv = float4(w4[i]);
        for (int r = 0; r < NR; r++) acc[r] += dot(*((const device float4*)(x + r * DIN) + i), wv);
      }
    } else {
      for (uint i = lane; i < DIN; i += 32) {
        float wv = float(w[o * DIN + i]);
        for (int r = 0; r < NR; r++) acc[r] += x[r * DIN + i] * wv;
      }
    }
    for (int r = 0; r < NR; r++) {
      float s = simd_sum(acc[r]);
      if (lane == 0) y[r * DOUT + o] = s;
    }
    """)
@inline(__always) func rms(_ x: MLXArray, _ w: MLXArray, _ eps: Float) -> MLXArray {
  MLXFast.rmsNorm(x, weight: w, eps: eps)
}
@inline(__always) func lnorm(_ x: MLXArray, _ w: MLXArray?, _ b: MLXArray?, _ eps: Float = 1e-5) -> MLXArray {
  MLXFast.layerNorm(x, weight: w, bias: b, eps: eps)
}
@inline(__always) func elu(_ x: MLXArray) -> MLXArray { which(x .> 0, x, exp(x) - 1) }
@inline(__always) func gelu(_ x: MLXArray) -> MLXArray { 0.5 * x * (1 + erf(x * Float(0.70710678118654752))) }
@inline(__always) func silu(_ x: MLXArray) -> MLXArray { x / (1 + exp(-x)) }
/// a (..., 2 ffn) -> silu(a[:ffn]) * a[ffn:]
@inline(__always) func swiglu(_ a: MLXArray, _ ffn: Int) -> MLXArray {
  silu(a[.ellipsis, 0 ..< ffn]) * a[.ellipsis, ffn ..< 2 * ffn]
}

/// rope cos|sin table for t positions starting at pos (half-split, hd/2 freqs), as nn.ts ropeTable
func ropeTable(_ pos: Double, _ t: Int, _ hd: Int, _ theta: Double) -> [Float] {
  let half = hd / 2
  var tab = [Float](repeating: 0, count: 2 * t * half)
  for i in 0 ..< t {
    for j in 0 ..< half {
      let invf = Double(Float(1 / pow(theta, Double(2 * j) / Double(hd))))
      let a = Double(Float((pos + Double(i)) * invf))
      tab[i * half + j] = Float(cos(a))
      tab[t * half + i * half + j] = Float(sin(a))
    }
  }
  return tab
}

/// half-split RoPE on x (t, h, hd) with cos/sin (t, hd/2)
func rope(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
  let hd = x.dim(-1), half = hd / 2
  let c3 = expandedDimensions(c, axis: 1), s3 = expandedDimensions(s, axis: 1)
  let x1 = x[.ellipsis, 0 ..< half], x2 = x[.ellipsis, half ..< hd]
  return concatenated([x1 * c3 - x2 * s3, x1 * s3 + x2 * c3], axis: -1)
}
/// [cos (t·half) | sin (t·half)] host table -> (cos, sin) arrays (t, half)
func ropeArrays(_ tab: [Float], t: Int) -> (MLXArray, MLXArray) {
  let half = tab.count / (2 * t)
  let a = MLXArray(tab, [2, t, half])
  return (a[0], a[1])
}

nonisolated(unsafe) var manualMaskedAttention = ProcessInfo.processInfo.environment["KAIROS_MANUAL_ATTN"] != nil
/// softmax attention of q (t, h, hd) over k, v (n, h, hd), optional boolean mask (t, n) -> (t, h·hd)
func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, mask: MLXArray? = nil) -> MLXArray {
  let t = q.dim(0), h = q.dim(1), hd = q.dim(2)
  if let mask, manualMaskedAttention {
    let qq = q.transposed(1, 0, 2), kk = k.transposed(1, 2, 0), vv = v.transposed(1, 0, 2)   // (h,t,hd) (h,hd,n) (h,n,hd)
    let sc = which(mask[.newAxis], matmul(qq, kk) * (1 / sqrt(Float(hd))), MLXArray(-Float.infinity))
    return matmul(softmax(sc, axis: -1, precise: true), vv).transposed(1, 0, 2).reshaped([t, h * hd])
  }
  let qq = q.transposed(1, 0, 2)[.newAxis], kk = k.transposed(1, 0, 2)[.newAxis], vv = v.transposed(1, 0, 2)[.newAxis]
  let o = MLXFast.scaledDotProductAttention(queries: qq, keys: kk, values: vv, scale: 1 / sqrt(Float(hd)),
                                            mask: mask.map { .array($0) } ?? .none)
  return o[0].transposed(1, 0, 2).reshaped([t, h * hd])
}

/// test hook for the CLI
public func attendForTest(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ m: MLXArray?) -> MLXArray { attend(q, k, v, mask: m) }

/// The iOS Simulator has no Metal device MLX can use. MLX built with Metal needs it even on the CPU
/// stream (eval creates a Metal event), so there the model cannot run: the app shows this instead of
/// crashing. The UI still works there.
public let simulatorUnsupported: EngineError? = {
  #if targetEnvironment(simulator)
  EngineError(code: "mlx_simulator", "MLX needs a real device's GPU; the iOS Simulator is not supported")
  #else
  nil
  #endif
}()
