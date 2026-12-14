// Streaming Mimi encoder / decoder on MLX: a port of canvas/web/gpu/mimi.ts (itself candle's mimi, v0.1
// config). 80 ms (1920 samples, 24 kHz) in, 12 codes out, and back.
//
// Each half is written as a pure function (inputs, state) -> (outputs, state) and compiled once by MLX
// (fused kernels, one graph replay per frame). The state is explicit: conv histories, transposed-conv
// overlaps and the transformer's KV rings. The SEANet conv stacks can instead run on the Neural Engine
// (CoreMLMimi): then only the transformer / downsample / RVQ (encoder) or VQ / upsample / transformer
// (decoder) run here. MIT license.
import Foundation
import MLX

public enum Mimi {
  public static let frame = 1920, nq = 12, bins = 2048, qdim = 256, dim = 512
  static let ratios = [8, 6, 5, 4]
  static let nl = 8, nh = 8, hd = 64, ffn = 2048, ctx = 250
}

/// MLX compile switch (KAIROS_NO_COMPILE=1: plain lazy graphs, needed for debug taps)
nonisolated(unsafe) public var useCompile = ProcessInfo.processInfo.environment["KAIROS_NO_COMPILE"] == nil
@MLXActor func maybeCompile(_ f: @escaping ([MLXArray]) -> [MLXArray]) -> ([MLXArray]) -> [MLXArray] {
  useCompile ? compile(f) : f
}

/// host bookkeeping of a KV ring of R slots fed t rows per step (attn_cache semantics): the validity mask
/// (t, R), the one-hot write slots and the RoPE table of the step
struct RingClock {
  let R: Int, t: Int, ctx: Int
  var pos = 0
  var slotPos: [Int]
  init(R: Int, t: Int, ctx: Int) { self.R = R; self.t = t; self.ctx = ctx; slotPos = [Int](repeating: -1, count: R) }
  mutating func reset() { pos = 0; slotPos = [Int](repeating: -1, count: R) }
  /// [mask (t, R) bool, onehot_0 .. onehot_{t-1} (R, 1, 1) bool, cos (t, hd/2), sin (t, hd/2)]
  mutating func next(hd: Int, theta: Double) -> [MLXArray] {
    for i in 0 ..< t { slotPos[(pos + i) % R] = pos + i }
    var m = [Bool](repeating: false, count: t * R)
    for i in 0 ..< t {
      let q = pos + i
      for s in 0 ..< R { let kp = slotPos[s]; m[i * R + s] = kp >= 0 && kp <= q && q - kp <= ctx }
    }
    var out = [MLXArray(m, [t, R])]
    for i in 0 ..< t { var oh = [Bool](repeating: false, count: R); oh[(pos + i) % R] = true; out.append(MLXArray(oh, [R, 1, 1])) }
    let (c, s) = ropeArrays(ropeTable(Double(pos), t, hd, theta), t: t)
    out += [c, s]
    pos += t
    return out
  }
}

/// streaming causal conv1d (StreamConv / conv + hist_shift kernels) as a pure function of the history
@MLXActor struct ConvW {
  let w: MLXArray, b: MLXArray?
  let cin: Int, k: Int, stride: Int, dil: Int, hl: Int
  init(_ ws: Weights, cin: Int, k: Int, stride: Int = 1, dil: Int = 1) {
    w = ws("weight").transposed(0, 2, 1)       // torch (cout, cin, k) -> mlx (cout, k, cin)
    b = ws.has("bias") ? ws("bias") : nil
    self.cin = cin; self.k = k; self.stride = stride; self.dil = dil
    hl = (k - 1) * dil + 1 - stride
  }
  var zeroState: [MLXArray] { hl > 0 ? [MLXArray.zeros([hl, cin])] : [] }
  /// x (l, cin), h (hl, cin) -> y (l / stride, cout), new h
  func apply(_ x: MLXArray, _ h: MLXArray?) -> (MLXArray, MLXArray?) {
    var full = x, nh: MLXArray? = nil
    if hl > 0, let h { full = concatenated([h, x], axis: 0); nh = full[(full.dim(0) - hl)...] }
    let y = conv1d(full[.newAxis], w, stride: stride, dilation: dil)[0]
    return (b.map { y + $0 } ?? y, nh)
  }
}

/// streaming conv-transpose1d with overlap state (StreamConvTr / convtr kernel)
@MLXActor struct ConvTrW {
  let w: MLXArray, b: MLXArray?
  let cout: Int, k: Int, s: Int, depthwise: Bool, ol: Int
  init(_ ws: Weights, cout: Int, k: Int, s: Int, depthwise: Bool = false) {
    w = ws("weight").transposed(1, 2, 0)       // torch (cin, cout/groups, k) -> mlx (cout, k, cin/groups)
    b = ws.has("bias") ? ws("bias") : nil
    self.cout = cout; self.k = k; self.s = s; self.depthwise = depthwise; ol = k - s
  }
  var zeroState: [MLXArray] { [MLXArray.zeros([ol, cout])] }
  /// x (l, cin), ov (ol, cout) -> y (l·s, cout), new ov
  func apply(_ x: MLXArray, _ ov: MLXArray) -> (MLXArray, MLXArray) {
    let l = x.dim(0), lo = l * s
    var full: MLXArray
    if depthwise {                               // full[t·s + j, o] += x[t, o] · w[o, j]
      let wk = w[0]                              // (k, cout)
      full = MLXArray.zeros([(l - 1) * s + k, cout])
      for t in 0 ..< l {
        full = concatenated([full[0 ..< t * s], full[(t * s) ..< (t * s + k)] + x[t ..< t + 1] * wk, full[(t * s + k)...]], axis: 0)
      }
    } else {
      full = convTransposed1d(x[.newAxis], w, stride: s)[0]
    }
    var y = concatenated([full[0 ..< ol] + ov, full[ol ..< lo]], axis: 0)
    if let b { y = y + b }
    return (y, full[lo...])
  }
}

@MLXActor struct ResW {
  let c1: ConvW, c2: ConvW
  init(_ w: Weights, dim: Int) {
    c1 = ConvW(w.pp("block.1.conv"), cin: dim, k: 3)
    c2 = ConvW(w.pp("block.3.conv"), cin: dim / 2, k: 1)
  }
  func apply(_ x: MLXArray, _ h: MLXArray) -> (MLXArray, MLXArray) {
    let (y, nh) = c1.apply(elu(x), h)
    return (x + c2.apply(elu(y), nil).0, nh!)
  }
}

/// 8-layer streaming transformer over t rows (t, 512), KV rings of CTX slots
@MLXActor struct MimiTransformerW {
  let layers: [Weights]
  init(_ w: Weights) { layers = (0 ..< Mimi.nl).map { w.pp("layers.\($0)") } }
  var zeroState: [MLXArray] { (0 ..< 2 * Mimi.nl).map { _ in MLXArray.zeros([Mimi.ctx, Mimi.nh, Mimi.hd]) } }
  /// ring = [mask, onehots..., cos, sin]; st = [kc_0..kc_7, vc_0..vc_7]
  func apply(_ xin: MLXArray, ring: [MLXArray], _ st: [MLXArray], tap: ((String, MLXArray) -> Void)? = nil) -> (MLXArray, [MLXArray]) {
    let t = xin.dim(0), H = Mimi.nh, HD = Mimi.hd
    let mask = ring[0], oh = Array(ring[1 ... t]), c = ring[t + 1], s = ring[t + 2]
    var x = xin, kc = Array(st[0 ..< Mimi.nl]), vc = Array(st[Mimi.nl...])
    for (i, L) in layers.enumerated() {
      let h = lnorm(x, L("input_layernorm.weight"), L("input_layernorm.bias"))
      let q = rope(lin(h, L("self_attn.q_proj.weight")).reshaped([t, H, HD]), cos: c, sin: s)
      let k = rope(lin(h, L("self_attn.k_proj.weight")).reshaped([t, H, HD]), cos: c, sin: s)
      let v = lin(h, L("self_attn.v_proj.weight")).reshaped([t, H, HD])
      for j in 0 ..< t { kc[i] = which(oh[j], k[j ..< j + 1], kc[i]); vc[i] = which(oh[j], v[j ..< j + 1], vc[i]) }
      let att = attend(q, kc[i], vc[i], mask: mask)
      let o = lin(att, L("self_attn.o_proj.weight"))
      x = x + o * L("self_attn_layer_scale.scale")
      let h2 = lnorm(x, L("post_attention_layernorm.weight"), L("post_attention_layernorm.bias"))
      let ff2 = gelu(lin(h2, L("mlp.fc1.weight")))
      x = x + lin(ff2, L("mlp.fc2.weight")) * L("mlp_layer_scale.scale")
      if i == 0, let tap { tap("n1", h); tap("att", att); tap("o", o); tap("ff2", ff2); tap("x1", x) }
    }
    return (x, kc + vc)
  }
}

/// codebooks e[k] = embed_sum / max(usage, 1e-5) (k = 0 semantic, 1..11 acoustic) and c2 = |e|²/2
@MLXActor public final class Codebooks {
  let e: MLXArray, c2: MLXArray      // (12, 2048, 256), (12, 2048)
  public init(_ W: Weights) {
    let nq = Mimi.nq, n = Mimi.bins, d = Mimi.qdim
    var e = [Float](repeating: 0, count: nq * n * d), c2 = [Float](repeating: 0, count: nq * n)
    for k in 0 ..< nq {
      let name = k == 0 ? "semantic" : "acoustic", li = k == 0 ? 0 : k - 1
      let C = W.pp("quantizer.\(name)_residual_vector_quantizer.layers.\(li).codebook")
      let sum = C.host("embed_sum"), use = C.host("cluster_usage")
      for i in 0 ..< n {
        let u = Double(max(use[i], 1e-5))
        var s = 0.0
        for j in 0 ..< d {
          let v = Float(Double(sum[i * d + j]) / u)
          e[(k * n + i) * d + j] = v; s += Double(v) * Double(v)
        }
        c2[k * n + i] = Float(s / 2)
      }
    }
    self.e = MLXArray(e, [nq, n, d]); self.c2 = MLXArray(c2, [nq, n])
    eval(self.e, self.c2)
  }
}

/// the encoder's weights and compiled step. seanet = false: the conv stack runs elsewhere (Core ML) and the
/// step starts from its output (2, 512)
@MLXActor public final class MimiEncoderGraph {
  let conv0: ConvW, blocks: [(ResW, ConvW)], convOut: ConvW, tr: MimiTransformerW, down: ConvW
  let cb: Codebooks, semIn: MLXArray, acIn: MLXArray
  public let seanet: Bool
  var fn: (([MLXArray]) -> [MLXArray])!
  var tap: ((String, MLXArray) -> Void)?

  public init(_ W: Weights, codebooks: Codebooks, seanet: Bool = true) {
    let E = W.pp("encoder")
    conv0 = ConvW(E.pp("layers.0.conv"), cin: 1, k: 7)
    var c = 64, li = 1
    var bl: [(ResW, ConvW)] = []
    for r in Mimi.ratios.reversed() {
      bl.append((ResW(E.pp("layers.\(li)"), dim: c), ConvW(E.pp("layers.\(li + 2).conv"), cin: c, k: 2 * r, stride: r)))
      c *= 2; li += 3
    }
    blocks = bl
    convOut = ConvW(E.pp("layers.\(li + 1).conv"), cin: c, k: 3)
    tr = MimiTransformerW(W.pp("encoder_transformer"))
    down = ConvW(W.pp("downsample.conv"), cin: Mimi.dim, k: 4, stride: 2)
    cb = codebooks
    semIn = W("quantizer.semantic_residual_vector_quantizer.input_proj.weight").squeezed(axis: -1)
    acIn = W("quantizer.acoustic_residual_vector_quantizer.input_proj.weight").squeezed(axis: -1)
    self.seanet = seanet
    fn = maybeCompile { [unowned self] in self.pure($0) }
  }

  /// state layout: [seanet histories (if seanet)] + [downsample history, kc x 8, vc x 8]
  var seanetState: [MLXArray] { conv0.zeroState + blocks.flatMap { $0.0.c1.zeroState + $0.1.zeroState } + convOut.zeroState }
  public var zeroState: [MLXArray] { (seanet ? seanetState : []) + down.zeroState + tr.zeroState }

  /// inputs: [pcm (1920) | pre (2, 512), rep (bool), mask, oh0, oh1, cos, sin] + state -> [codes (12)] + state
  func pure(_ a: [MLXArray]) -> [MLXArray] {
    var st = Array(a[7...]), ns: [MLXArray] = []
    var x: MLXArray
    if seanet {
      var h: MLXArray?
      (x, h) = conv0.apply(a[0].reshaped([Mimi.frame, 1]), st.removeFirst()); ns.append(h!)
      tap?("l0", x)
      var li = 1
      for (rb, conv) in blocks {
        (x, h) = rb.apply(x, st.removeFirst()); ns.append(h!); tap?("res\(li)", x)
        (x, h) = conv.apply(elu(x), st.removeFirst()); ns.append(h!); tap?("conv\(li + 2)", x)
        li += 3
      }
      (x, h) = convOut.apply(elu(x), st.removeFirst()); ns.append(h!)
    } else {
      x = a[0].reshaped([2, Mimi.dim])
    }
    tap?("pretr", x)
    // downsample: replicate-padded on the very first frame (conv kernel's rep flag)
    let dh = st.removeFirst()
    let (y, trs) = tr.apply(x, ring: Array(a[2 ..< 7]), st, tap: tap)
    tap?("tr", y)
    let h0 = which(a[1], broadcast(y[0 ..< 1], to: [down.hl, Mimi.dim]), dh)
    let (z, ndh) = down.apply(y, h0)
    tap?("z", z)
    return [quantize(z)] + ns + [ndh!] + trs
  }

  /// split RVQ (vq_argmin / vq_sub) -> 12 codes (int32)
  func quantize(_ z: MLXArray) -> MLXArray {
    var out: [MLXArray] = []
    let zs = z.reshaped([Mimi.dim])
    out.append(argMin(cb.c2[0] - matmul(cb.e[0], lin(zs, semIn))))
    var r = lin(zs, acIn)
    for k in 1 ..< Mimi.nq {
      let idx = argMin(cb.c2[k] - matmul(cb.e[k], r))
      out.append(idx)
      if k < Mimi.nq - 1 { r = r - take(cb.e[k], idx, axis: 0) }
    }
    return stacked(out).asType(.int32)
  }
}

/// one streaming encoder (one polyphase stream): its state and ring clock
@MLXActor public final class MimiEncoder {
  let g: MimiEncoderGraph
  var state: [MLXArray]
  var clock = RingClock(R: Mimi.ctx, t: 2, ctx: Mimi.ctx)
  var first = true
  public var tap: ((String, MLXArray) -> Void)? { get { g.tap } set { g.tap = newValue } }
  public init(_ g: MimiEncoderGraph) { self.g = g; state = g.zeroState }
  public convenience init(_ W: Weights, codebooks: Codebooks) { self.init(MimiEncoderGraph(W, codebooks: codebooks)) }
  func reset() { state = g.zeroState; clock.reset(); first = true }
  /// pcm (1920) or, without SEANet, the conv stack's output (2, 512) -> codes (lazy; state evaluated with them)
  public func step(_ x: MLXArray) -> MLXArray {
    let out = g.fn([x, MLXArray(first)] + clock.next(hd: Mimi.hd, theta: 10000) + state)
    first = false
    state = Array(out[1...])
    return out[0]
  }
  public func step(_ pcm: [Float]) -> MLXArray { step(MLXArray(pcm)) }
  var pending: [MLXArray] { state }
}

/// the decoder's weights and compiled step; seanet = false: the step ends at the transformer output (2, 512)
@MLXActor public final class MimiDecoderGraph {
  let up: ConvTrW, tr: MimiTransformerW, conv0: ConvW, blocks: [(ConvTrW, ResW)], convOut: ConvW
  let cb: Codebooks, semOut: MLXArray, acOut: MLXArray
  public let seanet: Bool
  var fn: (([MLXArray]) -> [MLXArray])!

  public init(_ W: Weights, codebooks: Codebooks, seanet: Bool = true) {
    cb = codebooks
    semOut = W("quantizer.semantic_residual_vector_quantizer.output_proj.weight").squeezed(axis: -1)
    acOut = W("quantizer.acoustic_residual_vector_quantizer.output_proj.weight").squeezed(axis: -1)
    up = ConvTrW(W.pp("upsample.conv"), cout: Mimi.dim, k: 4, s: 2, depthwise: true)
    tr = MimiTransformerW(W.pp("decoder_transformer"))
    let D = W.pp("decoder")
    var c = 1024, li = 1
    conv0 = ConvW(D.pp("layers.0.conv"), cin: Mimi.dim, k: 7)
    var bl: [(ConvTrW, ResW)] = []
    for r in Mimi.ratios {
      bl.append((ConvTrW(D.pp("layers.\(li + 1).conv"), cout: c / 2, k: 2 * r, s: r), ResW(D.pp("layers.\(li + 2)"), dim: c / 2)))
      c /= 2; li += 3
    }
    blocks = bl
    convOut = ConvW(D.pp("layers.\(li + 1).conv"), cin: c, k: 3)
    self.seanet = seanet
    fn = maybeCompile { [unowned self] in self.pure($0) }
  }

  public var zeroState: [MLXArray] {
    up.zeroState + tr.zeroState + (seanet ? conv0.zeroState + blocks.flatMap { $0.0.zeroState + $0.1.c1.zeroState } + convOut.zeroState : [])
  }

  /// inputs: [codes (12), mask, oh0, oh1, cos, sin] + state -> [pcm (1920) | x (2, 512)] + state
  func pure(_ a: [MLXArray]) -> [MLXArray] {
    var st = Array(a[6...]), ns: [MLXArray] = []
    // vq_gather + output_proj (semantic, then the 11 acoustic codebooks summed)
    let idx = minimum(a[0].asType(.int32), Int32(Mimi.bins - 1)) + MLXArray(Int32(Mimi.bins)) * MLXArray(0 ..< Int32(Mimi.nq))
    let rows = take(cb.e.reshaped([Mimi.nq * Mimi.bins, Mimi.qdim]), idx, axis: 0)
    let z = (lin(rows[0], semOut) + lin(rows[1...].sum(axis: 0), acOut)).reshaped([1, Mimi.dim])
    let (u, nov) = up.apply(z, st.removeFirst()); ns.append(nov)
    let trs = Array(st[0 ..< 2 * Mimi.nl]); st.removeFirst(2 * Mimi.nl)
    var (x, ntr) = tr.apply(u, ring: Array(a[1 ..< 6]), trs)
    ns += ntr
    if !seanet { return [x] + ns }
    var h: MLXArray?
    (x, h) = conv0.apply(x, st.removeFirst()); ns.append(h!)
    for (ct, rb) in blocks {
      var o: MLXArray
      (x, o) = ct.apply(elu(x), st.removeFirst()); ns.append(o)
      (x, o) = rb.apply(x, st.removeFirst()); ns.append(o)
    }
    (x, h) = convOut.apply(elu(x), st.removeFirst()); ns.append(h!)
    return [x.reshaped([Mimi.frame])] + ns
  }
}

@MLXActor public final class MimiDecoder {
  let g: MimiDecoderGraph
  var state: [MLXArray]
  var clock = RingClock(R: Mimi.ctx, t: 2, ctx: Mimi.ctx)
  public init(_ g: MimiDecoderGraph) { self.g = g; state = g.zeroState }
  public convenience init(_ W: Weights, codebooks: Codebooks) { self.init(MimiDecoderGraph(W, codebooks: codebooks)) }
  func reset() { state = g.zeroState; clock.reset() }
  public func step(_ codes: MLXArray) -> MLXArray {
    let out = g.fn([codes] + clock.next(hd: Mimi.hd, theta: 10000) + state)
    state = Array(out[1...])
    return out[0]
  }
}

/// micro-benchmark of the Mimi pieces (kairos-cli perf): ms per call, each piece compiled on its own
@MLXActor public func mimiPerf(_ W: Weights) -> [(String, Double)] {
  let cb = Codebooks(W)
  let eg = MimiEncoderGraph(W, codebooks: cb), dg = MimiDecoderGraph(W, codebooks: cb)
  func time(_ f: () -> [MLXArray]) -> Double {
    for _ in 0 ..< 5 { eval(f()) }
    let t0 = Prof.now(); for _ in 0 ..< 30 { eval(f()) }
    return (Prof.now() - t0) / 30
  }
  let pcm = MLXRandom.normal([Mimi.frame]) * 0.1, x2 = MLXRandom.normal([2, Mimi.dim])
  var clock = RingClock(R: Mimi.ctx, t: 2, ctx: Mimi.ctx)
  let ring = clock.next(hd: Mimi.hd, theta: 10000)
  let encSea = maybeCompile { (a: [MLXArray]) -> [MLXArray] in
    var x = eg.conv0.apply(a[0].reshaped([Mimi.frame, 1]), MLXArray.zeros([6, 1])).0
    for (rb, conv) in eg.blocks { x = rb.apply(x, MLXArray.zeros([2, x.dim(1)])).0; x = conv.apply(elu(x), MLXArray.zeros([conv.hl, conv.cin])).0 }
    return [eg.convOut.apply(elu(x), MLXArray.zeros([2, eg.convOut.cin])).0]
  }
  let trf = maybeCompile { (a: [MLXArray]) -> [MLXArray] in [eg.tr.apply(a[0], ring: ring, eg.tr.zeroState).0] }
  let rvq = maybeCompile { (a: [MLXArray]) -> [MLXArray] in [eg.quantize(a[0][0 ..< 1])] }
  var out: [(String, Double)] = []
  out.append(("enc seanet", time { encSea([pcm]) }))
  out.append(("enc transformer", time { trf([x2]) }))
  out.append(("enc rvq", time { rvq([x2]) }))
  let decSea = maybeCompile { (a: [MLXArray]) -> [MLXArray] in
    var x = dg.conv0.apply(a[0], MLXArray.zeros([6, Mimi.dim])).0
    for (ct, rb) in dg.blocks { x = ct.apply(elu(x), MLXArray.zeros([ct.ol, ct.cout])).0; x = rb.apply(x, MLXArray.zeros([2, x.dim(1)])).0 }
    return [dg.convOut.apply(elu(x), MLXArray.zeros([2, dg.convOut.cin])).0]
  }
  out.append(("dec seanet", time { decSea([x2]) }))
  // the decoder's conv-transposes alone
  var x = MLXRandom.normal([2, 1024])
  for (i, (ct, _)) in dg.blocks.enumerated() {
    let xi = x
    out.append(("dec convtr\(i) \(xi.shape)", time { [ct.apply(xi, MLXArray.zeros([ct.ol, ct.cout])).0] }))
    x = MLXRandom.normal([xi.dim(0) * ct.s, ct.cout])
  }
  return out
}
