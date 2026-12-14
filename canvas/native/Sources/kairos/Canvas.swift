// The canvas "cortex" (canvas3) on MLX: a port of canvas/web/gpu/canvas.ts (CanvasGpu) with the same host
// side (geometry, xorshift noise, slot features) so a seeded run follows the WebGPU engine step by step.
// MIT license.
import Foundation
import MLX

public struct CanvasCfg: Codable, Sendable {
  public var n_q: Int, card: Int, context: Int, d_model: Int, n_layers: Int, n_heads: Int, ffn_dim: Int
  public var rope_theta: Double, norm_eps: Double, horizon: Int, max_block: Int, d_lat: Int, d_enc: Int, d_can: Int
  public var den_layers: Int, den_heads: Int, den_ffn: Int, sigma_min: Double, sigma_max: Double
  public var depth_d_model: Int, depth_n_layers: Int, depth_n_heads: Int, depth_ffn_dim: Int, depth_factor: Int
  public var rate: Int?, onset_mix: Int?, step: Int?
  public var mind: MindJson?
}

public struct Sampling: Sendable, Equatable {
  public var temp: Float = 0.8, topK = 250, tempAc: Float = 0.7, topKAc = 250
  public init(temp: Float = 0.8, topK: Int = 250, tempAc: Float = 0.7, topKAc: Int = 250) {
    self.temp = temp; self.topK = topK; self.tempAc = tempAc; self.topKAc = topKAc
  }
}

// canvas3 time features: φ(z(x)), z(x) = sign(x) ln(1 + |x| / 10 ms), 12 log-spaced periods 0.3..30
let timeW: [Float] = (0 ..< 12).map { k in
  let p = Float(pow(10, log10(0.3) + Double(k) * (log10(30) - log10(0.3)) / 11))
  return Float(2 * Double.pi / Double(p))
}
func phiZ(_ x: Double, _ out: inout [Float], _ o: Int) {
  let sg: Double = x > 0 ? 1 : (x < 0 ? -1 : 0)
  let z = Float(sg * log1p(abs(x) / 0.01))
  out[o] = z / 4
  for k in 0 ..< 12 {
    let a = Double(Float(Double(z) * Double(timeW[k])))
    out[o + 1 + k] = Float(sin(a)); out[o + 13 + k] = Float(cos(a) - 1)
  }
}
func erfAS(_ x: Double) -> Double {        // Abramowitz-Stegun 7.1.26 (as canvas.ts erf)
  let s: Double = x > 0 ? 1 : (x < 0 ? -1 : 0), a = abs(x), t = 1 / (1 + 0.3275911 * a)
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a))
}

/// slot geometry (same rules as canvas/geometry.py)
struct Geometry {
  var slots: [(Int, Int)] = []
  var parent: [Int] = []
  let h: Int, maxBlock: Int
  init(h: Int, maxBlock: Int) {
    self.h = h; self.maxBlock = maxBlock
    spawn(0)
    parent = slots.map { _ in -1 }
  }
  mutating func spawn(_ t: Int) {
    var end = slots.last.map { $0.0 + $0.1 } ?? t
    while end < t + h {
      var best = 1, s = 1
      while s <= maxBlock { if end % s == 0 && s <= max(end - t, 1) { best = s }; s *= 2 }
      slots.append((end, best))
      end += best
    }
  }
  mutating func advance(_ t: Int) {
    let old = slots
    slots = []
    var par: [Int] = []
    for (i, (a, s)) in old.enumerated() {
      if a + s <= t { continue }
      var stack: [(Int, Int)] = [(a, s)]
      while !stack.isEmpty {
        let (a2, s2) = stack.removeFirst()
        if a2 + s2 <= t { continue }
        if s2 > max(a2 - t, 1) { let hh = s2 / 2; stack.insert((a2 + hh, hh), at: 0); stack.insert((a2, hh), at: 0) }
        else { slots.append((a2, s2)); par.append(i) }
      }
    }
    let n = slots.count
    spawn(t)
    for _ in n ..< slots.count { par.append(-1) }
    parent = par
  }
}

/// xorshift64* identical to engine/src/lib.rs Rng and canvas.ts Rng
struct Rng {
  var s: UInt64
  init(seed: UInt64) { s = max(1, seed) }
  mutating func next() -> Float {
    var x = s
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27
    s = x
    let r = x &* 0x2545F4914F6CDD1D
    return Float((Double(r >> 40) + 0.5) / 16777216)
  }
  mutating func gauss() -> Float {
    let u1 = max(Double(next()), 1e-7), u2 = Double(next())
    return Float(sqrt(-2 * log(u1)) * cos(2 * Double.pi * u2))
  }
}

/// host inputs of a single-query ring step at absolute position pos (R slots): one-hot write slot (R, 1, 1)
/// and the keys a query may see (1, R): slots 0..<min(pos+1, R) (attn_cache with positions restarting at 0)
func ringStep(_ pos: Int, _ R: Int, ntot: Int? = nil) -> (MLXArray, MLXArray) {
  var oh = [Bool](repeating: false, count: R); oh[pos % R] = true
  let n = min(ntot ?? pos + 1, R)
  return (MLXArray(oh, [R, 1, 1]), MLXArray((0 ..< R).map { $0 < n }, [1, R]))
}
func ringValid(_ ntot: Int, _ R: Int) -> MLXArray { MLXArray((0 ..< R).map { $0 < min(ntot, R) }, [1, R]) }

/// pre-norm block, SwiGLU MLP, single-step ring attention (canvas.ts Block) as a pure function of its ring
@MLXActor struct BlockW {
  let w: Weights, d: Int, h: Int, ffn: Int, size: Int, eps: Float
  var zeroState: [MLXArray] { [MLXArray.zeros([size, h, d / h]), MLXArray.zeros([size, h, d / h])] }
  /// x (1, d); oh (R, 1, 1) write slot; valid (1, R); rope (cos, sin) (1, hd/2) or nil -> x, kc, vc
  func apply(_ x: MLXArray, _ kc: MLXArray, _ vc: MLXArray, oh: MLXArray, valid: MLXArray, rope r: (MLXArray, MLXArray)?) -> (MLXArray, MLXArray, MLXArray) {
    let hd = d / h
    let qkv = lin(rms(x, w("n1.weight"), eps), w("attn.qkv.weight"))
    var q = qkv[0..., 0 ..< d].reshaped([1, h, hd]), k = qkv[0..., d ..< 2 * d].reshaped([1, h, hd])
    let v = qkv[0..., (2 * d) ..< (3 * d)].reshaped([1, h, hd])
    if let r { q = rope(q, cos: r.0, sin: r.1); k = rope(k, cos: r.0, sin: r.1) }
    let nk = which(oh, k, kc), nv = which(oh, v, vc)
    var y = x + lin(attend(q, nk, nv, mask: valid), w("attn.proj.weight"))
    y = y + lin(swiglu(lin(rms(y, w("n2.weight"), eps), w("mlp.w_in.weight")), ffn), w("mlp.w_out.weight"))
    return (y, nk, nv)
  }
}

/// top-k / temperature sampling of logits (n) (sample kernel): temp <= 0 -> argmax (first on ties);
/// else the k largest, p ∝ exp((v - max) / temp) in index order, first index whose cumulative mass >= u·total.
/// temp, k (effective, 1..n) and u are arrays so that one compiled graph serves every setting.
func sampleCode(_ lg: MLXArray, temp: MLXArray, k: MLXArray, u: MLXArray) -> MLXArray {
  let n = lg.dim(0)
  let greedy = argMax(lg).asType(.int32)
  let mx = lg.max()
  let thr = take(sorted(lg), MLXArray(Int32(n)) - k)
  let e = which(lg .>= thr, exp((lg - mx) / maximum(temp, MLXArray(Float(1e-6)))), MLXArray(Float(0)))
  let cs = cumsum(e)
  let tgt = u * cs[n - 1]
  let pick = argMax(cs .>= tgt).asType(.int32)
  return which(temp .<= 0, greedy, which(tgt .<= 0, greedy, pick))
}

public struct CortexOut { public var frame: MLXArray; public var gate: MLXArray; public var surprise: MLXArray; public var onset: MLXArray? }

/// the cortex of one frame as four compiled pieces: A (slot canvas, S rows), B (temporal transformer, fixed
/// shapes), C (denoiser + gate, S rows), D (depth transformer + sampling, fixed). A and C retrace once per
/// distinct slot count S; B and D are traced once.
@MLXActor public final class CanvasCortex {
  let W: Weights, c: CanvasCfg
  let rate: Int, smax: Int, eps: Float
  var geo: Geometry
  var rng: Rng
  public var pos = 0
  public var S = 0
  public var sampling = Sampling()
  public var gateThreshold: Float = 0.5
  public var noiseScale: Double = 1
  public var lastGate: Float = 0, lastSurprise: Float = 0, lastSoon: Float = -1
  let hasPhi: Bool, hasOnset: Bool
  // state carried between frames
  var userB: MLXArray, selfB: MLXArray
  public var x0: MLXArray
  public var encU: MLXArray, encS: MLXArray
  var rings: [MLXArray]
  let blocks: [BlockW], dblocks: [BlockW]
  let silence: MLXArray
  var fnA: (([MLXArray]) -> [MLXArray])!, fnB: (([MLXArray]) -> [MLXArray])!, fnC: (([MLXArray]) -> [MLXArray])!, fnD: (([MLXArray]) -> [MLXArray])!

  public init(_ W: Weights, cfg c: CanvasCfg, seed: UInt64) throws {
    self.W = W; self.c = c
    rate = c.rate ?? 1
    eps = Float(c.norm_eps)
    rng = Rng(seed: seed)
    geo = Geometry(h: c.horizon * rate, maxBlock: c.max_block * rate)
    var sm = 0
    var gg = Geometry(h: c.horizon * rate, maxBlock: c.max_block * rate)
    for t in 1 ..< rate * (4 * c.horizon + 2 * c.max_block) { gg.advance(t); sm = max(sm, gg.slots.count) }
    smax = max(sm, geo.slots.count)
    if smax > 64 { throw EngineError("too many slots \(smax)") }
    hasPhi = W.has("time_phi.weight"); hasOnset = W.has("onset_head.weight")
    userB = MLXArray.zeros([c.n_q], type: Int32.self); selfB = MLXArray.zeros([c.n_q], type: Int32.self)
    x0 = MLXArray.zeros([smax, 2 * c.d_lat])
    encU = MLXArray.zeros([c.d_lat]); encS = MLXArray.zeros([c.d_lat])
    blocks = (0 ..< c.n_layers).map { BlockW(w: W.pp("layers.\($0)"), d: c.d_model, h: c.n_heads, ffn: c.ffn_dim, size: c.context, eps: Float(c.norm_eps)) }
    dblocks = (0 ..< c.depth_n_layers).map { BlockW(w: W.pp("dep_layers.\($0)"), d: c.depth_d_model, h: c.depth_n_heads, ffn: c.depth_ffn_dim, size: c.n_q, eps: Float(c.norm_eps)) }
    rings = blocks.flatMap { $0.zeroState }
    silence = MLXArray(W.host("silence_frame").map { Int32($0) })
    fnA = maybeCompile { [unowned self] in self.pieceA($0) }
    fnB = maybeCompile { [unowned self] in self.pieceB($0) }
    fnC = maybeCompile { [unowned self] in self.pieceC($0) }
    fnD = maybeCompile { [unowned self] in self.pieceD($0) }
  }

  public func reset() {
    pos = 0
    geo = Geometry(h: c.horizon * rate, maxBlock: c.max_block * rate)
  }

  /// frame encoder: Σ emb[k·card + code_k] -> rmsnorm -> out
  func encOut(_ name: String, _ codes: MLXArray) -> MLXArray {
    let E = W.pp(name)
    let idx = minimum(codes, Int32(c.card - 1)) + MLXArray(Int32(c.card)) * MLXArray(0 ..< Int32(c.n_q))
    let ge = take(E("emb.weight"), idx, axis: 0).asType(.float32).sum(axis: 0)
    return lin(rms(ge, E("norm.weight"), eps), E("out.weight"))
  }

  /// A: [user, self, start, extra, feat, noise, tf, parent, pmask, alpha, x0] -> [x_in (1, d), tok (S, cc), surprise, encU, encS]
  func pieceA(_ a: [MLXArray]) -> [MLXArray] {
    let L = c.d_lat, d = c.d_model, cc = c.d_can, hh = c.den_heads, hdc = cc / hh
    let (user, slf, start, extra, feat, noise, tf, par, pmask, alpha, x0p) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10])
    let S = feat.dim(0)
    // surprise: target encoding of the user frame vs the previous "now" estimate
    let tu = encOut("tgt_user", user)
    let sur = (x0p[0, 0 ..< L] - lnorm(tu, nil, nil)).square().mean()
    let eu = encOut("enc_user", user), es = encOut("enc_self", slf)
    var x = lin(eu, W("in_user.weight")) + lin(es, W("in_self.weight"))
    x = which(start, W("start"), x) + extra
    // canvas carry + noise
    let z = alpha * (take(x0p, par, axis: 0) * pmask) + noise
    var tok = lin(silu(lin(feat, W("time_mlp.0.weight"), W("time_mlp.0.bias"))), W("time_mlp.2.weight"), W("time_mlp.2.bias"))
    tok = tok + lin(z, W("slot_in.weight"))
    if hasPhi { tok = tok + lin(tf, W("time_phi.weight")) }
    // loop encoder: one learned query per head pools all slots
    let kv = lin(rms(tok, W("loop_norm.weight"), eps), W("loop_kv.weight"))
    let pooled = attend(W("loop_query").reshaped([1, hh, hdc]), kv[0..., 0 ..< cc].reshaped([S, hh, hdc]), kv[0..., cc ..< 2 * cc].reshaped([S, hh, hdc]))
    x = x.reshaped([1, d]) + lin(pooled, W("loop_out.weight"))
    return [x, tok, sur, eu, es]
  }

  /// B: [x_in, cos, sin, oh, valid] + rings -> [h] + rings
  func pieceB(_ a: [MLXArray]) -> [MLXArray] {
    var x = a[0], out: [MLXArray] = []
    for (i, b) in blocks.enumerated() {
      let (y, k, v) = b.apply(x, a[5 + 2 * i], a[6 + 2 * i], oh: a[3], valid: a[4], rope: (a[1], a[2]))
      x = y; out += [k, v]
    }
    return [rms(x, W("norm.weight"), eps)] + out
  }

  /// C: [tok, h, x0] -> [x0 (smax rows), nf (1, cc + L), gate logit (1), onset]
  func pieceC(_ a: [MLXArray]) -> [MLXArray] {
    let (tok, h, x0p) = (a[0], a[1], a[2])
    let S = tok.dim(0), L = c.d_lat, cc = c.d_can, hh = c.den_heads, hdc = cc / hh
    var y = tok + lin(h, W("den_cond.weight"))
    for i in 0 ..< c.den_layers {
      let B = W.pp("den_layers.\(i)")
      let qkv = lin(rms(y, B("n1.weight"), eps), B("attn.qkv.weight"))
      let att = attend(qkv[0..., 0 ..< cc].reshaped([S, hh, hdc]), qkv[0..., cc ..< 2 * cc].reshaped([S, hh, hdc]), qkv[0..., (2 * cc) ..< (3 * cc)].reshaped([S, hh, hdc]))
      y = y + lin(att, B("attn.proj.weight"))
      y = y + lin(swiglu(lin(rms(y, B("n2.weight"), eps), B("mlp.w_in.weight")), c.den_ffn), B("mlp.w_out.weight"))
    }
    let hid = rms(y, W("den_norm.weight"), eps)
    let nx0 = lin(hid, W("den_out.weight"))
    let nf = concatenated([hid[0], nx0[0, L ..< 2 * L]], axis: 0).reshaped([1, cc + L])
    let gl = lin(silu(lin(nf, W("gate.0.weight"), W("gate.0.bias"))), W("gate.2.weight"), W("gate.2.bias")).reshaped([1])
    let onset = hasOnset ? lin(nf, W("onset_head.weight"), W("onset_head.bias")).reshaped([-1]) : MLXArray.zeros([1])
    let x0n = S < smax ? concatenated([nx0, x0p[S...]], axis: 0) : nx0     // rows >= S are never read
    return [x0n, nf, gl, onset]
  }

  /// D: [h, nf, gl, us (12), temps (2), ks (2), thr] -> [frame (12), sampled (12)]; depth rings are fresh per frame
  func pieceD(_ a: [MLXArray]) -> [MLXArray] {
    let (h, nf, gl, us, temps, ks, thr) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6])
    let F = c.depth_factor, card = c.card, nq = c.n_q
    let base = lin(h, W("dep_h.weight")) + lin(nf, W("dep_slot.weight"))
    var code = MLXArray(Int32(card))
    var codes: [MLXArray] = []
    let demb = W("dep_emb.weight"), dpos = W("dep_pos"), heads = W("dep_heads")
    var st = dblocks.map { $0.zeroState }
    for j in 0 ..< nq {
      let er = take(demb, minimum(code, Int32(card)) + Int32(j * (card + 1)), axis: 0).asType(.float32).reshaped([1, F])
      var zz = (base + dpos[j]) + lin(er, W("dep_emb_proj.weight"))
      let (oh, valid) = ringStep(j, nq)
      for (bi, b) in dblocks.enumerated() {
        let (y, k, v) = b.apply(zz, st[bi][0], st[bi][1], oh: oh, valid: valid, rope: nil)
        zz = y; st[bi] = [k, v]
      }
      let dout = lin(rms(zz, W("dep_norm.weight"), eps), W("dep_out.weight"))
      let logits = lin(dout, heads[j]).reshaped([card])
      let i = j == 0 ? 0 : 1
      code = sampleCode(logits, temp: temps[i], k: ks[i], u: us[j])
      codes.append(code)
    }
    let sampled = stacked(codes)
    return [which(sigmoid(gl) .> thr, sampled, silence), sampled]
  }

  /// host-side per-frame inputs (canvas.ts prepare)
  struct Host { var S: Int; var feat: [Float]; var parent: [Int32]; var alpha: [Float]; var noise: [Float]; var tf: [Float]; var us: [Float]; var rope: [Float] }
  func prepare() -> Host {
    let t = pos, L = c.d_lat
    if t > 0 { geo.advance(t) }
    let S = geo.slots.count
    let lh = log2(1 + Double(c.horizon))
    var h = Host(S: S, feat: .init(repeating: 0, count: S * 4), parent: .init(repeating: -1, count: S), alpha: .init(repeating: 0, count: S),
                 noise: .init(repeating: 0, count: S * 2 * L), tf: .init(repeating: 0, count: S * 75), us: .init(repeating: 0, count: c.n_q), rope: [])
    let r = Double(rate), F80 = Double(Float(0.08))
    for (j, (a, s0)) in geo.slots.enumerated() {
      let ra = Double(a - t) / r, s = Double(s0) / r, rb = ra + s, center = ra + s / 2
      if hasPhi {
        phiZ(Double(Float(ra * F80)), &h.tf, j * 75); phiZ(Double(Float(rb * F80)), &h.tf, j * 75 + 25); phiZ(Double(Float(s * F80)), &h.tf, j * 75 + 50)
      }
      let lam = min(1, max(0, log2(1 + center) / lh))
      let sigma = Float(c.sigma_min + (c.sigma_max - c.sigma_min) * lam)
      h.feat[j * 4] = Float(log2(1 + ra) / 9); h.feat[j * 4 + 1] = Float(log2(1 + rb) / 9)
      h.feat[j * 4 + 2] = sigma; h.feat[j * 4 + 3] = Float(log2(s) / 8)
      h.parent[j] = t > 0 ? Int32(geo.parent[j]) : -1
      h.alpha[j] = Float(sqrt(1 - Double(sigma) * Double(sigma)))
      for k in 0 ..< 2 * L { h.noise[j * 2 * L + k] = Float(Double(sigma) * noiseScale * Double(rng.gauss())) }
    }
    for j in 0 ..< c.n_q { h.us[j] = rng.next() }
    h.rope = ropeTable(Double(t) / r, 1, c.d_model / c.n_heads, c.rope_theta)
    return h
  }

  /// the frame's graph: user_prev = u[t-1] (nil at t = 0), extra = the mind's readout projection (d_model)
  func graph(_ userPrev: MLXArray?, extra: MLXArray?) -> CortexOut {
    let hs = prepare()
    S = hs.S
    let S = hs.S, L = c.d_lat
    if let userPrev { userB = userPrev }
    let parent = hs.parent.map { max($0, 0) }, pmask = hs.parent.map { Float($0 >= 0 ? 1 : 0) }
    let a = fnA([userB, selfB, MLXArray(pos == 0), extra ?? MLXArray.zeros([c.d_model]), MLXArray(hs.feat, [S, 4]), MLXArray(hs.noise, [S, 2 * L]),
                 MLXArray(hs.tf, [S, 75]), MLXArray(parent), MLXArray(pmask, [S, 1]), MLXArray(hs.alpha, [S, 1]), x0])
    encU = a[3]; encS = a[4]
    let (rc, rs) = ropeArrays(hs.rope, t: 1)
    let (oh, valid) = ringStep(pos, c.context)
    let b = fnB([a[0], rc, rs, oh, valid] + rings)
    rings = Array(b[1...])
    let cc = fnC([a[1], b[0], x0])
    x0 = cc[0]
    let s = sampling, n = c.card
    let eff = { (k: Int) in Int32(k == 0 || k > n ? n : k) }
    let d = fnD([b[0], cc[1], cc[2], MLXArray(hs.us), MLXArray([s.temp, s.tempAc]), MLXArray([eff(s.topK), eff(s.topKAc)]), MLXArray(gateThreshold)])
    selfB = d[0]
    return CortexOut(frame: d[0], gate: cc[2], surprise: a[2], onset: hasOnset ? cc[3] : nil)
  }

  /// arrays to evaluate with the frame (the carried state)
  var stateArrays: [MLXArray] { [x0, selfB, encU, encS] + rings }

  /// after eval: host scalars (gate, surprise, P(speak within 1 s))
  func finish(_ o: CortexOut) {
    let gate = o.gate.item(Float.self)
    if let on = o.onset {
      let raw = on.asArray(Float.self).map { Double($0) }, M = (raw.count - 1) / 3
      let p0 = 1 / (1 + exp(-raw[0]))
      let mx = raw[1 ..< 1 + M].max()!
      var z = 0.0, acc = 0.0
      for m in 0 ..< M {
        let w = exp(raw[1 + m] - mx), ls = min(3, max(-3, raw[1 + 2 * M + m]))
        z += w; acc += w * 0.5 * (1 + erfAS((0 - raw[1 + M + m]) / (exp(ls) * 2.0.squareRoot())))
      }
      lastSoon = Float(p0 + (1 - p0) * acc / z)
    }
    lastGate = Float(1 / (1 + exp(-Double(gate))))
    lastSurprise = pos > 0 ? o.surprise.item(Float.self) : 0
    pos += 1
  }

  /// one standalone step (no mind): u[t-1] -> m[t]
  public func step(_ userPrev: [Int32]?) -> [Int32] {
    let o = graph(userPrev.map { MLXArray($0) }, extra: nil)
    eval([o.frame, o.gate, o.surprise] + (o.onset.map { [$0] } ?? []) + stateArrays)
    finish(o)
    return o.frame.asArray(Int32.self)
  }
}
