// canvas5/6 on MLX: the canvas3 cortex + the phonetic mind, a port of canvas/web/gpu/mind.ts (Canvas5Gpu),
// streaming exactly as canvas/canvas5_stream.py. Per frame t (now = t·f):
//   trunk        new events (known from the previous frame) through the Υ6Φ trunk into the readout caches
//   readout      at now -> r; to_cortex(r) -> the cortex's extra input; thought canvases
//   cortex       CanvasCortex with the extra input -> m[t]
//   perception   frame t-1 of both channels -> CTC logits (+ ARPAbet / music tiers for canvas6)
// then on the host: online CTC (heard events), the thought gate (own thought events), the canvas carry.
// MIT license.
import Foundation
import MLX

public struct MindJson: Codable, Sendable {
  public var d: Int, heads: Int, ffn: Int, read_layers: Int, perc_d: Int, perc_layers: Int, K: Int
  public var den_layers: Int, mix: Int, lat: Double, lead: Double
  public var tokens: [String], V: Int, PH0: Int, GR0: Int, N_PH: Int, N_GR: Int
  public var arch: String?, N_AR: Int?, N_MU: Int?, MU0: Int?
  public var specials: [String: Int], proxy: [Int], m_sched: [Double], mrope_time_periods: [Double]
  public var trunk: Trunk
  public struct Trunk: Codable, Sendable {
    public var d: Int, L: Int, H: Int, head_dim: Int, n_idx: Int, time_periods: [Double], phi_periods: [Double]
    public var tau_scale: Double, z_unit: Double, SPN: Int, PAD: Int, BOS_REAL: Int, ctx: Int
  }
}
public struct MindOpts: Codable, Sendable, Equatable {
  public var blankPen: Double = 4, gap: Double = 0.2, maskThr: Double = 0.5, thoughtThr: Double = 0
  public init() {}
}
public struct MindEvent: Sendable {
  public var tok: Int, ch: Int, t0: Double, t1: Double, av: Double
  var feat: [Float]? = nil
}
/// what the mind heard / thought this frame (the web app's MindInfo)
public struct MindInfo: Sendable {
  public var heard: [(Int, String)], thought: String?, gate: Float, other: [String], selfTok: [String], events: Int, opts: MindOpts
}

let EMAX = 8, RING = 1024
let TAU2 = 2 * Double.pi
@inline(__always) func mod2pi(_ x: Double) -> Double { let r = x.truncatingRemainder(dividingBy: TAU2); return (r + TAU2).truncatingRemainder(dividingBy: TAU2) }

/// online greedy CTC of one (channel, tier), as canvas5_stream.Ctc
struct Ctc {
  var cur = 0
  var pend: (Int, Double, Int)? = nil       // token, t0, last frame
  let base: Int
  mutating func push(_ j: Int, _ y: Int, _ fs: Double, _ gap: Double) -> [(Int, Double, Double)] {
    var out: [(Int, Double, Double)] = []
    if y != 0 && y != cur {
      if let p = pend { out.append((p.0, p.1, Double(j) * fs)) }
      pend = (base + y - 1, Double(j) * fs, j)
    } else if y != 0, pend != nil { pend!.2 = j }
    else if y == 0, let p = pend, Double(j + 1) * fs - Double(p.2 + 1) * fs >= gap - 1e-9 {
      out.append((p.0, p.1, Double(p.2 + 1) * fs))
      pend = nil
    }
    cur = y
    return out
  }
}

func softmaxInto(_ x: [Float], _ out: inout [Float], _ o: Int) {
  var m = -Float.infinity
  for v in x { m = max(m, v) }
  var s: Float = 0
  for i in 0 ..< x.count { let e = Float(exp(Double(x[i] - m))); out[o + i] = e; s += e }
  for i in 0 ..< x.count { out[o + i] /= s }
}

@MLXActor public final class CanvasMind {
  public let cortex: CanvasCortex
  let W: Weights, c: CanvasCfg
  public let mc: MindJson
  public var opts = MindOpts()
  public var t = 0
  let fs: Double, F: Int, nAr: Int, nMu: Int, eps: Float
  // host state
  public var ev: [MindEvent] = []
  var pending: [MindEvent] = []
  var avc: [Double] = [], clock: [Double] = [], unit: [Bool] = []
  var ctc: [[Ctc]] = []
  public var est: [Int]
  var shift = [0, 0]
  var feats: [Int: [[Float]]] = [:]
  public var lastHeard: [MindEvent] = [], lastThought: String? = nil, lastThoughtGate: Float = 0
  // host tables
  let tokE: [Float], newTok: [Float], newCh: [Float], mTok: [Float], tCh: [Float], tSlot: [Float], muZ: [Float]
  let idxF: [Double], tf: [Double], mtf: [Double], omega: [Float]
  // gpu state: trunk rings (k, v per layer), readout rings, perception rings (2 channels x layers)
  var tst: [MLXArray], rst: [MLXArray], pst: [MLXArray]
  let pblocks: [[BlockW]]
  var fnT: (([MLXArray]) -> [MLXArray])!, fnR: (([MLXArray]) -> [MLXArray])!, fnP: (([MLXArray]) -> [MLXArray])!
  /// last readback of the perception (for parity taps)
  public var lastPerc: [[Float]] = []
  public var lastR: [Float] = []

  public init(_ W: Weights, cfg c: CanvasCfg, seed: UInt64) throws {
    guard let mc = c.mind else { throw EngineError("model has no mind") }
    self.W = W; self.c = c; self.mc = mc
    let tr = mc.trunk
    eps = Float(c.norm_eps)
    fs = 0.08 / Double(c.rate ?? 1)
    nAr = mc.N_AR ?? 0; nMu = mc.N_MU ?? 0
    F = mc.N_PH + 1 + mc.N_GR + 1 + nAr + nMu + mc.perc_d
    tokE = W.host("trunk.tok.weight"); newTok = W.host("new_tok.weight"); newCh = W.host("new_ch.weight")
    mTok = W.host("m_tok.weight"); tCh = W.host("t_ch.weight"); tSlot = W.host("t_slot.weight"); muZ = W.host("trunk.mu_z")
    idxF = (0 ..< tr.n_idx).map { pow(10000, -Double($0) / Double(tr.n_idx)) }
    tf = tr.time_periods.map { TAU2 / $0 }
    mtf = mc.mrope_time_periods.map { TAU2 / $0 }
    omega = tr.phi_periods.map { Float(TAU2 / $0) }
    est = [Int](repeating: mc.specials["<mask>"]!, count: 2 * mc.K)
    cortex = try CanvasCortex(W, cfg: c, seed: seed)
    let ring = { (n: Int) in (0 ..< 2 * n).map { _ in MLXArray.zeros([RING, tr.H, tr.head_dim]) } }
    tst = ring(tr.L); rst = ring(mc.read_layers)
    let pd = mc.perc_d
    pblocks = (0 ..< 2).map { ch in (0 ..< mc.perc_layers).map { l in
      BlockW(w: W.pp("perc.\(ch).\(l)"), d: pd, h: pd / 64, ffn: 3 * pd, size: RING, eps: Float(c.norm_eps)) } }
    pst = pblocks.flatMap { $0.flatMap { $0.zeroState } }
    fnT = maybeCompile { [unowned self] in self.pieceT($0) }
    fnR = maybeCompile { [unowned self] in self.pieceR($0) }
    fnP = maybeCompile { [unowned self] in self.pieceP($0) }
    reset()
  }

  public var lastGate: Float { cortex.lastGate }
  public var lastSurprise: Float { cortex.lastSurprise }
  public var lastSoon: Float { cortex.lastSoon }

  func newCtc() -> [[Ctc]] {
    (0 ..< 2).map { _ in nMu > 0 ? [Ctc(base: mc.PH0), Ctc(base: mc.GR0), Ctc(base: mc.MU0!)] : [Ctc(base: mc.PH0), Ctc(base: mc.GR0)] }
  }

  public func reset() {
    cortex.reset()
    t = 0; ev = []; avc = []; clock = []; unit = []; feats = [:]; shift = [0, 0]
    ctc = newCtc()
    est = [Int](repeating: mc.specials["<mask>"]!, count: 2 * mc.K)
    pending = [MindEvent(tok: mc.specials["<bos>"]!, ch: 0, t0: 0, t1: 0, av: -1)]
  }

  struct Staged { var emb: [Float]; var adin: [Float]?; var hv: [Float]; var krope: [Float]; var pos: Int }

  /// host side of one trunk event (mind.ts stageEvent). redo: event index recomputed in place
  func stageEvent(_ e: MindEvent, redo: Int = -1) -> Staged {
    let tr = mc.trunk, d = tr.d
    let i = redo >= 0 ? redo : ev.count
    let id = mc.proxy[e.tok]
    let prevAv = i > 0 ? avc[i - 1] : 0
    let av = max(prevAv, max(e.av, 0))
    let inc = i > 0 ? av - prevAv : 0
    let dd = min(max(e.t1 - e.t0, 0), inc), gg = inc - dd
    let isUnit = id >= tr.SPN, hasPrev = isUnit && i > 0 && unit[i - 1]
    let dE = isUnit ? dd : 0, gE = hasPrev ? gg : 0
    let clk = (i > 0 ? clock[i - 1] : 0) + dE + gE
    let zf = { (x: Double) -> Double in (x > 0 ? 1 : (x < 0 ? -1 : 0)) * log1p(abs(x) / tr.z_unit) }
    if redo < 0 { avc.append(av); clock.append(clk); unit.append(isUnit) }
    var emb = [Float](repeating: 0, count: d)
    for j in 0 ..< d { emb[j] = tokE[id * d + j] + newTok[e.tok * d + j] + newCh[e.ch * d + j] }
    let heard = e.ch < 2 && e.feat != nil
    var hv = [Float](repeating: 0, count: 54)
    for j in 0 ..< tr.n_idx { hv[j] = Float(mod2pi(Double(i) * idxF[j])) }
    for j in 0 ..< 8 { hv[24 + j] = Float(mod2pi(clk * tf[j])); hv[32 + j] = Float(tf[j]) }
    hv[40] = isUnit ? Float(zf(dE) - Double(muZ[muZ.count / 2 + id])) : 0
    hv[41] = Float(zf(gE))
    for j in 0 ..< 12 { hv[42 + j] = omega[j] }
    var kr = [Float](repeating: 0, count: 64)
    for j in 0 ..< 24 { let a = mod2pi(Double(i) * idxF[j]); kr[j] = Float(cos(a)); kr[32 + j] = Float(sin(a)) }
    for j in 0 ..< 8 { let a = mod2pi(e.av * mtf[j]); kr[24 + j] = Float(cos(a)); kr[56 + j] = Float(sin(a)) }
    if redo < 0 { ev.append(e) }
    return Staged(emb: emb, adin: heard ? e.feat : nil, hv: hv, krope: kr, pos: i)
  }

  /// T, one event through the trunk and into the readout rings (slot program):
  /// [emb (1, d), adin (1, F), heard (1), hv (54), kcos, ksin (1, 32), oh, valid] + trunk rings + readout rings -> rings
  func pieceT(_ a: [MLXArray]) -> [MLXArray] {
    let tr = mc.trunk, d = tr.d, H = tr.H, hd = tr.head_dim
    let (oh, valid) = (a[6], a[7])
    var ts = Array(a[8 ..< 8 + 2 * tr.L]), rs = Array(a[(8 + 2 * tr.L)...])
    let ad = lin(silu(lin(a[1], W("adapter.0.weight"), W("adapter.0.bias"))), W("adapter.2.weight"), W("adapter.2.bias"))
    var h = which(a[2], ad + a[0], a[0])
    let hv = a[3]
    let base = hv[0 ..< 32], omT = hv[32 ..< 40], zdg = hv[40 ..< 42], om = hv[42 ..< 54]
    let tau = Float(tr.tau_scale)
    for l in 0 ..< tr.L {
      let B = W.pp("trunk.blocks.\(l)"), LT = W.pp("trunk.time.\(l)")
      let rr = lin(lnorm(h, nil, nil), LT("r.weight")).reshaped([3])
      // mind_time: rotary table of τ = e + tau·r_τ and the φ inputs of the δ/γ injections
      let ang = concatenated([base[0 ..< 24], base[24 ..< 32] + tau * rr[0] * omT], axis: 0)
      let cs = cos(ang).reshaped([1, 32]), sn = sin(ang).reshaped([1, 32])
      let zz = zdg + rr[1 ..< 3]
      let za = expandedDimensions(zz, axis: 1) * om
      let ph = concatenated([expandedDimensions(zz / 4, axis: 1), sin(za), cos(za) - 1], axis: 1)   // (2, 25)
      h = h + lin(ph[0 ..< 1], LT("Wd.weight"))
      h = h + lin(ph[1 ..< 2], LT("Wg.weight"))
      let qkv = lin(lnorm(h, B("ln1.weight"), B("ln1.bias")), B("qkv.weight"), B("qkv.bias"))
      let q = rope(qkv[0..., 0 ..< d].reshaped([1, H, hd]), cos: cs, sin: sn)
      let k = rope(qkv[0..., d ..< 2 * d].reshaped([1, H, hd]), cos: cs, sin: sn)
      let v = qkv[0..., (2 * d) ..< (3 * d)].reshaped([1, H, hd])
      ts[2 * l] = which(oh, k, ts[2 * l]); ts[2 * l + 1] = which(oh, v, ts[2 * l + 1])
      h = h + lin(attend(q, ts[2 * l], ts[2 * l + 1], mask: valid), B("proj.weight"), B("proj.bias"))
      h = h + lin(gelu(lin(lnorm(h, B("ln2.weight"), B("ln2.bias")), B("fc.weight"), B("fc.bias"))), B("out.weight"), B("out.bias"))
    }
    let hev = lnorm(h, W("trunk.ln_f.weight"), W("trunk.ln_f.bias"))
    for rl in 0 ..< mc.read_layers {
      let kvb = lin(hev, W("r_layers.\(rl).attn.kv.weight"))
      let k = rope(kvb[0..., 0 ..< d].reshaped([1, H, hd]), cos: a[4], sin: a[5])
      rs[2 * rl] = which(oh, k, rs[2 * rl]); rs[2 * rl + 1] = which(oh, kvb[0..., d ..< 2 * d].reshaped([1, H, hd]), rs[2 * rl + 1])
    }
    return ts + rs
  }

  /// R, readout at now and the thought canvases: [rq (1, 25), qcos, qsin, valid (nEv), tin (2K, d)] + readout rings
  /// -> [r, extra (d_model), logits (2K, V), traw (2K, ·), tgl (K)]
  func pieceR(_ a: [MLXArray]) -> [MLXArray] {
    let K = mc.K, d = mc.trunk.d, H = mc.trunk.H, hd = mc.trunk.head_dim, N2 = 2 * K
    var x = W("r_query").reshaped([1, d]) + lin(a[0], W("r_elapsed.weight"))
    for rl in 0 ..< mc.read_layers {
      let B = W.pp("r_layers.\(rl)")
      let q = rope(lin(rms(x, B("n1.weight"), eps), B("attn.q.weight")).reshaped([1, H, hd]), cos: a[1], sin: a[2])
      x = x + lin(attend(q, a[5 + 2 * rl], a[6 + 2 * rl], mask: a[3]), B("attn.proj.weight"))
      x = x + lin(swiglu(lin(rms(x, B("n2.weight"), eps), B("mlp.w_in.weight")), mc.ffn), B("mlp.w_out.weight"))
    }
    let r = rms(x, W("r_norm.weight"), eps)
    let extra = lin(r, W("to_cortex.weight")).reshaped([c.d_model])
    var y = a[4] + lin(r, W("t_cond.weight"))
    for l in 0 ..< mc.den_layers {
      let B = W.pp("t_layers.\(l)")
      let qkv = lin(rms(y, B("n1.weight"), eps), B("attn.qkv.weight"))
      let att = attend(qkv[0..., 0 ..< d].reshaped([N2, H, hd]), qkv[0..., d ..< 2 * d].reshaped([N2, H, hd]), qkv[0..., (2 * d) ..< (3 * d)].reshaped([N2, H, hd]))
      y = y + lin(att, B("attn.proj.weight"))
      y = y + lin(swiglu(lin(rms(y, B("n2.weight"), eps), B("mlp.w_in.weight")), mc.ffn), B("mlp.w_out.weight"))
    }
    let tn = rms(y, W("t_norm.weight"), eps)
    return [r, extra, lin(tn, W("t_tok.weight"), W("t_tok.bias")), lin(tn, W("t_time.weight"), W("t_time.bias")),
            lin(tn[K ..< N2], W("t_gate.weight"), W("t_gate.bias")).reshaped([K])]
  }

  /// P, perception of frame t-1, both channels: [encU, encS, cos, sin, oh, valid] + perception rings
  /// -> [per channel: ph, gr, hid (+ ar, mu)] + rings
  func pieceP(_ a: [MLXArray]) -> [MLXArray] {
    var out: [MLXArray] = [], st = Array(a[6...]), si = 0
    for ch in 0 ..< 2 {
      var px = lin(a[ch].reshaped([1, c.d_lat]), W("perc_in.\(ch).weight"))
      for b in pblocks[ch] {
        let (y, k, v) = b.apply(px, st[si], st[si + 1], oh: a[4], valid: a[5], rope: (a[2], a[3]))
        px = y; st[si] = k; st[si + 1] = v; si += 2
      }
      let hid = rms(px, W("perc_norm.\(ch).weight"), eps).reshaped([-1])
      out += [lin(hid, W("perc_ph.\(ch).weight"), W("perc_ph.\(ch).bias")), lin(hid, W("perc_gr.\(ch).weight"), W("perc_gr.\(ch).bias")), hid]
      if nMu > 0 { out += [lin(hid, W("perc_ar.\(ch).weight"), W("perc_ar.\(ch).bias")), lin(hid, W("perc_mu.\(ch).weight"), W("perc_mu.\(ch).bias"))] }
    }
    return out + st
  }

  /// u[t-1] (nil at t = 0) -> m[t]
  public func step(_ userPrev: [Int32]?) -> [Int32] {
    let K = mc.K, d = mc.trunk.d, V = mc.V
    let now = Double(t) * fs, MASK = mc.specials["<mask>"]!
    let tStart = Prof.now()
    // 1. new events -> trunk
    var staged: [Staged] = []
    if t == 2, let f0 = feats[0] { ev[0].feat = f0[0]; staged.append(stageEvent(ev[0], redo: 0)) }
    while !pending.isEmpty && staged.count < EMAX { staged.append(stageEvent(pending.removeFirst())) }
    for s in staged {
      let (oh, valid) = ringStep(s.pos, RING)
      let (kc, ks) = ropeArrays(s.krope, t: 1)
      let o = fnT([MLXArray(s.emb, [1, d]), MLXArray(s.adin ?? [Float](repeating: 0, count: F), [1, F]), MLXArray(s.adin != nil),
                   MLXArray(s.hv), kc, ks, oh, valid] + tst + rst)
      tst = Array(o[0 ..< tst.count]); rst = Array(o[tst.count...])
    }
    if Prof.sync { eval(tst + rst); Prof.add("model.1 trunk x\(staged.count)", Prof.now() - tStart) }
    let nEv = ev.count
    // 2. readout query at now
    var rq = [Float](repeating: 0, count: 25)
    phiZ(max(now - ev[nEv - 1].av, 0), &rq, 0)
    var qr = [Float](repeating: 0, count: 64)
    for j in 0 ..< 24 { let a = mod2pi(Double(nEv - 1) * idxF[j]); qr[j] = Float(cos(a)); qr[32 + j] = Float(sin(a)) }
    for j in 0 ..< 8 { let a = mod2pi(now * mtf[j]); qr[24 + j] = Float(cos(a)); qr[56 + j] = Float(sin(a)) }
    let (qc, qs) = ropeArrays(qr, t: 1)
    // 3. thought canvases: carried estimate, shifted by what was realised, re-masked by slot
    var xs = [Int](repeating: MASK, count: 2 * K)
    for ch in 0 ..< 2 { var k = 0; while k + shift[ch] < K { if mc.m_sched[k] < opts.maskThr { xs[ch * K + k] = est[ch * K + k + shift[ch]] }; k += 1 } }
    var tin = [Float](repeating: 0, count: 2 * K * d)
    for ch in 0 ..< 2 { for k in 0 ..< K {
      let o = (ch * K + k) * d, tk = xs[ch * K + k]
      for j in 0 ..< d { tin[o + j] = mTok[tk * d + j] + tCh[ch * d + j] + tSlot[k * d + j] }
    } }
    shift = [0, 0]
    let ro = fnR([MLXArray(rq, [1, 25]), qc, qs, ringValid(nEv, RING), MLXArray(tin, [2 * K, d])] + rst)
    let (r, extra, logits, traw, tgl) = (ro[0], ro[1], ro[2], ro[3], ro[4])
    var tS = Prof.now()
    if Prof.sync { eval(ro); Prof.add("model.2 readout+thoughts", Prof.now() - tS); tS = Prof.now() }
    // 4. cortex
    let co = cortex.graph(userPrev.map { MLXArray($0) }, extra: extra)
    if Prof.sync { eval([co.frame, co.gate, co.surprise] + cortex.stateArrays); Prof.add("model.3 cortex", Prof.now() - tS); tS = Prof.now() }
    // 5. perception of frame t-1
    var perc: [MLXArray] = []
    if t > 0 {
      let (pc, ps) = ropeArrays(ropeTable(Double(t - 1) / Double(c.rate ?? 1), 1, 64, c.rope_theta), t: 1)
      let (oh, valid) = ringStep(t - 1, RING)
      let po = fnP([cortex.encU, cortex.encS, pc, ps, oh, valid] + pst)
      let np = po.count - pst.count
      perc = Array(po[0 ..< np]); pst = Array(po[np...])
    }
    if Prof.sync { eval(perc + pst); Prof.add("model.4 perception", Prof.now() - tS) }
    let tb = Prof.now()
    eval([co.frame, co.gate, co.surprise, logits, traw, tgl, r] + (co.onset.map { [$0] } ?? []) + perc + cortex.stateArrays + tst + rst + pst)
    Prof.add("model.eval", Prof.now() - tb); Prof.add("model.build", tb - tStart)
    cortex.finish(co)
    // 6. thoughts -> estimate, gate -> own thought event
    let lg = logits.asArray(Float.self), trw = traw.asArray(Float.self), gl = tgl.asArray(Float.self)
    lastR = r.asArray(Float.self)
    for s in 0 ..< 2 * K {
      var b = 0, bv = -Float.infinity
      for v in 0 ..< V { let z = lg[s * V + v]; if z > bv { bv = z; b = v } }
      est[s] = b
    }
    let sp = mc.specials, tok = est[K]
    lastThoughtGate = gl[0]; lastThought = nil
    let reserved = ["<pad>", "<bos>", "<eos>", "<unk>", "<mask>"].compactMap { sp[$0] }
    if Double(gl[0]) > opts.thoughtThr && !reserved.contains(tok) {
      let M = mc.mix, o = K * 2 * (1 + 3 * M) + (1 + 3 * M)
      var w = 0
      for m in 1 ..< M where trw[o + 1 + m] > trw[o + 1 + w] { w = m }
      let du = 1 / (1 + exp(-Double(trw[o]))) > 0.5 ? 0 : exp(Double(trw[o + 1 + M + w]))
      pending.append(MindEvent(tok: tok, ch: 2, t0: now + mc.lead, t1: now + mc.lead + du, av: now))
      shift[1] = 1
      lastThought = mc.tokens[tok]
    }
    // 7. perception -> online CTC -> heard events
    lastHeard = []
    lastPerc = perc.map { $0.asArray(Float.self) }
    if !perc.isEmpty {
      let j = t - 1
      var heard: [MindEvent] = [], fe: [[Float]] = []
      let S = nMu > 0 ? 5 : 3
      for ch in 0 ..< 2 {
        let lph = lastPerc[S * ch], lgr = lastPerc[S * ch + 1], hid = lastPerc[S * ch + 2]
        var ft = [Float](repeating: 0, count: F)
        let o0 = mc.N_PH + 1 + mc.N_GR + 1
        softmaxInto(lph, &ft, 0); softmaxInto(lgr, &ft, mc.N_PH + 1)
        var tiers = [lph, lgr]
        if nMu > 0 {
          softmaxInto(lastPerc[S * ch + 3], &ft, o0); softmaxInto(lastPerc[S * ch + 4], &ft, o0 + nAr)
          tiers.append(lastPerc[S * ch + 4])
        }
        for (i, v) in hid.enumerated() { ft[o0 + nAr + nMu + i] = v }
        fe.append(ft)
        for (tier, l) in tiers.enumerated() {
          var yy = 0, yv = l[0] - (tier == 2 ? 0 : Float(opts.blankPen))
          for v in 1 ..< l.count where l[v] > yv { yv = l[v]; yy = v }
          for (tk, t0, t1) in ctc[ch][tier].push(j, yy, fs, opts.gap) { heard.append(MindEvent(tok: tk, ch: ch, t0: t0, t1: t1, av: now)) }
        }
      }
      feats[j] = fe
      feats[j - 64] = nil
      heard.sort { $0.t1 != $1.t1 ? $0.t1 < $1.t1 : $0.t0 < $1.t0 }
      for i in heard.indices {
        let jf = min(max(Int(ceil(heard[i].t1 / fs - 1e-9)) - 1, 0), j)
        heard[i].feat = (feats[jf] ?? fe)[heard[i].ch]
        pending.append(heard[i])
        if heard[i].ch == 0 { shift[0] += 1 }
      }
      lastHeard = heard
    }
    t += 1
    return co.frame.asArray(Int32.self)
  }

  public func info() -> MindInfo {
    let tk = mc.tokens, K = mc.K
    return MindInfo(heard: lastHeard.map { ($0.ch, tk[$0.tok]) }, thought: lastThought, gate: lastThoughtGate,
                    other: est[0 ..< K].map { tk[$0] }, selfTok: est[K...].map { tk[$0] }, events: ev.count, opts: opts)
  }
}
