// canvas5 on WebGPU: the canvas3 auditory cortex (CanvasGpu) + the phonetic mind (canvas/canvas5_model.py),
// streaming exactly as canvas/canvas5_stream.py. One submit per frame t (now = t·f):
//   slot programs   up to EMAX new events (known from the previous readback) through the Υ6Φ trunk
//                   (10 x 384, KV ring) and into the readout's key/value caches
//   frame program   readout at now -> r; to_cortex(r) -> the cortex's extra input; thought canvases (think)
//   cortex          CanvasGpu (canvas3) with the extra input -> m[t]
//   perception      frame t-1 of both channels (the cortex's frame encodings) -> CTC logits + state
// After the readback the host runs the online CTC (heard events), the thought gate (own thought events) and
// the canvas carry; new events enter the trunk at the next frame. MIT license.
import { Buf, f, Gpu, Param, Program, Readback, Taps, TapView } from "./runtime.ts";
import { elt, linear, norm, OP, ropeTable, Weights } from "./nn.ts";
import { Tensors } from "./st.ts";
import { L as i18n } from "../app/src/i18n.ts";   // aliased: L is a local name (d_lat) below
import { Block, CanvasCfg, CanvasGpu, erf, phiZ, scratch } from "./canvas.ts";

export type MindJson = {
  d: number; heads: number; ffn: number; read_layers: number; perc_d: number; perc_layers: number; K: number;
  den_layers: number; mix: number; lat: number; lead: number;
  tokens: string[]; V: number; PH0: number; GR0: number; N_PH: number; N_GR: number;
  arch?: string; N_AR?: number; N_MU?: number; MU0?: number;        // canvas6: ARPAbet + music (♩ ♪ ♫ ♬) tiers of the ear
  specials: Record<string, number>; proxy: number[]; m_sched: number[]; mrope_time_periods: number[];
  trunk: { d: number; L: number; H: number; head_dim: number; n_idx: number; time_periods: number[]; phi_periods: number[];
           tau_scale: number; z_unit: number; SPN: number; PAD: number; BOS_REAL: number; ctx: number };
};
export type MindOpts = { blankPen: number; gap: number; maskThr: number; thoughtThr: number };
export type MindEvent = { tok: number; ch: number; t0: number; t1: number; av: number; feat?: Float32Array };

const EMAX = 8;           // events per frame: up to 6 CTC streams (2 channels x phones, letters, music) + 1 thought (+ <bos> again at frame 2)
const R = 1024;           // trunk / readout / perception rings
const TAU2 = 2 * Math.PI;
const mod2pi = (x: number) => ((x % TAU2) + TAU2) % TAU2;

class Ctc {             // online greedy CTC of one (channel, tier), as canvas5_stream.Ctc
  cur = 0;
  pend: [number, number, number] | null = null;    // token, t0, last frame
  constructor(public base: number) {}
  push(j: number, y: number, fs: number, gap: number): [number, number, number][] {
    const out: [number, number, number][] = [];
    if (y !== 0 && y !== this.cur) {
      if (this.pend) out.push([this.pend[0], this.pend[1], j * fs]);
      this.pend = [this.base + y - 1, j * fs, j];
    } else if (y !== 0 && this.pend) this.pend[2] = j;
    else if (y === 0 && this.pend && (j + 1) * fs - (this.pend[2] + 1) * fs >= gap - 1e-9) {
      out.push([this.pend[0], this.pend[1], (this.pend[2] + 1) * fs]);
      this.pend = null;
    }
    this.cur = y;
    return out;
  }
}

function softmaxInto(x: Float32Array, out: Float32Array, o: number) {
  let m = -Infinity;
  for (const v of x) m = Math.max(m, v);
  let s = 0;
  for (let i = 0; i < x.length; i++) { const e = Math.exp(x[i] - m); out[o + i] = e; s += e; }
  for (let i = 0; i < x.length; i++) out[o + i] /= s;
}

export class Canvas5Gpu {
  cortex: CanvasGpu;
  mc: MindJson;
  opts: MindOpts = { blankPen: 4, gap: 0.2, maskThr: 0.5, thoughtThr: 0 };
  t = 0;
  fs: number;
  // host state
  ev: MindEvent[] = [];
  pending: MindEvent[] = [];
  avc: number[] = []; clock: number[] = []; unit: boolean[] = [];
  ctc: Ctc[][];
  est: Int32Array; shift = [0, 0];
  feats = new Map<number, Float32Array[]>();       // frame -> per channel adapter input
  lastHeard: MindEvent[] = []; lastThought: string | null = null; lastThoughtGate = 0;
  // host tables
  tokE: Float32Array; newTok: Float32Array; newCh: Float32Array; mTok: Float32Array; tCh: Float32Array; tSlot: Float32Array;
  muZ: Float32Array; tTime: Float32Array; tTimeB: Float32Array;
  idxF: Float64Array; tf: Float64Array; mtf: Float64Array; omega: Float32Array;
  // gpu
  slotProgs: Program[] = []; frameProg: Program; percProg: Program;
  slotH: { emb: Float32Array; adin: Float32Array; hv: Float32Array; krope: Float32Array; pos: number; heard: boolean }[] = [];
  nSlots = 0;
  rqH: Float32Array; qropeH: Float32Array; tinH: Float32Array; propeH: Float32Array;
  rb: Readback; prb: Readback;
  nEv = 0;              // events in the trunk
  F: number;            // adapter input width
  nAr = 0; nMu = 0;     // canvas6 tiers (0 for canvas5)

  static async create(g: Gpu, t: Tensors, cfg: CanvasCfg & { mind: MindJson }, seed = 1, taps?: Taps) {
    const W = new Weights(g, t);
    const m = new Canvas5Gpu(g, W, cfg, seed, taps);      // host tables are read before the upload releases them
    await g.dev.queue.onSubmittedWorkDone();
    return m;
  }

  constructor(public g: Gpu, W: Weights, public c: CanvasCfg & { mind: MindJson }, seed: number, public taps?: Taps) {
    const mc = this.mc = c.mind;
    const tr = mc.trunk, d = tr.d, H = tr.H, hd = tr.head_dim, L = c.d_lat, K = mc.K, V = mc.V;
    this.fs = 0.08 / (c.rate ?? 1);
    this.nAr = mc.N_AR ?? 0; this.nMu = mc.N_MU ?? 0;
    this.F = mc.N_PH + 1 + mc.N_GR + 1 + this.nAr + this.nMu + mc.perc_d;
    const host = (k: string) => Float32Array.from(W.raw(k).data as Float32Array);
    this.tokE = host("trunk.tok.weight"); this.newTok = host("new_tok.weight"); this.newCh = host("new_ch.weight");
    this.mTok = host("m_tok.weight"); this.tCh = host("t_ch.weight"); this.tSlot = host("t_slot.weight");
    this.muZ = host("trunk.mu_z"); this.tTime = host("t_time.weight"); this.tTimeB = host("t_time.bias");
    this.idxF = Float64Array.from({ length: tr.n_idx }, (_, k) => 10000 ** (-k / tr.n_idx));
    this.tf = Float64Array.from(tr.time_periods, (p) => TAU2 / p);
    this.mtf = Float64Array.from(mc.mrope_time_periods, (p) => TAU2 / p);
    this.omega = Float32Array.from(tr.phi_periods, (p) => Math.fround(TAU2 / p));
    this.ctc = [0, 1].map(() => this.nMu ? [new Ctc(mc.PH0), new Ctc(mc.GR0), new Ctc(mc.MU0!)] : [new Ctc(mc.PH0), new Ctc(mc.GR0)]);
    this.est = new Int32Array(2 * K).fill(mc.specials["<mask>"]);

    this.cortex = new CanvasGpu(g, W, c, seed, taps);
    const extra = this.cortex.extraB!;
    const T = (p: Program, group: string, name: string, b: Buf, shape: number[], view: TapView, desc: string, n?: number) =>
      p.tap(taps, { name, shape, view, desc, group, n }, b);
    const eps = c.norm_eps, sc = 1 / Math.sqrt(hd);
    const ones = g.upload(new Float32Array(d).fill(1), "ones"), zer = g.zeros(d, "zeros");

    // ---------------- trunk + readout caches, shared scratch
    const tkc = Array.from({ length: tr.L }, () => g.zeros(H * R * hd)), tvc = Array.from({ length: tr.L }, () => g.zeros(H * R * hd));
    const rkc = Array.from({ length: mc.read_layers }, () => g.zeros(H * R * hd)), rvc = Array.from({ length: mc.read_layers }, () => g.zeros(H * R * hd));
    const h = g.zeros(d, "trunk.h"), a = g.zeros(d), qkv = g.zeros(3 * d), att = g.zeros(d), fc = g.zeros(4 * d), ge = g.zeros(4 * d);
    const rr = g.zeros(3), tab = g.zeros(64), ph = g.zeros(50), ad1 = g.zeros(d), ad2 = g.zeros(d), hev = g.zeros(d, "hev"), kvb = g.zeros(2 * d);
    for (let k = 0; k < EMAX; k++) {
      const p = new Program(g);
      const sh = { emb: new Float32Array(d), adin: new Float32Array(this.F), hv: new Float32Array(54), krope: new Float32Array(64), pos: 0, heard: false };
      this.slotH.push(sh);
      const embB = g.zeros(d), adB = g.zeros(this.F), hvB = g.zeros(54), krB = g.zeros(64);
      p.hostWrite(embB, () => sh.emb); p.hostWrite(adB, () => sh.adin); p.hostWrite(hvB, () => sh.hv); p.hostWrite(krB, () => sh.krope);
      elt(p, OP.copy, d, embB, null, h);
      linear(p, adB, W.get("adapter.0.weight"), W.get("adapter.0.bias"), ad1, 1, this.F, d);
      elt(p, OP.silu, d, ad1, null, ad2);
      const ap = (): Param[] => [sh.heard ? 1 : 0, d, d, 0, d, 0, 0, d, 3, 0];
      p.run("linear", ap(), [ad2, W.get("adapter.2.weight"), W.get("adapter.2.bias"), h], [d], { dyn: ap });
      if (k === 0) T(p, i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"), "mind.ev_in", h, [d], "vec", i18n("είσοδος του κορμού για το νέο γεγονός: E_Υ6Φ[μονάδα] + E_νέο[token] + E_κανάλι + adapter(σύμβολα φλοιού)", "trunk input for the new event: E_Υ6Φ[unit] + E_new[token] + E_channel + adapter(cortex symbols)"));
      for (let l = 0; l < tr.L; l++) {
        const B = W.pp(`trunk.blocks.${l}`), LT = W.pp(`trunk.time.${l}`);
        norm(p, h, ones, zer, a, 1, d, 1e-5);
        linear(p, a, LT.get("r.weight"), null, rr, 1, d, 3);
        p.run("mind_time", [f(tr.tau_scale)], [hvB, rr, tab, ph], [1]);
        linear(p, ph, LT.get("Wd.weight"), null, h, 1, 25, d, { acc: true });
        linear(p, ph, LT.get("Wg.weight"), null, h, 1, 25, d, { acc: true, xoff: 25 });
        norm(p, h, B.get("ln1.weight"), B.get("ln1.bias"), a, 1, d, 1e-5);
        linear(p, a, B.get("qkv.weight"), B.get("qkv.bias"), qkv, 1, d, 3 * d);
        for (const off of [0, d]) p.run("rope", [1, H, hd, off, 3 * d, 0], [tab, qkv], [Math.ceil(H * hd / 2 / 64)]);
        const kvp = (): Param[] => [1, H, hd, d, 2 * d, 3 * d, R, sh.pos];
        const atp = (): Param[] => [1, H, hd, 0, 3 * d, R, sh.pos + 1, sh.pos, R, 0, d, f(sc)];
        p.run("kv_write", kvp(), [qkv, qkv, tkc[l], tvc[l]], [Math.ceil(d / 64)], { dyn: kvp });
        p.run("attn_cache", atp(), [qkv, tkc[l], tvc[l], att], [H, 1], { dyn: atp });
        linear(p, att, B.get("proj.weight"), B.get("proj.bias"), h, 1, d, d, { acc: true });
        norm(p, h, B.get("ln2.weight"), B.get("ln2.bias"), a, 1, d, 1e-5);
        linear(p, a, B.get("fc.weight"), B.get("fc.bias"), fc, 1, d, 4 * d);
        elt(p, OP.gelu, 4 * d, fc, null, ge);
        linear(p, ge, B.get("out.weight"), B.get("out.bias"), h, 1, 4 * d, d, { acc: true });
        if (k === 0 && (l === 4 || l === tr.L - 1)) T(p, i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"), `mind.trunk${l}`, h, [d], "vec", i18n(`κορμός Υ6Φ: residual μετά το στρώμα ${l + 1}/${tr.L} (νέο γεγονός)`, `Υ6Φ trunk: residual after layer ${l + 1}/${tr.L} (new event)`));
      }
      norm(p, h, W.get("trunk.ln_f.weight"), W.get("trunk.ln_f.bias"), hev, 1, d, 1e-5);
      if (k === 0) T(p, i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"), "mind.hev", hev, [d], "vec", i18n("η κατάσταση του μυαλού για το νέο γεγονός (έξοδος κορμού) — μνήμη του readout", "the mind's state for the new event (trunk output) — memory of the readout"));
      for (let rl = 0; rl < mc.read_layers; rl++) {
        linear(p, hev, W.get(`r_layers.${rl}.attn.kv.weight`), null, kvb, 1, d, 2 * d);
        p.run("rope", [1, H, hd, 0, 2 * d, 0], [krB, kvb], [Math.ceil(H * hd / 2 / 64)]);
        const kvp = (): Param[] => [1, H, hd, 0, d, 2 * d, R, sh.pos];
        p.run("kv_write", kvp(), [kvb, kvb, rkc[rl], rvc[rl]], [Math.ceil(d / 64)], { dyn: kvp });
      }
      this.slotProgs.push(p);
    }

    // ---------------- frame: readout -> to_cortex, thought canvases
    const p = this.frameProg = new Program(g);
    this.rqH = new Float32Array(25); this.qropeH = new Float32Array(64); this.tinH = new Float32Array(2 * K * d);
    const rqB = g.zeros(25), qrB = g.zeros(64), tinB = g.zeros(2 * K * d);
    p.hostWrite(rqB, () => this.rqH); p.hostWrite(qrB, () => this.qropeH); p.hostWrite(tinB, () => this.tinH);
    const x = g.zeros(d, "readout.x"), q = g.zeros(d), ab = g.zeros(2 * mc.ffn), mm = g.zeros(mc.ffn), r = g.zeros(d, "readout.r");
    elt(p, OP.copy, d, W.get("r_query"), null, x);
    linear(p, rqB, W.get("r_elapsed.weight"), null, x, 1, 25, d, { acc: true });
    for (let rl = 0; rl < mc.read_layers; rl++) {
      const B = W.pp(`r_layers.${rl}`);
      norm(p, x, B.get("n1.weight"), null, a, 1, d, eps);
      linear(p, a, B.get("attn.q.weight"), null, q, 1, d, d);
      p.run("rope", [1, H, hd, 0, d, 0], [qrB, q], [Math.ceil(H * hd / 2 / 64)]);
      const atp = (): Param[] => [1, H, hd, 0, d, R, this.nEv, this.nEv - 1, R, 0, d, f(sc)];
      p.run("attn_cache", atp(), [q, rkc[rl], rvc[rl], att], [H, 1], { dyn: atp });
      linear(p, att, B.get("attn.proj.weight"), null, x, 1, d, d, { acc: true });
      norm(p, x, B.get("n2.weight"), null, a, 1, d, eps);
      linear(p, a, B.get("mlp.w_in.weight"), null, ab, 1, d, 2 * mc.ffn);
      elt(p, OP.swiglu, mc.ffn, ab, null, mm, { m: mc.ffn });
      linear(p, mm, B.get("mlp.w_out.weight"), null, x, 1, mc.ffn, d, { acc: true });
    }
    norm(p, x, W.get("r_norm.weight"), null, r, 1, d, eps);
    T(p, i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"), "mind.r", r, [d], "vec", i18n("readout: τι διαβάζει ο φλοιός από το μυαλό στο τώρα (ένα query πάνω σε όλα τα γεγονότα)", "readout: what the cortex reads from the mind at now (one query over all events)"));
    linear(p, r, W.get("to_cortex.weight"), null, extra, 1, d, c.d_model);
    T(p, i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"), "mind.extra", extra, [c.d_model], "vec", i18n("to_cortex(r): ό,τι προστίθεται στην είσοδο του χρονικού transformer του φλοιού", "to_cortex(r): what is added to the input of the cortex's temporal transformer"));
    // thoughts: 2 canvases x K slots
    const N2 = 2 * K, y = g.zeros(N2 * d, "think.y"), ta = g.zeros(N2 * d), tq = g.zeros(N2 * 3 * d), tt = g.zeros(N2 * d),
      tab2 = g.zeros(N2 * 2 * mc.ffn), tm = g.zeros(N2 * mc.ffn), cb = g.zeros(d), tn = g.zeros(N2 * d, "think.hid");
    const logits = g.zeros(N2 * V, "think.logits"), traw = g.zeros(N2 * 2 * (1 + 3 * mc.mix)), tgl = g.zeros(K, "think.gate");
    linear(p, r, W.get("t_cond.weight"), null, cb, 1, d, d);
    elt(p, OP.addrow, N2 * d, tinB, cb, y, { m: d });
    for (let l = 0; l < mc.den_layers; l++) {
      const B = W.pp(`t_layers.${l}`);
      norm(p, y, B.get("n1.weight"), null, ta, N2, d, eps);
      linear(p, ta, B.get("attn.qkv.weight"), null, tq, N2, d, 3 * d);
      p.run("attn_full", [N2, N2, H, hd, 0, 3 * d, d, 2 * d, 3 * d, 0, d, f(sc)], [tq, tq, tt], [H, N2]);
      linear(p, tt, B.get("attn.proj.weight"), null, y, N2, d, d, { acc: true });
      norm(p, y, B.get("n2.weight"), null, ta, N2, d, eps);
      linear(p, ta, B.get("mlp.w_in.weight"), null, tab2, N2, d, 2 * mc.ffn);
      elt(p, OP.swiglu, N2 * mc.ffn, tab2, null, tm, { m: mc.ffn });
      linear(p, tm, B.get("mlp.w_out.weight"), null, y, N2, mc.ffn, d, { acc: true });
    }
    norm(p, y, W.get("t_norm.weight"), null, tn, N2, d, eps);
    linear(p, tn, W.get("t_tok.weight"), W.get("t_tok.bias"), logits, N2, d, V);
    linear(p, tn, W.get("t_time.weight"), W.get("t_time.bias"), traw, N2, d, 2 * (1 + 3 * mc.mix));
    linear(p, tn, W.get("t_gate.weight"), W.get("t_gate.bias"), tgl, K, d, 1, { xoff: K * d });
    T(p, i18n("σκέψεις", "thoughts"), "mind.think_logits", logits, [N2, V], "mat", i18n(`logits των δύο καμβάδων σκέψης (${K} μελλοντικά tokens του άλλου, ${K} δικά μου) × ${V} tokens`, `logits of the two thought canvases (${K} future tokens of the other, ${K} of mine) × ${V} tokens`));
    T(p, i18n("σκέψεις", "thoughts"), "mind.think_gate", tgl, [K], "vec", i18n("πύλη εξόδου σκέψης (logit) ανά slot του καμβά ΕΑΥΤΟΥ· slot 0 > κατώφλι ⇒ η σκέψη στέλνεται", "thought output gate (logit) per slot of the SELF canvas; slot 0 > threshold ⇒ the thought is sent"));
    this.rb = new Readback(g, [{ buf: logits }, { buf: traw }, { buf: tgl }]);

    // ---------------- perception of frame t-1 (both channels)
    const pp = this.percProg = new Program(g);
    const pd = mc.perc_d;
    this.propeH = new Float32Array(64);
    const prB = g.zeros(64);
    pp.hostWrite(prB, () => this.propeH);
    const psc = scratch(g, 1, pd, 3 * pd);
    const outs: { buf: Buf }[] = [];
    [this.cortex.encU, this.cortex.encS].forEach((enc, ch) => {
      const px = g.zeros(pd), hid = g.zeros(pd, `perc${ch}.hid`), lph = g.zeros(mc.N_PH + 1), lgr = g.zeros(mc.N_GR + 1);
      linear(pp, enc, W.get(`perc_in.${ch}.weight`), null, px, 1, L, pd);
      for (let l = 0; l < mc.perc_layers; l++)
        new Block(g, W.pp(`perc.${ch}.${l}`), pd, pd / 64, 3 * pd, R, eps, psc).rec(pp, px, () => this.t - 1, prB);
      norm(pp, px, W.get(`perc_norm.${ch}.weight`), null, hid, 1, pd, eps);
      linear(pp, hid, W.get(`perc_ph.${ch}.weight`), W.get(`perc_ph.${ch}.bias`), lph, 1, pd, mc.N_PH + 1);
      linear(pp, hid, W.get(`perc_gr.${ch}.weight`), W.get(`perc_gr.${ch}.bias`), lgr, 1, pd, mc.N_GR + 1);
      const who = ch === 0 ? i18n("του άλλου", "other") : i18n("του εαυτού", "self");
      T(pp, i18n("αντίληψη", "perception"), `perc${ch}.ph`, lph, [mc.N_PH + 1], "vec", i18n(`CTC logits φωνημάτων ${who} (0 = blank) για το προηγούμενο καρέ`, `CTC phoneme logits, ${who} (0 = blank) for the previous frame`));
      T(pp, i18n("αντίληψη", "perception"), `perc${ch}.gr`, lgr, [mc.N_GR + 1], "vec", i18n(`CTC logits γραμμάτων/στίξης ${who} (0 = blank)`, `CTC letter/punctuation logits, ${who} (0 = blank)`));
      T(pp, i18n("αντίληψη", "perception"), `perc${ch}.hid`, hid, [pd], "vec", i18n(`κατάσταση αντίληψης ${who} (μπαίνει και στον adapter)`, `perception state, ${who} (also fed to the adapter)`));
      outs.push({ buf: lph }, { buf: lgr }, { buf: hid });
      if (this.nMu) {                        // canvas6: ARPAbet (adapter input only) and music tiers
        const lar = g.zeros(this.nAr), lmu = g.zeros(this.nMu);
        linear(pp, hid, W.get(`perc_ar.${ch}.weight`), W.get(`perc_ar.${ch}.bias`), lar, 1, pd, this.nAr);
        linear(pp, hid, W.get(`perc_mu.${ch}.weight`), W.get(`perc_mu.${ch}.bias`), lmu, 1, pd, this.nMu);
        T(pp, i18n("αντίληψη", "perception"), `perc${ch}.mu`, lmu, [this.nMu], "vec", i18n(`CTC logits μουσικής ${who} (0 = blank, ♩ ♪ ♫ ♬)`, `CTC music logits, ${who} (0 = blank, ♩ ♪ ♫ ♬)`));
        outs.push({ buf: lar }, { buf: lmu });
      }
    });
    this.prb = new Readback(g, outs);
    taps?.register({ name: "mind.events", n: 4096, shape: [4096], dtype: "u32", view: "text", group: i18n("μυαλό (Υ6Φ)", "mind (Υ6Φ)"),
      desc: i18n("τα τελευταία γεγονότα του μυαλού: κανάλι (άλλος / εγώ / σκέψη), token, χρόνος", "the mind's latest events: channel (other / me / thought), token, time") });
    taps?.register({ name: "mind.canvases", n: 4096, shape: [4096], dtype: "u32", view: "text", group: i18n("σκέψεις", "thoughts"),
      desc: i18n("οι δύο καμβάδες σκέψης (argmax): τι περιμένει να ακούσει από τον άλλο και τι σκοπεύει να πει", "the two thought canvases (argmax): what it expects to hear from the other and what it intends to say") });
    this.reset();
  }

  // cortex passthroughs (Engine interface)
  get lastGate() { return this.cortex.lastGate; }
  get lastSurprise() { return this.cortex.lastSurprise; }
  get lastSoon() { return this.cortex.lastSoon; }
  get S() { return this.cortex.S; }
  set gateThreshold(v: number) { this.cortex.gateThreshold = v; }
  get gateThreshold() { return this.cortex.gateThreshold; }
  get sampling() { return this.cortex.sampling; }

  /** host side of one trunk event -> slot k inputs. redo: event index to recompute in place (no new event) */
  private stageEvent(k: number, e: MindEvent, redo = -1) {
    const mc = this.mc, tr = mc.trunk, d = tr.d, sh = this.slotH[k];
    const i = redo >= 0 ? redo : this.ev.length;
    const id = mc.proxy[e.tok];
    const prevAv = i ? this.avc[i - 1] : 0;
    const avc = Math.max(prevAv, Math.max(e.av, 0));
    const inc = i ? avc - prevAv : 0;
    const dd = Math.min(Math.max(e.t1 - e.t0, 0), inc), gg = inc - dd;
    const unit = id >= tr.SPN, hasPrev = unit && i > 0 && this.unit[i - 1];
    const dE = unit ? dd : 0, gE = hasPrev ? gg : 0;
    const clock = (i ? this.clock[i - 1] : 0) + dE + gE;
    const zf = (x: number) => Math.sign(x) * Math.log1p(Math.abs(x) / tr.z_unit);
    if (redo < 0) { this.avc.push(avc); this.clock.push(clock); this.unit.push(unit); }
    // embedding (host tables) and adapter input
    for (let j = 0; j < d; j++) sh.emb[j] = this.tokE[id * d + j] + this.newTok[e.tok * d + j] + this.newCh[e.ch * d + j];
    sh.heard = e.ch < 2 && !!e.feat;
    if (sh.heard) sh.adin.set(e.feat!);
    // rotary bases + time inputs
    const hv = sh.hv;
    for (let j = 0; j < tr.n_idx; j++) hv[j] = mod2pi(i * this.idxF[j]);
    for (let j = 0; j < 8; j++) { hv[24 + j] = mod2pi(clock * this.tf[j]); hv[32 + j] = this.tf[j]; }
    hv[40] = unit ? zf(dE) - this.muZ[this.muZ.length / 2 + id] : 0;      // mu_z[src = 1 (real), unit]
    hv[41] = zf(gE);
    hv.set(this.omega, 42);
    // readout key rotation: index i, time av (raw)
    const kr = sh.krope;
    for (let j = 0; j < 24; j++) { const a = mod2pi(i * this.idxF[j]); kr[j] = Math.cos(a); kr[32 + j] = Math.sin(a); }
    for (let j = 0; j < 8; j++) { const a = mod2pi(e.av * this.mtf[j]); kr[24 + j] = Math.cos(a); kr[56 + j] = Math.sin(a); }
    sh.pos = i;
    if (redo < 0) this.ev.push(e);
  }

  /** u[t-1] (null at t = 0) -> m[t] */
  async step(userPrev: Uint32Array | null): Promise<Uint32Array> {
    const mc = this.mc, K = mc.K, d = mc.trunk.d, t = this.t, now = t * this.fs, MASK = mc.specials["<mask>"];
    this.taps?.begin();
    const enc = this.g.dev.createCommandEncoder();
    // 1. new events -> trunk slots (index R-1 at most in the ring's attention window)
    this.nSlots = 0;
    // <bos> is a channel-0 event, so (as in training) it carries the adapter of frame 0's perception, which
    // exists from frame 2 on: recompute it in place then (frames 0-1 see it without, as the reference does)
    if (t === 2 && this.feats.has(0)) { this.ev[0].feat = this.feats.get(0)![0]; this.stageEvent(this.nSlots++, this.ev[0], 0); }
    while (this.pending.length && this.nSlots < EMAX) this.stageEvent(this.nSlots++, this.pending.shift()!);
    for (let k = 0; k < this.nSlots; k++) this.slotProgs[k].encode(enc, k === 0 ? this.taps : undefined);
    this.nEv = this.ev.length;
    // 2. readout query at now
    const last = this.ev[this.nEv - 1].av;
    phiZ(Math.max(now - last, 0), this.rqH, 0);
    for (let j = 0; j < 24; j++) { const a = mod2pi((this.nEv - 1) * this.idxF[j]); this.qropeH[j] = Math.cos(a); this.qropeH[32 + j] = Math.sin(a); }
    for (let j = 0; j < 8; j++) { const a = mod2pi(now * this.mtf[j]); this.qropeH[24 + j] = Math.cos(a); this.qropeH[56 + j] = Math.sin(a); }
    // 3. thought canvases: carried estimate, shifted by what was realised, re-masked by slot
    const x = new Int32Array(2 * K).fill(MASK);
    for (let c = 0; c < 2; c++) for (let k = 0; k + this.shift[c] < K; k++)
      if (mc.m_sched[k] < this.opts.maskThr) x[c * K + k] = this.est[c * K + k + this.shift[c]];
    for (let c = 0; c < 2; c++) for (let k = 0; k < K; k++) {
      const o = (c * K + k) * d, tk = x[c * K + k];
      for (let j = 0; j < d; j++) this.tinH[o + j] = this.mTok[tk * d + j] + this.tCh[c * d + j] + this.tSlot[k * d + j];
    }
    this.shift = [0, 0];
    this.frameProg.encode(enc, this.taps);
    this.rb.encode(enc);
    // 4. cortex
    this.cortex.encodeStep(enc, userPrev);
    // 5. perception of frame t-1
    if (t > 0) {
      ropeTable((t - 1) / (this.c.rate ?? 1), 1, 64, this.c.rope_theta, this.propeH);
      this.percProg.encode(enc, this.taps);
      this.prb.encode(enc);
    }
    this.g.dev.queue.submit([enc.finish()]);
    const [frame, th, pr] = await Promise.all([this.cortex.finishStep(), this.rb.read(), t > 0 ? this.prb.read() : Promise.resolve(null)]);
    // 6. thoughts -> estimate, gate -> own thought event
    const V = mc.V, lg = new Float32Array(th[0]), traw = new Float32Array(th[1]), gl = new Float32Array(th[2]);
    for (let s = 0; s < 2 * K; s++) {
      let b = 0, bv = -Infinity;
      for (let v = 0; v < V; v++) { const z = lg[s * V + v]; if (z > bv) { bv = z; b = v; } }
      this.est[s] = b;
    }
    const sp = mc.specials, tok = this.est[K];
    this.lastThoughtGate = gl[0]; this.lastThought = null;
    if (gl[0] > this.opts.thoughtThr && ![sp["<pad>"], sp["<bos>"], sp["<eos>"], sp["<unk>"], sp["<mask>"]].includes(tok)) {
      const M = mc.mix, o = K * 2 * (1 + 3 * M) + (1 + 3 * M);     // slot (self, 0), duration head
      let w = 0;
      for (let m = 1; m < M; m++) if (traw[o + 1 + m] > traw[o + 1 + w]) w = m;
      const du = 1 / (1 + Math.exp(-traw[o])) > 0.5 ? 0 : Math.exp(traw[o + 1 + M + w]);
      this.pending.push({ tok, ch: 2, t0: now + mc.lead, t1: now + mc.lead + du, av: now });
      this.shift[1] = 1;
      this.lastThought = mc.tokens[tok];
    }
    // 7. perception -> online CTC -> heard events
    this.lastHeard = [];
    if (pr) {
      const j = t - 1, heard: MindEvent[] = [];
      const fe: Float32Array[] = [];
      for (let ch = 0; ch < 2; ch++) {
        const S = this.nMu ? 5 : 3;
        const lph = new Float32Array(pr[S * ch]), lgr = new Float32Array(pr[S * ch + 1]), hid = new Float32Array(pr[S * ch + 2]);
        const ft = new Float32Array(this.F);
        const o0 = mc.N_PH + 1 + mc.N_GR + 1;
        softmaxInto(lph, ft, 0); softmaxInto(lgr, ft, mc.N_PH + 1);
        const tiers = [lph, lgr];
        if (this.nMu) {
          const lar = new Float32Array(pr[S * ch + 3]), lmu = new Float32Array(pr[S * ch + 4]);
          softmaxInto(lar, ft, o0); softmaxInto(lmu, ft, o0 + this.nAr);
          tiers.push(lmu);
        }
        ft.set(hid, o0 + this.nAr + this.nMu);
        fe.push(ft);
        tiers.forEach((l, tier) => {
          let y = 0, yv = l[0] - (tier === 2 ? 0 : this.opts.blankPen);      // music: no blank penalty (trained blank on speech)
          for (let v = 1; v < l.length; v++) if (l[v] > yv) { yv = l[v]; y = v; }
          for (const [tk, t0, t1] of this.ctc[ch][tier].push(j, y, this.fs, this.opts.gap)) heard.push({ tok: tk, ch, t0, t1, av: now });
        });
      }
      this.feats.set(j, fe);
      this.feats.delete(j - 64);
      heard.sort((a, b) => a.t1 - b.t1 || a.t0 - b.t0);
      for (const e of heard) {
        const jf = Math.min(Math.max(Math.ceil(e.t1 / this.fs - 1e-9) - 1, 0), j);
        e.feat = (this.feats.get(jf) ?? fe)[e.ch];
        this.pending.push(e);
        if (e.ch === 0) this.shift[0]++;
      }
      this.lastHeard = heard;
    }
    this.taps?.put("mind.events", () => this.text(this.ev.slice(-40).map((e) =>
      `${i18n(["άλλος", "εγώ", "σκέψη"], ["other", "me", "thought"])[e.ch]}  ${mc.tokens[e.tok]}  ${e.t0.toFixed(2)}–${e.t1.toFixed(2)} s`).reverse().join("\n")));
    this.taps?.put("mind.canvases", () => this.text(
      i18n("ΑΛΛΟΣ: ", "OTHER: ") + `${Array.from(this.est.subarray(0, K), (v) => mc.tokens[v]).join(" ")}\n${i18n("ΕΓΩ:   ", "SELF:  ")}${Array.from(this.est.subarray(K), (v) => mc.tokens[v]).join(" ")}\n` +
      `${i18n("πύλη σκέψης", "thought gate")} ${this.lastThoughtGate.toFixed(2)}${this.lastThought ? `  → «${this.lastThought}»` : ""}`));
    this.t++;
    return frame;
  }

  private text(s: string) { return Uint32Array.from(s.slice(0, 4095), (ch) => ch.codePointAt(0)!); }

  /** a new conversation: host state only (the rings' attention windows follow the positions, which restart) */
  reset() {
    const mc = this.mc;
    this.cortex.reset();
    this.t = 0; this.ev = []; this.avc = []; this.clock = []; this.unit = []; this.feats.clear(); this.shift = [0, 0];
    this.ctc = [0, 1].map(() => this.nMu ? [new Ctc(mc.PH0), new Ctc(mc.GR0), new Ctc(mc.MU0!)] : [new Ctc(mc.PH0), new Ctc(mc.GR0)]);
    this.est.fill(mc.specials["<mask>"]);
    this.pending = [{ tok: mc.specials["<bos>"], ch: 0, t0: 0, t1: 0, av: -1 }];
  }
}
