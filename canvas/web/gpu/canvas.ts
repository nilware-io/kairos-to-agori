// "Canvas of the future" streaming model on WebGPU (port of engine/src/canvas.rs). MIT license.
import { Buf, f, Gpu, Param, Program, Readback, Taps, TapView } from "./runtime.ts";
import { elt, linear, norm, OP, ropeTable, Weights } from "./nn.ts";
import { Tensors } from "./st.ts";
import { L as i18n } from "../app/src/i18n.ts";   // aliased: L is a local name (d_lat) below

export type CanvasCfg = {
  n_q: number; card: number; context: number; d_model: number; n_layers: number; n_heads: number; ffn_dim: number;
  rope_theta: number; norm_eps: number; horizon: number; max_block: number; d_lat: number; d_enc: number; d_can: number;
  den_layers: number; den_heads: number; den_ffn: number; sigma_min: number; sigma_max: number;
  depth_d_model: number; depth_n_layers: number; depth_n_heads: number; depth_ffn_dim: number; depth_factor: number;
  rate?: number; onset_mix?: number;      // canvas3: frames per 80 ms (polyphase Mimi), when-will-I-speak head
};

// canvas3 time features: φ(z(x)), z(x) = sign(x) ln(1 + |x| / 10 ms), 12 log-spaced periods 0.3..30
const TIME_W = Array.from({ length: 12 }, (_, k) => Math.fround(2 * Math.PI / Math.fround(10 ** (Math.log10(0.3) + k * (Math.log10(30) - Math.log10(0.3)) / 11))));
export function phiZ(x: number, out: Float32Array, o: number) {
  const z = Math.fround(Math.sign(x) * Math.log1p(Math.abs(x) / 0.01));
  out[o] = z / 4;
  for (let k = 0; k < 12; k++) { const a = Math.fround(z * TIME_W[k]); out[o + 1 + k] = Math.sin(a); out[o + 13 + k] = Math.cos(a) - 1; }
}
export function erf(x: number) {        // Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7)
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
}
export type Sampling = { temp: number; top_k: number; temp_ac: number; top_k_ac: number };

// ------------------------------------------------------------------ geometry (same rules as canvas/geometry.py)
export class Geometry {
  slots: [number, number][] = [];
  parent: number[] = [];
  constructor(public h: number, public maxBlock: number) {
    this.spawn(0);
    this.parent = this.slots.map(() => -1);
  }
  spawn(t: number) {
    let end = this.slots.length ? this.slots[this.slots.length - 1][0] + this.slots[this.slots.length - 1][1] : t;
    while (end < t + this.h) {
      let best = 1;
      for (let s = 1; s <= this.maxBlock; s *= 2) if (end % s === 0 && s <= Math.max(end - t, 1)) best = s;
      this.slots.push([end, best]);
      end += best;
    }
  }
  advance(t: number) {
    const old = this.slots;
    this.slots = [];
    const parent: number[] = [];
    old.forEach(([a, s], i) => {
      if (a + s <= t) return;
      const stack: [number, number][] = [[a, s]];
      while (stack.length) {
        const [a2, s2] = stack.shift()!;
        if (a2 + s2 <= t) continue;
        if (s2 > Math.max(a2 - t, 1)) { const h = s2 / 2; stack.unshift([a2 + h, h]); stack.unshift([a2, h]); }
        else { this.slots.push([a2, s2]); parent.push(i); }
      }
    });
    const n = this.slots.length;
    this.spawn(t);
    for (let i = n; i < this.slots.length; i++) parent.push(-1);
    this.parent = parent;
  }
}

/** xorshift64* identical to engine/src/lib.rs Rng */
export class Rng {
  s: bigint;
  constructor(seed: number) { this.s = BigInt(Math.max(1, Math.floor(seed))); }
  next(): number {
    let x = this.s;
    x ^= x >> 12n; x ^= (x << 25n) & 0xffffffffffffffffn; x ^= x >> 27n;
    this.s = x;
    const r = (x * 0x2545F4914F6CDD1Dn) & 0xffffffffffffffffn;
    return Math.fround((Number(r >> 40n) + 0.5) / 16777216);
  }
  gauss(): number {
    const u1 = Math.max(this.next(), 1e-7), u2 = this.next();
    return Math.fround(Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
  }
}

/** pre-norm block with SwiGLU MLP and single-step ring-cache attention */
export class Block {
  kc: Buf; vc: Buf;
  constructor(public g: Gpu, public w: Weights, public d: number, public h: number, public ffn: number, public size: number,
    public eps: number, public s: Scratch) {
    this.kc = g.zeros(h * size * (d / h)); this.vc = g.zeros(h * size * (d / h));
  }
  /** x (1, d) in place. pos(): absolute position; rope: table buffer or null */
  rec(p: Program, x: Buf, pos: () => number, rope: Buf | null, staticPos?: number) {
    const { d, h, ffn, size, w, s } = this, hd = d / h;
    norm(p, x, w.get("n1.weight"), null, s.a, 1, d, this.eps);
    linear(p, s.a, w.get("attn.qkv.weight"), null, s.qkv, 1, d, 3 * d);
    if (rope) for (const off of [0, d]) p.run("rope", [1, h, hd, off, 3 * d, 0], [rope, s.qkv], [Math.ceil(h * hd / 2 / 64)]);
    const kvp = (): Param[] => [1, h, hd, d, 2 * d, 3 * d, size, pos()];
    const ap = (): Param[] => [1, h, hd, 0, 3 * d, size, pos() + 1, pos(), size, 0, d, f(1 / Math.sqrt(hd))];
    const dyn = staticPos === undefined;
    p.run("kv_write", kvp(), [s.qkv, s.qkv, this.kc, this.vc], [Math.ceil(d / 64)], dyn ? { dyn: kvp } : {});
    p.run("attn_cache", ap(), [s.qkv, this.kc, this.vc, s.att], [h, 1], dyn ? { dyn: ap } : {});
    linear(p, s.att, w.get("attn.proj.weight"), null, x, 1, d, d, { acc: true });
    norm(p, x, w.get("n2.weight"), null, s.a, 1, d, this.eps);
    linear(p, s.a, w.get("mlp.w_in.weight"), null, s.ab, 1, d, 2 * ffn);
    elt(p, OP.swiglu, ffn, s.ab, null, s.m, { m: ffn });
    linear(p, s.m, w.get("mlp.w_out.weight"), null, x, 1, ffn, d, { acc: true });
  }
}
export type Scratch = { a: Buf; qkv: Buf; att: Buf; ab: Buf; m: Buf };
export const scratch = (g: Gpu, rows: number, d: number, ffn: number): Scratch => ({
  a: g.zeros(rows * d), qkv: g.zeros(rows * 3 * d), att: g.zeros(rows * d), ab: g.zeros(rows * 2 * ffn), m: g.zeros(rows * ffn),
});

export class CanvasGpu {
  prog: Program;
  geo: Geometry;
  rng: Rng;
  pos = 0;
  S = 0;
  smax: number;
  sampling: Sampling = { temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 };
  gateThreshold = 0.5;
  noiseScale = 1.0;
  lastGate = 0;
  lastSurprise = 0;
  lastSoon = -1;        // canvas3: P(I speak within 1 s); -1 = model has no onset head
  rate = 1;
  tfH: Float32Array | null = null; tfB: Buf | null = null; onB: Buf | null = null;
  // host-written per frame
  userB: Buf; metaB: Buf; noiseB: Buf; featB: Buf; ropeB: Buf; usB: Buf;
  metaH: Float32Array; noiseH: Float32Array; featH: Float32Array; ropeH: Float32Array; usH = new Float32Array(16);
  // outputs
  outB: Buf; glB: Buf; surB: Buf; rb: Readback;
  // canvas4/5: the mind's readout projection added to the temporal input; the frame encoders' outputs (L)
  extraB: Buf | null = null; encU!: Buf; encS!: Buf;

  static async create(g: Gpu, t: Tensors, cfg: CanvasCfg, seed = 1, taps?: Taps) {
    const W = new Weights(g, t);
    await W.preload();
    const m = new CanvasGpu(g, W, cfg, seed, taps);
    await g.dev.queue.onSubmittedWorkDone();
    return m;
  }

  constructor(public g: Gpu, W: Weights, public c: CanvasCfg, seed: number, public taps?: Taps) {
    const p = new Program(g);
    this.prog = p;
    const T = (group: string, name: string, b: Buf, shape: number[], view: TapView, desc: string, dtype: "f32" | "u32" = "f32") =>
      p.tap(taps, { name, shape, view, desc, dtype, group }, b);
    this.rng = new Rng(seed);
    const r = this.rate = c.rate ?? 1;
    this.geo = new Geometry(c.horizon * r, c.max_block * r);
    // largest slot count over a long run (the geometry is periodic in the block sizes)
    let smax = 0;
    { const gg = new Geometry(c.horizon * r, c.max_block * r); for (let t = 1; t < r * (4 * c.horizon + 2 * c.max_block); t++) { gg.advance(t); smax = Math.max(smax, gg.slots.length); } }
    this.smax = smax = Math.max(smax, this.geo.slots.length);
    if (smax > 64) throw new Error(`too many slots ${smax}`);
    const { d_model: d, d_can: cc, d_lat: L, d_enc: de, n_q: nq, card, depth_d_model: dd, depth_factor: F } = c;
    const eps = c.norm_eps, hh = c.den_heads, hdc = cc / hh;
    const Sdyn = () => this.S;

    this.userB = g.upload(new Uint32Array(nq), "user");
    const selfB = g.upload(new Uint32Array(nq), "prev_self");
    this.metaH = new Float32Array(2 * smax); this.metaB = g.zeros(2 * smax, "meta");
    this.noiseH = new Float32Array(smax * 2 * L); this.noiseB = g.zeros(smax * 2 * L, "noise");
    this.featH = new Float32Array(smax * 4); this.featB = g.zeros(smax * 4, "feats");
    this.ropeH = new Float32Array(d / c.n_heads); this.ropeB = g.zeros(d / c.n_heads, "rope");
    this.usB = g.zeros(16, "uniforms");
    p.hostWrite(this.metaB, () => this.metaH);
    p.hostWrite(this.noiseB, () => this.noiseH);
    p.hostWrite(this.featB, () => this.featH);
    p.hostWrite(this.ropeB, () => this.ropeH);
    p.hostWrite(this.usB, () => this.usH);
    taps?.register({ name: "cv.slots", n: 4 * smax + 1, shape: [smax, 4], dtype: "f32", view: "slots", group: i18n("καμβάς: γεωμετρία", "canvas: geometry"),
      desc: i18n("οι θέσεις του καμβά του μέλλοντος: αρχή και μέγεθος κάθε slot (σε καρέ από το τώρα) και επίπεδο θορύβου σ", "positions on the canvas of the future: start and size of each slot (in frames from now) and noise level σ") });
    T(i18n("είσοδος", "input"), "cv.user", this.userB, [nq], "codes", i18n("οι κωδικοί Mimi του χρήστη (προηγούμενο καρέ) που διαβάζει το μοντέλο", "the user's Mimi codes (previous frame) that the model reads"), "u32");
    T(i18n("είσοδος", "input"), "cv.self", selfB, [nq], "codes", i18n("οι κωδικοί που είπε το ίδιο στο προηγούμενο καρέ (ακούει τον εαυτό του)", "the codes it said itself in the previous frame (it hears itself)"), "u32");

    // --- frame encoders
    const encOut = (name: string, codes: Buf, y: Buf, acc: boolean, proj?: [string, number]) => {
      const E = W.pp(name), ge = g.zeros(de), gn = g.zeros(de), eo = g.zeros(L, name + ".out");
      if (name === "enc_user") this.encU = eo; else if (name === "enc_self") this.encS = eo;
      p.run("vq_gather", [card, de, 0, nq, 0], [E.get("emb.weight"), codes, ge], [1]);
      norm(p, ge, E.get("norm.weight"), null, gn, 1, de, eps);
      if (!proj) { linear(p, gn, E.get("out.weight"), null, y, 1, de, L); return; }
      linear(p, gn, E.get("out.weight"), null, eo, 1, de, L);
      linear(p, eo, W.get(proj[0] + ".weight"), null, y, 1, L, proj[1], { acc });
    };
    // surprise (t > 0): target encoding of the user frame vs the previous "now" estimate
    const x0 = g.zeros(smax * 2 * L, "x0");
    const tu = g.zeros(L);
    this.surB = g.zeros(1, "surprise");
    encOut("tgt_user", this.userB, tu, false);
    T(i18n("έκπληξη", "surprise"), "cv.tu", tu, [L], "vec", i18n("κωδικοποίηση-στόχος (EMA encoder) του καρέ χρήστη που μόλις ήρθε", "target encoding (EMA encoder) of the user frame that just arrived"));
    p.run("surprise", [L], [tu, x0, this.surB], [1]);
    T(i18n("έκπληξη", "surprise"), "cv.surprise", this.surB, [1], "scalar", i18n("έκπληξη: απόσταση του καρέ χρήστη από την πρόβλεψη του «τώρα» slot του προηγούμενου καρέ", "surprise: distance of the user frame from the prediction of the previous frame's “now” slot"));
    // e_prev
    const x = g.zeros(d, "x");
    encOut("enc_user", this.userB, x, false, ["in_user", d]);
    encOut("enc_self", selfB, x, true, ["in_self", d]);
    const startN = () => [this.pos === 0 ? d : 0, OP.copy, 0, 0, 0, 1, 0, f(0)] as Param[];
    p.run("elt", startN(), [W.get("start"), g.dummy, x], [Math.ceil(d / 256)], { dyn: startN });
    if (W.has("to_cortex.weight")) {           // canvas4/5: written by the mind before this program runs
      this.extraB = g.zeros(d, "mind_extra");
      elt(p, OP.acc, d, this.extraB, null, x);
    }
    T(i18n("είσοδος", "input"), "cv.e_prev", x, [d], "vec", i18n("είσοδος του χρονικού transformer: κωδικοποιήσεις χρήστη + εαυτού (d_model)", "input of the temporal transformer: user + self encodings (d_model)"));
    // canvas tokens
    const z = g.zeros(smax * 2 * L), tok = g.zeros(smax * cc), t1 = g.zeros(smax * cc), t2 = g.zeros(smax * cc);
    const zp = (): Param[] => [this.S, 2 * L, this.pos > 0 ? 1 : 0];
    p.run("canvas_z", zp(), [x0, this.metaB, this.noiseB, z], [Math.ceil(smax * 2 * L / 64)], { dyn: zp });
    T(i18n("καμβάς", "canvas"), "cv.z", z, [smax, 2 * L], "mat", i18n("ο θορυβώδης καμβάς: η εκτίμηση του προηγούμενου καρέ, μεταφερμένη και ξαναθορυβημένη (slots × [χρήστης | εαυτός])", "the noisy canvas: the previous frame's estimate, shifted and re-noised (slots × [user | self])"));
    const linS = (xb: Buf, wname: string, bias: boolean, yb: Buf, din: number, dout: number, o: { acc?: boolean; ystride?: number; yoff?: number } = {}) => {
      for (let r0 = 0; r0 < smax; r0 += 16) {
        const ps = (): Param[] => [Math.max(0, Math.min(16, this.S - r0)), din, dout, r0 * din, din, 0, (o.yoff ?? 0) + r0 * (o.ystride ?? dout), o.ystride ?? dout,
          (bias ? 1 : 0) | (o.acc ? 2 : 0), 0];
        p.run("linear", ps(), [xb, W.get(wname + ".weight"), bias ? W.get(wname + ".bias") : g.dummy, yb], [dout], { dyn: ps });
      }
    };
    const normS = (xb: Buf, wname: string, yb: Buf, dim: number) => {
      const ps = (): Param[] => [this.S, dim, 0, dim, 0, dim, f(eps), 0];
      p.run("norm", ps(), [xb, W.get(wname + ".weight"), g.dummy, yb], [smax], { dyn: ps });
    };
    const eltS = (op: number, width: number, a: Buf, b: Buf | null, y: Buf, m = 1) => {
      const ps = (): Param[] => [this.S * width, op, 0, 0, 0, m, 0, f(0)];
      p.run("elt", ps(), [a, b ?? g.dummy, y], [Math.ceil(smax * width / 256)], { dyn: ps });
    };
    linS(this.featB, "time_mlp.0", true, t1, 4, cc);
    eltS(OP.silu, cc, t1, null, t2);
    linS(t2, "time_mlp.2", true, tok, cc, cc);
    linS(z, "slot_in", false, tok, 2 * L, cc, { acc: true });
    if (W.has("time_phi.weight")) {             // canvas3: slot span in seconds
      this.tfH = new Float32Array(smax * 75); this.tfB = g.zeros(smax * 75, "tsec_phi");
      p.hostWrite(this.tfB, () => this.tfH);
      linS(this.tfB, "time_phi", false, tok, 75, cc, { acc: true });
    }
    // loop encoder: one learned query per head pools all slots
    const ln = g.zeros(smax * cc), kv = g.zeros(smax * 2 * cc), pooled = g.zeros(cc);
    normS(tok, "loop_norm", ln, cc);
    linS(ln, "loop_kv", false, kv, cc, 2 * cc);
    const lp = (): Param[] => [1, this.S, hh, hdc, 0, 0, 0, cc, 2 * cc, 0, cc, f(1 / Math.sqrt(hdc))];
    p.run("attn_full", lp(), [W.get("loop_query"), kv, pooled], [hh, 1], { dyn: lp });
    T(i18n("καμβάς", "canvas"), "cv.tok", tok, [smax, cc], "mat", i18n("tokens των slots (καμβάς + χρόνος/θέση) πριν τον αποθορυβοποιητή", "slot tokens (canvas + time/position) before the denoiser"));
    T(i18n("καμβάς", "canvas"), "cv.loop", pooled, [cc], "vec", i18n("περίληψη όλου του καμβά (attention pooling) που ξαναμπαίνει στον χρονικό transformer", "summary of the whole canvas (attention pooling) fed back into the temporal transformer"));
    linear(p, pooled, W.get("loop_out.weight"), null, x, 1, cc, d, { acc: true });
    T(i18n("χρονικός transformer", "temporal transformer"), "cv.x_in", x, [d], "vec", i18n("είσοδος + περίληψη καμβά, στην είσοδο του χρονικού transformer", "input + canvas summary, at the input of the temporal transformer"));
    // temporal transformer
    const ts = scratch(g, 1, d, c.ffn_dim);
    for (let i = 0; i < c.n_layers; i++) {
      new Block(g, W.pp(`layers.${i}`), d, c.n_heads, c.ffn_dim, c.context, eps, ts).rec(p, x, () => this.pos, this.ropeB);
      T(i18n("χρονικός transformer", "temporal transformer"), `cv.layer${i}`, x, [d], "vec", i18n(`residual stream μετά το στρώμα ${i + 1}/${c.n_layers} (KV-cache ${c.context} καρέ)`, `residual stream after layer ${i + 1}/${c.n_layers} (KV-cache ${c.context} frames)`));
    }
    const h = g.zeros(d, "h");
    norm(p, x, W.get("norm.weight"), null, h, 1, d, eps);
    T(i18n("χρονικός transformer", "temporal transformer"), "cv.h", h, [d], "vec", i18n("η κατάσταση του «μυαλού» στο τώρα (έξοδος, κανονικοποιημένη)", "the state of the “mind” at now (output, normalized)"));
    // denoiser over the slots
    const dc = g.zeros(cc), y = g.zeros(smax * cc), a = g.zeros(smax * cc), qkv = g.zeros(smax * 3 * cc), att = g.zeros(smax * cc),
      ab = g.zeros(smax * 2 * c.den_ffn), mm = g.zeros(smax * c.den_ffn);
    linear(p, h, W.get("den_cond.weight"), null, dc, 1, d, cc);
    eltS(OP.addrow, cc, tok, dc, y, cc);
    for (let i = 0; i < c.den_layers; i++) {
      const B = `den_layers.${i}`;
      normS(y, B + ".n1", a, cc);
      linS(a, B + ".attn.qkv", false, qkv, cc, 3 * cc);
      const fp = (): Param[] => [this.S, this.S, hh, hdc, 0, 3 * cc, cc, 2 * cc, 3 * cc, 0, cc, f(1 / Math.sqrt(hdc))];
      p.run("attn_full", fp(), [qkv, qkv, att], [hh, smax], { dyn: fp });
      linS(att, B + ".attn.proj", false, y, cc, cc, { acc: true });
      normS(y, B + ".n2", a, cc);
      linS(a, B + ".mlp.w_in", false, ab, cc, 2 * c.den_ffn);
      eltS(OP.swiglu, c.den_ffn, ab, null, mm, c.den_ffn);
      linS(mm, B + ".mlp.w_out", false, y, c.den_ffn, cc, { acc: true });
    }
    const hid = g.zeros(smax * cc);
    normS(y, "den_norm", hid, cc);
    linS(hid, "den_out", false, x0, cc, 2 * L);
    T(i18n("καμβάς", "canvas"), "cv.hid", hid, [smax, cc], "mat", i18n("κρυφή κατάσταση του αποθορυβοποιητή ανά slot", "hidden state of the denoiser per slot"));
    T(i18n("καμβάς", "canvas"), "cv.x0", x0, [smax, 2 * L], "mat", i18n("ο καθαρός καμβάς: πρόβλεψη του μέλλοντος ανά slot (slots × [χρήστης | εαυτός])", "the clean canvas: prediction of the future per slot (slots × [user | self])"));
    // gate on the "now" slot
    const nf = g.zeros(cc + L), g1 = g.zeros(cc), g2 = g.zeros(cc);
    elt(p, OP.copy, cc, hid, null, nf);
    elt(p, OP.copy, L, x0, null, nf, { aoff: L, yoff: cc });
    this.glB = g.zeros(1, "gate");
    linear(p, nf, W.get("gate.0.weight"), W.get("gate.0.bias"), g1, 1, cc + L, cc);
    elt(p, OP.silu, cc, g1, null, g2);
    linear(p, g2, W.get("gate.2.weight"), W.get("gate.2.bias"), this.glB, 1, cc, 1);
    if (W.has("onset_head.weight")) {           // canvas3: when will I speak (P(now) + log-normal mixture)
      const M = c.onset_mix ?? 4;
      this.onB = g.zeros(1 + 3 * M, "onset");
      linear(p, nf, W.get("onset_head.weight"), W.get("onset_head.bias"), this.onB, 1, cc + L, 1 + 3 * M);
      T(i18n("πύλη & φωνή", "gate & voice"), "cv.onset", this.onB, [1 + 3 * M], "vec", i18n("πότε θα μιλήσω: P(τώρα), βάρη, μ και log σ των log-normal (canvas3)", "when I will speak: P(now), weights, μ and log σ of the log-normals (canvas3)"));
    }
    T(i18n("πύλη & φωνή", "gate & voice"), "cv.gate", this.glB, [1], "scalar", i18n("πύλη (logit): θέλει να μιλήσει τώρα; σιγμοειδής > κατώφλι ⇒ φωνή", "gate (logit): does it want to speak now? sigmoid > threshold ⇒ voice"));
    // depth transformer over the 12 codebooks (always run; finalize picks voice or silence)
    const base = g.zeros(dd), zz = g.zeros(dd), er = g.zeros(F), dn = g.zeros(dd), dout = g.zeros(F), logits = g.zeros(card);
    linear(p, h, W.get("dep_h.weight"), null, base, 1, d, dd);
    linear(p, nf, W.get("dep_slot.weight"), null, base, 1, cc + L, dd, { acc: true });
    const dcodes = g.upload(Uint32Array.from({ length: nq + 1 }, (_, i) => i === 0 ? card : 0), "dcodes");
    const dsc = scratch(g, 1, dd, c.depth_ffn_dim);
    const dblocks = Array.from({ length: c.depth_n_layers }, (_, i) =>
      new Block(g, W.pp(`dep_layers.${i}`), dd, c.depth_n_heads, c.depth_ffn_dim, nq, eps, dsc));
    for (let j = 0; j < nq; j++) {
      elt(p, OP.add, dd, base, W.get("dep_pos"), zz, { boff: j * dd });
      p.run("vq_gather", [card + 1, F, j, 1, 0], [W.get("dep_emb.weight"), dcodes, er], [1]);
      linear(p, er, W.get("dep_emb_proj.weight"), null, zz, 1, F, dd, { acc: true });
      for (const b of dblocks) b.rec(p, zz, () => j, null, j);
      norm(p, zz, W.get("dep_norm.weight"), null, dn, 1, dd, eps);
      linear(p, dn, W.get("dep_out.weight"), null, dout, 1, dd, F);
      linear(p, dout, W.get("dep_heads"), null, logits, 1, F, card, { woff: j * card * F });
      if (j === 0) T(i18n("πύλη & φωνή", "gate & voice"), "cv.c0_logits", logits, [card], "vec", i18n("logits του σημασιολογικού κωδικού c0 (2048 επιλογές) πριν τη δειγματοληψία", "logits of the semantic code c0 (2048 choices) before sampling"));
      const sp = (): Param[] => {
        const s = this.sampling, temp = j === 0 ? s.temp : s.temp_ac, k = j === 0 ? s.top_k : s.top_k_ac;
        return [card, k, j + 1, j, f(temp), 0];
      };
      p.run("sample", sp(), [logits, this.usB, dcodes], [1], { dyn: sp });
    }
    const sil = W.raw("silence_frame").data;
    const silB = g.upload(Uint32Array.from(sil, (v) => v >>> 0), "silence");
    this.outB = g.zeros(nq, "out");
    const fp = (): Param[] => [nq, f(this.gateThreshold)];
    p.run("finalize", fp(), [this.glB, dcodes, silB, this.outB], [1], { dyn: fp });
    p.copy(this.outB, selfB);
    T(i18n("πύλη & φωνή", "gate & voice"), "cv.sampled", dcodes, [nq + 1], "codes", i18n("οι 12 κωδικοί που δειγματοληπτήθηκαν (πριν την πύλη· πρώτος = BOS)", "the 12 sampled codes (before the gate; first = BOS)"), "u32");
    T(i18n("πύλη & φωνή", "gate & voice"), "cv.out", this.outB, [nq], "codes", i18n("έξοδος: φωνή αν η πύλη είναι ανοιχτή, αλλιώς σιωπή", "output: voice if the gate is open, otherwise silence"), "u32");
    this.rb = new Readback(g, [{ buf: this.outB }, { buf: this.glB }, { buf: this.surB }, ...(this.onB ? [{ buf: this.onB }] : [])]);
  }

  reset() {
    this.pos = 0;
    this.geo = new Geometry(this.c.horizon * this.rate, this.c.max_block * this.rate);
  }

  /** host-side per-frame inputs: geometry, slot features, carry map, noise, rope, sampling uniforms */
  private prepare() {
    const c = this.c, t = this.pos, L = c.d_lat;
    if (t > 0) this.geo.advance(t);
    const S = this.geo.slots.length;
    if (S > this.smax) throw new Error(`slots ${S} > ${this.smax}`);
    this.S = S;
    const lh = Math.log2(1 + c.horizon);
    this.metaH.fill(0); this.noiseH.fill(0); this.featH.fill(0); this.tfH?.fill(0);
    const r = this.rate, F80 = Math.fround(0.08);
    this.geo.slots.forEach(([a, s0], j) => {
      // slot geometry in 80 ms units (canvas3: frames are 80/rate ms)
      const ra = (a - t) / r, s = s0 / r, rb = ra + s, center = ra + s / 2;
      if (this.tfH) { phiZ(Math.fround(ra * F80), this.tfH, j * 75); phiZ(Math.fround(rb * F80), this.tfH, j * 75 + 25); phiZ(Math.fround(s * F80), this.tfH, j * 75 + 50); }
      const lam = Math.min(1, Math.max(0, Math.log2(1 + center) / lh));
      const sigma = Math.fround(c.sigma_min + (c.sigma_max - c.sigma_min) * lam);
      this.featH.set([Math.log2(1 + ra) / 9, Math.log2(1 + rb) / 9, sigma, Math.log2(s) / 8], j * 4);
      const par = this.geo.parent[j];
      this.metaH[2 * j] = t > 0 ? par : -1;
      this.metaH[2 * j + 1] = Math.fround(Math.sqrt(1 - sigma * sigma));
      for (let k = 0; k < 2 * L; k++) this.noiseH[j * 2 * L + k] = sigma * this.noiseScale * this.rng.gauss();
    });
    for (let j = 0; j < c.n_q; j++) this.usH[j] = this.rng.next();
    ropeTable(t / this.rate, 1, c.d_model / c.n_heads, c.rope_theta, this.ropeH);   // RoPE at real time (80 ms units)
  }

  /** user_prev = u[t-1] (ignored at t = 0) -> model frame m[t] */
  async step(userPrev: Uint32Array | null): Promise<Uint32Array> {
    this.taps?.begin();
    const enc = this.g.dev.createCommandEncoder();
    this.encodeStep(enc, userPrev);
    this.g.dev.queue.submit([enc.finish()]);
    return this.finishStep();
  }

  /** the frame's commands (host inputs written, program + readback encoded); taps.begin() is the caller's */
  encodeStep(enc: GPUCommandEncoder, userPrev: Uint32Array | null) {
    this.prepare();
    this.taps?.put("cv.slots", () => {
      const a = new Float32Array(4 * this.smax + 1);
      a[0] = this.S;
      this.geo.slots.forEach(([s0, sz], j) => a.set([s0 - this.pos, sz, this.featH[j * 4 + 2], this.geo.parent[j]], 1 + 4 * j));
      return a;
    });
    if (userPrev) this.g.write(this.userB, userPrev);
    this.prog.encode(enc, this.taps);
    this.rb.encode(enc);
  }

  /** after submit: read the frame back -> m[t] */
  async finishStep(): Promise<Uint32Array> {
    const [o, gl, su, on] = await this.rb.read();
    const gate = new Float32Array(gl)[0];
    if (on) {                                   // P(speak within 1 s) = p0 + (1 - p0) Σ w_m Φ((ln 1 - μ_m) / σ_m)
      const raw = new Float32Array(on), M = (raw.length - 1) / 3, p0 = 1 / (1 + Math.exp(-raw[0]));
      const mx = Math.max(...raw.subarray(1, 1 + M));
      let z = 0, acc = 0;
      for (let m = 0; m < M; m++) {
        const w = Math.exp(raw[1 + m] - mx), ls = Math.min(3, Math.max(-3, raw[1 + 2 * M + m]));
        z += w; acc += w * 0.5 * (1 + erf((0 - raw[1 + M + m]) / (Math.exp(ls) * Math.SQRT2)));
      }
      this.lastSoon = p0 + (1 - p0) * acc / z;
    }
    this.lastGate = 1 / (1 + Math.exp(-gate));
    this.lastSurprise = this.pos > 0 ? new Float32Array(su)[0] : 0;
    this.pos++;
    return new Uint32Array(o);
  }
}
