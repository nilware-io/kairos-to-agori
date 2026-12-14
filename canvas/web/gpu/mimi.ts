// Streaming Mimi encoder / decoder on WebGPU (port of candle-transformers mimi, v0.1 config). MIT license.
import { Buf, Gpu, Program, Readback, Taps, TapView } from "./runtime.ts";
import { actLinear, attnCache, elt, linear, norm, OP, ropeTable, StreamConv, StreamConvTr, Weights } from "./nn.ts";
import { Tensors } from "./st.ts";
import { L } from "../app/src/i18n.ts";

export const FRAME = 1920, NQ = 12, BINS = 2048, QDIM = 256, DIM = 512;
const RATIOS = [8, 6, 5, 4];
const NL = 8, NH = 8, HD = 64, FFN = 2048, CTX = 250;

type Res = { c1: StreamConv; c2: StreamConv; dim: number };

/** 8-layer streaming transformer, input/output (t, 512) row-major */
class Transformer {
  kc: Buf[] = []; vc: Buf[] = [];
  pos = 0;
  tab: Float32Array;
  tabBuf: Buf; h: Buf; qkv: Buf; att: Buf; tmp: Buf; ff: Buf; ff2: Buf;
  constructor(public g: Gpu, public w: Weights, public t: number) {
    for (let i = 0; i < NL; i++) { this.kc.push(g.zeros(NH * CTX * HD)); this.vc.push(g.zeros(NH * CTX * HD)); }
    this.tab = new Float32Array(t * HD);
    this.tabBuf = g.zeros(t * HD);
    this.h = g.zeros(t * DIM); this.qkv = g.zeros(t * 3 * DIM); this.att = g.zeros(t * DIM);
    this.tmp = g.zeros(t * DIM); this.ff = g.zeros(t * FFN); this.ff2 = g.zeros(t * FFN);
  }
  reset() { this.pos = 0; }
  tap?: (n: string, b: Buf) => void;
  rec(p: Program, x: Buf) {
    const t = this.t, g = this.g;
    const tap = (n: string, b: Buf, i: number) => { if (i === 0 && this.tap) this.tap(n, b); };
    p.hostWrite(this.tabBuf, () => ropeTable(this.pos, t, HD, 10000, this.tab));
    for (let i = 0; i < NL; i++) {
      const L = this.w.pp(`layers.${i}`);
      norm(p, x, L.get("input_layernorm.weight"), L.get("input_layernorm.bias"), this.h, t, DIM, 1e-5);
      tap("n1", this.h, i);
      for (const [j, n] of ["q", "k", "v"].entries())
        linear(p, this.h, L.lin(`self_attn.${n}_proj.weight`), null, this.qkv, t, DIM, DIM, { yoff: j * DIM, ystride: 3 * DIM });
      tap("qkv", this.qkv, i); tap("tab", this.tabBuf, i);
      for (const off of [0, DIM])
        p.run("rope", [t, NH, HD, off, 3 * DIM, 0], [this.tabBuf, this.qkv], [Math.ceil(t * NH * HD / 2 / 64)]);
      tap("rope", this.qkv, i);
      p.run("kv_write", [t, NH, HD, DIM, 2 * DIM, 3 * DIM, CTX, 0], [this.qkv, this.qkv, this.kc[i], this.vc[i]],
        [Math.ceil(t * DIM / 64)], { dyn: () => [t, NH, HD, DIM, 2 * DIM, 3 * DIM, CTX, this.pos] });
      const ap = () => [t, NH, HD, 0, 3 * DIM, CTX, this.pos + t, this.pos, CTX, 0, DIM, { f: 1 / Math.sqrt(HD) }];
      attnCache(p, ap(), [this.qkv, this.kc[i], this.vc[i], this.att], [NH, t], ap);
      tap("att", this.att, i); tap("kc", this.kc[i], i);
      linear(p, this.att, L.lin("self_attn.o_proj.weight"), null, this.tmp, t, DIM, DIM);
      tap("o", this.tmp, i);
      elt(p, OP.lsres, t * DIM, this.tmp, L.get("self_attn_layer_scale.scale"), x, { m: DIM });
      norm(p, x, L.get("post_attention_layernorm.weight"), L.get("post_attention_layernorm.bias"), this.h, t, DIM, 1e-5);
      linear(p, this.h, L.lin("mlp.fc1.weight"), null, this.ff, t, DIM, FFN);
      actLinear(p, "gelu", this.ff, this.ff2, L.lin("mlp.fc2.weight"), null, this.tmp, t, FFN, DIM);
      elt(p, OP.lsres, t * DIM, this.tmp, L.get("mlp_layer_scale.scale"), x, { m: DIM });
      tap("ff2", this.ff2, i); tap("x1", x, i);
    }
    // advance position after the frame's ops (dyn closures run in order during encode)
    p.hostWrite(g.dummy, () => { this.pos += t; return null; });
  }
}

function resblock(g: Gpu, w: Weights, dim: number): Res {
  return { c1: new StreamConv(g, w.pp("block.1.conv"), dim, dim / 2, 3), c2: new StreamConv(g, w.pp("block.3.conv"), dim / 2, dim, 1), dim };
}
function recRes(g: Gpu, p: Program, r: Res, x: Buf, l: number) {
  const a = g.zeros(r.dim * l), b = g.zeros(r.dim / 2 * l), c = g.zeros(r.dim / 2 * l), d = g.zeros(r.dim * l);
  elt(p, OP.elu, r.dim * l, x, null, a);
  r.c1.rec(p, a, l, b);
  elt(p, OP.elu, r.dim / 2 * l, b, null, c);
  r.c2.rec(p, c, l, d);
  elt(p, OP.acc, r.dim * l, d, null, x);
}

export class MimiEncoder {
  prog: Program; pcm: Buf; codes: Buf; rb: Readback;
  taps: [string, Buf][] = [];
  static debug = false;
  resets: (() => void)[] = [];
  static async create(g: Gpu, t: Tensors, taps?: Taps) {
    const W = new Weights(g, t);
    await W.preload(["encoder.", "encoder_transformer.", "downsample.", "quantizer."], [".codebook.", ...(g.has.fast ? ["conv.weight"] : [])]);   // fast: conv weights on first use (f16 or f32 by kernel)
    const m = new MimiEncoder(g, W, taps);
    await g.dev.queue.onSubmittedWorkDone();
    return m;
  }
  /** k streaming encoders on one set of weights (polyphase Mimi, canvas3) */
  static async createMany(g: Gpu, t: Tensors, k: number, taps?: Taps) {
    const W = new Weights(g, t);
    await W.preload(["encoder.", "encoder_transformer.", "downsample.", "quantizer."], [".codebook.", ...(g.has.fast ? ["conv.weight"] : [])]);   // fast: conv weights on first use (f16 or f32 by kernel)
    const ms = Array.from({ length: k }, (_, i) => new MimiEncoder(g, W, i === 0 ? taps : undefined));
    await g.dev.queue.onSubmittedWorkDone();
    return ms;
  }
  constructor(public g: Gpu, W: Weights, public tapset?: Taps) {
    const p = new Program(g, "mimi_enc");
    this.prog = p;
    const tap = (n: string, b: Buf) => { if (!MimiEncoder.debug) return; const c = g.zeros(b.n, "tap"); p.copy(b, c); this.taps.push([n, c]); };
    const T = (name: string, b: Buf, shape: number[], view: TapView, desc: string, dtype: "f32" | "u32" = "f32") =>
      p.tap(tapset, { name, shape, view, desc, dtype, group: "Mimi encoder" }, b);
    this.pcm = g.zeros(FRAME, "pcm");
    T("enc.pcm", this.pcm, [FRAME], "pcm", L("είσοδος: 80 ms ήχου (24 kHz) από το μικρόφωνο, μετά το gain/noise gate", "input: 80 ms of audio (24 kHz) from the microphone, after gain/noise gate"));
    const E = W.pp("encoder");
    const reg = <T extends { reset(): void }>(m: T) => { this.resets.push(() => m.reset()); return m; };
    let l = FRAME, c = 64;
    let x = g.zeros(c * l);
    reg(new StreamConv(g, E.pp("layers.0.conv"), 1, 64, 7)).rec(p, this.pcm, l, x);
    tap("l0", x);
    T("enc.conv0", x, [c, l], "mat", L("SEANet: πρώτη συνέλιξη, 64 κανάλια × 1920 δείγματα", "SEANet: first convolution, 64 channels × 1920 samples"));
    let li = 1;
    for (const r of [...RATIOS].reverse()) {
      const rb = resblock(g, E.pp(`layers.${li}`), c);
      this.resets.push(() => { rb.c1.reset(); rb.c2.reset(); });
      recRes(g, p, rb, x, l);
      tap(`res${li}`, x);
      const a = g.zeros(c * l); elt(p, OP.elu, c * l, x, null, a);
      const conv = reg(new StreamConv(g, E.pp(`layers.${li + 2}.conv`), c, 2 * c, 2 * r, r));
      l /= r; c *= 2;
      x = g.zeros(c * l); conv.rec(p, a, l * r, x);
      tap(`conv${li + 2}`, x);
      T(`enc.down${r}`, x, [c, l], "mat", L(`SEANet: μετά το resblock και την υποδειγματοληψία ×${r}: ${c} κανάλια × ${l} βήματα`, `SEANet: after the resblock and ×${r} downsampling: ${c} channels × ${l} steps`));
      li += 3;
    }
    const a = g.zeros(c * l); elt(p, OP.elu, c * l, x, null, a);
    const y = g.zeros(DIM * l);
    reg(new StreamConv(g, E.pp(`layers.${li + 1}.conv`), c, DIM, 3)).rec(p, a, l, y);
    // transformer over l (=2) steps
    const tr = reg(new Transformer(g, W.pp("encoder_transformer"), l));
    tr.tap = tap;
    const xt = g.zeros(l * DIM);
    elt(p, OP.transpose, DIM * l, y, null, xt, { m: l });
    tap("pretr", xt);
    T("enc.pretr", xt, [l, DIM], "mat", L("είσοδος του transformer του encoder (25 Hz: 2 βήματα × 512)", "input of the encoder transformer (25 Hz: 2 steps × 512)"));
    tr.rec(p, xt);
    tap("tr", xt);
    T("enc.tr", xt, [l, DIM], "mat", L("έξοδος του transformer του encoder (8 στρώματα, παράθυρο 10 s)", "output of the encoder transformer (8 layers, 10 s window)"));
    const yc = g.zeros(DIM * l);
    elt(p, OP.transpose, DIM * l, xt, null, yc, { m: DIM });
    const z = g.zeros(DIM);
    reg(new StreamConv(g, W.pp("downsample.conv"), DIM, DIM, 4, 2, 1, true)).rec(p, yc, l, z);
    tap("z", z);
    T("enc.z", z, [DIM], "vec", L("λανθάνον διάνυσμα 12.5 Hz πριν την κβάντιση (512)", "12.5 Hz latent vector before quantization (512)"));
    // split RVQ
    const { emb, c2 } = codebooks(g, W);
    this.codes = g.upload(new Uint32Array(NQ), "codes");
    const r = g.zeros(QDIM), dots = g.zeros(BINS, "vq_dots");
    for (const [name, k0, nk] of [["semantic", 0, 1], ["acoustic", 1, NQ - 1]] as const) {
      const Q = W.pp(`quantizer.${name}_residual_vector_quantizer`);
      linear(p, z, Q.lin("input_proj.weight"), null, r, 1, DIM, QDIM);
      for (let k = k0; k < k0 + nk; k++) {
        const sub = k < k0 + nk - 1;
        if (g.has.fast) {                 // the distances' dot products in parallel (GEMV), then argmin + residual
          linear(p, r, emb, null, dots, 1, QDIM, BINS, { woff: k * BINS * QDIM });
          p.run("vq_pick", [BINS, QDIM, 0, k, k, sub ? 1 : 0], [dots, emb, c2, this.codes, r], [1]);
          continue;
        }
        p.run("vq_argmin", [BINS, QDIM, 0, k, k], [r, emb, c2, this.codes], [1]);
        if (sub) p.run("vq_sub", [BINS, QDIM, 0, k, k], [emb, this.codes, r], [1]);
      }
    }
    T("enc.codes", this.codes, [NQ], "codes", L("οι 12 κωδικοί Mimi του καρέ (0 = σημασιολογικός, 1–11 ακουστικοί)", "the frame's 12 Mimi codes (0 = semantic, 1–11 acoustic)"), "u32");
    this.rb = new Readback(g, [{ buf: this.codes }]);
  }
  reset() { for (const r of this.resets) r(); }
  async step(pcm: Float32Array): Promise<Uint32Array> {
    this.tapset?.begin();
    this.g.write(this.pcm, pcm);
    const enc = this.g.dev.createCommandEncoder();
    this.prog.encode(enc, this.tapset);
    this.rb.encode(enc);
    this.g.submit(enc);
    return new Uint32Array((await this.rb.read())[0]);
  }
}

function codebooks(g: Gpu, W: Weights) {
  const e = new Float32Array(NQ * BINS * QDIM), c2 = new Float32Array(NQ * BINS);
  for (let k = 0; k < NQ; k++) {
    const name = k === 0 ? "semantic" : "acoustic", li = k === 0 ? 0 : k - 1;
    const C = W.pp(`quantizer.${name}_residual_vector_quantizer.layers.${li}.codebook`);
    const ts = C.raw("embed_sum"), tu = C.raw("cluster_usage");
    const sum = ts.data as Float32Array, use = tu.data as Float32Array;
    for (let i = 0; i < BINS; i++) {
      const u = Math.max(use[i], 1e-5);
      let s = 0;
      for (let d = 0; d < QDIM; d++) {
        const v = Math.fround(sum[i * QDIM + d] / u);
        e[(k * BINS + i) * QDIM + d] = v; s += v * v;
      }
      c2[k * BINS + i] = s / 2;
    }
    ts.release(); tu.release();
  }
  return { emb: g.upload(e, "codebooks"), c2: g.upload(c2, "c2") };
}

export class MimiDecoder {
  prog: Program; codes: Buf; out: Buf; rb: Readback;
  resets: (() => void)[] = [];
  static async create(g: Gpu, t: Tensors, taps?: Taps) {
    const W = new Weights(g, t);
    await W.preload(["decoder.", "decoder_transformer.", "upsample.", "quantizer."], [".codebook.", ...(g.has.fast ? ["conv.weight"] : [])]);   // fast: conv weights on first use (f16 or f32 by kernel)
    const m = new MimiDecoder(g, W, taps);
    await g.dev.queue.onSubmittedWorkDone();
    return m;
  }
  static async createMany(g: Gpu, t: Tensors, k: number, taps?: Taps) {
    const W = new Weights(g, t);
    await W.preload(["decoder.", "decoder_transformer.", "upsample.", "quantizer."], [".codebook.", ...(g.has.fast ? ["conv.weight"] : [])]);   // fast: conv weights on first use (f16 or f32 by kernel)
    const ms = Array.from({ length: k }, (_, i) => new MimiDecoder(g, W, i === 0 ? taps : undefined));
    await g.dev.queue.onSubmittedWorkDone();
    return ms;
  }
  constructor(public g: Gpu, W: Weights, public tapset?: Taps) {
    const p = new Program(g, "mimi_dec");
    this.prog = p;
    const reg = <T extends { reset(): void }>(m: T) => { this.resets.push(() => m.reset()); return m; };
    const T = (name: string, b: Buf, shape: number[], view: TapView, desc: string, dtype: "f32" | "u32" = "f32") =>
      p.tap(tapset, { name, shape, view, desc, dtype, group: "Mimi decoder" }, b);
    const { emb } = codebooks(g, W);
    this.codes = g.upload(new Uint32Array(NQ), "codes");
    T("dec.codes", this.codes, [NQ], "codes", L("οι 12 κωδικοί που έβγαλε το μοντέλο για αυτό το καρέ", "the 12 codes the model produced for this frame"), "u32");
    const q = g.zeros(QDIM), z = g.zeros(DIM);
    for (const [name, k0, nk] of [["semantic", 0, 1], ["acoustic", 1, NQ - 1]] as const) {
      const Q = W.pp(`quantizer.${name}_residual_vector_quantizer`);
      p.run("vq_gather", [BINS, QDIM, k0, nk, 0], [emb, this.codes, q], [1]);
      linear(p, q, Q.lin("output_proj.weight"), null, z, 1, QDIM, DIM, { acc: k0 > 0 });
    }
    T("dec.z", z, [DIM], "vec", L("λανθάνον 12.5 Hz από τους κωδικούς (άθροισμα των 12 codebooks)", "12.5 Hz latent from the codes (sum of the 12 codebooks)"));
    let l = 2;
    const up = g.zeros(DIM * l);
    reg(new StreamConvTr(g, W.pp("upsample.conv"), DIM, DIM, 4, 2, true)).rec(p, z, 1, up);
    const tr = reg(new Transformer(g, W.pp("decoder_transformer"), l));
    const xt = g.zeros(l * DIM);
    elt(p, OP.transpose, DIM * l, up, null, xt, { m: l });
    tr.rec(p, xt);
    T("dec.tr", xt, [l, DIM], "mat", L("έξοδος του transformer του decoder (25 Hz: 2 βήματα × 512)", "output of the decoder transformer (25 Hz: 2 steps × 512)"));
    const yc = g.zeros(DIM * l);
    elt(p, OP.transpose, DIM * l, xt, null, yc, { m: DIM });
    const D = W.pp("decoder");
    let c = 1024;
    let x = g.zeros(c * l);
    reg(new StreamConv(g, D.pp("layers.0.conv"), DIM, c, 7)).rec(p, yc, l, x);
    let li = 1;
    for (const r of RATIOS) {
      const a = g.zeros(c * l); elt(p, OP.elu, c * l, x, null, a);
      const ct = reg(new StreamConvTr(g, D.pp(`layers.${li + 1}.conv`), c, c / 2, 2 * r, r));
      const y = g.zeros(c / 2 * l * r); ct.rec(p, a, l, y);
      l *= r; c /= 2; x = y;
      const rb = resblock(g, D.pp(`layers.${li + 2}`), c);
      this.resets.push(() => { rb.c1.reset(); rb.c2.reset(); });
      recRes(g, p, rb, x, l);
      T(`dec.up${r}`, x, [c, l], "mat", L(`SEANet: υπερδειγματοληψία ×${r} και resblock: ${c} κανάλια × ${l} βήματα`, `SEANet: ×${r} upsampling and resblock: ${c} channels × ${l} steps`));
      li += 3;
    }
    const a = g.zeros(c * l); elt(p, OP.elu, c * l, x, null, a);
    this.out = g.zeros(l);
    reg(new StreamConv(g, D.pp(`layers.${li + 1}.conv`), c, 1, 3)).rec(p, a, l, this.out);
    T("dec.pcm", this.out, [l], "pcm", L("έξοδος: 80 ms ήχου 24 kHz προς τα ηχεία", "output: 80 ms of 24 kHz audio to the speakers"));
    this.rb = new Readback(g, [{ buf: this.out }]);
  }
  reset() { for (const r of this.resets) r(); }
  async step(codes: Uint32Array): Promise<Float32Array> {
    this.tapset?.begin();
    this.g.write(this.codes, codes);
    const enc = this.g.dev.createCommandEncoder();
    this.prog.encode(enc, this.tapset);
    this.rb.encode(enc);
    this.g.submit(enc);
    return new Float32Array((await this.rb.read())[0]);
  }
}
