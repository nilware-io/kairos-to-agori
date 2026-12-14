// Layer helpers that record ops into a Program. MIT license.
import { Buf, f, Gpu, Param, Program } from "./runtime.ts";
import { Tensors } from "./st.ts";
import type { LinPro } from "./kernels.ts";

export class Weights {
  cache = new Map<string, Buf>();
  constructor(public g: Gpu, public t: Tensors, public prefix = "") {}
  has(k: string) { return this.t.has(this.prefix + k); }
  raw(k: string) {
    const v = this.t.get(this.prefix + k);
    if (!v) throw new Error(`missing tensor ${this.prefix + k}`);
    return v;
  }
  shape(k: string) { return this.raw(k).shape; }
  /** a weight matrix for linear(): as stored when that is f16 and the engine keeps f16 (exact), else f32 */
  lin(k: string): Buf {
    const t = this.raw(k);
    if (!this.g.has.f16 || t.dtype !== "F16") return this.get(k);
    const key = this.prefix + k + "#h";
    let b = this.cache.get(key);
    if (!b) { b = this.g.uploadHalf(t.bytes, key); this.cache.set(key, b); }
    return b;
  }
  get(k: string): Buf {
    const key = this.prefix + k;
    let b = this.cache.get(key);
    if (!b) {
      const t = this.raw(k), d = t.data;
      b = this.g.upload(d instanceof Float32Array ? d : new Float32Array(d), key);
      t.release();                 // the GPU has its copy (writeBuffer copies synchronously)
      this.cache.set(key, b);
    }
    return b;
  }
  /** upload every tensor (under prefix) in chunks, letting the queue drain between them */
  async preload(only?: string[], skip: string[] = [], maxPending = 16 << 20) {
    let pending = 0;
    for (const [k, v] of this.t) {
      if (!k.startsWith(this.prefix) || this.cache.has(k) || this.cache.has(k + "#h")) continue;
      if (only && !only.some((p) => k.startsWith(p))) continue;
      if (skip.some((p) => k.includes(p))) continue;
      if (this.g.has.f16 && v.dtype === "F16" && v.shape.length >= 2 && !k.endsWith("conv.weight")) { this.lin(k.slice(this.prefix.length)); pending += v.byteLength / 2; }
      else { this.get(k.slice(this.prefix.length)); pending += v.byteLength; }
      if (pending > maxPending) { this.g.dev.queue.submit([]); await this.g.dev.queue.onSubmittedWorkDone(); pending = 0; }
    }
    this.g.dev.queue.submit([]); await this.g.dev.queue.onSubmittedWorkDone();
  }
  pp(p: string) {
    const w = new Weights(this.g, this.t, this.prefix + p + ".");
    w.cache = this.cache;
    return w;
  }
}

const wg2 = (n: number): [number, number] => n <= 65535 ? [n, 1] : [65535, Math.ceil(n / 65535)];

export type LinOpt = { xoff?: number; xstride?: number; yoff?: number; ystride?: number; acc?: boolean; woff?: number; boff?: number;
  /** rows this frame (<= rows; 0 = skip), read at encode time */
  nDyn?: () => number;
  /** fused prologue (fast kernels): norm of each x row (weight nw, bias nb: LayerNorm) or an activation */
  pro?: { kind: LinPro; nw?: Buf; nb?: Buf | null; eps?: number };
  /** output column stride (fast kernels): y[yoff + r ystride + o ostride] */
  ostride?: number };
/** rows per GEMV dispatch */
export const linRows = (g: Gpu) => g.has.fast ? 32 : 16;
/** y[r] = W x[r] (+ b), W (dout, din); more rows than one dispatch takes are split */
export function linear(p: Program, x: Buf, w: Buf, b: Buf | null, y: Buf, rows: number, din: number, dout: number, o: LinOpt = {}) {
  const RM = linRows(p.g);
  if (rows > RM) {
    for (let r0 = 0; r0 < rows; r0 += RM)
      linear(p, x, w, b, y, Math.min(RM, rows - r0), din, dout, {
        ...o, xoff: (o.xoff ?? 0) + r0 * (o.xstride ?? din), yoff: (o.yoff ?? 0) + r0 * (o.ystride ?? dout),
        nDyn: o.nDyn && (() => Math.max(0, Math.min(RM, o.nDyn!() - r0))) });
    return;
  }
  const flags = (b ? 1 : 0) | (o.acc ? 2 : 0);
  const ps = (n: number): Param[] => [n, din, dout, o.xoff ?? 0, o.xstride ?? din, o.woff ?? 0, o.yoff ?? 0, o.ystride ?? dout, flags, o.boff ?? 0, f(o.pro?.eps ?? 0), o.ostride ?? 1];
  const dyn = o.nDyn && (() => ps(o.nDyn!()));
  if (!p.g.has.fast) {
    if (w.half || o.pro || (o.ostride ?? 1) !== 1) throw new Error("linear: half weights / prologue / ostride need the fast kernels");
    p.run("linear", ps(rows).slice(0, 10), [x, w, b ?? p.g.dummy, y], wg2(dout), { dyn: dyn && (() => dyn().slice(0, 10)) });
    return;
  }
  const pro = o.pro?.kind ?? "none";
  const R = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : rows <= 8 ? 8 : rows <= 16 ? 16 : 32;
  const xs = o.xstride ?? din, al = (v: number) => v % 4 === 0;
  const v4 = al(din) && al(o.xoff ?? 0) && al(xs) && al(o.woff ?? 0);
  const sg = p.g.has.subgroups;
  const bufs = [x, w, b ?? p.g.dummy, y];
  if (v4 && R >= 8 && pro !== "rms" && pro !== "ln") {         // many rows: tiled GEMM
    p.run(`gemm_${w.half ? 1 : 0}_${pro}`, ps(rows), bufs, wg2(Math.ceil(dout / 32)), { dyn, tag: `${rows}x${din}x${dout}` });
    return;
  }
  const name = `lin_${R}_${v4 ? 1 : 0}${w.half ? 1 : 0}${sg ? 1 : 0}_${pro}`;
  if (pro === "rms" || pro === "ln") bufs.push(o.pro!.nw!);
  if (pro === "ln") bufs.push(o.pro!.nb!);
  p.run(name, ps(rows), bufs, wg2(Math.ceil(dout / 4)), { dyn, tag: `${rows}x${din}x${dout}` });
}

/** attention over a ring cache (attn_cache parameters); the fast kernel when the engine has it */
export function attnCache(p: Program, ps: Param[], bufs: Buf[], wg: [number, number], dyn?: () => Param[]) {
  p.run(p.g.has.fast ? "attn_cache2" : "attn_cache", ps, bufs, wg, dyn ? { dyn } : {});
}

/**
 * One new token of a cached self-attention layer, from its fused qkv row (q | k | v, h heads x hd each):
 * rope on q and k (half-split, table [cos | sin] of hd/2, or none), k and v written into the ring caches
 * (h, size, hd) at pos % size, attention of q over the ring -> att. Fused into one dispatch when the engine
 * fuses (each workgroup is one head: it writes and then reads only its own head's cache), else rope, kv_write,
 * attn_cache as before.
 */
export function selfAttn(p: Program, qkv: Buf, rope: Buf | null, kc: Buf, vc: Buf, att: Buf, h: number, hd: number,
  size: number, pos: () => number, staticPos?: number, scale = 1 / Math.sqrt(hd)) {
  const d = h * hd;
  const dyn = staticPos === undefined;
  if (p.g.has.fuse) {
    const fp = (): Param[] => { const t = pos(); return [1, h, hd, 0, 3 * d, size, t + 1, t, size, 0, d, f(scale), d, 2 * d, rope ? 1 : 0, 1]; };
    p.run("attn_cache2_kv", fp(), [qkv, kc, vc, att, rope ?? p.g.dummy], [h, 1], dyn ? { dyn: fp } : {});
    return;
  }
  if (rope) for (const off of [0, d]) p.run("rope", [1, h, hd, off, 3 * d, 0], [rope, qkv], [Math.ceil(h * hd / 2 / 64)]);
  const kvp = (): Param[] => [1, h, hd, d, 2 * d, 3 * d, size, pos()];
  const ap = (): Param[] => [1, h, hd, 0, 3 * d, size, pos() + 1, pos(), size, 0, d, f(scale)];
  p.run("kv_write", kvp(), [qkv, qkv, kc, vc], [Math.ceil(d / 64)], dyn ? { dyn: kvp } : {});
  attnCache(p, ap(), [qkv, kc, vc, att], [h, 1], dyn ? ap : undefined);
}

/** linear of norm(x) (RMSNorm, or LayerNorm with nb): fused into the GEMV when the engine fuses and the rows
 *  are few (every workgroup computes the norms itself), else norm into scratch `a`, then linear */
export function normLinear(p: Program, x: Buf, nw: Buf, nb: Buf | null, eps: number, a: Buf, w: Buf, b: Buf | null, y: Buf,
  rows: number, din: number, dout: number, o: LinOpt = {}) {
  if (p.g.has.fuse && rows <= 2 && !o.nDyn) return linear(p, x, w, b, y, rows, din, dout, { ...o, pro: { kind: nb ? "ln" : "rms", nw, nb, eps } });
  norm(p, x, nw, nb, a, rows, din, eps, { xoff: o.xoff, xstride: o.xstride });
  linear(p, a, w, b, y, rows, din, dout, { ...o, xoff: 0, xstride: din });
}

/** linear of act(x): swiglu (x rows [gate | up], 2·din wide), gelu, silu; fused when the engine fuses,
 *  else the elementwise op into scratch `m` (rows x din), then linear */
export function actLinear(p: Program, kind: "swiglu" | "gelu" | "silu", x: Buf, m: Buf, w: Buf, b: Buf | null, y: Buf,
  rows: number, din: number, dout: number, o: LinOpt = {}) {
  const xs = kind === "swiglu" ? 2 * din : din;
  if (p.g.has.fuse) return linear(p, x, w, b, y, rows, din, dout, { ...o, xstride: xs, pro: { kind } });
  const op = kind === "swiglu" ? OP.swiglu : kind === "gelu" ? OP.gelu : OP.silu;
  if (o.nDyn) { const nd = o.nDyn; elt(p, op, rows * din, x, null, m, { m: din, dyn: () => [nd() * din, op, 0, 0, 0, din, 0, f(0)] }); }
  else elt(p, op, rows * din, x, null, m, { m: din });
  linear(p, m, w, b, y, rows, din, dout, o);
}

/** RMSNorm (b = null) or LayerNorm over rows */
export function norm(p: Program, x: Buf, w: Buf, b: Buf | null, y: Buf, rows: number, d: number, eps: number,
  o: { xoff?: number; xstride?: number; yoff?: number; ystride?: number } = {}) {
  p.run("norm", [rows, d, o.xoff ?? 0, o.xstride ?? d, o.yoff ?? 0, o.ystride ?? d, f(eps), b ? 1 : 0],
    [x, w, b ?? p.g.dummy, y], [rows]);
}

export const OP = { add: 0, acc: 1, elu: 2, gelu: 3, swiglu: 4, lsres: 5, copy: 6, silu: 7, addrow: 8, transpose: 9, add2rows: 10 };
export function elt(p: Program, op: number, n: number, a: Buf, b: Buf | null, y: Buf,
  o: { aoff?: number; boff?: number; yoff?: number; m?: number; m2?: number; f0?: number; dyn?: () => Param[] } = {}) {
  const groups = Math.ceil(n / 256);
  p.run("elt", [n, op, o.aoff ?? 0, o.boff ?? 0, o.yoff ?? 0, o.m ?? 1, o.m2 ?? 0, f(o.f0 ?? 0)], [a, b ?? p.g.dummy, y],
    groups <= 65535 ? [groups] : [65535, Math.ceil(groups / 65535)], { dyn: o.dyn });
}

/** streaming causal conv1d with history (Mimi StreamableConv1d semantics) */
export class StreamConv {
  hl: number; hist: Buf; tmp: Buf; b: Buf | null;
  first = true;
  constructor(public g: Gpu, public ws: Weights, public cin: number, public cout: number, public k: number,
    public stride = 1, public dil = 1, public replicate = false) {
    this.b = ws.has("bias") ? ws.get("bias") : null;
    this.hl = (k - 1) * dil + 1 - stride;
    this.hist = this.hl > 0 ? g.zeros(cin * this.hl, "hist") : g.dummy;
    this.tmp = this.hl > 0 ? g.zeros(cin * this.hl, "histtmp") : g.dummy;
  }
  reset() {
    if (this.hl > 0) this.g.write(this.hist, new Float32Array(this.cin * this.hl));
    this.first = true;
  }
  /** y (cout, l/stride) = conv([hist | x (cin, l)]) */
  rec(p: Program, x: Buf, l: number, y: Buf) {
    const lout = l / this.stride;
    const ps = (rep: number): Param[] => [this.cin, this.cout, this.k, this.stride, this.dil, this.hl, l, lout, this.b ? 1 : 0, rep];
    const dyn = this.replicate ? () => { const r = this.first ? 1 : 0; this.first = false; return ps(r); } : undefined;
    const fast = p.g.has.fast, tag = `${this.cin}>${this.cout} k${this.k}s${this.stride} l${lout}`;
    if (fast && lout <= 16 && this.cout >= 64) {
      // few output steps: im2col, then the GEMV over the weight rows (cout, cin k), f16 when stored so
      const n = this.cin * this.k, cols = this.g.zeros(lout * n, "im2col");
      p.run("im2col", ps(0), [this.hl > 0 ? this.hist : x, x, cols], [Math.ceil(lout * n / 256)], { dyn, tag });
      linear(p, cols, this.ws.lin("weight"), this.b, y, lout, n, this.cout, { ystride: 1, ostride: lout });
    } else {
    const bufs = [this.hl > 0 ? this.hist : x, x, this.ws.get("weight"), this.b ?? this.g.dummy, y];
    if (lout * this.cout < 8192) p.run("conv_red", ps(0), bufs, [lout, this.cout], { dyn, tag });
    else if (fast && lout >= 32) p.run("convg", ps(0), bufs, [Math.ceil(lout / 32), Math.ceil(this.cout / 32)], { dyn, tag });
    else if (fast) p.run("conv8", ps(0), bufs, [Math.ceil(lout / 64), Math.ceil(this.cout / 8)], { dyn, tag });
    else p.run("conv", ps(0), bufs, [Math.ceil(lout / 64), this.cout], { dyn });
    }
    if (this.hl > 0) {
      p.run("hist_shift", [this.cin, this.hl, l, 0], [this.hist, x, this.tmp], [Math.ceil(this.cin * this.hl / 64)]);
      p.copy(this.tmp, this.hist);
    }
  }
}

/** streaming conv-transpose1d with overlap state (Mimi StreamableConvTranspose1d semantics) */
export class StreamConvTr {
  ol: number; ov: Buf; ovn: Buf; b: Buf | null;
  constructor(public g: Gpu, public ws: Weights, public cin: number, public cout: number, public k: number, public s: number,
    public depthwise = false) {
    this.b = ws.has("bias") ? ws.get("bias") : null;
    this.ol = k - s;
    this.ov = g.zeros(cout * this.ol, "ov");
    this.ovn = g.zeros(cout * this.ol, "ovn");
  }
  reset() { this.g.write(this.ov, new Float32Array(this.cout * this.ol)); }
  rec(p: Program, x: Buf, l: number, y: Buf) {
    const tot = l * this.s + this.ol;
    const ps = [this.cin, this.cout, this.k, this.s, l, this.depthwise ? 1 : 0, this.b ? 1 : 0], tag = `${this.cin}>${this.cout} k${this.k} l${l}`;
    const fast = p.g.has.fast, raw = this.ws.raw("weight");
    if (fast && !this.depthwise && l <= 16 && p.g.has.f16 && raw.dtype === "F16") {
      // few input steps: z[ti, (j, o)] = Σ_c x[c, ti] w[c, o, j] as one GEMV over the taps' weight rows
      // (transposed once on the host, kept f16), then the overlap-add of convtr
      const kc = this.k * this.cout, xt = this.g.zeros(l * this.cin, "convtr.xt"), z = this.g.zeros(l * kc, "convtr.z");
      this.wt ??= this.transposed(raw.bytes);
      elt(p, OP.transpose, this.cin * l, x, null, xt, { m: l });
      linear(p, xt, this.wt, null, z, l, this.cin, kc);
      p.run("convtr_add", ps, [z, this.b ?? this.g.dummy, this.ov, y, this.ovn], [Math.ceil(tot / 64), this.cout], { tag });
    } else {
      const bufs = [x, this.ws.get("weight"), this.b ?? this.g.dummy, this.ov, y, this.ovn];
      if (fast && !this.depthwise && this.k === 2 * this.s && l >= 32)
        p.run("convtrg", ps, bufs, [Math.ceil((l + 1) / 32), Math.ceil(this.cout / 32), this.s], { tag });
      else if (fast) p.run("convtr8", ps, bufs, [Math.ceil(tot / 64), Math.ceil(this.cout / 8)], { tag });
      else p.run("convtr", ps, bufs, [Math.ceil(tot / 64), this.cout]);
    }
    p.copy(this.ovn, this.ov);
  }
  private wt?: Buf;
  /** f16 w (cin, cout, k) -> (k, cout, cin) */
  private transposed(bytes: Uint8Array): Buf {
    const { cin, cout, k } = this, src = new Uint16Array(bytes.slice().buffer), dst = new Uint16Array(cin * cout * k);
    for (let c = 0; c < cin; c++) for (let o = 0; o < cout; o++) for (let j = 0; j < k; j++)
      dst[(j * cout + o) * cin + c] = src[(c * cout + o) * k + j];
    return this.g.uploadHalf(new Uint8Array(dst.buffer), "convtr.wt");
  }
}

/** rope cos|sin table for t positions starting at pos (half-split, hd/2 freqs) */
export function ropeTable(pos: number, t: number, hd: number, theta: number, out?: Float32Array): Float32Array {
  const half = hd / 2;
  const tab = out ?? new Float32Array(2 * t * half);
  for (let i = 0; i < t; i++)
    for (let j = 0; j < half; j++) {
      const invf = Math.fround(1 / Math.pow(theta, (2 * j) / hd));
      const a = Math.fround((pos + i) * invf);
      tab[i * half + j] = Math.cos(a);
      tab[t * half + i * half + j] = Math.sin(a);
    }
  return tab;
}
