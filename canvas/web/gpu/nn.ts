// Layer helpers that record ops into a Program. MIT license.
import { Buf, f, Gpu, Param, Program } from "./runtime.ts";
import { Tensors } from "./st.ts";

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
      if (!k.startsWith(this.prefix) || this.cache.has(k)) continue;
      if (only && !only.some((p) => k.startsWith(p))) continue;
      if (skip.some((p) => k.includes(p))) continue;
      this.get(k.slice(this.prefix.length));
      pending += v.byteLength;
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

export type LinOpt = { xoff?: number; xstride?: number; yoff?: number; ystride?: number; acc?: boolean; woff?: number; boff?: number };
/** y[r] = W x[r] (+ b), rows <= 16, W (dout, din) */
export function linear(p: Program, x: Buf, w: Buf, b: Buf | null, y: Buf, rows: number, din: number, dout: number, o: LinOpt = {}) {
  if (rows > 16) {
    for (let r0 = 0; r0 < rows; r0 += 16)
      linear(p, x, w, b, y, Math.min(16, rows - r0), din, dout, {
        ...o, xoff: (o.xoff ?? 0) + r0 * (o.xstride ?? din), yoff: (o.yoff ?? 0) + r0 * (o.ystride ?? dout) });
    return;
  }
  const flags = (b ? 1 : 0) | (o.acc ? 2 : 0);
  p.run("linear", [rows, din, dout, o.xoff ?? 0, o.xstride ?? din, o.woff ?? 0, o.yoff ?? 0, o.ystride ?? dout, flags, o.boff ?? 0],
    [x, w, b ?? p.g.dummy, y], wg2(dout));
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
    groups <= 65535 ? [groups] : [65535, Math.ceil(groups / 65535)]);
}

/** streaming causal conv1d with history (Mimi StreamableConv1d semantics) */
export class StreamConv {
  hl: number; hist: Buf; tmp: Buf; w: Buf; b: Buf | null;
  first = true;
  constructor(public g: Gpu, ws: Weights, public cin: number, public cout: number, public k: number,
    public stride = 1, public dil = 1, public replicate = false) {
    this.w = ws.get("weight");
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
    const bufs = [this.hl > 0 ? this.hist : x, x, this.w, this.b ?? this.g.dummy, y];
    if (lout * this.cout < 8192) p.run("conv_red", ps(0), bufs, [lout, this.cout], { dyn });
    else p.run("conv", ps(0), bufs, [Math.ceil(lout / 64), this.cout], { dyn });
    if (this.hl > 0) {
      p.run("hist_shift", [this.cin, this.hl, l, 0], [this.hist, x, this.tmp], [Math.ceil(this.cin * this.hl / 64)]);
      p.copy(this.tmp, this.hist);
    }
  }
}

/** streaming conv-transpose1d with overlap state (Mimi StreamableConvTranspose1d semantics) */
export class StreamConvTr {
  ol: number; ov: Buf; ovn: Buf; w: Buf; b: Buf | null;
  constructor(public g: Gpu, ws: Weights, public cin: number, public cout: number, public k: number, public s: number,
    public depthwise = false) {
    this.w = ws.get("weight");
    this.b = ws.has("bias") ? ws.get("bias") : null;
    this.ol = k - s;
    this.ov = g.zeros(cout * this.ol, "ov");
    this.ovn = g.zeros(cout * this.ol, "ovn");
  }
  reset() { this.g.write(this.ov, new Float32Array(this.cout * this.ol)); }
  rec(p: Program, x: Buf, l: number, y: Buf) {
    const tot = l * this.s + this.ol;
    p.run("convtr", [this.cin, this.cout, this.k, this.s, l, this.depthwise ? 1 : 0, this.b ? 1 : 0],
      [x, this.w, this.b ?? this.g.dummy, this.ov, y, this.ovn], [Math.ceil(tot / 64), this.cout]);
    p.copy(this.ovn, this.ov);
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
