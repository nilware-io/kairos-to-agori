// unit tests of the engine options' kernels (GEMV / GEMM with f16 weights and fused prologues, fused
// self-attention, conv / convtr paths, VQ) vs JS references, for each option set. Run on a CPU adapter:
//   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan deno run --unstable-webgpu -A fast_test.ts
// MIT license.
import { Buf, f, Gpu, GpuOpts, Program, Readback } from "../runtime.ts";
import { linear, normLinear, actLinear, selfAttn, StreamConv, StreamConvTr, Weights } from "../nn.ts";
import { Tensor, Tensors } from "../st.ts";

let seed = 1; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32 - 0.5; };
const R = (n: number, s = 1) => Float32Array.from({ length: n }, () => rnd() * s);
let fails = 0;
const cmp = (name: string, a: Float32Array, b: Float32Array) => {
  let m = 0, s = 0; for (let i = 0; i < b.length; i++) { m = Math.max(m, Math.abs(a[i] - b[i])); s = Math.max(s, Math.abs(b[i])); }
  const bad = !(m / Math.max(s, 1e-6) <= 1e-4);
  if (bad) fails++;
  console.log("  " + name.padEnd(40), "max abs err", m.toExponential(2), "scale", s.toFixed(2), bad ? "  <<< FAIL" : "");
};
// f16 helpers: values exactly representable in f16, and their bytes
function toHalf(x: number): number {
  const f32 = new Float32Array([x]), u = new Uint32Array(f32.buffer)[0];
  const s = (u >>> 16) & 0x8000, e = ((u >>> 23) & 0xff) - 127 + 15, m = u & 0x7fffff;
  if (e <= 0) return s;
  return s | (e << 10) | (m >> 13);
}
function fromHalf(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
}
function halfTensor(name: string, shape: number[], scale = 1) {
  const n = shape.reduce((a, b) => a * b, 1), h = new Uint16Array(n), v = new Float32Array(n);
  for (let i = 0; i < n; i++) { h[i] = toHalf(rnd() * scale); v[i] = fromHalf(h[i]); }
  return { t: new Tensor(shape, "F16", new Uint8Array(h.buffer), name), v };
}
const f32Tensor = (name: string, v: Float32Array, shape: number[]) => new Tensor(shape, "F32", new Uint8Array(v.buffer), name);

async function suite(opts: Partial<GpuOpts>) {
  const g = await Gpu.create(opts);
  console.log("options", JSON.stringify(g.has), "adapter", g.adapterInfo.description ?? g.adapterInfo.vendor);
  const run = async (p: Program, outs: Buf[]) => {
    g.dev.pushErrorScope("validation");
    const rb = new Readback(g, outs.map((buf) => ({ buf })));
    const e = g.dev.createCommandEncoder(); p.encode(e); rb.encode(e); g.submit(e);
    const err = await g.dev.popErrorScope(); if (err) { console.log("VALIDATION", err.message); fails++; }
    return (await rb.read()).map((a) => new Float32Array(a));
  };
  // ---- linear: rows, din (v4 / scalar), f16 weights, prologues, acc, bias, dynamic rows, output stride
  for (const [rows, din, dout, pro] of [[1, 384, 300, "none"], [2, 512, 129, "rms"], [1, 384, 65, "ln"], [5, 384, 70, "rms"],
    [12, 256, 100, "swiglu"], [32, 384, 77, "none"], [32, 768, 40, "gelu"], [3, 75, 50, "none"], [1, 25, 9, "silu"], [20, 64, 33, "silu"]] as const) {
    const xw = pro === "swiglu" ? 2 * din : din;
    const x = R(rows * xw, 2), b = R(dout), y0 = R(rows * dout), nw = R(din), nb = R(din);
    const W = new Weights(g, new Map([["w", halfTensor("w", [dout, din]).t]]) as Tensors);
    const wv = Float32Array.from(new Uint16Array(W.raw("w").bytes.slice().buffer), fromHalf);
    const wb = W.lin("w");
    const nDyn = rows > 2 ? () => rows - 1 : undefined, nr = nDyn ? rows - 1 : rows;
    const p = new Program(g), y = g.upload(y0.slice()), scratch = g.zeros(rows * xw);
    const xb = g.upload(x), bb = g.upload(b);
    if (pro === "rms" || pro === "ln") normLinear(p, xb, g.upload(nw), pro === "ln" ? g.upload(nb) : null, 1e-5, scratch, wb, bb, y, rows, din, dout, { acc: true, nDyn });
    else if (pro === "none") linear(p, xb, wb, bb, y, rows, din, dout, { acc: true, nDyn });
    else actLinear(p, pro, xb, scratch, wb, bb, y, rows, din, dout, { acc: true, nDyn });
    const [o] = await run(p, [y]);
    const ref = y0.slice();
    for (let r = 0; r < nr; r++) {
      const xr = new Float64Array(din);
      let mean = 0, v = 0;
      if (pro === "ln") { for (let i = 0; i < din; i++) mean += x[r * xw + i]; mean /= din; }
      for (let i = 0; i < din; i++) v += (x[r * xw + i] - mean) ** 2; v /= din;
      for (let i = 0; i < din; i++) {
        const a = x[r * xw + i];
        xr[i] = pro === "rms" ? a / Math.sqrt(v + 1e-5) * nw[i] : pro === "ln" ? (a - mean) / Math.sqrt(v + 1e-5) * nw[i] + nb[i]
          : pro === "swiglu" ? a / (1 + Math.exp(-a)) * x[r * xw + din + i] : pro === "gelu" ? 0.5 * a * (1 + erf(a / Math.SQRT2))
          : pro === "silu" ? a / (1 + Math.exp(-a)) : a;
      }
      for (let o_ = 0; o_ < dout; o_++) { let s = b[o_]; for (let i = 0; i < din; i++) s += xr[i] * wv[o_ * din + i]; ref[r * dout + o_] += s; }
    }
    cmp(`linear ${rows}x${din}x${dout} ${pro}${wb.half ? " f16" : ""}`, o, ref);
  }
  { // output stride (conv GEMV layout): y[o * lout + t]
    const rows = 3, din = 128, dout = 40, x = R(rows * din), w = R(dout * din);
    if (g.has.fast) {
      const p = new Program(g), y = g.zeros(rows * dout);
      linear(p, g.upload(x), g.upload(w), null, y, rows, din, dout, { ystride: 1, ostride: rows });
      const [o] = await run(p, [y]); const ref = new Float32Array(rows * dout);
      for (let r = 0; r < rows; r++) for (let o_ = 0; o_ < dout; o_++) { let s = 0; for (let i = 0; i < din; i++) s += x[r * din + i] * w[o_ * din + i]; ref[o_ * rows + r] = s; }
      cmp("linear ostride", o, ref);
    }
  }
  // ---- self-attention of a new token (rope, ring write, attention) twice in a row
  for (const [H, hd, size, rope] of [[6, 64, 1024, true], [4, 48, 12, false]] as const) {
    const d = H * hd, kc0 = R(H * size * hd), vc0 = R(H * size * hd), half = hd / 2;
    const tab = new Float32Array(hd); for (let j = 0; j < half; j++) { const a = rnd() * 6; tab[j] = Math.cos(a); tab[half + j] = Math.sin(a); }
    const kc = g.upload(kc0.slice()), vc = g.upload(vc0.slice()), tb = g.upload(tab), att = g.zeros(d);
    const K = kc0.slice(), V = vc0.slice();
    for (const pos of [size + 5, size + 6]) {
      const qkv = R(3 * d), p = new Program(g), qb = g.upload(qkv);
      selfAttn(p, qb, rope ? tb : null, kc, vc, att, H, hd, size, () => pos);
      const [o] = await run(p, [att]);
      const rot = (base: number) => { const out = qkv.slice(base, base + d); if (!rope) return out;
        for (let h = 0; h < H; h++) for (let j = 0; j < half; j++) { const x1 = qkv[base + h * hd + j], x2 = qkv[base + h * hd + half + j];
          out[h * hd + j] = x1 * tab[j] - x2 * tab[half + j]; out[h * hd + half + j] = x1 * tab[half + j] + x2 * tab[j]; } return out; };
      const q = rot(0), k = rot(d), slot = pos % size;
      for (let h = 0; h < H; h++) for (let i = 0; i < hd; i++) { K[(h * size + slot) * hd + i] = k[h * hd + i]; V[(h * size + slot) * hd + i] = qkv[2 * d + h * hd + i]; }
      const ref = new Float32Array(d);
      for (let h = 0; h < H; h++) {
        const sc: number[] = [], sl: number[] = [];
        for (let kp = pos + 1 - size; kp <= pos; kp++) { const s_ = kp % size; let dd = 0; for (let i = 0; i < hd; i++) dd += q[h * hd + i] * K[(h * size + s_) * hd + i]; sc.push(dd / Math.sqrt(hd)); sl.push(s_); }
        const m = Math.max(...sc), e = sc.map((v) => Math.exp(v - m)), z = e.reduce((a, b) => a + b);
        for (let i = 0; i < hd; i++) { let a = 0; e.forEach((ev, j) => a += ev * V[(h * size + sl[j]) * hd + i]); ref[h * hd + i] = a / z; }
      }
      cmp(`selfAttn h${H} hd${hd} ring ${size} pos ${pos}${rope ? " rope" : ""}`, o, ref);
    }
  }
  // ---- streaming conv: GEMV (lout <= 16), tiled GEMM (lout >= 32), conv8 between; random history
  for (const [cin, cout, k, stride, l] of [[512, 1024, 16, 8, 16], [256, 512, 12, 6, 96], [128, 64, 3, 1, 24], [64, 32, 3, 1, 1920], [1024, 512, 3, 1, 2]]) {
    const hl = k - stride, lout = l / stride;
    const wt = halfTensor("c.weight", [cout, cin, k], 0.1), bv = R(cout);
    const W = new Weights(g, new Map<string, Tensor>([["c.weight", wt.t], ["c.bias", f32Tensor("c.bias", bv, [cout])]]));
    const conv = new StreamConv(g, W.pp("c"), cin, cout, k, stride);
    const h = R(cin * hl), x = R(cin * l);
    g.write(conv.hist, h);
    const p = new Program(g), y = g.zeros(cout * lout);
    conv.rec(p, g.upload(x), l, y);
    const [o] = await run(p, [y]); const ref = new Float32Array(cout * lout);
    for (let o_ = 0; o_ < cout; o_++) for (let t = 0; t < lout; t++) { let s = bv[o_]; for (let c = 0; c < cin; c++) for (let j = 0; j < k; j++) { const idx = t * stride + j; s += wt.v[(o_ * cin + c) * k + j] * (idx < hl ? h[c * hl + idx] : x[c * l + idx - hl]); } ref[o_ * lout + t] = s; }
    cmp(`StreamConv ${cin}>${cout} k${k}s${stride} lout ${lout}`, o, ref);
  }
  // ---- streaming convtr: GEMV (l <= 16), tiled (l >= 32), depthwise
  for (const [cin, cout, k, s, l, dw] of [[1024, 512, 16, 8, 2, 0], [512, 256, 12, 6, 16, 0], [128, 64, 8, 4, 480, 0], [512, 512, 4, 2, 1, 1]]) {
    const ol = k - s;
    const wt = halfTensor("t.weight", dw ? [cout, 1, k] : [cin, cout, k], 0.1), bv = R(cout), ov = R(cout * ol);
    const W = new Weights(g, new Map<string, Tensor>([["t.weight", wt.t], ["t.bias", f32Tensor("t.bias", bv, [cout])]]));
    const ct = new StreamConvTr(g, W.pp("t"), cin, cout, k, s, !!dw);
    g.write(ct.ov, ov);
    const x = R(cin * l), p = new Program(g), y = g.zeros(cout * l * s);
    ct.rec(p, g.upload(x), l, y);
    const [o, on] = await run(p, [y, ct.ov]);
    const T = l * s + ol, full = new Float32Array(cout * T);
    for (let o_ = 0; o_ < cout; o_++) for (let t = 0; t < l; t++) for (let j = 0; j < k; j++) {
      if (dw) full[o_ * T + t * s + j] += x[o_ * l + t] * wt.v[o_ * k + j];
      else for (let c = 0; c < cin; c++) full[o_ * T + t * s + j] += x[c * l + t] * wt.v[(c * cout + o_) * k + j]; }
    const ref = new Float32Array(cout * l * s), refov = new Float32Array(cout * ol);
    for (let o_ = 0; o_ < cout; o_++) { for (let t = 0; t < l * s; t++) ref[o_ * l * s + t] = full[o_ * T + t] + (t < ol ? ov[o_ * ol + t] : 0) + bv[o_]; for (let t = 0; t < ol; t++) refov[o_ * ol + t] = full[o_ * T + l * s + t]; }
    cmp(`StreamConvTr ${cin}>${cout} k${k} l${l}${dw ? " dw" : ""}`, o, ref); cmp("  overlap", on, refov);
  }
  // ---- VQ: distances' dots (GEMV) + argmin + residual (vq_pick), vs vq_argmin + vq_sub
  {
    const n = 2048, d = 256, cb = 3, e = R(4 * n * d), c2 = new Float32Array(4 * n), x = R(d);
    for (let i = 0; i < 4 * n; i++) { let s = 0; for (let j = 0; j < d; j++) s += e[i * d + j] ** 2; c2[i] = s / 2; }
    const eb = g.upload(e), cb2 = g.upload(c2), codes = g.upload(new Uint32Array(4)), xb = g.upload(x), dots = g.zeros(n);
    const p = new Program(g);
    if (g.has.fast) { linear(p, xb, eb, null, dots, 1, d, n, { woff: cb * n * d }); p.run("vq_pick", [n, d, 0, cb, 1, 1], [dots, eb, cb2, codes, xb], [1]); }
    else { p.run("vq_argmin", [n, d, 0, cb, 1], [xb, eb, cb2, codes], [1]); p.run("vq_sub", [n, d, 0, cb, 1], [eb, codes, xb], [1]); }
    const [cc, xr] = await run(p, [codes, xb]);
    let best = Infinity, bi = 0;
    for (let k = 0; k < n; k++) { let s = 0; for (let j = 0; j < d; j++) s += x[j] * e[(cb * n + k) * d + j]; const v = c2[cb * n + k] - s; if (v < best) { best = v; bi = k; } }
    const code = new Uint32Array(cc.buffer)[1];
    console.log("  vq code", code, "ref", bi, code === bi ? "" : "  <<< FAIL"); if (code !== bi) fails++;
    cmp("vq residual", xr, x.map((v, j) => v - e[(cb * n + bi) * d + j]));
  }
  g.dev.destroy();
}
function erf(x: number) { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }

for (const o of [{}, { subgroups: false }, { f16: false }, { fuse: false }, { fast: false }] as Partial<GpuOpts>[]) await suite(o);
console.log(fails ? `${fails} FAILED` : "all ok");
Deno.exit(fails ? 1 : 0);
