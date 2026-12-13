// unit tests: each kernel vs a JS reference on random data
import { Gpu, Program, Readback, Buf } from "../runtime.ts";
import { linear, norm, elt, OP } from "../nn.ts";
const g = await Gpu.create();
let seed = 1; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32 - 0.5; };
const R = (n: number) => Float32Array.from({ length: n }, rnd);
async function run(p: Program, outs: Buf[]) {
  g.dev.pushErrorScope("validation");
  const rb = new Readback(g, outs.map((buf) => ({ buf })));
  const e = g.dev.createCommandEncoder(); p.encode(e); rb.encode(e); g.dev.queue.submit([e.finish()]);
  const err = await g.dev.popErrorScope(); if (err) console.log("VALIDATION", err.message);
  return (await rb.read()).map((a) => new Float32Array(a));
}
const cmp = (name: string, a: Float32Array, b: Float32Array) => {
  let m = 0, s = 0; for (let i = 0; i < b.length; i++) { m = Math.max(m, Math.abs(a[i] - b[i])); s = Math.max(s, Math.abs(b[i])); }
  console.log(name.padEnd(12), "max abs err", m.toExponential(2), "scale", s.toFixed(2), m / s > 1e-4 ? "  <<< FAIL" : "");
};
{ // linear
  const rows = 2, din = 512, dout = 300; const x = R(rows * din), w = R(dout * din), b = R(dout);
  const p = new Program(g), y = g.zeros(rows * dout);
  linear(p, g.upload(x), g.upload(w), g.upload(b), y, rows, din, dout);
  const [o] = await run(p, [y]); const ref = new Float32Array(rows * dout);
  for (let r = 0; r < rows; r++) for (let j = 0; j < dout; j++) { let s = b[j]; for (let i = 0; i < din; i++) s += x[r * din + i] * w[j * din + i]; ref[r * dout + j] = s; }
  cmp("linear", o, ref);
}
{ // layernorm
  const rows = 2, d = 512; const x = R(rows * d), w = R(d), b = R(d);
  const p = new Program(g), y = g.zeros(rows * d); norm(p, g.upload(x), g.upload(w), g.upload(b), y, rows, d, 1e-5);
  const [o] = await run(p, [y]); const ref = new Float32Array(rows * d);
  for (let r = 0; r < rows; r++) { let m = 0; for (let i = 0; i < d; i++) m += x[r * d + i]; m /= d; let v = 0; for (let i = 0; i < d; i++) v += (x[r * d + i] - m) ** 2; v /= d;
    for (let i = 0; i < d; i++) ref[r * d + i] = (x[r * d + i] - m) / Math.sqrt(v + 1e-5) * w[i] + b[i]; }
  cmp("layernorm", o, ref);
}
for (const [nm, op, fn] of [["elu", OP.elu, (v: number) => v > 0 ? v : Math.exp(v) - 1], ["gelu", OP.gelu, (v: number) => 0.5 * v * (1 + erf(v / Math.SQRT2))]] as const) {
  const n = 5000, x = R(n).map((v) => v * 8); const p = new Program(g), y = g.zeros(n); elt(p, op, n, g.upload(x), null, y);
  const [o] = await run(p, [y]); cmp(nm, o, x.map(fn));
}
function erf(x: number) { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }
for (const [cin, cout, k, stride, l] of [[64, 32, 3, 1, 1920], [512, 1024, 16, 8, 16], [1, 64, 7, 1, 1920], [1024, 512, 3, 1, 2]]) {
  const hl = k - stride, lout = l / stride; const h = R(cin * hl), x = R(cin * l), w = R(cout * cin * k), b = R(cout);
  const p = new Program(g), y = g.zeros(cout * lout), hb = g.upload(h), xb = g.upload(x), wb = g.upload(w), bb = g.upload(b);
  const ps = [cin, cout, k, stride, 1, hl, l, lout, 1, 0];
  p.run("conv", ps, [hb, xb, wb, bb, y], [Math.ceil(lout / 64), cout]);
  const y2 = g.zeros(cout * lout); p.run("conv_red", ps, [hb, xb, wb, bb, y2], [lout, cout]);
  const [o, o2] = await run(p, [y, y2]); const ref = new Float32Array(cout * lout);
  for (let o_ = 0; o_ < cout; o_++) for (let t = 0; t < lout; t++) { let s = b[o_]; for (let c = 0; c < cin; c++) for (let j = 0; j < k; j++) { const idx = t * stride + j; s += w[(o_ * cin + c) * k + j] * (idx < hl ? h[c * hl + idx] : x[c * l + idx - hl]); } ref[o_ * lout + t] = s; }
  cmp(`conv ${cin}x${k}`, o, ref); cmp(`conv_red`, o2, ref);
}
for (const [cin, cout, k, s, l, dw] of [[1024, 512, 16, 8, 2, 0], [512, 512, 4, 2, 1, 1], [128, 64, 8, 4, 480, 0]]) {
  const ol = k - s; const x = R(cin * l), w = R(dw ? cout * k : cin * cout * k), b = R(cout), ov = R(cout * ol);
  const p = new Program(g), y = g.zeros(cout * l * s), ovn = g.zeros(cout * ol);
  p.run("convtr", [cin, cout, k, s, l, dw, 1], [g.upload(x), g.upload(w), g.upload(b), g.upload(ov), y, ovn], [Math.ceil((l * s + ol) / 64), cout]);
  const [o, on] = await run(p, [y, ovn]); const full = new Float32Array(cout * (l * s + ol));
  const T = l * s + ol;
  for (let o_ = 0; o_ < cout; o_++) for (let t = 0; t < l; t++) for (let j = 0; j < k; j++) {
    if (dw) full[o_ * T + t * s + j] += x[o_ * l + t] * w[o_ * k + j];
    else for (let c = 0; c < cin; c++) full[o_ * T + t * s + j] += x[c * l + t] * w[(c * cout + o_) * k + j]; }
  const ref = new Float32Array(cout * l * s), refov = new Float32Array(cout * ol);
  for (let o_ = 0; o_ < cout; o_++) { for (let t = 0; t < l * s; t++) ref[o_ * l * s + t] = full[o_ * T + t] + (t < ol ? ov[o_ * ol + t] : 0) + b[o_]; for (let t = 0; t < ol; t++) refov[o_ * ol + t] = full[o_ * T + l * s + t]; }
  cmp(`convtr ${cin}`, o, ref); cmp("convtr ov", on, refov);
}
{ // attention with ring cache
  const H = 8, hd = 64, Rr = 250, t = 2, pos = 300; const q = R(t * 3 * H * hd), kc = R(H * Rr * hd), vc = R(H * Rr * hd);
  const p = new Program(g), y = g.zeros(t * H * hd);
  p.run("attn_cache", [t, H, hd, 0, 3 * H * hd, Rr, pos + t, pos, 250, 0, H * hd, { f: 0.125 }], [g.upload(q), g.upload(kc), g.upload(vc), y], [H, t]);
  const [o] = await run(p, [y]); const ref = new Float32Array(t * H * hd);
  for (let h = 0; h < H; h++) for (let ti = 0; ti < t; ti++) { const qp = pos + ti; const sc: number[] = [], vs: number[] = [];
    for (let kp = pos + t - Rr; kp < pos + t; kp++) { if (kp > qp || qp - kp > 250) continue; const sl = kp % Rr; let d = 0; for (let i = 0; i < hd; i++) d += q[ti * 3 * H * hd + h * hd + i] * kc[(h * Rr + sl) * hd + i]; sc.push(d * 0.125); vs.push(sl); }
    const m = Math.max(...sc); const e = sc.map((v) => Math.exp(v - m)); const z = e.reduce((a, b) => a + b);
    for (let i = 0; i < hd; i++) { let a = 0; e.forEach((ev, j) => a += ev * vc[(h * Rr + vs[j]) * hd + i]); ref[ti * H * hd + h * hd + i] = a / z; } }
  cmp("attn_cache", o, ref);
}
