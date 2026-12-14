// WGSL compute kernels (f32 math; f16 weights widened exactly in registers). Binding 0 is always the uniform
// params struct. The table holds the fixed kernels; GEMV / GEMM variants are generated (kernelSource). MIT license.

const NEG_INF = "-3.0e38";

export const KERNELS: Record<string, string> = {
  // canvas5 mind trunk (kairos Υ6Φ), one event per layer: from the layer's time read-out r = (r_τ, r_δ, r_γ),
  // the rotary table of τ = e + tau·r_τ ([cos 32 | sin 32]: 24 index pairs, then 8 time pairs) and the inputs
  // φ(z_δ + r_δ), φ(z_γ + r_γ) of the δ/γ injections. hv = [base angles (32: index, e·ω_t mod 2π), ω_t (8),
  // z_δ, z_γ, φ frequencies (12)]
  mind_time: /* wgsl */ `
struct P { tau: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hv: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> tab: array<f32>;
@group(0) @binding(4) var<storage, read_write> ph: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 32u) {
    var a = hv[i];
    if (i >= 24u) { a = a + p.tau * r[0] * hv[32u + i - 24u]; }
    tab[i] = cos(a); tab[32u + i] = sin(a);
  }
  if (i < 50u) {
    let w = i / 25u; let k = i % 25u;
    let z = hv[40u + w] + r[1u + w];
    if (k == 0u) { ph[i] = z / 4.0; }
    else if (k <= 12u) { ph[i] = sin(z * hv[42u + k - 1u]); }
    else { ph[i] = cos(z * hv[42u + k - 13u]) - 1.0; }
  }
}`,

  // y[r, o] = sum_i x[r, i] * W[o, i] (+ b[o]) (accumulate into y if flags&2). rows <= 16.
  linear: /* wgsl */ `
struct P { n: u32, din: u32, dout: u32, xoff: u32, xstride: u32, woff: u32, yoff: u32, ystride: u32, flags: u32, boff: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 1024>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let o = wid.x + wid.y * 65535u;
  if (o >= p.dout) { return; }
  var acc: array<f32, 16>;
  for (var r = 0u; r < 16u; r++) { acc[r] = 0.0; }
  let wrow = p.woff + o * p.din;
  for (var i = li; i < p.din; i += 64u) {
    let wv = w[wrow + i];
    for (var r = 0u; r < p.n; r++) { acc[r] += x[p.xoff + r * p.xstride + i] * wv; }
  }
  for (var r = 0u; r < 16u; r++) { red[r * 64u + li] = acc[r]; }
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { for (var r = 0u; r < 16u; r++) { red[r * 64u + li] += red[r * 64u + li + s]; } }
    workgroupBarrier();
  }
  if (li == 0u) {
    for (var r = 0u; r < p.n; r++) {
      var v = red[r * 64u];
      if ((p.flags & 1u) != 0u) { v += b[p.boff + o]; }
      let yi = p.yoff + r * p.ystride + o;
      if ((p.flags & 2u) != 0u) { v += y[yi]; }
      y[yi] = v;
    }
  }
}`,

  // row-wise RMSNorm (kind 0) or LayerNorm (kind 1), one workgroup per row
  norm: /* wgsl */ `
struct P { n: u32, d: u32, xoff: u32, xstride: u32, yoff: u32, ystride: u32, eps: f32, kind: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;
fn reduce(li: u32, v: f32) -> f32 {
  red[li] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wid.x;
  if (r >= p.n) { return; }
  let xo = p.xoff + r * p.xstride;
  var mean = 0.0;
  if (p.kind == 1u) {
    var s = 0.0;
    for (var i = li; i < p.d; i += 256u) { s += x[xo + i]; }
    mean = reduce(li, s) / f32(p.d);
  }
  var s2 = 0.0;
  for (var i = li; i < p.d; i += 256u) { let v = x[xo + i] - mean; s2 += v * v; }
  let inv = 1.0 / sqrt(reduce(li, s2) / f32(p.d) + p.eps);
  let yo = p.yoff + r * p.ystride;
  for (var i = li; i < p.d; i += 256u) {
    var v = (x[xo + i] - mean) * inv * w[i];
    if (p.kind == 1u) { v += b[i]; }
    y[yo + i] = v;
  }
}`,

  // elementwise ops over n elements (see ops below); a, b read-only, y written
  elt: /* wgsl */ `
struct P { n: u32, op: u32, aoff: u32, boff: u32, yoff: u32, m: u32, m2: u32, f0: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
fn erf_(x: f32) -> f32 {
  let z = abs(x);
  let t = 1.0 / (1.0 + 0.5 * z);
  let r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
          t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return select(r - 1.0, 1.0 - r, x >= 0.0);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= p.n) { return; }
  switch p.op {
    case 0u: { y[p.yoff + i] = a[p.aoff + i] + b[p.boff + i]; }                 // add
    case 1u: { y[p.yoff + i] = y[p.yoff + i] + a[p.aoff + i]; }                 // accumulate
    case 2u: { let v = a[p.aoff + i]; y[p.yoff + i] = select(exp(v) - 1.0, v, v > 0.0); }   // elu
    case 3u: { let v = a[p.aoff + i]; y[p.yoff + i] = 0.5 * v * (1.0 + erf_(v * 0.70710678118654752)); } // gelu (erf)
    case 4u: {                                                                     // swiglu, m = ffn
      let r = i / p.m; let c = i % p.m;
      let g = a[p.aoff + r * 2u * p.m + c];
      y[p.yoff + i] = g / (1.0 + exp(-g)) * a[p.aoff + r * 2u * p.m + p.m + c];
    }
    case 5u: { y[p.yoff + i] = y[p.yoff + i] + a[p.aoff + i] * b[p.boff + i % p.m]; }  // layer-scale residual
    case 6u: { y[p.yoff + i] = a[p.aoff + i]; }                                  // copy
    case 7u: { let v = a[p.aoff + i]; y[p.yoff + i] = v / (1.0 + exp(-v)); }     // silu
    case 8u: { y[p.yoff + i] = a[p.aoff + i] + b[p.boff + i % p.m]; }            // broadcast add (row vector b)
    case 9u: { let r = i / p.m; let c = i % p.m; y[p.yoff + c * (p.n / p.m) + r] = a[p.aoff + i]; } // transpose (rows, m)
    case 10u: { y[p.yoff + i] = a[p.aoff + i] + b[p.boff + i % p.m] + b[p.m2 + i % p.m]; } // add two row vectors
    default: {}
  }
}`,

  // in-place half-split RoPE on t tokens x h heads; tab = [cos(t, hd/2) | sin(t, hd/2)]
  rope: /* wgsl */ `
struct P { t: u32, h: u32, hd: u32, off: u32, tstride: u32, taboff: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> tab: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let half = p.hd / 2u;
  let i = gid.x;
  if (i >= p.t * p.h * half) { return; }
  let t = i / (p.h * half); let h = (i / half) % p.h; let j = i % half;
  let base = p.off + t * p.tstride + h * p.hd;
  let c = tab[p.taboff + t * half + j];
  let s = tab[p.taboff + p.t * half + t * half + j];
  let x1 = x[base + j]; let x2 = x[base + half + j];
  x[base + j] = x1 * c - x2 * s;
  x[base + half + j] = x1 * s + x2 * c;
}`,

  // write t tokens of k and v (h heads x hd, token stride tstride) into ring caches (h, R, hd) at (pos0 + t) % R
  kv_write: /* wgsl */ `
struct P { t: u32, h: u32, hd: u32, koff: u32, voff: u32, tstride: u32, r: u32, pos0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> src2: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<f32>;
@group(0) @binding(4) var<storage, read_write> vc: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.t * p.h * p.hd) { return; }
  let t = i / (p.h * p.hd); let h = (i / p.hd) % p.h; let d = i % p.hd;
  let slot = (p.pos0 + t) % p.r;
  let ci = (h * p.r + slot) * p.hd + d;
  kc[ci] = src[p.koff + t * p.tstride + h * p.hd + d];
  vc[ci] = src2[p.voff + t * p.tstride + h * p.hd + d];
}`,

  // attention of t queries (abs positions pos0..) over a ring cache holding the last ntot tokens (R slots);
  // key p valid iff p <= qpos and qpos - p <= ctx. one workgroup per (head, query).
  attn_cache: /* wgsl */ `
struct P { t: u32, h: u32, hd: u32, qoff: u32, qtstride: u32, r: u32, ntot: u32, pos0: u32, ctx: u32, yoff: u32, ytstride: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> sc: array<f32, 1024>;
var<workgroup> ok: array<u32, 1024>;
var<workgroup> red: array<f32, 64>;
var<workgroup> redok: array<u32, 64>;
var<workgroup> qs: array<f32, 128>;
// unsigned arithmetic only (signed % and huge sentinels behave differently across backends)
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wid.x; let t = wid.y;
  let qpos = p.pos0 + t;
  let last = p.ntot - 1u;
  let lastslot = last % p.r;
  let qb = p.qoff + t * p.qtstride + h * p.hd;
  for (var d = li; d < p.hd; d += 64u) { qs[d] = q[qb + d]; }
  workgroupBarrier();
  var mx = 0.0; var any = 0u;
  for (var s = li; s < p.r; s += 64u) {
    let diff = (lastslot + p.r - s) % p.r;      // how many tokens back from the newest
    var valid = 0u; var v = 0.0;
    if (diff <= last) {
      let kp = last - diff;
      if (kp <= qpos && qpos - kp <= p.ctx) {
        valid = 1u;
        let kb = (h * p.r + s) * p.hd;
        var dot = 0.0;
        for (var d = 0u; d < p.hd; d++) { dot += qs[d] * kc[kb + d]; }
        v = dot * p.scale;
        if (any == 0u) { mx = v; } else { mx = max(mx, v); }
        any = 1u;
      }
    }
    sc[s] = v; ok[s] = valid;
  }
  red[li] = mx; redok[li] = any;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) {
      if (redok[li + s] != 0u) {
        if (redok[li] == 0u) { red[li] = red[li + s]; } else { red[li] = max(red[li], red[li + s]); }
        redok[li] = 1u;
      }
    }
    workgroupBarrier();
  }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var s = li; s < p.r; s += 64u) {
    var e = 0.0;
    if (ok[s] != 0u) { e = exp(sc[s] - m); }
    sc[s] = e; sum += e;
  }
  red[li] = sum;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let tot = red[0];
  for (var d = li; d < p.hd; d += 64u) {
    var acc = 0.0;
    for (var s = 0u; s < p.r; s++) { acc += sc[s] * vc[(h * p.r + s) * p.hd + d]; }
    y[p.yoff + t * p.ytstride + h * p.hd + d] = acc / tot;
  }
}`,

  // full attention, nq queries x nk keys (nk <= 64), no mask; one workgroup per (head, query)
  attn_full: /* wgsl */ `
struct P { nq: u32, nk: u32, h: u32, hd: u32, qoff: u32, qtstride: u32, koff: u32, voff: u32, kvtstride: u32, yoff: u32, ytstride: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kv: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> sc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wid.x; let t = wid.y;
  if (t >= p.nq) { return; }
  let qb = p.qoff + t * p.qtstride + h * p.hd;
  if (li < p.nk) {
    var dot = 0.0;
    let kb = p.koff + li * p.kvtstride + h * p.hd;
    for (var d = 0u; d < p.hd; d++) { dot += q[qb + d] * kv[kb + d]; }
    sc[li] = dot * p.scale;
  }
  workgroupBarrier();
  var m = ${NEG_INF};
  for (var s = 0u; s < p.nk; s++) { m = max(m, sc[s]); }
  var tot = 0.0;
  for (var s = 0u; s < p.nk; s++) { tot += exp(sc[s] - m); }
  for (var d = li; d < p.hd; d += 64u) {
    var acc = 0.0;
    for (var s = 0u; s < p.nk; s++) { acc += exp(sc[s] - m) * kv[p.voff + s * p.kvtstride + h * p.hd + d]; }
    y[p.yoff + t * p.ytstride + h * p.hd + d] = acc / tot;
  }
}`,

  // streaming conv1d over [hist (cin, hl) | x (cin, l)] -> y (cout, lout); one thread per output
  conv: /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, stride: u32, dil: u32, hl: u32, l: u32, lout: u32, bias: u32, rep: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; let o = gid.y;
  if (t >= p.lout || o >= p.cout) { return; }
  var acc = 0.0;
  for (var c = 0u; c < p.cin; c++) {
    let wb = (o * p.cin + c) * p.k;
    for (var j = 0u; j < p.k; j++) {
      let idx = t * p.stride + j * p.dil;
      var v: f32;
      if (idx < p.hl) { v = select(hist[c * p.hl + idx], x[c * p.l], p.rep != 0u); } else { v = x[c * p.l + idx - p.hl]; }
      acc += w[wb + j] * v;
    }
  }
  if (p.bias != 0u) { acc += b[o]; }
  y[o * p.lout + t] = acc;
}`,

  // same, one workgroup per output with a reduction over cin*k (for few long outputs)
  conv_red: /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, stride: u32, dil: u32, hl: u32, l: u32, lout: u32, bias: u32, rep: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x; let o = wid.y;
  var acc = 0.0;
  let n = p.cin * p.k;
  for (var e = li; e < n; e += 64u) {
    let c = e / p.k; let j = e % p.k;
    let idx = t * p.stride + j * p.dil;
    var v: f32;
    if (idx < p.hl) { v = select(hist[c * p.hl + idx], x[c * p.l], p.rep != 0u); } else { v = x[c * p.l + idx - p.hl]; }
    acc += w[o * n + e] * v;
  }
  red[li] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) {
    var v = red[0];
    if (p.bias != 0u) { v += b[o]; }
    y[o * p.lout + t] = v;
  }
}`,

  // new conv history = last hl samples of [hist | x]  (written to tmp, copied back by the host program)
  hist_shift: /* wgsl */ `
struct P { cin: u32, hl: u32, l: u32, replicate_init: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> tmp: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.cin * p.hl) { return; }
  let c = i / p.hl; let j = i % p.hl;
  if (p.replicate_init != 0u) { tmp[i] = x[c * p.l]; return; }   // first frame of a replicate-padded conv
  let idx = p.l + j;
  if (idx < p.hl) { tmp[i] = hist[c * p.hl + idx]; } else { tmp[i] = x[c * p.l + idx - p.hl]; }
}`,

  // streaming conv-transpose1d: y (cout, l*s) and new overlap (cout, k-s); w (cin, cout, k) or depthwise (cout, 1, k)
  convtr: /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, s: u32, l: u32, dw: u32, bias: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> ov: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ovn: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; let o = gid.y;
  let ol = p.k - p.s;
  let lo = p.l * p.s;
  if (t >= lo + ol || o >= p.cout) { return; }
  var acc = 0.0;
  for (var j = t % p.s; j < p.k; j += p.s) {
    if (j > t) { break; }
    let ti = (t - j) / p.s;
    if (ti >= p.l) { continue; }
    if (p.dw != 0u) {
      acc += x[o * p.l + ti] * w[o * p.k + j];
    } else {
      for (var c = 0u; c < p.cin; c++) { acc += x[c * p.l + ti] * w[(c * p.cout + o) * p.k + j]; }
    }
  }
  if (t < lo) {
    if (t < ol) { acc += ov[o * ol + t]; }
    if (p.bias != 0u) { acc += b[o]; }
    y[o * lo + t] = acc;
  } else {
    ovn[o * ol + (t - lo)] = acc;
  }
}`,

  // argmin_k (c2[k] - <x, e_k>) over one codebook of n codes (dim d) at codebook index cb -> codes[cidx]
  vq_argmin: /* wgsl */ `
struct P { n: u32, d: u32, xoff: u32, cb: u32, cidx: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> e: array<f32>;
@group(0) @binding(3) var<storage, read> c2: array<f32>;
@group(0) @binding(4) var<storage, read_write> codes: array<u32>;
var<workgroup> xs: array<f32, 256>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  for (var i = li; i < p.d; i += 256u) { xs[i] = x[p.xoff + i]; }
  workgroupBarrier();
  var best = 3.0e38; var bi = 0u;
  for (var k = li; k < p.n; k += 256u) {
    let eb = (p.cb * p.n + k) * p.d;
    var dot = 0.0;
    for (var i = 0u; i < p.d; i++) { dot += xs[i] * e[eb + i]; }
    let v = c2[p.cb * p.n + k] - dot;
    if (v < best) { best = v; bi = k; }
  }
  rv[li] = best; ri[li] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) {
      let v2 = rv[li + s]; let i2 = ri[li + s];
      if (v2 < rv[li] || (v2 == rv[li] && i2 < ri[li])) { rv[li] = v2; ri[li] = i2; }
    }
    workgroupBarrier();
  }
  if (li == 0u) { codes[p.cidx] = ri[0]; }
}`,

  // x -= e[cb, codes[cidx]]  (residual update)
  vq_sub: /* wgsl */ `
struct P { n: u32, d: u32, xoff: u32, cb: u32, cidx: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> e: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<u32>;
@group(0) @binding(3) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let code = codes[p.cidx];
  for (var i = li; i < p.d; i += 256u) { x[p.xoff + i] -= e[(p.cb * p.n + code) * p.d + i]; }
}`,

  // y[i] = sum_{k=k0}^{k0+nk-1} e[k, codes[coff + k]][i]
  vq_gather: /* wgsl */ `
struct P { n: u32, d: u32, k0: u32, nk: u32, coff: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> e: array<f32>;
@group(0) @binding(2) var<storage, read> codes: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  for (var i = li; i < p.d; i += 256u) {
    var acc = 0.0;
    for (var k = p.k0; k < p.k0 + p.nk; k++) { acc += e[(k * p.n + min(codes[p.coff + k], p.n - 1u)) * p.d + i]; }
    y[i] = acc;
  }
}`,

  // canvas carry: z[j, k] = alpha_j * x0[parent_j, k] + noise[j, k] (noise pre-scaled by sigma * noise_scale)
  canvas_z: /* wgsl */ `
struct P { s: u32, w: u32, carry: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x0: array<f32>;
@group(0) @binding(2) var<storage, read> mt: array<f32>;   // per slot: parent (-1 = none), alpha
@group(0) @binding(3) var<storage, read> noise: array<f32>;
@group(0) @binding(4) var<storage, read_write> z: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.s * p.w) { return; }
  let j = i / p.w; let k = i % p.w;
  let par = mt[2u * j];
  var c = 0.0;
  if (p.carry != 0u && par >= 0.0) { c = x0[u32(par) * p.w + k]; }
  z[i] = mt[2u * j + 1u] * c + noise[i];
}`,

  // surprise = mean((x0[0, :L] - layernorm_noaffine(tu))^2), single workgroup
  surprise: /* wgsl */ `
struct P { l: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> tu: array<f32>;
@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 256>;
fn reduce(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var s = 0.0;
  for (var i = li; i < p.l; i += 256u) { s += tu[i]; }
  let m = reduce(li, s) / f32(p.l);
  var v = 0.0;
  for (var i = li; i < p.l; i += 256u) { let d = tu[i] - m; v += d * d; }
  let inv = 1.0 / sqrt(reduce(li, v) / f32(p.l) + 1e-5);
  var e = 0.0;
  for (var i = li; i < p.l; i += 256u) { let d = x0[i] - (tu[i] - m) * inv; e += d * d; }
  let r = reduce(li, e) / f32(p.l);
  if (li == 0u) { out[0] = r; }
}`,

  // top-k / temperature sampling (or argmax if temp <= 0) of n logits -> codes[cidx]; uniform from us[uidx]
  sample: /* wgsl */ `
struct P { n: u32, topk: u32, cidx: u32, uidx: u32, temp: f32, loff: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> lg: array<f32>;
@group(0) @binding(2) var<storage, read> us: array<f32>;
@group(0) @binding(3) var<storage, read_write> codes: array<u32>;
var<workgroup> rf: array<f32, 256>;
var<workgroup> ru: array<u32, 256>;
var<workgroup> pre: array<f32, 257>;
fn key(x: f32) -> u32 { let b = bitcast<u32>(x); return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u); }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let per = (p.n + 255u) / 256u;
  let i0 = li * per; let i1 = min(i0 + per, p.n);
  // max (first index on ties)
  var bm = -3.0e38; var bi = 0xffffffffu;
  for (var i = i0; i < i1; i++) { let v = lg[p.loff + i]; if (v > bm || bi == 0xffffffffu) { bm = v; bi = i; } }
  rf[li] = bm; ru[li] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) {
      let v2 = rf[li + s]; let i2 = ru[li + s];
      if (i2 != 0xffffffffu && (ru[li] == 0xffffffffu || v2 > rf[li] || (v2 == rf[li] && i2 < ru[li]))) { rf[li] = v2; ru[li] = i2; }
    }
    workgroupBarrier();
  }
  let mx = rf[0]; let amax = ru[0];
  workgroupBarrier();
  if (p.temp <= 0.0) { if (li == 0u) { codes[p.cidx] = amax; } return; }
  // threshold key T = k-th largest (binary search on order-preserving keys)
  var k = p.topk; if (k == 0u || k > p.n) { k = p.n; }
  var lo = 0u; var hi = 0xffffffffu;    // invariant: count(key >= lo) >= k
  for (var it = 0u; it < 32u; it++) {
    let mid = lo + (hi - lo + 1u) / 2u;
    var c = 0u;
    for (var i = i0; i < i1; i++) { if (key(lg[p.loff + i]) >= mid) { c++; } }
    ru[li] = c;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { ru[li] += ru[li + s]; } workgroupBarrier(); }
    let tot = workgroupUniformLoad(&ru[0]);
    if (tot >= k) { lo = mid; } else { hi = mid - 1u; }
    if (lo == hi) { break; }
  }
  // probabilities in index order, inclusive prefix over threads
  var ls = 0.0;
  for (var i = i0; i < i1; i++) { let v = lg[p.loff + i]; if (key(v) >= lo) { ls += exp((v - mx) / p.temp); } }
  pre[li + 1u] = ls;
  workgroupBarrier();
  if (li == 0u) { pre[0] = 0.0; for (var t = 1u; t <= 256u; t++) { pre[t] += pre[t - 1u]; } }
  workgroupBarrier();
  let tgt = us[p.uidx] * pre[256];
  if (tgt > pre[li] && tgt <= pre[li + 1u]) {
    var acc = pre[li]; var last = 0xffffffffu;
    for (var i = i0; i < i1; i++) {
      let v = lg[p.loff + i];
      if (key(v) >= lo) { acc += exp((v - mx) / p.temp); last = i; if (acc >= tgt) { codes[p.cidx] = i; return; } }
    }
    codes[p.cidx] = last;
  }
  if (li == 0u && tgt <= 0.0) { codes[p.cidx] = amax; }
}`,

  // gate decision -> output frame (sampled or silence); stats[0] = gate logit
  finalize: /* wgsl */ `
struct P { nq: u32, thr: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> gl: array<f32>;
@group(0) @binding(2) var<storage, read> dc: array<u32>;
@group(0) @binding(3) var<storage, read> sil: array<u32>;
@group(0) @binding(4) var<storage, read_write> outc: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(local_invocation_index) li: u32) {
  if (li >= p.nq) { return; }
  let g = 1.0 / (1.0 + exp(-gl[0]));
  outc[li] = select(sil[li], dc[li + 1u], g > p.thr);
}`,
};

// ------------------------------------------------------------------ generated kernels (engine options)

/** what the GEMV applies to x while reading it (fused prologue) */
export type LinPro = "none" | "rms" | "ln" | "swiglu" | "gelu" | "silu";

/**
 * y[r, o] = Σ_i pro(x)[r, i] · W[o, i] (+ b[o]) (+= y if flags&2), r < n <= R (R rows of accumulators).
 * 128 threads per workgroup, 4 outputs per workgroup; W rows read with vec4 loads (v4: din, offsets and
 * strides multiples of 4), stored f32 or as f16 pairs in u32 (half; widened exactly with unpack2x16float,
 * so the arithmetic stays f32). sg: one subgroup per output row and subgroupAdd (any subgroup size; the
 * subgroups of a workgroup are taken as consecutive ranges of local_invocation_index); otherwise 32 lanes
 * per output and a workgroup-memory tree. pro rms / ln: the row's norm (weight nw, bias nb) computed by
 * every workgroup itself; swiglu: x rows hold [gate (din) | up (din)], xstride counts both.
 */
const U = (n: number, f: (i: number) => string, sep = "\n") => Array.from({ length: n }, (_, i) => f(i)).join(sep);
export function linSrc(R: number, v4: boolean, half: boolean, sg: boolean, pro: LinPro): string {
  const T = v4 ? "vec4<f32>" : "f32", norm = pro === "rms" || pro === "ln";
  const W = half ? (v4 ? "vec2<u32>" : "u32") : T;
  const wload = half
    ? (v4 ? "let h = w[p.woff / 4u + o * (p.din / 4u) + i]; return vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y));"
          : "let e = p.woff + o * p.din + i; return unpack2x16float(w[e >> 1u])[e & 1u];")
    : (v4 ? "return w[p.woff / 4u + o * (p.din / 4u) + i];" : "return w[p.woff + o * p.din + i];");
  const xb = v4 ? "(p.xoff + r * p.xstride) / 4u" : "p.xoff + r * p.xstride";
  const half_ = v4 ? "p.din / 4u" : "p.din";
  const xf: Record<LinPro, string> = {
    none: `return x[${xb} + i];`,
    rms: `return x[${xb} + i] * stat[r].y * nw[i];`,
    ln: `return (x[${xb} + i] - stat[r].x) * stat[r].y * nw[i] + nb[i];`,
    swiglu: `let g = x[${xb} + i]; return g / (1.0 + exp(-g)) * x[${xb} + ${half_} + i];`,
    gelu: `let v = x[${xb} + i]; return 0.5 * v * (1.0 + erf_(v * 0.70710678118654752));`,
    silu: `let v = x[${xb} + i]; return v / (1.0 + exp(-v));`,
  };
  const dot_ = v4 ? "dot(X(r, i), wv)" : "X(r, i) * wv";
  const hsum = v4 ? "(v.x + v.y + v.z + v.w)" : "v";
  return /* wgsl */ `
${sg ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);" : ""}
struct P { n: u32, din: u32, dout: u32, xoff: u32, xstride: u32, woff: u32, yoff: u32, ystride: u32, flags: u32, boff: u32, eps: f32, ostride: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read> w: array<${W}>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
${norm ? `@group(0) @binding(5) var<storage, read> nw: array<${T}>;` : ""}
${pro === "ln" ? `@group(0) @binding(6) var<storage, read> nb: array<${T}>;` : ""}
var<workgroup> red: array<f32, 128>;
${norm ? `var<workgroup> stat: array<vec2<f32>, ${R}>;` : ""}
fn erf_(x: ${T}) -> ${T} {
  let z = abs(x);
  let t = 1.0 / (1.0 + 0.5 * z);
  let r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
          t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return select(r - 1.0, 1.0 - r, x >= ${T}(0.0));
}
fn W(o: u32, i: u32) -> ${T} { ${wload} }
${!sg ? `fn A(r: u32, ${U(R, (q) => `a${q}: f32`, ", ")}) -> f32 { switch r { ${U(R, (q) => `case ${q}u: { return a${q}; }`, " ")} default: { return 0.0; } } }` : ""}
fn X(r: u32, i: u32) -> ${T} { ${xf[pro]} }
// sum over the workgroup (all 128 threads, uniform control flow)
fn wsum(li: u32, sgl: u32, sgs: u32, v: f32) -> f32 {
${sg ? `  let s = subgroupAdd(v);
  if (sgl == 0u) { red[li / sgs] = s; }
  workgroupBarrier();
  var t = 0.0;
  for (var k = 0u; k < 128u / sgs; k++) { t += red[k]; }
  workgroupBarrier();
  return t;` : `  red[li] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let t = red[0];
  workgroupBarrier();
  return t;`}
}
fn put(r: u32, o: u32, s: f32) {
  var v = s;
  if ((p.flags & 1u) != 0u) { v += b[p.boff + o]; }
  let yi = p.yoff + r * p.ystride + o * p.ostride;
  if ((p.flags & 2u) != 0u) { v += y[yi]; }
  y[yi] = v;
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32${sg ? ", @builtin(subgroup_invocation_id) sgl: u32, @builtin(subgroup_size) sgs: u32" : ""}) {
  if (p.n == 0u) { return; }
  let n4 = ${v4 ? "p.din / 4u" : "p.din"};
${norm ? `  for (var r = 0u; r < ${R}u; r++) {
    if (r < p.n) {
      var mean = 0.0;
      if (${pro === "ln" ? "true" : "false"}) {
        var s = 0.0;
        for (var i = li; i < n4; i += 128u) { let v = x[${xb} + i]; s += ${hsum}; }
        mean = wsum(li, ${sg ? "sgl, sgs" : "0u, 0u"}, s) / f32(p.din);
      }
      var s2 = 0.0;
      for (var i = li; i < n4; i += 128u) { let v = x[${xb} + i] - ${T}(mean); let q = v * v; s2 += ${hsum.replace(/v/g, "q")}; }
      let inv = 1.0 / sqrt(wsum(li, ${sg ? "sgl, sgs" : "0u, 0u"}, s2) / f32(p.din) + p.eps);
      if (li == 0u) { stat[r] = vec2<f32>(mean, inv); }
    }
  }
  workgroupBarrier();` : ""}
  let base = (wid.x + wid.y * 65535u) * 4u;
${sg ? `  let nsg = max(128u / sgs, 1u);
  for (var k = li / sgs; k < 4u; k += nsg) {
    let o = base + k;
    if (o < p.dout) {
${U(R, (r) => `      var a${r} = 0.0;`)}
      for (var i = sgl; i < n4; i += sgs) {
        let wv = W(o, i);
${U(R, (r) => `        if (${r}u < p.n) { a${r} += ${dot_.replace("r, i", r + "u, i")}; }`)}
      }
${U(R, (r) => `      if (${r}u < p.n) { let s = subgroupAdd(a${r}); if (sgl == 0u) { put(${r}u, o, s); } }`)}
    }
  }` : `  let lane = li % 32u; let o = base + li / 32u; let ok = o < p.dout;
${U(R, (r) => `  var a${r} = 0.0;`)}
  if (ok) {
    for (var i = lane; i < n4; i += 32u) {
      let wv = W(o, i);
${U(R, (r) => `      if (${r}u < p.n) { a${r} += ${dot_.replace("r, i", r + "u, i")}; }`)}
    }
  }
  for (var r = 0u; r < ${R}u; r++) {
    if (r < p.n) {
      red[li] = A(r${R > 1 ? ", " + U(R, (q) => "a" + q, ", ") : ", a0"});
      workgroupBarrier();
      for (var s = 16u; s > 0u; s >>= 1u) { if (lane < s) { red[li] += red[li + s]; } workgroupBarrier(); }
      if (lane == 0u && ok) { put(r, o, red[li]); }
      workgroupBarrier();
    }
  }`}
}`;
}

/**
 * y[r, o] (as linSrc) for many rows (n <= 32, v4 layout): a tiled GEMM, 32 rows x 32 outputs per workgroup
 * of 64 threads (4 x 4 each), K in chunks of 32 staged in workgroup memory. pro: none or an activation.
 */
export function gemmSrc(half: boolean, pro: LinPro): string {
  const xb = "(p.xoff + r * p.xstride) / 4u";
  const xf: Record<string, string> = {
    none: `return x[${xb} + i];`,
    swiglu: `let g = x[${xb} + i]; return g / (1.0 + exp(-g)) * x[${xb} + p.din / 4u + i];`,
    gelu: `let v = x[${xb} + i]; return 0.5 * v * (1.0 + erf_(v * 0.70710678118654752));`,
    silu: `let v = x[${xb} + i]; return v / (1.0 + exp(-v));`,
  };
  if (!xf[pro]) throw new Error(`gemm: prologue ${pro}`);
  return /* wgsl */ `
struct P { n: u32, din: u32, dout: u32, xoff: u32, xstride: u32, woff: u32, yoff: u32, ystride: u32, flags: u32, boff: u32, eps: f32, ostride: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<${half ? "vec2<u32>" : "vec4<f32>"}>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> xs: array<vec4<f32>, 256>;     // [row 32][k4 8]
var<workgroup> ws: array<vec4<f32>, 256>;     // [out 32][k4 8]
fn erf_(x: vec4<f32>) -> vec4<f32> {
  let z = abs(x);
  let t = 1.0 / (1.0 + 0.5 * z);
  let r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
          t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return select(r - 1.0, 1.0 - r, x >= vec4<f32>(0.0));
}
fn W(o: u32, i: u32) -> vec4<f32> {
  ${half ? "let h = w[p.woff / 4u + o * (p.din / 4u) + i]; return vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y));"
         : "return w[p.woff / 4u + o * (p.din / 4u) + i];"}
}
fn X(r: u32, i: u32) -> vec4<f32> { ${xf[pro]} }
fn put(r: u32, o: u32, s: f32) {
  var v = s;
  if ((p.flags & 1u) != 0u) { v += b[p.boff + o]; }
  let yi = p.yoff + r * p.ystride + o * p.ostride;
  if ((p.flags & 2u) != 0u) { v += y[yi]; }
  y[yi] = v;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (p.n == 0u) { return; }
  let ob = (wid.x + wid.y * 65535u) * 32u;
  let n4 = p.din / 4u;
  let r0 = (li / 8u) * 4u; let c0 = (li % 8u) * 4u;
${U(16, (q) => `  var a${q} = 0.0;`)}
  for (var k0 = 0u; k0 < n4; k0 += 8u) {
    for (var e = li; e < 256u; e += 64u) {
      let rr = e / 8u; let kk = k0 + e % 8u;
      xs[e] = select(vec4<f32>(0.0), X(min(rr, p.n - 1u), min(kk, n4 - 1u)), rr < p.n && kk < n4);
      ws[e] = select(vec4<f32>(0.0), W(min(ob + rr, p.dout - 1u), min(kk, n4 - 1u)), ob + rr < p.dout && kk < n4);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 8u; kk++) {
${U(4, (i) => `      let x${i} = xs[(r0 + ${i}u) * 8u + kk];`)}
${U(4, (j) => `      let w${j} = ws[(c0 + ${j}u) * 8u + kk];`)}
${U(16, (q) => `      a${q} += dot(x${q >> 2}, w${q & 3});`)}
    }
    workgroupBarrier();
  }
${U(16, (q) => `  if (r0 + ${q >> 2}u < p.n && ob + c0 + ${q & 3}u < p.dout) { put(r0 + ${q >> 2}u, ob + c0 + ${q & 3}u, a${q}); }`)}
}`;
}

/**
 * attention of t queries over a ring cache (same parameters and semantics as attn_cache): only the keys
 * the ring holds are visited (newest first), 256 threads per (head, query); the value sum is split over
 * slot groups x vec4 lanes. hd <= 128, hd % 4 == 0, ring <= 1024.
 */
export const ATTN2 = /* wgsl */ `
struct P { t: u32, h: u32, hd: u32, qoff: u32, qtstride: u32, r: u32, ntot: u32, pos0: u32, ctx: u32, yoff: u32, ytstride: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> sc: array<f32, 1024>;
var<workgroup> red: array<f32, 256>;
var<workgroup> qs: array<vec4<f32>, 32>;
var<workgroup> part: array<vec4<f32>, 256>;
fn rmax(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier(); return m;
}
fn rsum(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier(); return m;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wid.x; let t = wid.y;
  let qpos = p.pos0 + t;
  let last = p.ntot - 1u;
  let lastslot = last % p.r;
  let nk = min(p.r, p.ntot);              // keys in the ring: j tokens back from the newest, j < nk
  let n4 = p.hd / 4u;
  let qb = p.qoff + t * p.qtstride + h * p.hd;
  if (li < n4) { qs[li] = vec4<f32>(q[qb + 4u * li], q[qb + 4u * li + 1u], q[qb + 4u * li + 2u], q[qb + 4u * li + 3u]); }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = li; j < nk; j += 256u) {
    let kp = last - j;
    var v = -3.0e38;
    if (kp <= qpos && qpos - kp <= p.ctx) {
      let kb = (h * p.r + (lastslot + p.r - j) % p.r) * n4;
      var d4 = vec4<f32>(0.0);
      for (var d = 0u; d < n4; d++) { d4 += qs[d] * kc[kb + d]; }
      v = (d4.x + d4.y + d4.z + d4.w) * p.scale;
      mx = max(mx, v);
    }
    sc[j] = v;
  }
  let m = rmax(li, mx);
  var sum = 0.0;
  for (var j = li; j < nk; j += 256u) {
    let kp = last - j;
    var e = 0.0;
    if (kp <= qpos && qpos - kp <= p.ctx) { e = exp(sc[j] - m); }
    sc[j] = e; sum += e;
  }
  let tot = rsum(li, sum);       // (its barriers also publish sc)
  let ng = 256u / n4; let lane = li % n4; let grp = li / n4;
  var acc = vec4<f32>(0.0);
  if (grp < ng) {
    for (var j = grp; j < nk; j += ng) { acc += sc[j] * vc[(h * p.r + (lastslot + p.r - j) % p.r) * n4 + lane]; }
  }
  part[li] = acc;
  workgroupBarrier();
  if (li < n4) {
    var a = vec4<f32>(0.0);
    for (var g = 0u; g < ng; g++) { a += part[g * n4 + li]; }
    let yb = p.yoff + t * p.ytstride + h * p.hd + 4u * li;
    let o = a / tot;
    y[yb] = o.x; y[yb + 1u] = o.y; y[yb + 2u] = o.z; y[yb + 3u] = o.w;
  }
}`;
KERNELS.attn_cache2 = ATTN2;
// + (t = 1) rope of q, k and the k / v ring write of the new token (see nn.ts selfAttn)
KERNELS.attn_cache2_kv = ATTN2
  .replace("scale: f32 }", "scale: f32, koff: u32, voff: u32, rope: u32, kvw: u32 }")
  .replace("var<storage, read> kc: array<vec4<f32>>;", "var<storage, read_write> kc: array<vec4<f32>>;")
  .replace("var<storage, read> vc: array<vec4<f32>>;", "var<storage, read_write> vc: array<vec4<f32>>;\n@group(0) @binding(5) var<storage, read> tab: array<f32>;")
  .replace("  if (li < n4) { qs[li] = vec4<f32>(q[qb + 4u * li], q[qb + 4u * li + 1u], q[qb + 4u * li + 2u], q[qb + 4u * li + 3u]); }", `  if (li < n4) {
    qs[li] = roped(qb, li);
    let s = (p.pos0 % p.r);
    kc[(h * p.r + s) * n4 + li] = roped(p.koff + h * p.hd, li);
    let vb = p.voff + h * p.hd + 4u * li;
    vc[(h * p.r + s) * n4 + li] = vec4<f32>(q[vb], q[vb + 1u], q[vb + 2u], q[vb + 3u]);
  }
  storageBarrier();`)
  .replace("@compute @workgroup_size(256)", `// 4 dims (from 4 i) of a head's vector at base, rope'd (half-split) if p.rope
fn roped(base: u32, i4: u32) -> vec4<f32> {
  var o: vec4<f32>;
  let half = p.hd / 2u;
  for (var u = 0u; u < 4u; u++) {
    let d = 4u * i4 + u;
    var v = q[base + d];
    if (p.rope != 0u) {
      let j = d % half;
      let x1 = q[base + j]; let x2 = q[base + half + j];
      let c = tab[j]; let s = tab[half + j];
      v = select(x1 * s + x2 * c, x1 * c - x2 * s, d < half);
    }
    o[u] = v;
  }
  return o;
}
@compute @workgroup_size(256)`);

// conv / convtr with 8 output channels per thread (the input sample is loaded once for all 8; the weights
// are uniform over the workgroup). Each output sums in the same order as conv / convtr: identical results.
KERNELS.conv8 = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, stride: u32, dil: u32, hl: u32, l: u32, lout: u32, bias: u32, rep: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; let o0 = gid.y * 8u;
  if (t >= p.lout) { return; }
  var acc: array<f32, 8>;
  for (var q = 0u; q < 8u; q++) { acc[q] = 0.0; }
  for (var c = 0u; c < p.cin; c++) {
    for (var j = 0u; j < p.k; j++) {
      let idx = t * p.stride + j * p.dil;
      var v: f32;
      if (idx < p.hl) { v = select(hist[c * p.hl + idx], x[c * p.l], p.rep != 0u); } else { v = x[c * p.l + idx - p.hl]; }
      for (var q = 0u; q < 8u; q++) { acc[q] += w[(min(o0 + q, p.cout - 1u) * p.cin + c) * p.k + j] * v; }
    }
  }
  for (var q = 0u; q < 8u; q++) {
    let o = o0 + q;
    if (o < p.cout) { var a = acc[q]; if (p.bias != 0u) { a += b[o]; } y[o * p.lout + t] = a; }
  }
}`;

KERNELS.convtr8 = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, s: u32, l: u32, dw: u32, bias: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> ov: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ovn: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; let o0 = gid.y * 8u;
  let ol = p.k - p.s;
  let lo = p.l * p.s;
  if (t >= lo + ol) { return; }
  var acc: array<f32, 8>;
  for (var q = 0u; q < 8u; q++) { acc[q] = 0.0; }
  for (var j = t % p.s; j < p.k; j += p.s) {
    if (j > t) { break; }
    let ti = (t - j) / p.s;
    if (ti >= p.l) { continue; }
    if (p.dw != 0u) {
      for (var q = 0u; q < 8u; q++) { let o = min(o0 + q, p.cout - 1u); acc[q] += x[o * p.l + ti] * w[o * p.k + j]; }
    } else {
      for (var c = 0u; c < p.cin; c++) {
        let xv = x[c * p.l + ti];
        for (var q = 0u; q < 8u; q++) { acc[q] += xv * w[(c * p.cout + min(o0 + q, p.cout - 1u)) * p.k + j]; }
      }
    }
  }
  for (var q = 0u; q < 8u; q++) {
    let o = o0 + q;
    if (o >= p.cout) { continue; }
    var a = acc[q];
    if (t < lo) {
      if (t < ol) { a += ov[o * ol + t]; }
      if (p.bias != 0u) { a += b[o]; }
      y[o * lo + t] = a;
    } else {
      ovn[o * ol + (t - lo)] = a;
    }
  }
}`;

// im2col of a streaming conv for few output steps: cols[t, c k + j] = [hist | x][c, t stride + j dil]
KERNELS.im2col = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, stride: u32, dil: u32, hl: u32, l: u32, lout: u32, bias: u32, rep: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> cols: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = p.cin * p.k;
  let i = gid.x;
  if (i >= n * p.lout) { return; }
  let t = i / n; let e = i % n; let c = e / p.k; let j = e % p.k;
  let idx = t * p.stride + j * p.dil;
  var v: f32;
  if (idx < p.hl) { v = select(hist[c * p.hl + idx], x[c * p.l], p.rep != 0u); } else { v = x[c * p.l + idx - p.hl]; }
  cols[i] = v;
}`;

// convtr's overlap-add from per-tap products z[ti, j cout + o] (see StreamConvTr): same output and
// overlap handling as convtr
KERNELS.convtr_add = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, s: u32, l: u32, dw: u32, bias: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> ov: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read_write> ovn: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x; let o = gid.y;
  let ol = p.k - p.s;
  let lo = p.l * p.s;
  if (t >= lo + ol || o >= p.cout) { return; }
  var acc = 0.0;
  for (var j = t % p.s; j < p.k; j += p.s) {
    if (j > t) { break; }
    let ti = (t - j) / p.s;
    if (ti >= p.l) { continue; }
    acc += z[ti * p.k * p.cout + j * p.cout + o];
  }
  if (t < lo) {
    if (t < ol) { acc += ov[o * ol + t]; }
    if (p.bias != 0u) { acc += b[o]; }
    y[o * lo + t] = acc;
  } else {
    ovn[o * ol + (t - lo)] = acc;
  }
}`;

// conv as a tiled GEMM: y[o, t] = Σ_kk w[o, kk] · in[kk, t], kk = c·k + j (the order conv sums in, so the
// results are conv's). 32 outputs x 32 steps per workgroup of 64 threads (4 x 4 each), K in chunks of 32.
KERNELS.convg = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, stride: u32, dil: u32, hl: u32, l: u32, lout: u32, bias: u32, rep: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> hist: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> xs: array<vec4<f32>, 256>;    // [kk 32][t4 8]
var<workgroup> ws: array<vec4<f32>, 256>;    // [kk 32][o4 8]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let tb = wid.x * 32u; let ob = wid.y * 32u;
  let K = p.cin * p.k;
  let t0 = (li % 8u) * 4u; let o0 = (li / 8u) * 4u;
  var acc: array<vec4<f32>, 4>;          // [o 4] x vec4 over t
  for (var q = 0u; q < 4u; q++) { acc[q] = vec4<f32>(0.0); }
  for (var k0 = 0u; k0 < K; k0 += 32u) {
    for (var e = li; e < 256u; e += 64u) {
      let kk = e / 8u; let g = k0 + kk; let c = g / p.k; let j = g % p.k;
      var xv = vec4<f32>(0.0); var wv = vec4<f32>(0.0);
      if (g < K) {
        for (var u = 0u; u < 4u; u++) {
          let t = tb + (e % 8u) * 4u + u;
          if (t < p.lout) {
            let idx = t * p.stride + j * p.dil;
            var v: f32;
            if (idx < p.hl) { v = select(hist[c * p.hl + idx], x[c * p.l], p.rep != 0u); } else { v = x[c * p.l + idx - p.hl]; }
            xv[u] = v;
          }
          let o = ob + (e % 8u) * 4u + u;
          if (o < p.cout) { wv[u] = w[o * K + g]; }
        }
      }
      xs[e] = xv; ws[e] = wv;
    }
    workgroupBarrier();
    let n = min(32u, K - k0);
    for (var kk = 0u; kk < n; kk++) {
      let xv = xs[kk * 8u + t0 / 4u]; let wv = ws[kk * 8u + o0 / 4u];
      acc[0] += wv.x * xv; acc[1] += wv.y * xv; acc[2] += wv.z * xv; acc[3] += wv.w * xv;
    }
    workgroupBarrier();
  }
  for (var q = 0u; q < 4u; q++) {
    let o = ob + o0 + q;
    if (o >= p.cout) { continue; }
    for (var u = 0u; u < 4u; u++) {
      let t = tb + t0 + u;
      if (t < p.lout) { var a = acc[q][u]; if (p.bias != 0u) { a += b[o]; } y[o * p.lout + t] = a; }
    }
  }
}`;

// conv-transpose (k = 2 s, not depthwise) as a tiled GEMM per output phase ph = t % s (workgroup z):
// y[o, q s + ph] = Σ_m Σ_c x[c, q - m] w[c, o, ph + m s], summed in convtr's order (m, then c)
KERNELS.convtrg = /* wgsl */ `
struct P { cin: u32, cout: u32, k: u32, s: u32, l: u32, dw: u32, bias: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> ov: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ovn: array<f32>;
var<workgroup> xs: array<vec4<f32>, 256>;    // [kk 32][q4 8]
var<workgroup> ws: array<vec4<f32>, 256>;    // [kk 32][o4 8]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let qb = wid.x * 32u; let ob = wid.y * 32u; let ph = wid.z;
  let ol = p.k - p.s; let lo = p.l * p.s;
  let nq = (lo + ol - ph + p.s - 1u) / p.s;      // steps q with q s + ph < lo + ol
  let K = (p.k / p.s) * p.cin;                   // kk = m cin + c
  let q0 = (li % 8u) * 4u; let o0 = (li / 8u) * 4u;
  var acc: array<vec4<f32>, 4>;
  for (var r = 0u; r < 4u; r++) { acc[r] = vec4<f32>(0.0); }
  for (var k0 = 0u; k0 < K; k0 += 32u) {
    for (var e = li; e < 256u; e += 64u) {
      let kk = e / 8u; let g = k0 + kk; let m = g / p.cin; let c = g % p.cin;
      var xv = vec4<f32>(0.0); var wv = vec4<f32>(0.0);
      if (g < K) {
        for (var u = 0u; u < 4u; u++) {
          let q = qb + (e % 8u) * 4u + u;
          if (q >= m && q - m < p.l) { xv[u] = x[c * p.l + q - m]; }
          let o = ob + (e % 8u) * 4u + u;
          if (o < p.cout) { wv[u] = w[(c * p.cout + o) * p.k + ph + m * p.s]; }
        }
      }
      xs[e] = xv; ws[e] = wv;
    }
    workgroupBarrier();
    let n = min(32u, K - k0);
    for (var kk = 0u; kk < n; kk++) {
      let xv = xs[kk * 8u + q0 / 4u]; let wv = ws[kk * 8u + o0 / 4u];
      acc[0] += wv.x * xv; acc[1] += wv.y * xv; acc[2] += wv.z * xv; acc[3] += wv.w * xv;
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < 4u; r++) {
    let o = ob + o0 + r;
    if (o >= p.cout) { continue; }
    for (var u = 0u; u < 4u; u++) {
      let q = qb + q0 + u;
      if (q >= nq) { continue; }
      let t = q * p.s + ph;
      var a = acc[r][u];
      if (t < lo) {
        if (t < ol) { a += ov[o * ol + t]; }
        if (p.bias != 0u) { a += b[o]; }
        y[o * lo + t] = a;
      } else {
        ovn[o * ol + (t - lo)] = a;
      }
    }
  }
}`;

// VQ step after the code distances' dot products (a GEMV): code = argmin_k (c2[cb, k] - dots[k]) (first
// index on ties) -> codes[cidx]; with sub, the residual x -= e[cb, code]. One workgroup.
KERNELS.vq_pick = /* wgsl */ `
struct P { n: u32, d: u32, xoff: u32, cb: u32, cidx: u32, sub: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> dots: array<f32>;
@group(0) @binding(2) var<storage, read> e: array<f32>;
@group(0) @binding(3) var<storage, read> c2: array<f32>;
@group(0) @binding(4) var<storage, read_write> codes: array<u32>;
@group(0) @binding(5) var<storage, read_write> x: array<f32>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var best = 3.0e38; var bi = 0u;
  for (var k = li; k < p.n; k += 256u) {
    let v = c2[p.cb * p.n + k] - dots[k];
    if (v < best) { best = v; bi = k; }
  }
  rv[li] = best; ri[li] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) {
      let v2 = rv[li + s]; let i2 = ri[li + s];
      if (v2 < rv[li] || (v2 == rv[li] && i2 < ri[li])) { rv[li] = v2; ri[li] = i2; }
    }
    workgroupBarrier();
  }
  let code = ri[0];
  if (li == 0u) { codes[p.cidx] = code; }
  if (p.sub != 0u) { for (var i = li; i < p.d; i += 256u) { x[p.xoff + i] -= e[(p.cb * p.n + code) * p.d + i]; } }
}`;

/** source of a kernel by pipeline name: the fixed table, or a generated GEMV "lin_R_<v4><half><sg>_<pro>" */
export function kernelSource(name: string): string | undefined {
  if (KERNELS[name]) return KERNELS[name];
  const gm = /^gemm_([01])_(\w+)$/.exec(name);
  if (gm) return gemmSrc(gm[1] === "1", gm[2] as LinPro);
  const m = /^lin_(\d+)_([01])([01])([01])_(\w+)$/.exec(name);
  if (m) return linSrc(+m[1], m[2] === "1", m[3] === "1", m[4] === "1", m[5] as LinPro);
}
