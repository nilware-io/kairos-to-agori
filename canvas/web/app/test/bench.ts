/// <reference lib="webworker" />
// Dev-only speed + parity harness of the WebGPU engine, one stage per Worker as in the app (bench.html
// spawns them). Per frame: wall time, dispatches, and (with prof) GPU time per piece from timestamp
// queries. The model stage runs the reference inputs of canvas/native/tools/make_ref.ts (greedy, seed 1,
// gate 0.4) and checks frames, c0 argmax, thoughts and heard events against that reference; Mimi stages
// check codes / pcm. MIT license.
import { Gpu, parseGpuOpts, Prof, Program, Taps } from "../../gpu/runtime.ts";
import { linear } from "../../gpu/nn.ts";
import { readSafetensors } from "../../gpu/st.ts";
import { MimiDecoder, MimiEncoder } from "../../gpu/mimi.ts";
import { Canvas5Gpu } from "../../gpu/mind.ts";

export type Job = {
  role: "model" | "enc" | "dec" | "micro"; n: number; warm: number; prof: "" | "pass" | "kernel"; opts: string;
  assets: string; ref: string; model: string; pace: number; parity: boolean; sampled: boolean; taps: boolean;
};
const post = (m: Record<string, unknown>) => (self as unknown as Worker).postMessage(m);
const bytes = async (u: string) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); };
const stats = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? { mean: +(s.reduce((x, y) => x + y, 0) / s.length).toFixed(2), p50: +s[s.length >> 1].toFixed(2), p95: +s[Math.floor(s.length * 0.95)].toFixed(2) } : {};
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// all stages load first, then start together (page: "go" once every worker is ready)
let go: () => void;
const started = new Promise<void>((r) => { go = r; });
const ready = async () => { post({ ready: true }); await started; };
self.onmessage = async (e: MessageEvent) => {
  if (e.data === "go") return go();
  const j: Job = e.data;
  try { post({ role: j.role, done: true, ...(await run(j)) }); }
  catch (err) { post({ role: j.role, done: true, error: String((err as Error)?.stack ?? err) }); }
};

async function run(j: Job): Promise<Record<string, unknown>> {
  const g = await Gpu.create({ ...parseGpuOpts(j.opts), timestamps: !!j.prof });
  const info = { adapter: g.adapterInfo, use: g.has };
  const cfg = await (await fetch(`${j.assets}/${j.model}/model.json`)).json();
  const k = cfg.rate ?? 1, FR = 1920, hop = FR / k, phase = (i: number) => (k - ((i + 1) % k)) % k;
  const refCodes = new Uint32Array(await bytes(`${j.ref}/enc_codes.u32`));
  const N = Math.min(j.n, refCodes.length / 12);
  const wall: number[] = [], disp: number[] = [], gpu: Record<string, number[]> = {};
  const prof = j.prof && g.has.timestamps ? new Prof(g, j.prof) : null;
  // one timed frame: wall time (incl. readback), dispatches, GPU pieces
  const timed = async <T>(i: number, f: () => Promise<T>): Promise<T> => {
    if (j.pace && i >= j.warm) await sleep(Math.max(0, j.pace - (performance.now() - last)));
    last = performance.now();
    g.prof = i >= j.warm ? prof : null;
    const d0 = g.dispatches, t0 = performance.now();
    const r = await f();
    if (i >= j.warm) {
      wall.push(performance.now() - t0); disp.push(g.dispatches - d0);
      if (g.prof) for (const [l, ms] of Object.entries(await g.prof.collect())) (gpu[l] ??= []).push(ms);
    }
    return r;
  };
  let last = performance.now();
  const summary = () => ({
    wall: stats(wall), dispatches: stats(disp),
    gpu: Object.fromEntries(Object.entries(gpu).map(([l, a]) => [l, +(a.reduce((x, y) => x + y, 0) / wall.length).toFixed(3)])
      .sort((a, b) => (b[1] as number) - (a[1] as number))),
    gpuTotal: +(Object.values(gpu).reduce((s, a) => s + a.reduce((x, y) => x + y, 0), 0) / Math.max(1, wall.length)).toFixed(3),
  });

  if (j.role === "micro") {                // GEMV shapes in isolation: GPU µs per dispatch
    const out: Record<string, number> = {};
    for (const [rows, din, dout] of [[1, 384, 1536], [1, 384, 26], [8, 384, 26], [16, 384, 26], [32, 384, 26], [32, 384, 1536], [1, 1536, 384], [32, 768, 384]]) {
      const x = g.zeros(rows * din * 2), y = g.zeros(rows * dout);
      const w = g.uploadHalf(new Uint8Array(din * dout * 2).map((_, i) => (i & 1) ? 0x3c : 0), "w");
      const p = new Program(g, `${rows}x${din}x${dout}`);
      for (let i = 0; i < 20; i++) linear(p, x, w, null, y, rows, din, dout);
      for (const nm of [`lin_${rows}_111_none`, `lin_${rows}_101_none`, `lin_${rows}_110_none`]) {
        const p2 = new Program(g, `${nm} ${rows}x${din}x${dout}`);
        for (let i = 0; i < 20; i++) p2.run(nm, [rows, din, dout, 0, din, 0, 0, dout, 0, 0, 0, 0], [x, w, g.dummy, y], [Math.ceil(dout / 4)]);
        const pr = new Prof(g, "pass");
        for (let it = 0; it < 6; it++) {
          g.prof = it ? pr : null;
          const enc = g.dev.createCommandEncoder(); p2.encode(enc); g.submit(enc);
          await g.dev.queue.onSubmittedWorkDone();
          if (it) { const r = await pr.collect(); out[p2.name] = (out[p2.name] ?? 0) + r[p2.name] * 1000 / 20 / 5; }
        }
      }
      const pr = new Prof(g, "pass");
      for (let it = 0; it < 6; it++) {
        g.prof = it ? pr : null;
        const enc = g.dev.createCommandEncoder(); p.encode(enc); g.submit(enc);
        await g.dev.queue.onSubmittedWorkDone();
        if (it) { const r = await pr.collect(); out[p.name] = (out[p.name] ?? 0) + r[p.name] * 1000 / 20 / 5; }
      }
    }
    return { info, micro: out };
  }
  if (j.role === "enc") {
    const t = readSafetensors(await bytes(`${j.assets}/mimi.safetensors`));
    const es = await MimiEncoder.createMany(g, t, k);
    const i16 = new Int16Array(await bytes(`${j.assets}/${j.model}/sample_user.i16`));
    const win = new Float32Array(FR);
    let same = 0;
    await ready();
    for (let i = 0; i < N; i++) {
      win.copyWithin(0, hop); win.set(Float32Array.from(i16.subarray(i * hop, (i + 1) * hop), (x) => x / 32768), FR - hop);
      const c = await timed(i, () => es[phase(i)].step(win.slice()));
      if (c.every((v, q) => v === refCodes[i * 12 + q])) same++;
    }
    return { info, N, ...summary(), parity: { codesSame: same, of: N } };
  }
  if (j.role === "dec") {
    const t = readSafetensors(await bytes(`${j.assets}/mimi.safetensors`));
    const ds = await MimiDecoder.createMany(g, t, k);
    const ref = await (await fetch(`${j.ref}/model.json`)).json();
    const rpcm = new Float32Array(await bytes(`${j.ref}/dec_pcm.f32`));
    const ola = new Float32Array(FR);
    let err = 0, n = 1;
    await ready();
    for (let i = 0; i < N; i++) {
      const w = await timed(i, () => ds[phase(n)].step(Uint32Array.from(ref.steps[i + 1].frame)));
      n++;
      ola.copyWithin(0, hop); ola.fill(0, FR - hop);
      for (let q = 0; q < FR; q++) ola[q] += w[q] / k;
      for (let q = 0; q < hop; q++) err = Math.max(err, Math.abs(ola[q] - rpcm[i * hop + q]));
    }
    return { info, N, ...summary(), parity: { pcmMaxErr: err } };
  }

  // ---- model
  const tens = readSafetensors(await bytes(`${j.assets}/${j.model}/model.safetensors`));
  const ref = await (await fetch(`${j.ref}/model.json`)).json();
  const TAPS = ["cv.c0_logits", "cv.h", "mind.think_logits"];
  const taps = j.taps ? new Taps(g) : undefined;
  const mk = async (sampling: { temp: number; top_k: number; temp_ac: number; top_k_ac: number }) => {
    const m = await Canvas5Gpu.create(g, tens, cfg, 1, taps);
    Object.assign(m.sampling, sampling);
    m.gateThreshold = 0.4;
    taps?.set(TAPS, 1);
    return m;
  };
  const m = await mk({ temp: 0, top_k: 250, temp_ac: 0, top_k_ac: 250 });
  const tapRef: Record<string, Float32Array> = {};
  if (taps) for (const n of TAPS) tapRef[n] = new Float32Array(await bytes(`${j.ref}/taps_${n}.f32`));
  const par = { frames: 0, est: 0, heard: 0, thought: 0, c0argmax: 0, c0argmaxN: 0, gateErr: 0, first: -1,
    tapErr: {} as Record<string, number>, thinkArgmax: 0, thinkArgmaxN: 0 };
  await ready();
  for (let s = 0; s <= N; s++) {
    const f = await timed(s, () => m.step(s === 0 ? null : refCodes.slice((s - 1) * 12, s * 12)));
    const r = ref.steps[s];
    const okF = f.every((v, q) => v === r.frame[q]);
    if (okF) par.frames++; else if (par.first < 0) par.first = s;
    if (m.est.every((v, q) => v === r.est[q])) par.est++;
    if (JSON.stringify(m.lastHeard.map((e) => [e.ch, e.tok])) === JSON.stringify(r.heard.map((h: number[]) => [h[0], h[1]]))) par.heard++;
    if ((m.lastThought ?? null) === (r.thought ?? null)) par.thought++;
    par.gateErr = Math.max(par.gateErr, Math.abs(m.lastGate - r.gate));
    if (taps) {
      const d = await taps.collect();
      for (const n of TAPS) {
        const a = new Float32Array(d![n]), w = a.length, b = tapRef[n].subarray(s * w, (s + 1) * w);
        let e2 = 0;
        for (let q = 0; q < w; q++) e2 = Math.max(e2, Math.abs(a[q] - b[q]));
        par.tapErr[n] = Math.max(par.tapErr[n] ?? 0, e2);
        const am = (x: Float32Array, o: number, n: number) => { let bi = 0; for (let q = 1; q < n; q++) if (x[o + q] > x[o + bi]) bi = q; return bi; };
        if (n === "cv.c0_logits") { par.c0argmaxN++; if (am(a, 0, w) === am(b, 0, w)) par.c0argmax++; }
        if (n === "mind.think_logits") {
          const V = m.mc.V;
          for (let row = 0; row < w / V; row++) { par.thinkArgmaxN++; if (am(a, row * V, V) === am(b, row * V, V)) par.thinkArgmax++; }
        }
      }
    }
  }
  const res: Record<string, unknown> = { info, N, ...summary(), parity: { ...par, of: N + 1 } };
  if (j.sampled) {                          // seeded sampling: same seed -> same tokens
    const sref = (await (await fetch(`${j.ref}/sampled.json`)).json()).steps;
    const ms = await mk({ temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 });
    let same = 0, first = -1;
    for (let s = 0; s < sref.length; s++) {
      const f = await ms.step(s === 0 ? null : refCodes.slice((s - 1) * 12, s * 12));
      if (taps) await taps.collect();
      if (f.every((v, q) => v === sref[s].frame[q])) same++; else if (first < 0) first = s;
    }
    res.sampled = { same, of: sref.length, first };
  }
  return res;
}
