// Reference outputs of the WebGPU (TS) engine for the native MLX parity checks: the exact stage.worker
// pipeline (polyphase Mimi encode -> model -> polyphase Mimi decode) on a model's sample_user.i16. Each stage
// is recorded on its own inputs, so the native CLI can check every stage on the reference inputs (teacher
// forcing) as well as end to end. Run on a CPU WebGPU adapter (Mesa lavapipe), never on a shared GPU:
//
//   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan \
//     deno run --unstable-webgpu -A canvas/native/tools/make_ref.ts <assets dir> <model> <frames> <out dir>
//
// Out: enc_codes.u32 (N x 12), model.json (per step: frame, gate, surprise, soon, mind), taps_<name>.f32
// (N+1 steps x n), dec_pcm.f32 (N x hop), sampled.json (a short seeded run with sampling on). MIT license.
import { Gpu, Taps } from "../../web/gpu/runtime.ts";
import { readSafetensors } from "../../web/gpu/st.ts";
import { MimiDecoder, MimiEncoder } from "../../web/gpu/mimi.ts";
import { Canvas5Gpu } from "../../web/gpu/mind.ts";

const [dir, model = "r6pre1", nArg = "250", out = "ref"] = Deno.args;
const N = +nArg;
await Deno.mkdir(out, { recursive: true });
const g = await Gpu.create(Deno.env.get("KAIROS_GPU_FAST") === "0" ? { fast: false, subgroups: false, f16: false, fuse: false } : {});
console.log("adapter", JSON.stringify(g.adapterInfo));
if (!/llvmpipe|lavapipe|swiftshader|cpu/i.test(JSON.stringify(g.adapterInfo)) && !Deno.env.get("ALLOW_GPU"))
  throw new Error("not a CPU adapter: refusing to run on a GPU (set ALLOW_GPU=1 to override)");
const cfg = JSON.parse(await Deno.readTextFile(`${dir}/${model}/model.json`));
const k = cfg.rate ?? 1, FR = 1920, hop = FR / k;
const phase = (i: number) => (k - ((i + 1) % k)) % k;
const i16 = new Int16Array((await Deno.readFile(`${dir}/${model}/sample_user.i16`)).buffer);
const pcm = Float32Array.from(i16.subarray(0, N * hop), (x) => x / 32768);
const t0 = performance.now();

// ---- encode (stage.worker makeGpu "encode")
const mimiT = readSafetensors((await Deno.readFile(`${dir}/mimi.safetensors`)).buffer);
const codes = new Uint32Array(N * 12);
{
  const es = await MimiEncoder.createMany(g, mimiT, k);
  const win = new Float32Array(FR);
  for (let i = 0; i < N; i++) {
    win.copyWithin(0, hop); win.set(pcm.subarray(i * hop, (i + 1) * hop), FR - hop);
    codes.set(await es[phase(i)].step(win.slice()), i * 12);
  }
}
await Deno.writeFile(`${out}/enc_codes.u32`, new Uint8Array(codes.buffer));
console.log(`encode ${N} frames ${((performance.now() - t0) / N).toFixed(0)} ms/frame`);

// ---- model (stage.worker makeGpu "model"): greedy, seed 1, noise on, every step recorded (step 0 = null input)
const TAPS = ["cv.h", "cv.gate", "cv.c0_logits", "cv.x0", "mind.r", "mind.extra", "mind.think_logits", "mind.think_gate",
  "perc0.ph", "perc0.gr", "perc0.mu", "perc0.hid", "perc1.ph", "perc1.gr", "perc1.mu", "mind.hev"];
const mt = readSafetensors((await Deno.readFile(`${dir}/${model}/model.safetensors`)).buffer);
const run = async (steps: number, sampling: { temp: number; top_k: number; temp_ac: number; top_k_ac: number }, taps?: Taps) => {
  const m = await Canvas5Gpu.create(g, mt, cfg, 1, taps);
  Object.assign(m.sampling, sampling);
  m.gateThreshold = 0.4;
  taps?.set(TAPS, 1);
  const rec: unknown[] = [];
  const tapData: Record<string, Float32Array[]> = {};
  for (let s = 0; s <= steps; s++) {
    const f = await m.step(s === 0 ? null : codes.slice((s - 1) * 12, s * 12));
    const tk = m.mc.tokens, K = m.mc.K;
    rec.push({ frame: [...f], gate: m.lastGate, surprise: m.lastSurprise, soon: m.lastSoon, S: m.S,
      heard: m.lastHeard.map((e) => [e.ch, e.tok, e.t0, e.t1]), thought: m.lastThought, tgate: m.lastThoughtGate,
      est: [...m.est], nev: m.ev.length, other: Array.from(m.est.subarray(0, K), (v) => tk[v]).join(" "),
      self: Array.from(m.est.subarray(K), (v) => tk[v]).join(" ") });
    if (taps) {
      const d = await taps.collect();
      for (const n of TAPS) {
        const info = taps.list.find((t) => t.name === n)!;
        (tapData[n] ??= []).push(d?.[n] ? new Float32Array(d[n]) : new Float32Array(info.n));   // zeros when not run (perception at step 0)
      }
    }
  }
  return { rec, tapData };
};
const taps = new Taps(g);
const { rec, tapData } = await run(N, { temp: 0, top_k: 250, temp_ac: 0, top_k_ac: 250 }, taps);
await Deno.writeTextFile(`${out}/model.json`, JSON.stringify({ model, rate: k, steps: rec, taps: Object.fromEntries(TAPS.map((n) => [n, tapData[n][0].length])) }));
for (const n of TAPS) {
  const a = tapData[n], w = a[0].length, buf = new Float32Array(a.length * w);
  a.forEach((x, i) => buf.set(x, i * w));
  await Deno.writeFile(`${out}/taps_${n}.f32`, new Uint8Array(buf.buffer));
}
console.log(`model ${N + 1} steps ${((performance.now() - t0) / N).toFixed(0)} ms/frame cumulative`);

// ---- decode (stage.worker makeGpu "decode") of the model's frames 1..N
const frames = new Uint32Array(N * 12);
rec.slice(1).forEach((r, i) => frames.set((r as { frame: number[] }).frame, i * 12));
const dpcm = new Float32Array(N * hop);
{
  const ds = await MimiDecoder.createMany(g, mimiT, k);
  const ola = new Float32Array(FR);
  let n = 1;
  for (let i = 0; i < N; i++) {
    const w = await ds[phase(n)].step(frames.slice(i * 12, (i + 1) * 12));
    n++;
    ola.copyWithin(0, hop); ola.fill(0, FR - hop);
    for (let j = 0; j < FR; j++) ola[j] += w[j] / k;
    dpcm.set(ola.subarray(0, hop), i * hop);
  }
}
await Deno.writeFile(`${out}/dec_pcm.f32`, new Uint8Array(dpcm.buffer));
console.log(`decode done ${((performance.now() - t0) / 1000).toFixed(0)} s total`);

// ---- a short sampled run (seed 1): sampling and noise follow the seeded xorshift stream
const S2 = Math.min(N, 60);
const smp = await run(S2, { temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 });
await Deno.writeTextFile(`${out}/sampled.json`, JSON.stringify({ steps: smp.rec }));
console.log(`all done ${((performance.now() - t0) / 1000).toFixed(0)} s`);
Deno.exit(0);
