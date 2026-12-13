// Dev-only parity check in the browser (real GPU): WebGPU canvas vs the python/Rust reference frames.
// https://localhost:5173/test/parity.html?model=canvas3   (results also go to telemetry)
import { Gpu, Taps } from "../../gpu/runtime.ts";
import { readSafetensors } from "../../gpu/st.ts";
import { CanvasGpu } from "../../gpu/canvas.ts";
import { Canvas5Gpu } from "../../gpu/mind.ts";
/// <reference lib="webworker" />
// runs in a Worker (headless Chrome exposes the GPU adapter to workers, as the app uses it)
self.onmessage = (e: MessageEvent) => run(new URLSearchParams(e.data).get("model") ?? "canvas2");
async function run(model: string) {
const log = (m: Record<string, unknown>) => {
  (self as any).postMessage(m);
  fetch("./../telemetry", { method: "POST", body: JSON.stringify([{ ev: "parity", session: "parity", t: Math.round(performance.now()), model, ...m }]) });
};
try {
  const g = await Gpu.create();
  const cfg = await (await fetch(`../assets/${model}/model.json`)).json();
  const t = readSafetensors(await (await fetch(`../assets/${model}/model.safetensors`)).arrayBuffer());
  const ref = await (await fetch(`./${model}_ref.json`)).json();
  const taps = new Taps(g);
  taps.set(["mind.r"], 1);
  const m5 = cfg.mind ? await Canvas5Gpu.create(g, t, cfg, 1, taps) : null;
  const m = m5 ? m5.cortex : await CanvasGpu.create(g, t, cfg, 1);
  m.noiseScale = 0; m.gateThreshold = -1; m.sampling = { temp: 0, top_k: 0, temp_ac: 0, top_k_ac: 0 };
  if (m5) Object.assign(m5.opts, ref.opts);
  let heardSame = 0, heardN = 0, thoughtSame = 0, canvSame = 0, evSame = 0, mfirst = -1, mfirstMsg = "";
  let same = 0, gerr = 0, serr = 0, oerr = 0, first = -1, firstMsg = "";
  const t0 = performance.now();
  for (let i = 0; i < ref.frames.length; i++) {
    const u = i === 0 ? null : Uint32Array.from(ref.users[i - 1]);
    const f = m5 ? await m5.step(u) : await m.step(u);
    if (m5 && (i < 4 || i % 6 === 0) && i < 60) {
      const d = await taps.collect();
      const r6 = d ? Array.from(new Float32Array(d["mind.r"]).subarray(0, 6), (v) => +v.toFixed(5)) : null;
      log({ dbg: i, rdiff: r6 ? Math.max(...r6.map((v, k) => Math.abs(v - ref.log[i].r6[k]))) : -1, tg: +(m5.lastThoughtGate - ref.log[i].gate_thought).toFixed(5), nev: m5.ev.length + m5.pending.length, ref_nev: ref.log[i].n_events });
    } else if (m5) await taps.collect();
    if (m5) {
      const r = ref.log[i], tk = m5.mc.tokens, K = m5.mc.K;
      const hg = m5.lastHeard.map((e) => `${e.ch}:${tk[e.tok]}`).join(" "), hr = r.heard.map((h: any[]) => `${h[0]}:${h[1]}`).join(" ");
      heardN += r.heard.length; if (hg === hr) heardSame++;
      if ((m5.lastThought ?? null) === (r.thought ?? null)) thoughtSame++;
      const cg = Array.from(m5.est, (v) => tk[v]).join(" "), cr = [...r.other, ...r.self].join(" ");
      if (cg === cr) canvSame++;
      if (m5.ev.length + m5.pending.length === r.n_events) evSame++;
      if (mfirst < 0 && (hg !== hr || cg !== cr || (m5.lastThought ?? null) !== (r.thought ?? null)))
        { mfirst = i; mfirstMsg = `heard [${hg}] vs [${hr}] | thought ${m5.lastThought} vs ${r.thought} (gate ${m5.lastThoughtGate.toFixed(4)} vs ${r.gate_thought.toFixed(4)}) | canv ${cg} vs ${cr}`; }
    }
    if (f.every((v, k) => v === ref.frames[i][k])) same++;
    else if (first < 0) { first = i; firstMsg = `${[...f].join(",")} | ${ref.frames[i].join(",")}`; }
    gerr = Math.max(gerr, Math.abs(m.lastGate - ref.gates[i]));
    serr = Math.max(serr, Math.abs(m.lastSurprise - ref.surprise[i]));
    if (ref.soon) oerr = Math.max(oerr, Math.abs(m.lastSoon - ref.soon[i]));
  }
  if (m5) log({ mind: true, heardSame, heardN, thoughtSame, canvSame, mfirst, mfirstMsg });
  log({ same, n: ref.frames.length, first, firstMsg, gate: gerr, surprise: serr, soon: oerr, msPerFrame: (performance.now() - t0) / ref.frames.length, smax: m.smax });
} catch (e) { log({ error: String(e) }); }
}
