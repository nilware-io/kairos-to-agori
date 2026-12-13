// deno run --unstable-webgpu -A test/canvas_test.ts [assets_dir]
import { Gpu } from "../runtime.ts";
import { readSafetensors } from "../st.ts";
import { CanvasGpu } from "../canvas.ts";
const R = (p: string) => new URL("../../" + p, import.meta.url);
const dir = Deno.args[0] ?? "app/public/assets/canvas2/";
const g = await Gpu.create();
g.dev.pushErrorScope("validation");
const cfg = JSON.parse(await Deno.readTextFile(R(dir + "model.json")));
const m = await CanvasGpu.create(g, readSafetensors((await Deno.readFile(R(dir + "model.safetensors"))).buffer), cfg, 1);
const ref = JSON.parse(await Deno.readTextFile(R(`gpu_test/ref/${Deno.args[1] ?? "canvas2"}_ref.json`)));
m.noiseScale = 0; m.gateThreshold = -1; m.sampling = { temp: 0, top_k: 0, temp_ac: 0, top_k_ac: 0 };
let same = 0, gerr = 0, serr = 0, oerr = 0, first = -1; const t0 = performance.now();
for (let i = 0; i < ref.frames.length; i++) {
  const f = await m.step(i === 0 ? null : Uint32Array.from(ref.users[i - 1]));
  if (f.every((v, k) => v === ref.frames[i][k])) same++; else if (first < 0) { first = i; console.log("first diff", i, [...f].join(","), "|", ref.frames[i].join(",")); }
  gerr = Math.max(gerr, Math.abs(m.lastGate - ref.gates[i])); serr = Math.max(serr, Math.abs(m.lastSurprise - ref.surprise[i]));
  if (ref.soon) oerr = Math.max(oerr, Math.abs(m.lastSoon - ref.soon[i]));
  if (i === 0) { const e = await g.dev.popErrorScope(); if (e) console.log("VALIDATION", e.message); }
}
console.log(`frames identical ${same}/${ref.frames.length} | max gate diff ${gerr.toExponential(2)} | max surprise diff ${serr.toExponential(2)} | max soon diff ${oerr.toExponential(2)} | ${((performance.now() - t0) / ref.frames.length).toFixed(1)} ms/frame | smax ${m.smax}`);
m.reset(); m.gateThreshold = 0.4; m.noiseScale = 1; m.sampling = { temp: 0.8, top_k: 250, temp_ac: 0.7, top_k_ac: 250 };
let open = 0; const t1 = performance.now();
for (let i = 0; i < ref.frames.length; i++) { await m.step(i === 0 ? null : Uint32Array.from(ref.users[i - 1])); if (m.lastGate > 0.4) open++; }
console.log(`sampled run: gate open ${open}/${ref.frames.length}, ${((performance.now() - t1) / ref.frames.length).toFixed(1)} ms/frame`);
