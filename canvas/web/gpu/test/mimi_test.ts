// deno run --unstable-webgpu -A test/mimi_test.ts
import { Gpu } from "../runtime.ts";
import { readSafetensors } from "../st.ts";
import { MimiDecoder, MimiEncoder, FRAME } from "../mimi.ts";
const R = (p: string) => new URL("../../" + p, import.meta.url);
const g = await Gpu.create();
const t = readSafetensors((await Deno.readFile(R("www/assets/mimi.safetensors"))).buffer);
const pcm = new Float32Array((await Deno.readFile(R("gpu_test/ref/mimi_in.f32"))).buffer);
const refCodes: number[][] = JSON.parse(await Deno.readTextFile(R("gpu_test/ref/mimi.codes.json")));
const refPcm = new Float32Array((await Deno.readFile(R("gpu_test/ref/mimi.pcm.f32"))).buffer);
const enc = await MimiEncoder.create(g, t);
let match = 0, tot = 0, firstMis = -1, t0 = performance.now();
const got: Uint32Array[] = [];
for (let i = 0; i < refCodes.length; i++) {
  const c = await enc.step(pcm.subarray(i * FRAME, (i + 1) * FRAME));
  got.push(c);
  for (let k = 0; k < 12; k++) { tot++; if (c[k] === refCodes[i][k]) match++; else if (firstMis < 0) firstMis = i; }
  if (i < 3) console.log(i, [...c].join(","), "|", refCodes[i].join(","));
}
const te = performance.now() - t0;
console.log(`encoder: ${match}/${tot} codes match, first mismatch frame ${firstMis}, semantic ${got.filter((c, i) => c[0] === refCodes[i][0]).length}/${got.length}, ${(te / refCodes.length).toFixed(1)} ms/frame`);
const dec = await MimiDecoder.create(g, t);
let err = 0, en = 0; t0 = performance.now();
for (let i = 0; i < refCodes.length; i++) {
  const y = await dec.step(Uint32Array.from(refCodes[i]));
  for (let j = 0; j < FRAME; j++) { const d = y[j] - refPcm[i * FRAME + j]; err += d * d; en += refPcm[i * FRAME + j] ** 2; }
}
console.log(`decoder: rel err ${Math.sqrt(err / en).toExponential(2)}, ${((performance.now() - t0) / refCodes.length).toFixed(1)} ms/frame`);
