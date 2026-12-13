import { Gpu, Readback } from "../runtime.ts";
import { readSafetensors } from "../st.ts";
import { MimiEncoder, FRAME } from "../mimi.ts";
const R = (p: string) => new URL("../../" + p, import.meta.url);
const g = await Gpu.create();
const t = readSafetensors((await Deno.readFile(R("www/assets/mimi.safetensors"))).buffer);
const pcm = new Float32Array((await Deno.readFile(R("gpu_test/ref/mimi_in.f32"))).buffer);
MimiEncoder.debug = true;
const enc = await MimiEncoder.create(g, t);
const rb = new Readback(g, enc.taps.map(([, buf]) => ({ buf })));
const out: Record<string, number[]> = {};
for (let f = 0; f < 2; f++) {
  g.write(enc.pcm, pcm.subarray(f * FRAME, (f + 1) * FRAME));
  const e = g.dev.createCommandEncoder(); enc.prog.encode(e); rb.encode(e); g.dev.queue.submit([e.finish()]);
  const r = await rb.read();
  enc.taps.forEach(([n], i) => out[`f${f}_${n}`] = [...new Float32Array(r[i])]);
}
await Deno.writeTextFile(R(`gpu_test/ref/taps_${Deno.args[0]}.json`), JSON.stringify(out));
