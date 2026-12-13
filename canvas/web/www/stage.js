// One pipeline stage in a Web Worker: "encode" (Mimi), "model" (RQ-Transformer) or "decode" (Mimi).
// Frames flow worklet -> encode -> model -> decode -> worklet over MessagePorts, so the
// three stages run in parallel and the main thread only sees stats.
import init, { MimiEncoder, MimiDecoder, Model } from "./pkg/kairos_wasm.js";

let kind, engine, inPort, outPort;
let times = [], backlog = 0, drops = 0, frames = 0;
const MAX_BACKLOG = 8;   // frames; beyond this we drop input to keep latency bounded

async function fetchBytes(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || 0;
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (performance.now() - last > 250) {
      last = performance.now();
      postMessage({ type: "progress", kind, label, got, total });
    }
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  postMessage({ type: "progress", kind, label, got, total: got });
  return out;
}

function process(data) {
  const t0 = performance.now();
  let out;
  if (kind === "encode") out = engine.encode(data);
  else if (kind === "model") {
    out = data.length ? engine.step(data) : new Uint32Array(0);
    if (data.length) postMessage({ type: "canvas", gate: engine.gate(), surprise: engine.surprise(), slots: engine.slots() });
  }
  else out = data.length ? engine.decode(data) : new Float32Array(1920);
  times.push(performance.now() - t0);
  frames++;
  outPort.postMessage(out, [out.buffer]);
  if (times.length >= 25) {
    const s = [...times].sort((a, b) => a - b);
    postMessage({ type: "stats", kind, mean: s.reduce((a, b) => a + b, 0) / s.length,
                  p95: s[Math.floor(s.length * 0.95)], backlog, drops, frames });
    times = [];
  }
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "init") {
      kind = m.kind;
      inPort = m.inPort;
      outPort = m.outPort;
      await init();
      const cfg = await (await fetch("assets/model.json")).json();
      if (kind === "model") {
        const bytes = await fetchBytes("assets/model.safetensors", "model");
        engine = new Model(bytes, JSON.stringify(cfg), Math.random() * 2 ** 52);
      } else {
        const bytes = await fetchBytes("assets/mimi.safetensors", "mimi");
        engine = kind === "encode" ? new MimiEncoder(bytes, cfg.n_q) : new MimiDecoder(bytes, cfg.n_q);
      }
      // A queue + setTimeout(0) loop instead of handling each message inline lets us see
      // the backlog and drop input when this device is too slow.
      const queue = [];
      inPort.onmessage = (ev) => {
        if (queue.length >= MAX_BACKLOG) { queue.shift(); drops++; }
        queue.push(ev.data);
        backlog = queue.length;
        if (queue.length === 1) setTimeout(pump, 0);
      };
      const pump = () => {
        if (!queue.length) return;
        process(queue.shift());
        backlog = queue.length;
        if (queue.length) setTimeout(pump, 0);
      };
      postMessage({ type: "ready", kind, step: cfg.step });
    } else if (m.type === "reset") {
      engine.reset();
      times = []; drops = 0; frames = 0;
    } else if (m.type === "gate_thr" && kind === "model") {
      engine.set_gate_threshold(m.value);
    } else if (m.type === "sampling" && kind === "model") {
      engine.set_sampling(m.temp, m.top_k, m.temp_ac, m.top_k_ac);
    } else if (m.type === "bench") {
      // offline speed test: n frames of quiet noise through this stage alone
      const n = m.n || 50;
      const fake = kind === "encode" ? () => new Float32Array(1920).map(() => (Math.random() - 0.5) * 0.02)
                                     : () => Uint32Array.from({ length: 12 }, () => Math.floor(Math.random() * 2048));
      for (let i = 0; i < 5; i++) kind === "encode" ? engine.encode(fake()) : kind === "model" ? engine.step(fake()) : engine.decode(fake());
      const t0 = performance.now();
      for (let i = 0; i < n; i++) kind === "encode" ? engine.encode(fake()) : kind === "model" ? engine.step(fake()) : engine.decode(fake());
      engine.reset();
      postMessage({ type: "bench", kind, ms: (performance.now() - t0) / n });
    }
  } catch (err) {
    postMessage({ type: "error", kind, message: String(err && err.message || err) });
  }
};
