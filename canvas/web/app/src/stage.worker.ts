/// <reference lib="webworker" />
// One pipeline stage in a Web Worker: "encode" (Mimi), "model" (canvas / poc1) or "decode" (Mimi).
// Frames flow worklet -> encode -> model -> decode -> worklet over MessagePorts; the main thread only
// sees stats. Each stage runs on the chosen backend (WebGPU or WASM). MIT license.
import { Gpu, GpuOpts, parseGpuOpts, Taps } from "../../gpu/runtime.ts";
import { readSafetensors } from "../../gpu/st.ts";
import { MimiDecoder, MimiEncoder } from "../../gpu/mimi.ts";
import { CanvasGpu } from "../../gpu/canvas.ts";
import { Canvas5Gpu, MindOpts } from "../../gpu/mind.ts";
import type { MindInfo } from "./types.ts";
import type { Backend, Kind, ModelId, StageMsg } from "./types.ts";
import { assetUrl, cached, type Manifest } from "./store.ts";
import { CodedError, setBoth, setLang } from "./i18n.ts";

declare const self: DedicatedWorkerGlobalScope;

interface Engine {
  run(x: Float32Array | Uint32Array): Promise<Float32Array | Uint32Array>;
  reset(): Promise<void>;
  gate?(): number; surprise?(): number; slots?(): number; soon?(): number;
  setGate?(v: number): void;
  setSampling?(temp: number, topK: number, tempAc: number, topKAc: number): void;
  setMind?(o: Partial<MindOpts>): void;
  mind?(): MindInfo;
  backend: Backend;
  info: Record<string, unknown>;
  taps?: Taps;          // WebGPU only: optional debug copies of internal buffers (zero cost while off)
}

let kind: Kind, engine: Engine, outPort: MessagePort;
let base = "/";   // page directory (the app may live in a sub-path, e.g. /kairos-canvas2/)
let man: Manifest = null;
// WebGPU engine options (runtime.ts GPU_DEFAULTS; the page's ?gpu=sg=0,f16=0,fuse=0,fast=0 turns them off)
let gpuOpts: Partial<GpuOpts> = {};   // weights: hashed names (the page has already put them in the device store if the user chose so)
let times: number[] = [], backlog = 0, drops = 0, frames = 0;
const MAX_BACKLOG = 8;   // frames; beyond this input is dropped to keep latency bounded
const post = (m: StageMsg) => self.postMessage(m);
// one GPU job at a time: frames, reset and bench never overlap (two steps in flight = double mapAsync)
let lock: Promise<unknown> = Promise.resolve();
/** load diagnostics: each step goes to telemetry at once (a crash on a phone loses only the last step) */
const mark = (step: string, extra: Record<string, unknown> = {}) => post({ type: "mark", kind, step, ...extra } as StageMsg);
function serial<T>(f: () => Promise<T>): Promise<T> { const r = lock.then(f, f); lock = r.catch(() => {}); return r; }
/** an error for the page: the code (+ args) when there is one, the page turns it into text */
function errMsg(k: Kind, err: unknown): StageMsg {
  const message = String((err as Error)?.message ?? err);
  return err instanceof CodedError ? { type: "error", kind: k, message, code: err.code, args: err.args } : { type: "error", kind: k, message };
}
let gpuErrors = 0;
Gpu.onError = (message) => { if (gpuErrors++ < 20) post({ type: "error", kind, message: "WebGPU: " + message }); };

/** weights by their path under assets/: from the device store if there, else the network (not kept) */
async function fetchBytes(rel: string, label: string, tries = 3): Promise<Uint8Array> {
  const url = assetUrl(base, rel, man);
  const hit = await cached(url);
  mark("fetch", { rel, local: !!hit });
  if (hit) return readBody(hit, label, true);
  for (let i = 1; ; i++) {
    try { return await fetchOnce(url, label); }
    catch (e) {
      if (i >= tries || /404|δεν βρέθηκε|not found/.test(String((e as Error).message))) throw e;
      await new Promise((r) => setTimeout(r, 1000 * i));          // network hiccup: retry
    }
  }
}

/** a missing file on static hosts often comes back as an HTML page: name the file instead */
function check(r: Response, url: string) {
  const ct = r.headers.get("content-type") ?? "";
  if (!r.ok) throw new CodedError("not_found", { url, status: r.status });
  if (ct.includes("text/html")) throw new CodedError("not_found_html", { url });
}

async function fetchJson(url: string) {
  const r = await fetch(url);
  check(r, url);
  return r.json();
}

async function fetchOnce(url: string, label: string): Promise<Uint8Array> {
  const r = await fetch(url);
  check(r, url);
  return readBody(r, label);
}

async function readBody(r: Response, label: string, local = false): Promise<Uint8Array> {
  const total = +(r.headers.get("content-length") ?? 0);
  const reader = r.body!.getReader();
  // known size: fill one buffer in place (no second full copy — phones are tight on memory)
  let out = new Uint8Array(total || 1 << 20);
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) { const n = new Uint8Array(Math.max(out.length * 2, got + value.length)); n.set(out.subarray(0, got)); out = n; }
    out.set(value, got); got += value.length;
    if (performance.now() - last > 250) { last = performance.now(); post({ type: "progress", kind, label, got, total, local }); }
  }
  post({ type: "progress", kind, label, got, total: got, local });
  return got === out.length ? out : out.subarray(0, got);
}

async function makeWasm(model: ModelId, cfg: any, assets: string): Promise<Engine> {
  const pkg = model === "poc1" ? "poc1" : "canvas";
  const url = new URL(`pkg/${pkg}/kairos_wasm.js`, base).href;
  const mod = await import(/* @vite-ignore */ url);
  await mod.default();
  const info = { pkg };
  if (kind === "model") {
    const m = new mod.Model(await fetchBytes(`${model}/model.safetensors`, "model"), JSON.stringify(cfg), Math.random() * 2 ** 52);
    const isCanvas = model !== "poc1";
    return {
      backend: "wasm", info,
      run: async (x) => (x.length ? m.step(x) : new Uint32Array(0)),
      reset: async () => m.reset(),
      gate: isCanvas ? () => m.gate() : undefined,
      surprise: isCanvas ? () => m.surprise() : undefined,
      slots: isCanvas ? () => m.slots() : undefined,
      setGate: isCanvas ? (v) => m.set_gate_threshold(v) : undefined,
      setSampling: (a, b, c, d) => m.set_sampling(a, b, c, d),
    };
  }
  const bytes = await fetchBytes("mimi.safetensors", "mimi");
  const e = kind === "encode" ? new mod.MimiEncoder(bytes, cfg.n_q) : new mod.MimiDecoder(bytes, cfg.n_q);
  return {
    backend: "wasm", info,
    run: async (x) => kind === "encode" ? e.encode(x) : (x.length ? e.decode(x) : new Float32Array(1920)),
    reset: async () => e.reset(),
  };
}

async function makeGpu(model: ModelId, cfg: any, assets: string): Promise<Engine> {
  mark("gpu_create");
  const g = await Gpu.create(gpuOpts);
  mark("gpu_ok", { limits: { maxBuf: g.dev.limits.maxBufferSize, maxStorage: g.dev.limits.maxStorageBufferBindingSize } });
  const info = { adapter: g.adapterInfo };
  if (kind === "model") {
    const raw = await fetchBytes(`${model}/model.safetensors`, "model");
    mark("weights_read", { bytes: raw.length });
    const t = readSafetensors(raw.buffer as ArrayBuffer);
    mark("weights_parsed");
    const taps = new Taps(g);
    const seed = Math.floor(Math.random() * 2 ** 31) + 1;
    // canvas5: the cortex + the phonetic mind; a reset builds a fresh engine (the mind has event caches)
    const m: CanvasGpu | Canvas5Gpu = cfg.mind ? await Canvas5Gpu.create(g, t, cfg, seed, taps) : await CanvasGpu.create(g, t, cfg, seed, taps);
    const reset = async () => { m.reset(); await m.step(null); };
    await m.step(null);                       // step 0 needs no user input; its frame is dropped
    return {
      backend: "webgpu", info, taps,
      run: async (x) => (x.length ? m.step(x as Uint32Array) : new Uint32Array(0)),
      reset,
      gate: () => m.lastGate, surprise: () => m.lastSurprise, slots: () => m.S, soon: () => m.lastSoon,
      setGate: (v) => { m.gateThreshold = v; },
      setSampling: (temp, top_k, temp_ac, top_k_ac) => { Object.assign(m.sampling, { temp, top_k, temp_ac, top_k_ac }); },
      setMind: m instanceof Canvas5Gpu ? (o) => { Object.assign(m.opts, o); } : undefined,
      mind: m instanceof Canvas5Gpu ? () => {
        const tk = m.mc.tokens, K = m.mc.K;
        return { heard: m.lastHeard.map((e) => [e.ch, tk[e.tok]] as [number, string]), thought: m.lastThought, gate: m.lastThoughtGate,
          other: Array.from(m.est.subarray(0, K), (v) => tk[v]), self: Array.from(m.est.subarray(K), (v) => tk[v]), events: m.ev.length,
          opts: { ...m.opts } };
      } : undefined,
    };
  }
  const raw = await fetchBytes("mimi.safetensors", "mimi");
  mark("weights_read", { bytes: raw.length });
  const t = readSafetensors(raw.buffer as ArrayBuffer);
  mark("weights_parsed");
  const taps = new Taps(g);
  // polyphase Mimi (canvas3, rate k): k streams, phase p delayed by p·hop; frame i covers the 80 ms ending at
  // (i+1)·hop and belongs to phase p(i) = (k - (i+1) % k) % k (canvas/prep_v3.py). k = 1: plain Mimi.
  const k = cfg.rate ?? 1, FR = 1920, hop = FR / k;
  const phase = (i: number) => (k - ((i + 1) % k)) % k;
  if (kind === "encode") {
    const es = await MimiEncoder.createMany(g, t, k, taps);
    const win = new Float32Array(FR);
    let i = 0;
    return {
      backend: "webgpu", info: { ...info, rate: k }, taps,
      run: (x) => {                          // x = hop new samples; window = the last 80 ms
        win.copyWithin(0, hop); win.set(x as Float32Array, FR - hop);
        return es[phase(i++)].step(win.slice());
      },
      reset: async () => { win.fill(0); i = 0; es.forEach((e) => e.reset()); },
    };
  }
  const ds = await MimiDecoder.createMany(g, t, k, taps);
  const ola = new Float32Array(FR);           // ola[j] = time (t+1)·hop - 80 ms + j
  let n = 1;                                  // model frame index (frame 0 is dropped by the model stage)
  return {
    backend: "webgpu", info: { ...info, rate: k }, taps,
    run: async (x) => {
      if (k === 1) return x.length ? ds[0].step(x as Uint32Array) : new Float32Array(FR);
      const w = x.length ? await ds[phase(n)].step(x as Uint32Array) : new Float32Array(FR);
      n++;
      ola.copyWithin(0, hop); ola.fill(0, FR - hop);
      for (let j = 0; j < FR; j++) ola[j] += w[j] / k;      // mean of the k phase decodes
      return ola.slice(0, hop);                              // complete: covered by all k windows
    },
    reset: async () => { ola.fill(0); n = 1; ds.forEach((d) => d.reset()); },
  };
}

async function process(data: Float32Array | Uint32Array) {
  const t0 = performance.now();
  const out = await engine.run(data);
  if (kind === "model" && data.length && engine.gate)
    post({ type: "canvas", gate: engine.gate(), surprise: engine.surprise!(), slots: engine.slots!(), soon: engine.soon?.() ?? -1, mind: engine.mind?.() });
  times.push(performance.now() - t0);
  frames++;
  outPort.postMessage(out, [out.buffer]);
  if (engine.taps?.due) {                       // only when the debug panel asked for something
    const data = await engine.taps.collect();
    if (data) self.postMessage({ type: "tap", kind, frame: frames, data } as StageMsg, Object.values(data));
  }
  if (times.length >= 25) {
    const s = [...times].sort((a, b) => a - b);
    post({ type: "stats", kind, mean: s.reduce((a, b) => a + b, 0) / s.length, p95: s[Math.floor(s.length * 0.95)], backlog, drops, frames });
    times = [];
  }
}

self.onmessage = async (e: MessageEvent) => {
  const m = e.data;
  try {
    if (m.type === "init") {
      kind = m.kind;
      base = m.base ?? "/";
      man = m.man ?? null;
      gpuOpts = parseGpuOpts(m.gpu);
      setLang(m.lang === "en" ? "en" : "el");
      outPort = m.outPort;
      const model: ModelId = m.model;
      const assets = `${base}assets/${model}`;
      const cfg = await fetchJson(`${assets}/model.json`);
      // poc1's RQ-Transformer has no WebGPU port yet: its model stage always runs in WASM
      const backend: Backend = kind === "model" && model === "poc1" ? "wasm" : m.backend;
      if ((cfg.rate ?? 1) > 1 && backend !== "webgpu") throw new CodedError("polyphase_webgpu_only", { model, rate: cfg.rate });
      const t0 = performance.now();
      setBoth(true);                     // tap groups/descriptions and load errors in both languages: the page picks
      try { engine = backend === "webgpu" ? await makeGpu(model, cfg, assets) : await makeWasm(model, cfg, assets); }
      finally { setBoth(false); }
      const queue: (Float32Array | Uint32Array)[] = [];
      let busy = false;
      const pump = async () => {
        if (busy) return;
        busy = true;
        try {
          while (queue.length) { const x = queue.shift()!; backlog = queue.length; await serial(() => process(x)); }
        } catch (err) {
          post(errMsg(kind, err));
        }
        busy = false;
      };
      m.inPort.onmessage = (ev: MessageEvent) => {
        if (queue.length >= MAX_BACKLOG) { queue.shift(); drops++; }
        queue.push(ev.data);
        backlog = queue.length;
        pump();
      };
      mark("engine_ok");
      post({ type: "ready", kind, step: cfg.step, backend: engine.backend, info: engine.info, loadMs: performance.now() - t0 });
      post({ type: "taplist", kind, taps: engine.taps?.list ?? [] });
    } else if (m.type === "lang") {
      setLang(m.value === "en" ? "en" : "el");    // per-frame texts (mind events/canvases) follow at once
    } else if (m.type === "reset") {
      await serial(() => engine.reset());
      times = []; drops = 0; frames = 0;
    } else if (!engine) {
      return;   // settings arriving before the engine exists are re-sent by the page once all stages are ready
    } else if (m.type === "taps") {
      engine.taps?.set(m.active ?? [], m.every ?? 1);
    } else if (m.type === "gate_thr") {
      engine.setGate?.(m.value);
    } else if (m.type === "mind_opts") {
      engine.setMind?.(m.value);
    } else if (m.type === "sampling") {
      engine.setSampling?.(m.temp, m.top_k, m.temp_ac, m.top_k_ac);
    } else if (m.type === "bench") {
      // offline speed test: n frames of quiet noise through this stage alone
      const n = m.n || 50;
      const fake = () => kind === "encode" ? new Float32Array(1920 / (engine.info.rate as number ?? 1)).map(() => (Math.random() - 0.5) * 0.02)
                                           : Uint32Array.from({ length: 12 }, () => Math.floor(Math.random() * 2048));
      await serial(async () => {
        for (let i = 0; i < 5; i++) await engine.run(fake());
        const t0 = performance.now();
        for (let i = 0; i < n; i++) await engine.run(fake());
        post({ type: "bench", kind, ms: (performance.now() - t0) / n });
        await engine.reset();
      });
    }
  } catch (err) {
    post(errMsg(kind, err));
  }
};
