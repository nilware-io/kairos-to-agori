// Minimal WebGPU runtime: buffers, cached pipelines, and a recorded list of ops replayed every frame.
// All tensors are f32 (or u32 for codes). MIT license.
import { KERNELS } from "./kernels.ts";

export type Param = number | { f: number };
export const f = (x: number) => ({ f: x });

const SU = 0x80 /*STORAGE*/ | 0x08 /*COPY_DST*/ | 0x04 /*COPY_SRC*/;

export class Buf {
  constructor(public b: GPUBuffer, public n: number, public label: string) {}
}

type Op =
  | { k: "d"; pipe: GPUComputePipeline; bg: GPUBindGroup; wg: [number, number, number]; ub: GPUBuffer;
      dyn?: () => Param[]; ind?: { buf: GPUBuffer; off: number } }
  | { k: "c"; src: GPUBuffer; so: number; dst: GPUBuffer; dso: number; size: number }
  | { k: "w"; dst: GPUBuffer; data: () => ArrayBufferView | null }
  | { k: "t"; name: string; src: GPUBuffer; n: number };

// ------------------------------------------------------------------ debug taps
/** what a tap shows: "vec" one vector per frame, "mat" rows x cols (rows may vary: `rows` host tap),
 *  "codes" integer codes, "pcm" audio samples, "scalar" one number */
export type TapView = "vec" | "mat" | "codes" | "pcm" | "scalar" | "slots" | "text";
export interface TapInfo { name: string; n: number; shape: number[]; dtype: "f32" | "u32"; view: TapView; desc: string; group: string }

/**
 * Optional copies of internal buffers at fixed points of a Program. Registered taps cost nothing while
 * inactive (one boolean test per tap op; no copy, no compute-pass split, no readback). An active tap
 * copies its buffer into its own MAP_READ buffer right after the op that produced it; collect() maps
 * them after the frame's submit. Host-side state (geometry, sampling) is offered through put().
 */
export class Taps {
  list: TapInfo[] = [];
  active = new Set<string>();
  every = 1;
  due = false;                 // this frame reads taps
  private frame = 0;
  private stage = new Map<string, GPUBuffer>();
  private pending: string[] = [];
  private host: Record<string, ArrayBuffer> = {};
  constructor(public g: Gpu) {}
  register(t: TapInfo) { if (!this.list.some((x) => x.name === t.name)) this.list.push(t); }
  set(active: string[], every: number) {
    this.active = new Set(active); this.every = Math.max(1, every | 0);
    for (const [n, b] of this.stage) if (!this.active.has(n)) { b.destroy(); this.stage.delete(n); }
  }
  /** call before encoding a frame */
  begin() { this.due = this.active.size > 0 && this.frame % this.every === 0; this.pending = []; this.host = {}; this.frame++; }
  want(name: string) { return this.due && this.active.has(name); }
  copy(enc: GPUCommandEncoder, name: string, src: GPUBuffer, n: number) {
    let st = this.stage.get(name);
    if (!st) { st = this.g.dev.createBuffer({ size: n * 4, usage: 0x01 /*MAP_READ*/ | 0x08 /*COPY_DST*/, label: "tap." + name }); this.stage.set(name, st); }
    enc.copyBufferToBuffer(src, 0, st, 0, n * 4);
    this.pending.push(name);
  }
  /** host-side values, only computed when wanted: taps.put("x", () => array) */
  put(name: string, make: () => Float32Array | Uint32Array) {
    if (this.want(name)) { const a = make(); this.host[name] = a.slice().buffer as ArrayBuffer; }
  }
  /** after submit: the active taps of this frame (null when none) */
  async collect(): Promise<Record<string, ArrayBuffer> | null> {
    if (!this.due) return null;
    const out: Record<string, ArrayBuffer> = { ...this.host };
    const names = this.pending;
    await Promise.all(names.map((n) => this.stage.get(n)!.mapAsync(1 /*READ*/)));
    for (const n of names) { const b = this.stage.get(n)!; out[n] = b.getMappedRange().slice(0); b.unmap(); }
    return Object.keys(out).length ? out : null;
  }
}

export class Gpu {
  pipes = new Map<string, GPUComputePipeline>();
  dummy: Buf;
  adapterInfo: Record<string, unknown> = {};
  static onError?: (msg: string) => void;
  constructor(public dev: GPUDevice) {
    this.dummy = this.zeros(4, "dummy");
  }

  static async create(): Promise<Gpu> {
    // the browser's GPU process may not be up yet right after page load: retry a few times
    let ad: GPUAdapter | null = null;
    for (let i = 0; i < 6 && !ad; i++) {
      ad = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }) ?? null;
      if (!ad) await new Promise((r) => setTimeout(r, 500 * (i + 1)));
    }
    if (!ad) throw new Error("WebGPU: no adapter");
    const want = ["maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage",
                  "maxComputeWorkgroupStorageSize"] as const;
    const limits: Record<string, number> = {};
    // cap: requesting the adapter's full (e.g. 1 TB) maxBufferSize makes some drivers fail every allocation
    const cap: Record<string, number> = { maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30,
      maxStorageBuffersPerShaderStage: 10, maxComputeWorkgroupStorageSize: 32768 };
    for (const k of want) limits[k] = Math.min((ad.limits as any)[k], cap[k]);
    const dev = await ad.requestDevice({ requiredLimits: limits });
    dev.addEventListener?.("uncapturederror", (e: any) => { const m = e.error?.message; console.error("WebGPU error:", m); Gpu.onError?.(String(m)); });
    const g = new Gpu(dev);
    const i: any = (ad as any).info ?? {};
    g.adapterInfo = { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description,
      f16: ad.features.has("shader-f16"), maxBuf: ad.limits.maxBufferSize, maxBind: ad.limits.maxStorageBufferBindingSize };
    dev.lost?.then((l) => { console.error("WebGPU device lost:", l.message); Gpu.onError?.("device lost: " + l.message); });
    return g;
  }

  zeros(n: number, label = ""): Buf {
    const b = this.dev.createBuffer({ size: Math.max(16, Math.ceil(n * 4 / 16) * 16), usage: SU, label });
    return new Buf(b, n, label);
  }
  upload(a: Float32Array | Uint32Array, label = ""): Buf {
    const buf = this.zeros(a.length, label);
    this.dev.queue.writeBuffer(buf.b, 0, a.buffer as ArrayBuffer, a.byteOffset, a.byteLength);
    return buf;
  }
  write(buf: Buf, a: Float32Array | Uint32Array, offElems = 0) {
    this.dev.queue.writeBuffer(buf.b, offElems * 4, a.buffer as ArrayBuffer, a.byteOffset, a.byteLength);
  }

  pipe(name: string): GPUComputePipeline {
    let p = this.pipes.get(name);
    if (!p) {
      const code = KERNELS[name];
      if (!code) throw new Error(`no kernel ${name}`);
      const module = this.dev.createShaderModule({ code, label: name });
      p = this.dev.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" }, label: name });
      this.pipes.set(name, p);
    }
    return p;
  }
}

function packParams(ps: Param[]): ArrayBuffer {
  const ab = new ArrayBuffer(Math.max(16, Math.ceil(ps.length * 4 / 16) * 16));
  const dv = new DataView(ab);
  ps.forEach((p, i) => typeof p === "number" ? dv.setUint32(i * 4, p >>> 0, true) : dv.setFloat32(i * 4, p.f, true));
  return ab;
}

/** A fixed per-frame program: dispatches, copies and small writes, replayed in order. */
export class Program {
  ops: Op[] = [];
  constructor(public g: Gpu) {}

  /** kernel `name` with uniform params `ps` (static) and storage bindings 1..n (binding 0 = params). */
  run(name: string, ps: Param[], bufs: Buf[], wg: [number, number?, number?],
      opt: { dyn?: () => Param[]; ind?: { buf: GPUBuffer; off: number } } = {}) {
    const g = this.g;
    const pipe = g.pipe(name);
    const ub = g.dev.createBuffer({ size: packParams(ps).byteLength, usage: 0x40 /*UNIFORM*/ | 0x08, label: name + ".p" });
    g.dev.queue.writeBuffer(ub, 0, packParams(ps));
    const bg = g.dev.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: ub } }, ...bufs.map((b, i) => ({ binding: i + 1, resource: { buffer: b.b } }))],
      label: name,
    });
    this.ops.push({ k: "d", pipe, bg, wg: [wg[0], wg[1] ?? 1, wg[2] ?? 1], ub, dyn: opt.dyn, ind: opt.ind });
  }
  copy(src: Buf, dst: Buf, n = Math.min(src.n, dst.n), so = 0, dso = 0) {
    this.ops.push({ k: "c", src: src.b, so: so * 4, dst: dst.b, dso: dso * 4, size: n * 4 });
  }
  /** per-frame host write (data() may return null to skip) */
  hostWrite(dst: Buf, data: () => ArrayBufferView | null) {
    this.ops.push({ k: "w", dst: dst.b, data });
  }

  /** register a tap point here: buffer `b` as it is after the ops recorded so far */
  tap(taps: Taps | undefined, t: Omit<TapInfo, "n" | "dtype"> & { n?: number; dtype?: "f32" | "u32" }, b: Buf) {
    if (!taps) return;
    const n = t.n ?? b.n;
    taps.register({ ...t, n, dtype: t.dtype ?? "f32" });
    this.ops.push({ k: "t", name: t.name, src: b.b, n });
  }

  encode(enc: GPUCommandEncoder, taps?: Taps) {
    const q = this.g.dev.queue;
    let pass: GPUComputePassEncoder | null = null;
    for (const op of this.ops) {
      if (op.k === "d") {
        if (op.dyn) q.writeBuffer(op.ub, 0, packParams(op.dyn()));
        if (!pass) pass = enc.beginComputePass();
        pass.setPipeline(op.pipe);
        pass.setBindGroup(0, op.bg);
        if (op.ind) pass.dispatchWorkgroupsIndirect(op.ind.buf, op.ind.off);
        else pass.dispatchWorkgroups(op.wg[0], op.wg[1], op.wg[2]);
      } else if (op.k === "t") {
        if (!taps?.due || !taps.active.has(op.name)) continue;      // inactive: nothing at all
        if (pass) { pass.end(); pass = null; }
        taps.copy(enc, op.name, op.src, op.n);
      } else {
        if (pass) { pass.end(); pass = null; }
        if (op.k === "c") enc.copyBufferToBuffer(op.src, op.so, op.dst, op.dso, op.size);
        else {
          const d = op.data();
          // host writes are queued before this frame's command buffer is submitted, so they must only
          // touch buffers whose previous contents were consumed in an earlier frame
          if (d) q.writeBuffer(op.dst, 0, d.buffer as ArrayBuffer, d.byteOffset, d.byteLength);
        }
      }
    }
    if (pass) pass.end();
  }
}

/** read back several buffers after a submit */
export class Readback {
  stage: GPUBuffer;
  layout: { buf: Buf; off: number; n: number }[] = [];
  total = 0;
  constructor(public g: Gpu, bufs: { buf: Buf; n?: number }[]) {
    for (const { buf, n } of bufs) {
      const nn = n ?? buf.n;
      this.layout.push({ buf, off: this.total, n: nn });
      this.total += Math.ceil(nn / 4) * 4;
    }
    this.stage = g.dev.createBuffer({ size: this.total * 4, usage: 0x01 /*MAP_READ*/ | 0x08 });
  }
  encode(enc: GPUCommandEncoder) {
    for (const l of this.layout) enc.copyBufferToBuffer(l.buf.b, 0, this.stage, l.off * 4, l.n * 4);
  }
  async read(): Promise<ArrayBuffer[]> {
    await this.stage.mapAsync(1 /*READ*/);
    const all = this.stage.getMappedRange().slice(0);
    this.stage.unmap();
    return this.layout.map((l) => all.slice(l.off * 4, (l.off + l.n) * 4));
  }
}
