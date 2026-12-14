// Audio path (no main-thread hops):
//   mic -> AudioWorklet --port--> encode worker --port--> model worker --port--> decode worker --port--> AudioWorklet -> speakers
// A Pipeline owns the three workers and their port chain; switching model/backend builds a new one
// and hands fresh ports to the (single) worklet.
import type { Backend, Kind, ModelId, StageMsg } from "./types.ts";
import { tel } from "./telemetry.ts";
import { lang } from "./i18n.ts";

export const KINDS: Kind[] = ["encode", "model", "decode"];

export class Audio {
  ctx!: AudioContext;
  node!: AudioWorkletNode;
  src: MediaStreamAudioSourceNode | null = null;
  mic: MediaStream | null = null;
  onLevels?: (m: { raw: number; proc: number; out: number; model: number; gate: number }) => void;
  onPlay?: (m: { queued: number; underruns: number }) => void;
  async ensure() {
    if (this.ctx) return;
    this.ctx = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule(new URL("worklet.js", document.baseURI).href);
    this.node = new AudioWorkletNode(this.ctx, "duplex", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    this.node.port.onmessage = (e) => {
      if (e.data.type === "levels") this.onLevels?.(e.data);
      else if (e.data.type === "stats") this.onPlay?.(e.data);
    };
    this.node.connect(this.ctx.destination);
    tel("audio", { sampleRate: this.ctx.sampleRate, baseLatency: this.ctx.baseLatency, outputLatency: (this.ctx as any).outputLatency });
  }
  params(p: { inGain: number; outVol: number; gateDb: number }) { this.node?.port.postMessage({ type: "params", ...p }); }
  async startMic(aec: boolean) {
    this.mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: aec, noiseSuppression: aec, autoGainControl: true },
    });
    this.src = this.ctx.createMediaStreamSource(this.mic);
    this.src.connect(this.node);
  }
  stopMic() {
    this.src?.disconnect(); this.src = null;
    this.mic?.getTracks().forEach((t) => t.stop()); this.mic = null;
  }
  run(on: boolean, sample?: Float32Array, hop = 1920) {
    this.node.port.postMessage({ type: "run", on, hop, sample: sample ?? null }, sample ? [sample.buffer] : []);
  }
}

export class Pipeline {
  workers = {} as Record<Kind, Worker>;
  toEnc: MessagePort; fromDec: MessagePort;
  constructor(public model: ModelId, public backend: Backend, onMsg: (m: StageMsg) => void, opts: { man?: unknown; store?: boolean; parallel?: boolean; gpu?: string | null } = {}) {
    const chEnc = new MessageChannel(), chEM = new MessageChannel(), chMD = new MessageChannel(), chDec = new MessageChannel();
    const ports: Record<Kind, [MessagePort, MessagePort]> = {
      encode: [chEnc.port2, chEM.port1], model: [chEM.port2, chMD.port1], decode: [chMD.port2, chDec.port1],
    };
    this.toEnc = chEnc.port1; this.fromDec = chDec.port2;
    // stages load one after the other (model first): one big weights file in memory at a time, which keeps
    // phones under their per-tab memory limit. opts.parallel loads all three at once.
    const order: Kind[] = ["model", "encode", "decode"];
    const init = (kind: Kind) => {
      const [inPort, outPort] = ports[kind];
      this.workers[kind].postMessage({ type: "init", kind, inPort, outPort, model, backend, base: new URL(".", document.baseURI).href, man: opts.man ?? null, store: !!opts.store, lang: lang(), gpu: opts.gpu ?? null }, [inPort, outPort]);
    };
    for (const kind of KINDS) {
      const w = new Worker(new URL("./stage.worker.ts", import.meta.url), { type: "module" });
      this.workers[kind] = w;
      w.onmessage = (e) => {
        onMsg(e.data);
        if (!opts.parallel && e.data.type === "ready") { const i = order.indexOf(kind); if (i + 1 < order.length) init(order[i + 1]); }
      };
      w.onerror = (e) => onMsg({ type: "error", kind, message: e.message || "worker error" });
    }
    if (opts.parallel) KINDS.forEach(init); else init(order[0]);
  }
  attach(audio: Audio) {
    audio.node.port.postMessage({ type: "ports", toEnc: this.toEnc, fromDec: this.fromDec }, [this.toEnc, this.fromDec]);
  }
  send(kind: Kind | "all", m: object) {
    for (const k of kind === "all" ? KINDS : [kind]) this.workers[k].postMessage(m);
  }
  dispose() { for (const k of KINDS) this.workers[k].terminate(); }
}
