// Native shell (the kairos macOS / iOS app): the page runs in a WKWebView and the whole audio pipeline is
// native (AVAudioEngine + Mimi / model on Apple MLX or Core ML). These proxies stand in for Audio and
// Pipeline: they forward init / run / send / params to Swift and get the same StageMsg objects back.
// In a normal browser nothing here is used (isNative is false). MIT license.
import type { Backend, Kind, ModelId, StageMsg } from "./types.ts";
import { Audio, type Pipeline } from "./pipeline.ts";
import { CodedError, lang } from "./i18n.ts";
import { call, onNative } from "./bridge.ts";
export { isNative } from "./bridge.ts";

/** the backends the native app offers; the model always runs on MLX (GPU), Mimi's conv stacks on the choice.
 * First = default: Core ML on the CPU (fp32, exact) was the fastest on an M2 and leaves the GPU to the model. */
export const NATIVE_BACKENDS: { value: Backend; label: string }[] = [
  { value: "coreml", label: "Core ML CPU (Mimi) + MLX" },
  { value: "mlx", label: "MLX (Apple GPU)" },
  { value: "ane", label: "Core ML Neural Engine (Mimi, fp16) + MLX" },
];

export class NativeAudio extends Audio {
  sampleRel: string | null = null;       // set by the page before run(): the sample is read natively
  async ensure() {
    if (this.node) return;
    this.ctx = { resume: async () => {}, sampleRate: 24000 } as unknown as AudioContext;
    this.node = {} as AudioWorkletNode;
    onNative("audio", (m) => {
      if (m.type === "levels") this.onLevels?.(m);
      else if (m.type === "stats") this.onPlay?.(m);
    });
    await call("audio.ensure");
  }
  params(p: { inGain: number; outVol: number; gateDb: number }) {
    if (this.node) call("audio.params", { ...p, gateDb: Number.isFinite(p.gateDb) ? p.gateDb : null }).catch(() => {});
  }
  async startMic(aec: boolean) { await call("audio.mic", { on: true, aec }); }
  stopMic() { if (this.node) call("audio.mic", { on: false }).catch(() => {}); }
  run(on: boolean, _sample?: Float32Array, hop = 1920) {
    call("audio.run", { on, hop, sample: on ? this.sampleRel : null }).catch(() => {});
    this.sampleRel = null;
  }
}

let nextId = 1;
/** same surface as Pipeline (the page only uses attach / send / dispose) */
export class NativePipeline {
  id = nextId++;
  constructor(public model: ModelId, public backend: Backend, onMsg: (m: StageMsg) => void, opts: { store?: boolean } = {}) {
    onNative(`pipe:${this.id}`, onMsg);
    call("pipe.init", { id: this.id, model, backend, store: !!opts.store, lang: lang() })
      .catch((e) => onMsg({ type: "error", kind: "model", message: String((e as Error)?.message ?? e),
                             ...(e instanceof CodedError ? { code: e.code, args: e.args } : {}) }));
  }
  attach(_audio: Audio) { call("pipe.attach", { id: this.id }).catch(() => {}); }
  send(kind: Kind | "all", m: object) { call("pipe.send", { id: this.id, kind, msg: m }).catch(() => {}); }
  dispose() { onNative(`pipe:${this.id}`, null); call("pipe.dispose", { id: this.id }).catch(() => {}); }
}
export const asPipeline = (p: NativePipeline) => p as unknown as Pipeline;
