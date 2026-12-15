import type { TapInfo } from "../../gpu/runtime.ts";
export type { TapInfo };
import type { ErrArgs } from "./i18n.ts";
export type Kind = "encode" | "model" | "decode";
export type Backend = "webgpu" | "wasm" | "mlx" | "coreml" | "ane";   // mlx / coreml / ane: the native app (native.ts)
export type ModelId = "r6pre3t2" | "r6pre3t" | "r6pre3" | "r6pre2" | "r6pre1" | "r6pre0" | "canvas5" | "canvas3" | "canvas2" | "canvas1" | "poc1";
/** canvas5: what the mind heard / thought this frame (worker -> UI) */
export type MindInfo = { heard: [number, string][]; thought: string | null; gate: number; other: string[]; self: string[]; events: number;
  opts: { blankPen: number; gap: number; maskThr: number; thoughtThr: number } };
export type StageMsg =
  | { type: "mark"; kind: Kind; step: string; [k: string]: unknown }
  | { type: "progress"; kind: Kind; label: string; got: number; total: number; local?: boolean }
  | { type: "ready"; kind: Kind; step: number; backend: Backend; info: Record<string, unknown>; loadMs: number }
  | { type: "canvas"; gate: number; surprise: number; slots: number; soon: number; mind?: MindInfo }
  | { type: "stats"; kind: Kind; mean: number; p95: number; backlog: number; drops: number; frames: number }
  | { type: "bench"; kind: Kind; ms: number }
  | { type: "error"; kind: Kind; message: string; code?: string; args?: ErrArgs }   // code: text looked up at render (i18n.ts)
  | { type: "taplist"; kind: Kind; taps: TapInfo[] }
  | { type: "tap"; kind: Kind; frame: number; data: Record<string, ArrayBuffer> };
