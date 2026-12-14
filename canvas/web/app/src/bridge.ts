// The native app's message channel (WKWebView script message handler "kairos"). It imports only i18n.ts
// (itself import-free) so that store.ts (also used by the stage workers) can use it. Absent in a normal browser. MIT license.
import { CodedError } from "./i18n.ts";

type Handler = { postMessage(m: unknown): Promise<unknown> };
const handler: Handler | undefined = (globalThis as any).webkit?.messageHandlers?.kairos;
export const isNative = !!handler;

/** a request to the native side; its reply (or error) is the promise's result */
export function call<T = unknown>(op: string, args: Record<string, unknown> = {}): Promise<T> {
  if (!handler) return Promise.reject(new Error("not in the native app"));
  return (handler.postMessage({ op, ...args }) as Promise<T>).catch((e) => { throw coded(e); });
}

/** native errors with a code arrive as JSON: { message, code, args } */
function coded(e: unknown): unknown {
  try {
    const o = JSON.parse(String((e as Error)?.message ?? e));
    if (o && typeof o.code === "string") return new CodedError(o.code, o.args ?? {});
  } catch { /* plain text */ }
  return e;
}

// native -> page events: { ch: "pipe", id, msg } | { ch: "audio", msg } | { ch: "store", msg }
const listeners = new Map<string, (m: any) => void>();
if (isNative) (globalThis as any).__kairos = {
  recv: (e: { ch: string; id?: number; msg: unknown }) => listeners.get(e.id !== undefined ? `${e.ch}:${e.id}` : e.ch)?.(e.msg),
};
export const onNative = (ch: string, f: ((m: any) => void) | null) => { if (f) listeners.set(ch, f); else listeners.delete(ch); };
