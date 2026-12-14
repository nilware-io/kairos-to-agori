// The native app's message channel (WKWebView script message handler "kairos"), with no other imports so
// that store.ts (also used by the stage workers) can use it. Absent in a normal browser. MIT license.
type Handler = { postMessage(m: unknown): Promise<unknown> };
const handler: Handler | undefined = (globalThis as any).webkit?.messageHandlers?.kairos;
export const isNative = !!handler;

/** a request to the native side; its reply (or error) is the promise's result */
export function call<T = unknown>(op: string, args: Record<string, unknown> = {}): Promise<T> {
  if (!handler) return Promise.reject(new Error("not in the native app"));
  return handler.postMessage({ op, ...args }) as Promise<T>;
}

// native -> page events: { ch: "pipe", id, msg } | { ch: "audio", msg } | { ch: "store", msg }
const listeners = new Map<string, (m: any) => void>();
if (isNative) (globalThis as any).__kairos = {
  recv: (e: { ch: string; id?: number; msg: unknown }) => listeners.get(e.id !== undefined ? `${e.ch}:${e.id}` : e.ch)?.(e.msg),
};
export const onNative = (ch: string, f: ((m: any) => void) | null) => { if (f) listeners.set(ch, f); else listeners.delete(ch); };
