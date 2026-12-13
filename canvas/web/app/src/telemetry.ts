// Batched telemetry to the dev server (POST /telemetry -> telemetry.jsonl). Best effort, never throws.
const URL_ = new URL("telemetry", document.baseURI).href;
const session = Math.random().toString(36).slice(2, 10);
let buf: object[] = [];
let timer: number | undefined;
const t0 = performance.now();

export function tel(ev: string, data: Record<string, unknown> = {}) {
  buf.push({ session, ev, t: Math.round(performance.now() - t0), ...data });
  if (buf.length > 200) buf.splice(0, buf.length - 200);
  if (timer === undefined) timer = setTimeout(flush, 2000) as unknown as number;
}

export function flush() {
  timer = undefined;
  if (!buf.length) return;
  const body = JSON.stringify(buf);
  buf = [];
  try {
    if (!navigator.sendBeacon?.(URL_, new Blob([body], { type: "application/json" })))
      fetch(URL_, { method: "POST", body, keepalive: true }).catch(() => {});
  } catch { /* ignore */ }
}

addEventListener("pagehide", flush);
addEventListener("error", (e) => tel("js_error", { message: e.message, src: `${e.filename}:${e.lineno}` }));
addEventListener("unhandledrejection", (e) => tel("js_error", { message: String(e.reason?.message ?? e.reason) }));
tel("session", {
  ua: navigator.userAgent, webgpu: !!(navigator as any).gpu, cores: navigator.hardwareConcurrency,
  mem: (navigator as any).deviceMemory, screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
  url: location.href,
});
