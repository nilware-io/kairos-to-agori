// Model weights: content-addressed names from assets/manifest.json (written by deploy.sh / hash_assets.py;
// absent on the dev server -> plain names) and an explicit on-device store (Cache Storage). Weights are
// never fetched behind the user's back: the page asks first, and asks whether to keep them on the device.
// Shared by the page and the stage workers. In the native app the weights live in the app's own store
// (Application Support): the same calls are answered by Swift (bridge.ts). MIT license.
import { call, isNative, onNative } from "./bridge.ts";

export type Manifest = { version: number; files: Record<string, { file: string; sha256: string; bytes: number }> } | null;

export const CACHE = "kairos-models-v1";

export async function loadManifest(base: string): Promise<Manifest> {
  if (isNative) return call<Manifest>("store.manifest").catch(() => null);
  try {
    const r = await fetch(new URL("assets/manifest.json", base).href, { cache: "no-cache" });
    if (!r.ok || (r.headers.get("content-type") ?? "").includes("text/html")) return null;
    return await r.json();
  } catch { return null; }
}

/** rel = path under assets/, e.g. "mimi.safetensors", "canvas5/model.safetensors" */
export function assetUrl(base: string, rel: string, man: Manifest): string {
  return new URL(`assets/${man?.files[rel]?.file ?? rel}`, base).href;
}

export function weightsFor(model: string): string[] {
  return ["mimi.safetensors", `${model}/model.safetensors`];
}

const hasCaches = () => typeof caches !== "undefined";

/** which of rels are not on the device yet, and their sizes (manifest, else HEAD) */
export async function missing(base: string, rels: string[], man: Manifest): Promise<{ rel: string; bytes: number }[]> {
  if (isNative) return call("store.missing", { rels });
  const out = [];
  const c = hasCaches() ? await caches.open(CACHE) : null;
  for (const rel of rels) {
    const url = assetUrl(base, rel, man);
    if (c && await c.match(url)) continue;
    let bytes = man?.files[rel]?.bytes ?? 0;
    if (!bytes) {
      try { bytes = +((await fetch(url, { method: "HEAD", cache: "no-store" })).headers.get("content-length") ?? 0); } catch { /* unknown */ }
    }
    out.push({ rel, bytes });
  }
  return out;
}

export async function cached(url: string): Promise<Response | undefined> {
  return hasCaches() ? (await caches.open(CACHE)).match(url) : undefined;
}

export async function keep(url: string, bytes: Uint8Array): Promise<void> {
  if (!hasCaches()) return;
  await (await caches.open(CACHE)).put(url, new Response(bytes as BlobPart, { headers: { "content-type": "application/octet-stream", "content-length": String(bytes.length) } }));
}

export async function sha256hex(bytes: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", bytes as BufferSource);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** stored entries: url + bytes; and the total */
export async function stored(): Promise<{ urls: { url: string; bytes: number }[]; total: number }> {
  if (isNative) return call("store.stored");
  if (!hasCaches()) return { urls: [], total: 0 };
  const c = await caches.open(CACHE);
  const urls = [];
  for (const req of await c.keys()) {
    const r = await c.match(req);
    urls.push({ url: req.url, bytes: +(r?.headers.get("content-length") ?? 0) });
  }
  return { urls, total: urls.reduce((a, u) => a + u.bytes, 0) };
}

/** drop stored weights that the current manifest no longer names (older versions); returns bytes freed */
export async function prune(base: string, man: Manifest): Promise<number> {
  if (isNative) return call<number>("store.prune");
  if (!hasCaches() || !man) return 0;
  const keepSet = new Set(Object.keys(man.files).map((rel) => assetUrl(base, rel, man)));
  const c = await caches.open(CACHE);
  let freed = 0;
  for (const req of await c.keys()) {
    if (!req.url.startsWith(new URL("assets/", base).href) || keepSet.has(req.url)) continue;
    freed += +((await c.match(req))?.headers.get("content-length") ?? 0);
    await c.delete(req);
  }
  return freed;
}

export async function clearAll(): Promise<void> {
  if (isNative) { await call("store.clear"); return; }
  if (hasCaches()) await caches.delete(CACHE);
}

// ---- what this device has learned (reserved for the kairos LoRA cycles: per-device adapters trained on
// the user's own conversations). Kept apart from the weights: deleting weights frees space and changes
// nothing; a reset drops the learned adapters and returns to the base model.
export const LEARNED = "kairos-learned-v1";

export async function learnedBytes(): Promise<number> {
  if (!hasCaches()) return 0;
  const c = await caches.open(LEARNED);
  let n = 0;
  for (const req of await c.keys()) n += +((await c.match(req))?.headers.get("content-length") ?? 0);
  return n;
}

export async function resetLearned(): Promise<void> {
  if (hasCaches()) await caches.delete(LEARNED);
  try { localStorage.removeItem("kairos.learned"); } catch { /* no storage */ }
}

/** fetch each missing weights file ONCE, one after the other, streaming straight into the device store
 * (never the whole file in memory: phones crash when two workers each hold + copy 185 MB). Checks the size
 * against the manifest; the sha256 in the name is the version (TLS guards the transfer). */
export async function downloadToStore(base: string, rels: string[], man: Manifest,
  onProgress: (got: number, total: number) => void): Promise<void> {
  if (isNative) {
    onNative("store", (m: { got: number; total: number }) => onProgress(m.got, m.total));
    try { await call("store.download", { rels }); } finally { onNative("store", null); }
    return;
  }
  const c = await caches.open(CACHE);
  const todo = [];
  for (const rel of rels) { const url = assetUrl(base, rel, man); if (!(await c.match(url))) todo.push({ rel, url }); }
  let total = 0, done = 0;
  for (const t of todo) total += man?.files[t.rel]?.bytes ?? 0;
  for (const t of todo) {
    const r = await fetch(t.url, { cache: "no-store" });
    if (!r.ok || (r.headers.get("content-type") ?? "").includes("text/html")) throw new Error(`${t.rel}: HTTP ${r.status}`);
    const n = +(r.headers.get("content-length") ?? 0);
    if (!man?.files[t.rel]) total += n;
    let got = 0, last = 0;
    const count = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, ctl) {
        got += chunk.length; ctl.enqueue(chunk);
        const now = performance.now();
        if (now - last > 250) { last = now; onProgress(done + got, total); }
      },
    });
    const want = man?.files[t.rel]?.bytes ?? n;
    await c.put(t.url, new Response(r.body!.pipeThrough(count), { headers: { "content-type": "application/octet-stream", "content-length": String(want) } }));
    if (want && got !== want) { await c.delete(t.url); throw new Error(`${t.rel}: ${got} / ${want} bytes`); }
    done += got; onProgress(done, total);
  }
}
