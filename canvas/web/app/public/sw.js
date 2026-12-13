// Service worker (PWA): the app shell works offline. Model weights are NOT cached here: they are stored
// only when the user agrees (Cache Storage "kairos-models-v1", written by the stage workers), so this
// worker leaves *.safetensors alone. MIT license.
const SHELL = "kairos-shell-v1";

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(["./", "./manifest.webmanifest", "./favicon.svg", "./icon-192.png", "./worklet.js"])).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith("kairos-shell-") && k !== SHELL) await caches.delete(k);
    await self.clients.claim();
  })());
});

const immutable = (u) => /\/app\/.+-[A-Za-z0-9_-]{8}\.(js|css)$/.test(u.pathname) || /\.[0-9a-f]{64}\./.test(u.pathname);

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const u = new URL(req.url);
  if (u.origin !== location.origin || !u.pathname.startsWith(new URL("./", self.registration.scope).pathname)) return;
  if (u.pathname.endsWith(".safetensors") || u.pathname.endsWith("/telemetry")) return;   // weights: the page's own store
  if (req.mode === "navigate" || !immutable(u)) {
    // network first (a new deploy shows at once), the cached copy when offline
    e.respondWith((async () => {
      try {
        const r = await fetch(req);
        const nav = req.mode === "navigate";
        const html = (r.headers.get("content-type") || "").includes("text/html");
        // keep good copies only (a static host answers a missing file with an HTML page)
        if (r.ok && (nav || !html)) (await caches.open(SHELL)).put(nav ? "./" : req, r.clone());
        return r;
      } catch {
        const c = await caches.open(SHELL);
        return (await c.match(req.mode === "navigate" ? "./" : req, { ignoreSearch: req.mode === "navigate" })) || Response.error();
      }
    })());
    return;
  }
  // content-addressed (hash in the name): cache first, forever
  e.respondWith((async () => {
    const c = await caches.open(SHELL);
    const hit = await c.match(req);
    if (hit) return hit;
    const r = await fetch(req);
    if (r.ok) c.put(req, r.clone());
    return r;
  })());
});
