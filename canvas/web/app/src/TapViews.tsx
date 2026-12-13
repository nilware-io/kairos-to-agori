// Visualisations of debug taps. Each view keeps its own history and draws straight into a <canvas> on new
// data (no React re-render per frame). MIT license.
import { useEffect, useRef } from "react";
import { Box, Stack, Typography } from "@mui/material";
import type { TapInfo } from "./types.ts";
import { L, pick } from "./i18n.ts";

export type TapListener = (data: ArrayBuffer, frame: number) => void;
/** a tiny pub/sub for tap data, keyed by tap name */
export class TapBus {
  private subs = new Map<string, Set<TapListener>>();
  last = new Map<string, ArrayBuffer>();
  on(name: string, f: TapListener) {
    if (!this.subs.has(name)) this.subs.set(name, new Set());
    this.subs.get(name)!.add(f);
    return () => { this.subs.get(name)!.delete(f); };
  }
  emit(name: string, data: ArrayBuffer, frame: number) {
    this.last.set(name, data);
    this.subs.get(name)?.forEach((f) => f(data, frame));
  }
}

const HIST = 200;         // frames of history in scrolling views
const W = 600;

/** diverging colour: -1 blue, 0 neutral, +1 red */
function div(v: number, dark: boolean): [number, number, number] {
  const x = Math.max(-1, Math.min(1, v));
  const base = dark ? 24 : 250;
  if (x >= 0) return dark ? [base + 231 * x, base + 60 * x, base + 40 * x] : [base, base - 190 * x, base - 200 * x];
  const y = -x;
  return dark ? [base + 40 * y, base + 110 * y, base + 231 * y] : [base - 200 * y, base - 120 * y, base];
}
function hue(code: number): [number, number, number] {
  const h = (code * 0.618034) % 1, s = 0.65, l = 0.55;
  const f = (n: number) => { const k = (n + h * 12) % 12; return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [f(0) * 255, f(8) * 255, f(4) * 255];
}
const isDark = () => matchMedia("(prefers-color-scheme: dark)").matches;

function stats(a: Float32Array) {
  let s = 0, s2 = 0, mn = Infinity, mx = -Infinity, nan = 0;
  for (const v of a) { if (!Number.isFinite(v)) { nan++; continue; } s += v; s2 += v * v; mn = Math.min(mn, v); mx = Math.max(mx, v); }
  const n = a.length - nan, mean = s / Math.max(1, n);
  return { mean, std: Math.sqrt(Math.max(0, s2 / Math.max(1, n) - mean * mean)), min: mn, max: mx, norm: Math.sqrt(s2), nan };
}
const fmt = (v: number) => (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(1) : v.toFixed(3));

function useCanvas(h: number) {
  const ref = useRef<HTMLCanvasElement>(null);
  const el = <canvas ref={ref} width={W} height={h} style={{ width: "100%", height: h, imageRendering: "pixelated", borderRadius: 4, background: "rgba(127,127,127,0.08)" }} />;
  return [ref, el] as const;
}

export function TapView({ info, bus }: { info: TapInfo; bus: TapBus }) {
  const H = info.view === "scalar" ? 70 : info.view === "codes" ? 96 : info.view === "pcm" ? 70 : info.view === "slots" ? 70 : 128;
  const [ref, canvas] = useCanvas(H);
  const text = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const hist: Float32Array[] = [];
    let scale = 1e-6;
    const off = bus.on(info.name, (buf) => {
      const c = ref.current; if (!c) return;
      const g = c.getContext("2d")!;
      const dark = isDark();
      const a = info.dtype === "u32" ? Float32Array.from(new Uint32Array(buf)) : new Float32Array(buf);
      let line = "";
      if (info.view === "text") {                   // host text (code points, 0-terminated)
        const u = new Uint32Array(buf);
        let n = u.indexOf(0); if (n < 0) n = u.length;
        if (text.current) text.current.textContent = String.fromCodePoint(...u.subarray(0, n));
        return;
      } else if (info.view === "scalar") {
        hist.push(a); if (hist.length > HIST) hist.shift();
        const vals = hist.map((x) => x[0]);
        const mn = Math.min(...vals), mx = Math.max(...vals), span = Math.max(1e-9, mx - mn);
        g.clearRect(0, 0, W, H);
        g.strokeStyle = "#1976d2"; g.lineWidth = 2; g.beginPath();
        vals.forEach((v, i) => { const x = (i + HIST - vals.length) * W / (HIST - 1), y = H - 4 - (H - 8) * (v - mn) / span; i ? g.lineTo(x, y) : g.moveTo(x, y); });
        g.stroke();
        line = L(`τώρα ${fmt(a[0])} · εύρος [${fmt(mn)}, ${fmt(mx)}]`, `now ${fmt(a[0])} · range [${fmt(mn)}, ${fmt(mx)}]`) + (info.name === "cv.gate" ? ` · σ(·) = ${(1 / (1 + Math.exp(-a[0]))).toFixed(3)}` : "");
      } else if (info.view === "pcm") {
        g.clearRect(0, 0, W, H);
        g.strokeStyle = dark ? "#90caf9" : "#1565c0"; g.lineWidth = 1; g.beginPath();
        const step = a.length / W;
        for (let x = 0; x < W; x++) {
          let lo = 1, hi = -1;
          for (let i = Math.floor(x * step); i < Math.floor((x + 1) * step); i++) { lo = Math.min(lo, a[i]); hi = Math.max(hi, a[i]); }
          g.moveTo(x + 0.5, H / 2 - hi * H / 2); g.lineTo(x + 0.5, H / 2 - lo * H / 2);
        }
        g.stroke();
        const s = stats(a);
        line = `rms ${(20 * Math.log10(Math.max(1e-9, s.norm / Math.sqrt(a.length)))).toFixed(1)} dBFS · peak ${fmt(Math.max(-s.min, s.max))}`;
      } else if (info.view === "codes") {
        hist.push(a); if (hist.length > HIST) hist.shift();
        const rows = a.length, img = g.createImageData(HIST, rows);
        hist.forEach((col, i) => {
          const x = i + HIST - hist.length;
          for (let r = 0; r < rows; r++) { const [R, G, B] = hue(col[r]); const o = (r * HIST + x) * 4; img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255; }
        });
        g.imageSmoothingEnabled = false;
        createImageBitmap(img).then((bm) => { g.clearRect(0, 0, W, H); g.drawImage(bm, 0, 0, W, H); });
        line = Array.from(a).join(" ");
      } else if (info.view === "slots") {
        const S = a[0];
        g.clearRect(0, 0, W, H);
        const maxT = Math.max(16, ...Array.from({ length: S }, (_, j) => a[1 + 4 * j] + a[2 + 4 * j]));
        const X = (t: number) => W * Math.log2(1 + Math.max(0, t)) / Math.log2(1 + maxT);
        for (let j = 0; j < S; j++) {
          const ra = a[1 + 4 * j], sz = a[2 + 4 * j], sg = a[3 + 4 * j], par = a[4 + 4 * j];
          const x0 = X(ra), x1 = X(ra + sz);
          g.fillStyle = `rgba(${dark ? "144,202,249" : "25,118,210"},${(1 - sg) * 0.8 + 0.1})`;
          g.fillRect(x0 + 0.5, 8, Math.max(1, x1 - x0 - 1), H - 26);
          if (par < 0) { g.fillStyle = "#d98e04"; g.fillRect(x0 + 0.5, H - 16, Math.max(1, x1 - x0 - 1), 4); }
        }
        g.fillStyle = dark ? "#bbb" : "#555"; g.font = "11px sans-serif";
        for (const t of [1, 4, 16, 64, 256].filter((t) => t <= maxT)) g.fillText(`${t}`, X(t) + 2, H - 2);
        line = L(`${S} slots · ορίζοντας ${maxT.toFixed(0)} καρέ · σκούρο = λίγος θόρυβος (σ), πορτοκαλί = νέο slot`,
                 `${S} slots · horizon ${maxT.toFixed(0)} frames · dark = little noise (σ), orange = new slot`);
      } else {
        // vec: scrolling heatmap (rows = dimensions, folded to ≤128 by max |v|); mat: the current matrix
        let rows: number, cols: number, get: (r: number, c: number) => number;
        if (info.view === "mat") {
          rows = info.shape[0]; cols = info.shape[1];
          // trailing all-zero rows (unused slots) are trimmed
          let used = rows;
          while (used > 1 && a.subarray((used - 1) * cols, used * cols).every((v) => v === 0)) used--;
          rows = used;
          get = (r, c2) => a[r * cols + c2];
        } else {
          hist.push(a); if (hist.length > HIST) hist.shift();
          rows = a.length; cols = HIST;
          get = (r, c2) => { const col = hist[c2 - (HIST - hist.length)]; return col ? col[r] : 0; };
        }
        const R = Math.min(rows, info.view === "mat" ? 128 : 128), C = Math.min(cols, W);
        const s = stats(a);
        scale = Math.max(scale * 0.98, Math.max(Math.abs(s.min), Math.abs(s.max)));
        const img = g.createImageData(C, R);
        for (let y = 0; y < R; y++) {
          const r0 = Math.floor(y * rows / R), r1 = Math.max(r0 + 1, Math.floor((y + 1) * rows / R));
          for (let x = 0; x < C; x++) {
            const c0 = Math.floor(x * cols / C), c1 = Math.max(c0 + 1, Math.floor((x + 1) * cols / C));
            let v = 0;
            for (let r = r0; r < r1; r++) for (let cc = c0; cc < c1; cc++) { const u = get(r, cc); if (Math.abs(u) > Math.abs(v)) v = u; }
            const [Rr, Gg, Bb] = div(v / scale, dark);
            const o = (y * C + x) * 4; img.data[o] = Rr; img.data[o + 1] = Gg; img.data[o + 2] = Bb; img.data[o + 3] = 255;
          }
        }
        createImageBitmap(img).then((bm) => { g.imageSmoothingEnabled = false; g.clearRect(0, 0, W, H); g.drawImage(bm, 0, 0, W, H); });
        line = `${info.view === "mat" ? `${rows}×${cols} · ` : ""}` +
          L(`μέσος ${fmt(s.mean)} · τυπ. απόκλιση ${fmt(s.std)}`, `mean ${fmt(s.mean)} · std ${fmt(s.std)}`) +
          ` · [${fmt(s.min)}, ${fmt(s.max)}] · ‖x‖ ${fmt(s.norm)}` +
          (s.nan ? ` · ⚠ ${s.nan} NaN/Inf` : "");
        if (info.name.endsWith("logits")) {
          const mx = Math.max(...a); let z = 0; for (const v of a) z += Math.exp(v - mx);
          const top = Array.from(a.keys()).sort((i, j) => a[j] - a[i]).slice(0, 5);
          line += " · top: " + top.map((i) => `${i} (${(Math.exp(a[i] - mx) / z * 100).toFixed(0)}%)`).join(", ");
        }
      }
      if (text.current) text.current.textContent = line;
    });
    return off;
  }, [info, bus]);
  return (
    <Box>
      <Stack direction="row" spacing={1} alignItems="baseline">
        <Typography variant="subtitle2" sx={{ fontFamily: "monospace" }}>{info.name}</Typography>
        <Typography variant="caption" color="text.secondary">[{info.shape.join("×")}] {info.dtype}</Typography>
      </Stack>
      <Typography variant="caption" color="text.secondary" component="div">{pick(info.desc)}</Typography>
      {info.view !== "text" && canvas}
      <Typography variant="caption" component="div" ref={text}
        sx={{ fontFamily: "monospace", fontSize: info.view === "text" ? 12 : 11, wordBreak: "break-all", whiteSpace: info.view === "text" ? "pre-wrap" : undefined,
              maxHeight: info.view === "text" ? 260 : undefined, overflowY: "auto" }} />
    </Box>
  );
}
