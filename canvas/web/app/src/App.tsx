import { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert, AppBar, Box, Button, Card, CardContent, Chip, Container, FormControl, FormControlLabel, InputLabel,
  LinearProgress, Link, MenuItem, Select, Slider, Stack, Switch, Tab, Table, TableBody, TableCell, TableHead, TableRow,
  Tabs, Toolbar, Typography, Dialog, DialogTitle, DialogContent, DialogContentText, DialogActions,
} from "@mui/material";
import { clearAll, downloadToStore, learnedBytes, loadManifest, missing, prune, resetLearned, stored, weightsFor, type Manifest } from "./store.ts";
import { CodedError, L, detectLang, errText, lang, num, pick, type LangSetting } from "./i18n.ts";
import { DebugPanel } from "./DebugPanel.tsx";
import { HSlider } from "./HSlider.tsx";
import { Docs } from "./Docs.tsx";
import { TapBus } from "./TapViews.tsx";
import { Audio, KINDS, Pipeline } from "./pipeline.ts";
import type { Backend, Kind, MindInfo, ModelId, StageMsg, TapInfo } from "./types.ts";
import { flush, tel } from "./telemetry.ts";
import { asPipeline, isNative, NATIVE_BACKENDS, NativeAudio, NativePipeline } from "./native.ts";

type ModelInfo = { label: string; desc: () => string; gate: boolean; defaultThr: number; rate?: number };
export const MODELS: Record<ModelId, ModelInfo> = {
  r6pre3t2: { label: "to-agori-r6-pre3-t2", desc: () => L("όπως το pre3-t, με μεγαλύτερη προεκπαίδευση σε ελληνικό κείμενο (T2) και πιο αργή μάθηση του νου στους διαλόγους, ώστε να κρατά περισσότερα από το κείμενο — WebGPU ή η εφαρμογή kairos", "like pre3-t, with a longer Greek text pretraining (T2) and a slower mind learning rate on the dialogs, so it keeps more of the text — WebGPU or the kairos app"), gate: true, defaultThr: 0.4, rate: 2 },
  r6pre3t: { label: "to-agori-r6-pre3-t", desc: () => L("όπως το pre3, αλλά ο νους πρώτα προεκπαιδευμένος σε ελληνικό κείμενο (93M χαρακτήρες) — WebGPU ή η εφαρμογή kairos", "like pre3, but the mind first pretrained on Greek text (93M characters) — WebGPU or the kairos app"), gate: true, defaultThr: 0.4, rate: 2 },
  r6pre3: { label: "to-agori-r6-pre3", desc: () => L("ο νους σε 7× περισσότερους διαλόγους (386 νέοι καθημερινοί διάλογοι, κριμένοι από γλωσσικό μοντέλο), με το αυτί του pre2 — WebGPU ή η εφαρμογή kairos", "the mind on 7× more dialogs (386 new everyday dialogs, judged by a language model), with the pre2 ear — WebGPU or the kairos app"), gate: true, defaultThr: 0.4, rate: 2 },
  r6pre2: { label: "to-agori-r6-pre2", desc: () => L("το αυτί μαθαίνει ελληνικά (FLEURS και συνθετική φωνή), νότες ανά καρέ, και ο νους σε διαλόγους με τη φωνή πάνω από τον θόρυβο, τη φωνή του αγοριού και μουσική · άνω τελεία για τη σιωπή — WebGPU ή η εφαρμογή kairos", "the ear learns Greek (FLEURS and synthetic voices), per-frame notes, and the mind on dialogs with the voice above the noise, the boy's own voice and music · άνω τελεία for silence — WebGPU or the kairos app"), gate: true, defaultThr: 0.4, rate: 2 },
  r6pre1: { label: "to-agori-r6-pre1", desc: () => L("προεπισκόπηση του σταδίου B: ο νους εκπαιδευμένος σε διαλόγους (περιμένει, σκοπεύει, σκέψεις, άνω τελεία · για τη σιωπή) πάνω στο αυτί του r6 και στη φωνή του canvas3 (παγωμένα) — WebGPU ή η εφαρμογή kairos", "stage-B preview: the mind trained on dialogs (expects, intends, thoughts, άνω τελεία · for silence) on the r6 ear and the canvas3 voice (both frozen) — WebGPU or the kairos app"), gate: true, defaultThr: 0.4, rate: 2 },
  r6pre0: { label: "to-agori-r6-pre0", desc: () => L("προεπισκόπηση του r6: το αυτί του r6 (ελληνικά + αγγλικά + μουσική ♩ ♪ ♫ ♬, στο μέσο της προεκπαίδευσης με μουσική) και ο νους, πάνω στη φωνή του canvas3· ο νους ακόμα δεν οδηγεί τη φωνή — μόνο WebGPU", "r6 preview: the r6 ear (Greek + English + music ♩ ♪ ♫ ♬, midway through music pretraining) and the mind, on the canvas3 voice; the mind does not drive the voice yet — WebGPU only"), gate: true, defaultThr: 0.4, rate: 2 },
  canvas5: { label: "canvas5", desc: () => L("καμβάς canvas3 + φωνητικό μυαλό (κορμός Υ6Φ, εσωτερικές σκέψεις), καρέ 40 ms — μόνο WebGPU", "canvas3 canvas + phonetic mind (Υ6Φ trunk, inner thoughts), 40 ms frames — WebGPU only"), gate: true, defaultThr: 0.01, rate: 2 },
  canvas3: { label: "canvas3", desc: () => L("καμβάς με χρόνο, καρέ 40 ms (πολυφασικό Mimi ×2) — μόνο WebGPU", "canvas with time, 40 ms frames (polyphase Mimi ×2) — WebGPU only"), gate: true, defaultThr: 0.4, rate: 2 },
  canvas2: { label: "canvas2", desc: () => L("καμβάς, fine-tune σε παιδικούς διαλόγους (24.6M)", "canvas, fine-tuned on child dialogs (24.6M)"), gate: true, defaultThr: 0.4 },
  canvas1: { label: "canvas1", desc: () => L("καμβάς, βασικό (24.6M)", "canvas, base (24.6M)"), gate: true, defaultThr: 0.5 },
  poc1: { label: "poc1", desc: () => L("RQ-Transformer (68.7M), μοντέλο μόνο σε WASM", "RQ-Transformer (68.7M), model stage WASM only"), gate: false, defaultThr: 0.5 },
};
const MODEL_ORDER: ModelId[] = ["r6pre3t2", "r6pre3t", "r6pre3", "r6pre2", "r6pre1", "r6pre0", "canvas5", "canvas3", "canvas2", "canvas1", "poc1"];
const hasGpu = typeof navigator !== "undefined" && !!(navigator as any).gpu;

/** a decision is an option with a default: persisted settings */
const QS = new URLSearchParams(location.search);
function useSetting<T>(key: string, def: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    const q = QS.get(key);   // URL override (?model=canvas1&backend=wasm), not persisted
    if (q !== null) { try { return JSON.parse(q); } catch { return q as unknown as T; } }
    try { const s = localStorage.getItem("kairos." + key); return s === null ? def : JSON.parse(s); } catch { return def; }
  });
  return [v, (x: T) => { setV(x); localStorage.setItem("kairos." + key, JSON.stringify(x)); tel("setting", { key, value: x as unknown }); }];
}

type Stat = { mean?: number; p95?: number; backlog?: number; drops?: number; bench?: number };
const DB_MIN = -80;
const pct = (d: number) => Math.max(0, Math.min(100, (d - DB_MIN) * 100 / -DB_MIN));

function Meter({ label, value, text, muted, color }: { label: string; value: number; text: string; muted?: boolean; color?: "primary" | "secondary" | "warning" }) {
  return (
    <Stack direction="row" alignItems="center" spacing={1}>
      <Typography variant="body2" sx={{ width: 110, flexShrink: 0 }}>{label}</Typography>
      <LinearProgress variant="determinate" value={value} color={color ?? "primary"}
        sx={{ flex: 1, height: 10, borderRadius: 5, opacity: muted ? 0.35 : 1, "& .MuiLinearProgress-bar": { transition: "none" } }} />
      <Typography variant="caption" sx={{ width: 56, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{text}</Typography>
    </Stack>
  );
}

function Labeled({ label, value, children }: { label: string; value: string; children: React.ReactNode }) {
  return (
    <Box>
      <Stack direction="row" justifyContent="space-between"><Typography variant="body2">{label}</Typography>
        <Typography variant="body2" color="text.secondary">{value}</Typography></Stack>
      {children}
    </Box>
  );
}

function MindRow({ label, text }: { label: string; text: string }) {
  return (
    <Stack direction="row" spacing={1} alignItems="baseline">
      <Typography variant="caption" color="text.secondary" sx={{ minWidth: 120 }}>{label}</Typography>
      <Typography variant="body2" sx={{ fontFamily: "monospace", wordBreak: "break-all" }}>{text || "–"}</Typography>
    </Stack>
  );
}

export default function App({ langSet, setLangSet }: { langSet: LangSetting; setLangSet: (l: LangSetting) => void }) {
  const [model, setModel] = useSetting<ModelId>("model10", "r6pre3t");     // new key: the new default applies to everyone once
  // the native app (native.ts) has its own backends and setting key
  const [backend, setBackend] = useSetting<Backend>(isNative ? "nbackend" : "backend", isNative ? NATIVE_BACKENDS[0].value : hasGpu ? "webgpu" : "wasm");
  const [temp, setTemp] = useSetting("temp", 0.8);
  const [tempAc, setTempAc] = useSetting("tempAc", 0.7);
  const [thrBy, setThrBy] = useSetting<Record<string, number>>("gthr", {});
  const thr = thrBy[model] ?? MODELS[model].defaultThr;
  const [inGain, setInGain] = useSetting("inGain", 0);
  const [gateDb, setGateDb] = useSetting("gateDb", -80);
  const [vol, setVol] = useSetting("vol", 1);
  const [aec, setAec] = useSetting("aec", true);

  const [status, setStatus] = useState<{ text: () => string; sev: "info" | "success" | "error" | "warning" }>({ text: () => L("Φόρτωση…", "Loading…"), sev: "info" });
  const [prog, setProg] = useState(0);
  const [ready, setReady] = useState<Partial<Record<Kind, { backend: Backend; loadMs: number }>>>({});
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState<Partial<Record<Kind, Stat>>>({});
  const [levels, setLevels] = useState({ raw: -100, proc: -100, out: -100, model: -100, gate: 1 });
  const [canvasNow, setCanvasNow] = useState<{ gate: number; surprise: number; slots: number; soon: number; mind?: MindInfo }>({ gate: 0, surprise: 0, slots: 0, soon: -1 });
  const [mindOpts, setMindOpts] = useSetting("mindOpts", { blankPen: 4, thoughtThr: 0 });
  const gateAgg = useRef({ n: 0, sum: 0, max: 0, heard: 0, thoughts: 0 });
  const heardLog = useRef<{ other: string[]; self: string[]; thoughts: string[] }>({ other: [], self: [], thoughts: [] });
  const [play, setPlay] = useState("");
  const [tab, setTab] = useSetting<"talk" | "debug" | "docs">("tab", "talk");
  const [tapActive, setTapActive] = useSetting<string[]>("taps", []);
  const [tapEvery, setTapEvery] = useSetting("tapEvery", 1);
  const [tapLists, setTapLists] = useState<Partial<Record<Kind, TapInfo[]>>>({});
  const [tapFrames, setTapFrames] = useState<Partial<Record<Kind, number>>>({});
  const bus = useMemo(() => new TapBus(), []);
  const tapSeen = useRef(new Set<Kind>());

  const audio = useMemo(() => (isNative ? new NativeAudio() : new Audio()), []);
  const pipe = useRef<Pipeline | null>(null);
  const attached = useRef(false);
  const hist = useRef<{ gate: number; surprise: number }[]>([]);
  const chart = useRef<HTMLCanvasElement>(null);
  const progress = useRef<Record<string, { got: number; total: number }>>({});
  const bench = useRef<Partial<Record<Kind, number>>>({});
  const allReady = KINDS.every((k) => ready[k]);

  // weights: on the device already, or fetched only after the user asks (and chooses whether to keep them)
  const [need, setNeed] = useState<{ model: ModelId; bytes: number; man: Manifest; local?: boolean } | null>(null);
  const [askStore, setAskStore] = useState(false);
  const [consent, setConsent] = useState<{ model: ModelId; store: boolean } | null>(null);
  const [storedBytes, setStoredBytes] = useState(0);
  const [learned, setLearned] = useState(0);
  const [askReset, setAskReset] = useState(false);
  const [quota, setQuota] = useState<{ usage: number; quota: number } | null>(null);
  const refreshStored = () => {
    stored().then((s) => setStoredBytes(s.total)).catch(() => {});
    learnedBytes().then(setLearned).catch(() => {});
    navigator.storage?.estimate?.().then((e) => setQuota({ usage: e.usage ?? 0, quota: e.quota ?? 0 })).catch(() => {});
  };
  const pageBase = new URL(".", document.baseURI).href;

  // (re)build the pipeline whenever model or backend changes
  useEffect(() => {
    setReady({}); setStats({}); setProg(0); progress.current = {}; setTapLists({}); setNeed(null);
    let p: Pipeline | null = null, dead = false;
    (async () => {
      const man = await loadManifest(pageBase);
      prune(pageBase, man).then((f) => { if (f) tel("store_prune", { freed: f }); refreshStored(); }).catch(() => {});
      const miss = await missing(pageBase, weightsFor(model), man);
      if (dead) return;
      const ok = consent?.model === model;
      if (miss.length && !ok && !QS.get("auto")) {
        const bytes = miss.reduce((a, m) => a + m.bytes, 0);
        setNeed({ model, bytes, man });
        setStatus({ text: () => L(`Το ${model} δεν είναι αποθηκευμένο σε αυτή τη συσκευή: χρειάζεται λήψη ${num(bytes / 2 ** 20)} MB.`,
                            `${model} is not stored on this device: it needs a ${num(bytes / 2 ** 20)} MB download.`), sev: "info" });
        tel("store_need", { model, bytes, missing: miss.map((m) => m.rel) });
        return;
      }
      if (!miss.length && !ok && !QS.get("auto")) {
        // stored on the device: still nothing loads until the user asks (memory, battery, GPU)
        setNeed({ model, bytes: 0, man, local: true });
        setStatus({ text: () => L(`Το ${model} είναι αποθηκευμένο σε αυτή τη συσκευή. Πάτα «Φόρτωση» για να ξεκινήσει.`,
                                  `${model} is stored on this device. Press “Load” to start it.`), sev: "info" });
        return;
      }
      setStatus({ text: () => miss.length ? L(`Λήψη ${model} (${backend})…`, `Downloading ${model} (${backend})…`)
                                    : L(`Φόρτωση ${model} από τη συσκευή (${backend})…`, `Loading ${model} from this device (${backend})…`), sev: "info" });
      const t0 = performance.now();
      const store = (ok ? consent!.store : QS.get("store") !== "0") && (isNative || typeof caches !== "undefined");
      if (miss.length && store) {
        // into the device store first, once, streamed (then every worker just reads it from there)
        try {
          await downloadToStore(pageBase, weightsFor(model), man, (got, tot) => {
            if (dead) return;
            setProg(tot ? 100 * got / tot : 0);
            setStatus({ text: () => L(`Λήψη και αποθήκευση… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`, `Downloading and storing… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`), sev: "info" });
          });
        } catch (e) {
          tel("store_error", { model, message: String((e as Error).message) });
          setStatus({ text: () => L(`Η αποθήκευση απέτυχε (${(e as Error).message}). Δοκίμασε «Μόνο τώρα».`, `Storing failed (${(e as Error).message}). Try “Just this time”.`), sev: "error" });
          setNeed({ model, bytes: miss.reduce((a, m) => a + m.bytes, 0), man }); setConsent(null);
          return;
        }
        if (dead) return;
        refreshStored();
      }
      p = isNative ? asPipeline(new NativePipeline(model, backend, (m: StageMsg) => onMsg(m, t0), { store }))
                   : new Pipeline(model, backend, (m: StageMsg) => onMsg(m, t0), { man, store, parallel: QS.get("parallel") === "1", gpu: QS.get("gpu") });
      pipe.current = p;
      attached.current = false;
      if (audio.node) { p.attach(audio); attached.current = true; }
      tel("pipeline", { model, backend, fromDevice: !miss.length, store });
    })();
    return () => { dead = true; p?.dispose(); if (running) { audio.run(false); audio.stopMic(); setRunning(false); } };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, backend, consent]);

  async function chooseStore(store: boolean) {
    setAskStore(false);
    let persisted = false;
    if (store) persisted = (await navigator.storage?.persist?.().catch(() => false)) ?? false;
    tel("store_choice", { model, store, persisted });
    setConsent({ model, store });
  }

  function onMsg(m: StageMsg, t0: number) {
    if (m.type === "mark") {
      const { type: _t, ...rest } = m; void _t;
      tel("load", rest); flush();                 // at once: if the page dies next, this step is on record
    } else if (m.type === "progress") {
      progress.current[m.kind] = m;
      const v = Object.values(progress.current);
      const got = v.reduce((a, p) => a + p.got, 0), tot = v.reduce((a, p) => a + (p.total || p.got), 0);
      setProg(tot ? 100 * got / tot : 0);
      const local = v.every((p) => (p as { local?: boolean }).local);
      setStatus({ text: () => local ? L(`Φόρτωση από τη συσκευή… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`, `Loading from this device… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`)
                                    : L(`Κατέβασμα… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`, `Downloading… ${num(got / 2 ** 20)} / ${num(tot / 2 ** 20)} MB`), sev: "info" });
    } else if (m.type === "ready") {
      tel("ready", { kind: m.kind, backend: m.backend, info: m.info, loadMs: Math.round(m.loadMs), sinceStart: Math.round(performance.now() - t0) });
      setReady((r) => {
        const n = { ...r, [m.kind]: { backend: m.backend, loadMs: m.loadMs } };
        if (KINDS.every((k) => n[k])) { setProg(100); refreshStored(); setStatus({ text: () => L("Έτοιμο. Πάτα Έναρξη και μίλα.", "Ready. Press Start and talk."), sev: "success" }); }
        return n;
      });
    } else if (m.type === "canvas") {
      setCanvasNow(m);
      gateAgg.current.n++; gateAgg.current.sum += m.gate; gateAgg.current.max = Math.max(gateAgg.current.max, m.gate);
      if (m.mind) { gateAgg.current.heard += m.mind.heard.length; gateAgg.current.thoughts += m.mind.thought ? 1 : 0; }
      if (m.mind) {
        const L = heardLog.current, push = (a: string[], v: string) => { a.push(v); if (a.length > 48) a.shift(); };
        for (const [ch, tk] of m.mind.heard) push(ch === 0 ? L.other : L.self, tk);
        if (m.mind.thought) push(L.thoughts, m.mind.thought);
      }
      hist.current.push(m); if (hist.current.length > 125) hist.current.shift();
      drawChart();
    } else if (m.type === "stats") {
      tel("stats", { kind: m.kind, mean: +m.mean.toFixed(1), p95: +m.p95.toFixed(1), backlog: m.backlog, drops: m.drops, frames: m.frames });
      setStats((s) => ({ ...s, [m.kind]: { ...s[m.kind], mean: m.mean, p95: m.p95, backlog: m.backlog, drops: m.drops } }));
    } else if (m.type === "bench") {
      tel("bench", { kind: m.kind, ms: +m.ms.toFixed(1) });
      bench.current[m.kind] = m.ms;
      setStats((s) => ({ ...s, [m.kind]: { ...s[m.kind], bench: m.ms } }));
      if (KINDS.every((k) => bench.current[k] !== undefined)) {
        const worst = Math.max(...KINDS.map((k) => bench.current[k]!));
        const budget = 80 / (MODELS[model].rate ?? 1);
        setStatus(worst < budget ? { text: () => L(`Speed test OK: πιο αργό στάδιο ${worst.toFixed(0)} ms < ${budget} ms`, `Speed test OK: slowest stage ${worst.toFixed(0)} ms < ${budget} ms`), sev: "success" }
                                 : { text: () => L(`Πολύ αργό για realtime: πιο αργό στάδιο ${worst.toFixed(0)} ms > ${budget} ms`, `Too slow for real time: slowest stage ${worst.toFixed(0)} ms > ${budget} ms`), sev: "warning" });
      }
    } else if (m.type === "taplist") {
      setTapLists((l) => ({ ...l, [m.kind]: m.taps }));
    } else if (m.type === "tap") {
      for (const [n, buf] of Object.entries(m.data)) bus.emit(n, buf, m.frame);
      if (!tapSeen.current.has(m.kind)) {
        tapSeen.current.add(m.kind);
        tel("taps", { kind: m.kind, frame: m.frame, names: Object.keys(m.data), bytes: Object.values(m.data).reduce((a, b) => a + b.byteLength, 0) });
      }
      setTapFrames((f) => ({ ...f, [m.kind]: m.frame }));
    } else if (m.type === "error") {
      tel("error", { kind: m.kind, message: m.message });
      const msg = () => (m.code ? errText(m.code, m.args, lang(), m.message) : pick(m.message));
      setStatus({ text: () => L(`σφάλμα (${m.kind}): ${msg()}`, `error (${m.kind}): ${msg()}`), sev: "error" });
    }
  }

  function drawChart() {
    const c = chart.current; if (!c) return;
    const g = c.getContext("2d")!, W = c.width, H = c.height, h = hist.current, N = 125;
    g.clearRect(0, 0, W, H);
    g.fillStyle = "#8884"; g.fillRect(0, H * (1 - thrRef.current) - 0.5, W, 1);
    const line = (key: "gate" | "surprise", scale: number, color: string) => {
      g.strokeStyle = color; g.lineWidth = 2; g.beginPath();
      h.forEach((v, i) => { const x = (i + N - h.length) * W / (N - 1), y = H * (1 - Math.min(1, v[key] * scale)); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
    };
    line("surprise", 0.5, "#d98e04");
    line("gate", 1, "#1976d2");
  }
  const thrRef = useRef(thr); thrRef.current = thr;

  // ?auto=bench: speed test as soon as everything is loaded (for automated checks)
  useEffect(() => {
    if (!allReady) return;
    if (QS.get("auto") === "bench") runBench();
    if (QS.get("auto") === "sample") start(true);
  }, [allReady]);

  // live parameters
  useEffect(() => { pipe.current?.send("model", { type: "sampling", temp, top_k: 250, temp_ac: tempAc, top_k_ac: 250 }); }, [temp, tempAc, allReady]);
  useEffect(() => { pipe.current?.send("model", { type: "gate_thr", value: thr }); }, [thr, allReady]);
  useEffect(() => { pipe.current?.send("model", { type: "mind_opts", value: mindOpts }); }, [mindOpts, allReady]);
  useEffect(() => { pipe.current?.send("all", { type: "lang", value: lang() }); }, [langSet, allReady]);
  // debug taps: each stage gets the names it owns (a stage with none active does no extra work at all)
  useEffect(() => {
    for (const k of KINDS) {
      const own = new Set((tapLists[k] ?? []).map((t) => t.name));
      pipe.current?.send(k, { type: "taps", active: tapActive.filter((n) => own.has(n)), every: tapEvery });
    }
  }, [tapActive, tapEvery, tapLists, allReady]);
  useEffect(() => { audio.params({ inGain: 10 ** (inGain / 20), outVol: vol, gateDb: gateDb <= -80 ? -Infinity : gateDb }); }, [inGain, vol, gateDb, running]);
  useEffect(() => {
    // level summary for telemetry every ~5 s: does the model actually produce sound?
    let n = 0, maxOut = -200, sumOut = 0, gateOpen = 0, voiced = 0;
    audio.onLevels = (m) => {
      setLevels(m);
      n++; maxOut = Math.max(maxOut, m.model); sumOut += Math.max(m.model, -100); gateOpen += m.gate >= 0.5 ? 1 : 0;
      voiced += m.model > -45 ? 1 : 0;
      if (n >= 100) {
        const ga = gateAgg.current;
        tel("levels", { modelMax: +maxOut.toFixed(1), modelMean: +(sumOut / n).toFixed(1), modelVoiced: +(voiced / n).toFixed(2), inGateOpen: +(gateOpen / n).toFixed(2),
          speakGate: ga.n ? +(ga.sum / ga.n).toFixed(4) : null, speakGateMax: +ga.max.toFixed(4), heard: ga.heard, thoughts: ga.thoughts });
        gateAgg.current = { n: 0, sum: 0, max: 0, heard: 0, thoughts: 0 };
        n = 0; maxOut = -200; sumOut = 0; gateOpen = 0; voiced = 0;
      }
    };
    audio.onPlay = (m) => setPlay(`buffer ${m.queued} frames, underruns ${m.underruns}`);
  }, [audio]);

  async function start(sample: boolean) {
    try {
      await audio.ensure();
      if (!attached.current && pipe.current) { pipe.current.attach(audio); attached.current = true; }
      audio.params({ inGain: 10 ** (inGain / 20), outVol: vol, gateDb: gateDb <= -80 ? -Infinity : gateDb });
      await audio.ctx.resume();
      let pcm: Float32Array | undefined;
      if (sample && audio instanceof NativeAudio) audio.sampleRel = `${model}/sample_user.i16`;   // read natively
      else if (sample) {
        const r = await fetch(new URL(`assets/${model}/sample_user.i16`, document.baseURI).href);
        if (!r.ok) throw new Error(`sample: HTTP ${r.status}`);
        pcm = Float32Array.from(new Int16Array(await r.arrayBuffer()), (x) => x / 32768);
      } else await audio.startMic(aec);
      pipe.current!.send("all", { type: "reset" });
      pipe.current!.send("model", { type: "sampling", temp, top_k: 250, temp_ac: tempAc, top_k_ac: 250 });
      pipe.current!.send("model", { type: "gate_thr", value: thr });
      pipe.current!.send("model", { type: "mind_opts", value: mindOpts });
      heardLog.current = { other: [], self: [], thoughts: [] };
      hist.current = [];
      audio.run(true, pcm, 1920 / (MODELS[model].rate ?? 1));
      setRunning(true);
      tel("start", { sample, model, backend });
      setStatus(sample ? { text: () => L("Παίζει δείγμα χρήστη αντί για το μικρόφωνο…", "Playing a user sample instead of the microphone…"), sev: "success" }
                       : { text: () => L("Ακούει… πες μια σύντομη ιστορία, σταμάτα, μετά κάνε ερωτήσεις.", "Listening… tell a short story (in Greek), pause, then ask questions."), sev: "success" });
    } catch (err) {
      tel("error", { kind: "start", message: String((err as Error).message) });
      const why = () => (err instanceof CodedError ? errText(err.code, err.args) : (err as Error).message);
      setStatus({ text: () => L(`Δεν ξεκίνησε: ${why()}`, `Could not start: ${why()}`), sev: "error" });
    }
  }
  function stop() {
    audio.run(false); audio.stopMic(); setRunning(false);
    tel("stop", {});
    setStatus({ text: () => L("Σταμάτησε. Η επόμενη έναρξη ξεκινά νέα συνομιλία.", "Stopped. The next start begins a new conversation."), sev: "info" });
  }
  function runBench() {
    bench.current = {};
    setStatus({ text: () => L("Speed test (50 frames ανά στάδιο)…", "Speed test (50 frames per stage)…"), sev: "info" });
    pipe.current?.send("all", { type: "bench", n: 50 });
  }

  const info = MODELS[model];
  return (
    // safe areas: as an installed app (PWA) the page runs under the iPhone's status bar / notch / home bar
    <Box sx={{ pb: "calc(32px + env(safe-area-inset-bottom))", pl: "env(safe-area-inset-left)", pr: "env(safe-area-inset-right)" }}>
      <AppBar position="sticky" elevation={0} sx={{ pt: "env(safe-area-inset-top)" }}>
        <Toolbar variant="dense">
          <Typography variant="h6" sx={{ flex: 1 }}>{L("ΚΑΙΡΟΣ · το αγόρι", "KAIROS · the boy")}</Typography>
          {allReady && <Chip size="small" color="secondary" label={KINDS.map((k) => `${k[0]}:${ready[k]!.backend}`).join(" ")} />}
          <Select variant="standard" disableUnderline value={langSet} onChange={(e) => setLangSet(e.target.value as LangSetting)}
            sx={{ ml: 1, color: "inherit", fontSize: 14, "& .MuiSvgIcon-root": { color: "inherit" } }}
            renderValue={(v) => (v === "auto" ? `🌐 ${detectLang().toUpperCase()}` : `🌐 ${String(v).toUpperCase()}`)}>
            <MenuItem value="auto">{L("Αυτόματα", "Automatic")} ({detectLang() === "en" ? "English" : "Ελληνικά"})</MenuItem>
            <MenuItem value="el">Ελληνικά</MenuItem>
            <MenuItem value="en">English (US)</MenuItem>
          </Select>
        </Toolbar>
        <Tabs value={tab} onChange={(_, v) => setTab(v)} textColor="inherit" indicatorColor="secondary" variant="fullWidth">
          <Tab value="talk" label={L("Συνομιλία", "Talk")} />
          <Tab value="debug" label={`${L("Εσωτερικά", "Internals")}${tapActive.length ? ` (${tapActive.length})` : ""}`} />
          <Tab value="docs" label={L("Οδηγός", "Guide")} />
        </Tabs>
      </AppBar>
      {tab === "debug" && <Container maxWidth="md" sx={{ mt: 2 }}>
        <DebugPanel lists={tapLists} bus={bus} active={tapActive} setActive={setTapActive} every={tapEvery} setEvery={setTapEvery}
          running={running} frames={tapFrames} />
      </Container>}
      {tab === "docs" && <Container maxWidth="md" sx={{ mt: 2 }}><Docs lists={tapLists} /></Container>}
      <Container maxWidth="sm" sx={{ mt: 2, display: tab === "talk" ? undefined : "none" }}>
        <Stack spacing={2}>
          <Card variant="outlined"><CardContent><Stack spacing={2}>
            <Stack direction="row" spacing={1}>
              <FormControl size="small" fullWidth>
                <InputLabel>{L("Μοντέλο", "Model")}</InputLabel>
                <Select label={L("Μοντέλο", "Model")} value={model} disabled={running} onChange={(e) => setModel(e.target.value as ModelId)}>
                  <MenuItem value="to-agori-r6" disabled>to-agori-r6 {L("(σε εκπαίδευση: ελληνικά + αγγλικά)", "(in training: Greek + English)")}</MenuItem>
                  {MODEL_ORDER.map((m) => <MenuItem key={m} value={m}>{MODELS[m].label}{m === "r6pre3t" ? L(" (προεπιλογή)", " (default)") : ""}</MenuItem>)}
                </Select>
              </FormControl>
              <FormControl size="small" fullWidth>
                <InputLabel>Backend</InputLabel>
                <Select label="Backend" value={backend} disabled={running} onChange={(e) => setBackend(e.target.value as Backend)}>
                  {isNative ? NATIVE_BACKENDS.map((b) => <MenuItem key={b.value} value={b.value}>{b.label}</MenuItem>) : [
                    <MenuItem key="webgpu" value="webgpu" disabled={!hasGpu}>WebGPU{hasGpu ? "" : L(" (μη διαθέσιμο)", " (unavailable)")}</MenuItem>,
                    <MenuItem key="wasm" value="wasm">WASM (CPU)</MenuItem>]}
                </Select>
              </FormControl>
            </Stack>
            <Typography variant="caption" color="text.secondary">{info.desc()}</Typography>
            <Alert severity={status.sev} sx={{ py: 0 }}>{status.text()}</Alert>
            {need && !need.local && <Button variant="contained" onClick={() => setAskStore(true)}>
              {L(`Λήψη μοντέλου (${num(need.bytes / 2 ** 20)} MB)`, `Download model (${num(need.bytes / 2 ** 20)} MB)`)}
            </Button>}
            {need?.local && <Button variant="contained" onClick={() => { tel("load_local", { model }); setConsent({ model, store: true }); }}>
              {L("Φόρτωση μοντέλου (από τη συσκευή)", "Load model (from this device)")}
            </Button>}
            {!allReady && !need && <LinearProgress variant="determinate" value={prog} />}
            <Dialog open={askStore} onClose={() => setAskStore(false)}>
              <DialogTitle>{L("Αποθήκευση στη συσκευή;", "Keep it on this device?")}</DialogTitle>
              <DialogContent>
                <DialogContentText>
                  {L(`Το μοντέλο (${num((need?.bytes ?? 0) / 2 ** 20)} MB) μπορεί να μείνει αποθηκευμένο στον browser, ώστε την επόμενη φορά να ανοίγει αμέσως και χωρίς δίκτυο. Χωρίς αποθήκευση θα κατέβει ξανά σε κάθε επίσκεψη.`,
                     `The model (${num((need?.bytes ?? 0) / 2 ** 20)} MB) can stay stored in your browser, so it opens instantly next time, even offline. Without storing, it is downloaded again on every visit.`)}
                  {quota && quota.quota > 0 && <><br />{L(`Διαθέσιμος χώρος: ${num((quota.quota - quota.usage) / 2 ** 30, 1)} GB.`, `Available space: ${num((quota.quota - quota.usage) / 2 ** 30, 1)} GB.`)}</>}
                </DialogContentText>
              </DialogContent>
              <DialogActions>
                <Button onClick={() => setAskStore(false)}>{L("Άκυρο", "Cancel")}</Button>
                <Button onClick={() => chooseStore(false)}>{L("Μόνο τώρα", "Just this time")}</Button>
                <Button variant="contained" autoFocus onClick={() => chooseStore(true)}>{L("Αποθήκευση", "Store")}</Button>
              </DialogActions>
            </Dialog>
            <Stack direction="row" spacing={1}>
              <Button variant="contained" color={running ? "error" : "primary"} disabled={!allReady} onClick={() => (running ? stop() : start(false))} sx={{ flex: 2 }}>
                {running ? L("Τέλος", "Stop") : L("Έναρξη", "Start")}
              </Button>
              <Button variant="outlined" disabled={!allReady || running} onClick={() => start(true)} sx={{ flex: 1 }}>{L("Δείγμα", "Sample")}</Button>
              <Button variant="outlined" disabled={!allReady || running} onClick={runBench} sx={{ flex: 1 }}>Speed</Button>
            </Stack>
          </Stack></CardContent></Card>

          <Card variant="outlined"><CardContent><Stack spacing={1}>
            <Meter label={L("μικρόφωνο", "microphone")} value={pct(levels.raw)} text={levels.raw > -100 ? `${levels.raw.toFixed(0)} dB` : "–"} />
            <Meter label={L("ακούει", "hears")} value={pct(levels.proc)} muted={levels.gate < 0.5} text={levels.proc > -100 ? `${levels.proc.toFixed(0)} dB` : "–"} />
            <Meter label={L("Αγόρι", "Boy")} value={pct(levels.model)} color="secondary" text={levels.model > -100 ? `${levels.model.toFixed(0)} dB` : "–"} />
            {info.gate && <>
              <Meter label={L("θέλει να μιλήσει", "wants to speak")} value={100 * canvasNow.gate} muted={canvasNow.gate <= thr} text={canvasNow.gate.toFixed(2)} />
              <Meter label={L("έκπληξη", "surprise")} value={Math.min(100, 50 * canvasNow.surprise)} color="warning" text={canvasNow.surprise.toFixed(2)} />
              {canvasNow.soon >= 0 && <Meter label={L("μιλά σε ≤1 s", "speaks within 1 s")} value={100 * canvasNow.soon} color="secondary" text={canvasNow.soon.toFixed(2)} />}
              <canvas ref={chart} width={600} height={90} style={{ width: "100%", height: 90 }} />
              <Typography variant="caption" color="text.secondary">slots {canvasNow.slots} · {play}</Typography>
            </>}
          </Stack></CardContent></Card>

          {canvasNow.mind && <Card variant="outlined"><CardContent><Stack spacing={1}>
            <Typography variant="subtitle2">{L(`Μυαλό (${MODELS[model].label})`, `Mind (${MODELS[model].label})`)}</Typography>
            <MindRow label={L("ακούει τον άλλο", "hears the other")} text={heardLog.current.other.join(" ")} />
            <MindRow label={L("ακούει τον εαυτό", "hears itself")} text={heardLog.current.self.join(" ")} />
            {model === "r6pre0" && <Typography variant="caption" color="warning.main">{L("pre0: το αυτί είναι εκπαιδευμένο· το «περιμένει», το «σκοπεύει» και οι σκέψεις είναι ακόμα αεκπαίδευτα πάνω στο νέο αυτί (τα εκπαιδεύει το στάδιο B, έρχεται ως pre1)", "pre0: the ear is trained; «expects», «intends» and the thoughts are still untrained on the new ear (stage B trains them, coming as pre1)")}</Typography>}
            <MindRow label={L("περιμένει (άλλος)", "expects (other)")} text={canvasNow.mind.other.join(" ")} />
            <MindRow label={L("σκοπεύει (εγώ)", "intends (self)")} text={canvasNow.mind.self.join(" ")} />
            <MindRow label={L("σκέψεις που έστειλε", "thoughts sent")} text={heardLog.current.thoughts.join(" ") || "–"} />
            <Typography variant="caption" color="text.secondary">
              {L(`γεγονότα ${canvasNow.mind.events} · πύλη σκέψης ${canvasNow.mind.gate.toFixed(2)} (logit) · λεπτομέρειες στα «Εσωτερικά»`,
                 `events ${canvasNow.mind.events} · thought gate ${canvasNow.mind.gate.toFixed(2)} (logit) · details under "Internals"`)}
            </Typography>
            <Labeled label={L("ποινή blank (CTC)", "blank penalty (CTC)")} value={mindOpts.blankPen.toFixed(1)}>
              <HSlider size="small" min={0} max={8} step={0.5} value={mindOpts.blankPen} onChange={(_, v) => setMindOpts({ ...mindOpts, blankPen: v as number })} /></Labeled>
            <Labeled label={L("κατώφλι σκέψης (logit)", "thought threshold (logit)")} value={mindOpts.thoughtThr.toFixed(1)}>
              <HSlider size="small" min={-8} max={4} step={0.5} value={mindOpts.thoughtThr} onChange={(_, v) => setMindOpts({ ...mindOpts, thoughtThr: v as number })} /></Labeled>
          </Stack></CardContent></Card>}

          <Card variant="outlined"><CardContent><Stack spacing={1.5}>
            {info.gate && <Labeled label={L("κατώφλι πύλης", "gate threshold")} value={thr.toFixed(2)}>
              <HSlider size="small" min={0.01} max={0.95} step={0.01} value={thr} onChange={(_, v) => setThrBy({ ...thrBy, [model]: v as number })} /></Labeled>}
            <Labeled label="temp c0" value={temp.toFixed(2)}><HSlider size="small" min={0} max={1.2} step={0.05} value={temp} onChange={(_, v) => setTemp(v as number)} /></Labeled>
            <Labeled label="temp acoustic" value={tempAc.toFixed(2)}><HSlider size="small" min={0} max={1.2} step={0.05} value={tempAc} onChange={(_, v) => setTempAc(v as number)} /></Labeled>
            <Labeled label="mic gain" value={`${inGain > 0 ? "+" : ""}${inGain} dB`}><HSlider size="small" min={-12} max={24} step={1} value={inGain} onChange={(_, v) => setInGain(v as number)} /></Labeled>
            <Labeled label="noise gate" value={gateDb <= -80 ? "off" : `${gateDb} dB`}><HSlider size="small" min={-80} max={-20} step={1} value={gateDb} onChange={(_, v) => setGateDb(v as number)} /></Labeled>
            <Labeled label={L("ένταση εξόδου", "output volume")} value={`${Math.round(vol * 100)}%`}><HSlider size="small" min={0} max={2} step={0.05} value={vol} onChange={(_, v) => setVol(v as number)} /></Labeled>
            <Stack direction="row" spacing={1} alignItems="center">
              <FormControl size="small" sx={{ minWidth: 160 }}>
                <InputLabel>{L("Γλώσσα", "Language")}</InputLabel>
                <Select label={L("Γλώσσα", "Language")} value={langSet} onChange={(e) => setLangSet(e.target.value as LangSetting)}>
                  <MenuItem value="auto">{L("Αυτόματα", "Automatic")} ({detectLang() === "en" ? "English" : "Ελληνικά"})</MenuItem>
                  <MenuItem value="el">Ελληνικά</MenuItem>
                  <MenuItem value="en">English (US)</MenuItem>
                </Select>
              </FormControl>
              <Typography variant="caption" color="text.secondary" sx={{ flex: 1 }}>
                {L(`Αποθηκευμένα στη συσκευή: ${num(storedBytes / 2 ** 20)} MB`, `Stored on this device: ${num(storedBytes / 2 ** 20)} MB`)}
              </Typography>
              <Button size="small" disabled={!storedBytes || running} onClick={async () => { await clearAll(); tel("store_clear", { bytes: storedBytes }); refreshStored(); }}>
                {L("Διαγραφή", "Delete")}
              </Button>
            </Stack>
            <Stack direction="row" spacing={1} alignItems="center">
              <Typography variant="caption" color="text.secondary" sx={{ flex: 1 }}>
                {L(`Ό,τι έχει μάθει σε αυτή τη συσκευή: ${learned ? `${num(learned / 2 ** 20, 1)} MB` : "τίποτα ακόμα (βασικό μοντέλο)"}`,
                   `Learned on this device: ${learned ? `${num(learned / 2 ** 20, 1)} MB` : "nothing yet (base model)"}`)}
              </Typography>
              <Button size="small" color="warning" disabled={running} onClick={() => setAskReset(true)}>{L("Επαναφορά", "Reset")}</Button>
            </Stack>
            <Dialog open={askReset} onClose={() => setAskReset(false)}>
              <DialogTitle>{L("Επαναφορά στο βασικό μοντέλο;", "Reset to the base model?")}</DialogTitle>
              <DialogContent><DialogContentText>
                {L("Σβήνει ό,τι έχει μάθει το αγόρι σε αυτή τη συσκευή από τις συνομιλίες σας. Τα αποθηκευμένα βάρη του μοντέλου μένουν. Δεν αναιρείται.",
                   "Erases everything the boy has learned on this device from your conversations. The stored model weights stay. This cannot be undone.")}
              </DialogContentText></DialogContent>
              <DialogActions>
                <Button onClick={() => setAskReset(false)}>{L("Άκυρο", "Cancel")}</Button>
                <Button color="warning" variant="contained" onClick={async () => { setAskReset(false); await resetLearned(); tel("learned_reset", { bytes: learned }); refreshStored(); }}>
                  {L("Επαναφορά", "Reset")}</Button>
              </DialogActions>
            </Dialog>
            <FormControlLabel control={<Switch checked={aec} onChange={(e) => setAec(e.target.checked)} />} label={L("echo cancellation (για ηχεία)", "echo cancellation (for speakers)")} />
            <Button size="small" variant="outlined" disabled={running} onClick={() => {
              setTemp(0.8); setTempAc(0.7); setInGain(0); setGateDb(-80); setVol(1); setAec(true);
              const t = { ...thrBy }; delete t[model]; setThrBy(t);
              setMindOpts({ blankPen: 4, thoughtThr: 0 });
              tel("settings_reset", { model });
            }}>{L("Επαναφορά προεπιλογών", "Reset to defaults")}</Button>
          </Stack></CardContent></Card>

          <Card variant="outlined"><CardContent>
            <Table size="small">
              <TableHead><TableRow><TableCell>{L("στάδιο", "stage")}</TableCell><TableCell>backend</TableCell><TableCell align="right">ms/frame</TableCell>
                <TableCell align="right">p95</TableCell><TableCell align="right">{L("ουρά", "queue")}</TableCell><TableCell align="right">drops</TableCell></TableRow></TableHead>
              <TableBody>{KINDS.map((k) => {
                const s = stats[k] ?? {}, ms = s.mean ?? s.bench;
                return (<TableRow key={k}><TableCell>{k}</TableCell><TableCell>{ready[k]?.backend ?? "…"}</TableCell>
                  <TableCell align="right" sx={{ color: ms === undefined ? undefined : ms < 80 / (info.rate ?? 1) ? "success.main" : "error.main" }}>
                    {ms === undefined ? "–" : ms.toFixed(1) + (s.mean === undefined ? L(" (δοκιμή)", " (test)") : "")}</TableCell>
                  <TableCell align="right">{s.p95?.toFixed(1) ?? "–"}</TableCell><TableCell align="right">{s.backlog ?? "–"}</TableCell>
                  <TableCell align="right">{s.drops ?? "–"}</TableCell></TableRow>);
              })}</TableBody>
            </Table>
            <Typography variant="caption" color="text.secondary">{L(
              `Κάθε στάδιο πρέπει να μένει κάτω από ${80 / (info.rate ?? 1)} ms (ένα καρέ${(info.rate ?? 1) > 1 ? ` = 80 ms Mimi / ${info.rate} φάσεις` : " Mimi"}).`,
              `Every stage must stay under ${80 / (info.rate ?? 1)} ms (one frame${(info.rate ?? 1) > 1 ? ` = 80 ms Mimi / ${info.rate} phases` : " of Mimi"}).`)}</Typography>
          </CardContent></Card>

          <Typography variant="caption" color="text.secondary" align="center">
            kairos-lite · MIT · Mimi (Kyutai, CC-BY 4.0) · <Link href="https://github.com/kyutai-labs/moshi" target="_blank">moshi</Link>
          </Typography>
        </Stack>
      </Container>
    </Box>
  );
}
