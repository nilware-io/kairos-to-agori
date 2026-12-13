// UI + wiring. Audio path (no main-thread hops):
//   mic -> AudioWorklet --port--> encode worker --port--> model worker --port--> decode worker --port--> AudioWorklet -> speakers
const $ = (id) => document.getElementById(id);
const KINDS = ["encode", "model", "decode"];
const workers = {};
const ready = new Set();
const progress = {};
let ctx, node, micStream, running = false;

function setStatus(t, cls) { $("status").textContent = t; $("status").className = cls || ""; }

// ---- workers and the port chain
const chEnc = new MessageChannel();   // worklet -> encode
const chEM = new MessageChannel();    // encode  -> model
const chMD = new MessageChannel();    // model   -> decode
const chDec = new MessageChannel();   // decode  -> worklet
const ports = {
  encode: [chEnc.port2, chEM.port1],
  model: [chEM.port2, chMD.port1],
  decode: [chMD.port2, chDec.port1],
};

for (const kind of KINDS) {
  const w = new Worker("stage.js?v=c1", { type: "module" });
  workers[kind] = w;
  w.onmessage = (e) => onWorker(e.data);
  w.onerror = (e) => setStatus(`σφάλμα στο ${kind}: ${e.message}`, "bad");
  const [inPort, outPort] = ports[kind];
  w.postMessage({ type: "init", kind, inPort, outPort }, [inPort, outPort]);
}

function onWorker(m) {
  if (m.type === "progress") {
    progress[m.kind] = m;
    const vals = Object.values(progress);
    const got = vals.reduce((a, p) => a + p.got, 0), tot = vals.reduce((a, p) => a + (p.total || p.got), 0);
    $("prog").style.width = `${tot ? (100 * got / tot).toFixed(1) : 0}%`;
    setStatus(`Κατέβασμα μοντέλων… ${(got / 2 ** 20).toFixed(0)} / ${(tot / 2 ** 20).toFixed(0)} MB`);
  } else if (m.type === "ready") {
    ready.add(m.kind);
    if (m.kind === "model") $("ckpt").textContent = `καμβάς (canvas1), βήμα ${m.step}`;
    if (ready.size === KINDS.length) {
      $("prog").style.width = "100%";
      $("start").disabled = false; $("bench").disabled = false; $("sample").disabled = false;
      $("start").textContent = "Έναρξη";
      setStatus("Έτοιμο. Πάτα Έναρξη και μίλα.", "ok");
    } else {
      setStatus(`Αρχικοποίηση… (${[...ready].join(", ")} έτοιμα)`);
    }
  } else if (m.type === "canvas") {
    onCanvas(m);
  } else if (m.type === "stats") {
    $(`s-${m.kind}-mean`).textContent = m.mean.toFixed(1);
    $(`s-${m.kind}-mean`).className = m.mean < 80 ? "ok" : "bad";
    $(`s-${m.kind}-p95`).textContent = m.p95.toFixed(1);
    $(`s-${m.kind}-q`).textContent = m.backlog;
    $(`s-${m.kind}-d`).textContent = m.drops;
  } else if (m.type === "bench") {
    $(`s-${m.kind}-mean`).textContent = `${m.ms.toFixed(1)} (test)`;
    $(`s-${m.kind}-mean`).className = m.ms < 80 ? "ok" : "bad";
    benchDone.push(m);
    if (benchDone.length === KINDS.length) {
      const worst = Math.max(...benchDone.map((b) => b.ms));
      setStatus(worst < 80 ? `Speed test OK: πιο αργό στάδιο ${worst.toFixed(0)} ms < 80 ms` :
                             `Πολύ αργό για realtime: πιο αργό στάδιο ${worst.toFixed(0)} ms > 80 ms`, worst < 80 ? "ok" : "bad");
      $("bench").disabled = false; $("start").disabled = false;
    }
  } else if (m.type === "error") {
    setStatus(`σφάλμα (${m.kind}): ${m.message}`, "bad");
    console.error(m);
  }
}

let benchDone = [];
$("bench").onclick = () => {
  benchDone = [];
  $("bench").disabled = true; $("start").disabled = true;
  setStatus("Speed test (50 frames ανά στάδιο)…");
  for (const k of KINDS) workers[k].postMessage({ type: "bench", n: 50 });
};

// ---- sampling controls
function sendSampling() {
  const temp = +$("temp").value, tempAc = +$("tempAc").value;
  $("tempV").textContent = temp.toFixed(2); $("tempAcV").textContent = tempAc.toFixed(2);
  workers.model.postMessage({ type: "sampling", temp, top_k: 250, temp_ac: tempAc, top_k_ac: 250 });
}
$("temp").oninput = sendSampling;

// ---- mic gain, noise gate, output volume: all applied in the worklet, so the meters show them
const DB_MIN = -80;
const pct = (d) => `${Math.max(0, Math.min(100, (d - DB_MIN) * 100 / -DB_MIN))}%`;
function sendParams() {
  const g = +$("inGain").value, gate = +$("gate").value, vol = +$("vol").value;
  $("inGainV").textContent = `${g > 0 ? "+" : ""}${g} dB`;
  $("gateV").textContent = gate <= -80 ? "off" : `${gate} dB`;
  $("volV").textContent = `${Math.round(vol * 100)}%`;
  $("mGate").style.display = gate <= -80 ? "none" : "block";
  $("mGate").style.left = pct(gate);
  if (node) node.port.postMessage({ type: "params", inGain: 10 ** (g / 20), outVol: vol,
                                    gateDb: gate <= -80 ? -Infinity : gate });
}
for (const id of ["inGain", "gate", "vol"]) $(id).oninput = sendParams;
sendParams();

function onLevels(m) {
  $("mRaw").style.width = pct(m.raw);
  $("mUser").style.width = pct(m.proc);
  $("mUser").className = m.gate < 0.5 ? "lvl gated" : "lvl";
  $("dUser").textContent = m.proc > -100 ? `${m.proc.toFixed(0)} dB` : "–";
  $("mModel").style.width = pct(m.out);
  $("dModel").textContent = m.out > -100 ? `${m.out.toFixed(0)} dB` : "–";
}
$("tempAc").oninput = sendSampling;

// ---- canvas: speak gate + surprise, last 10 s
const HIST = 125, hist = [];
function sendGateThr() {
  const v = +$("gthr").value;
  $("gthrV").textContent = v.toFixed(2);
  workers.model.postMessage({ type: "gate_thr", value: v });
}
$("gthr").oninput = sendGateThr;
function onCanvas(m) {
  const thr = +$("gthr").value;
  $("mSpeak").style.width = `${(100 * m.gate).toFixed(0)}%`;
  $("mSpeak").className = m.gate > thr ? "lvl" : "lvl gated";
  $("dSpeak").textContent = m.gate.toFixed(2);
  $("mSurp").style.width = `${Math.min(100, 50 * m.surprise).toFixed(0)}%`;
  $("dSurp").textContent = m.surprise.toFixed(2);
  $("nSlots").textContent = m.slots;
  hist.push(m); if (hist.length > HIST) hist.shift();
  const c = $("chart"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.documentElement);
  g.fillStyle = css.getPropertyValue("--line"); g.fillRect(0, H * (1 - thr) - 0.5, W, 1);
  const line = (key, scale, color) => {
    g.strokeStyle = color; g.lineWidth = 1.5; g.beginPath();
    hist.forEach((h, i) => { const x = (i + HIST - hist.length) * W / (HIST - 1), y = H * (1 - Math.min(1, h[key] * scale));
                             i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  };
  line("surprise", 0.5, "#d98e04");
  line("gate", 1, css.getPropertyValue("--accent"));
}

// ---- audio (graph built once; ports can only be transferred to the worklet once)
let src;
async function setupAudio() {
  ctx = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
  await ctx.audioWorklet.addModule("worklet.js?v=c1");
  node = new AudioWorkletNode(ctx, "duplex", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
  node.port.postMessage({ type: "ports", toEnc: chEnc.port1, fromDec: chDec.port2 }, [chEnc.port1, chDec.port2]);
  node.port.onmessage = (e) => {
    if (e.data.type === "levels") onLevels(e.data);
    else if (e.data.type === "stats") $("play").textContent = `buffer ${e.data.queued} frames, underruns ${e.data.underruns}`;
  };
  node.connect(ctx.destination);
  sendParams();
}

let samplePcm = null;
async function loadSample() {
  if (!samplePcm) {
    const r = await fetch("assets/sample_user.i16?v=c1");
    if (!r.ok) throw new Error(`sample: HTTP ${r.status}`);
    const i16 = new Int16Array(await r.arrayBuffer());
    samplePcm = Float32Array.from(i16, (x) => x / 32768);
  }
  return samplePcm;
}

// useSample: feed a held-out training-style user recording instead of the microphone
async function start(useSample = false) {
  $("start").disabled = true; $("sample").disabled = true;
  try {
    if (!ctx) await setupAudio();
    await ctx.resume();
    let sample = null;
    if (useSample) {
      sample = (await loadSample()).slice();
    } else {
      const aec = $("aec").checked;
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: aec, noiseSuppression: aec, autoGainControl: true },
      });
      src = ctx.createMediaStreamSource(micStream);
      src.connect(node);
    }
    for (const k of KINDS) workers[k].postMessage({ type: "reset" });
    sendSampling(); sendGateThr(); hist.length = 0;
    node.port.postMessage({ type: "run", on: true, sample }, sample ? [sample.buffer] : []);
    running = true;
    $("start").textContent = "Τέλος"; $("start").className = "stop"; $("start").disabled = false;
    $("bench").disabled = true;
    setStatus(useSample ? "Παίζει δείγμα χρήστη (ιστορία + ερωτήσεις, 58 s) αντί για το μικρόφωνο…"
                        : "Ακούει… πες μια σύντομη ιστορία («Μια φορά κι έναν καιρό…»), σταμάτα, μετά κάνε ερωτήσεις.", "ok");
  } catch (err) {
    setStatus(`Δεν ξεκίνησε: ${err.message}. (Χρειάζεται https ή localhost, και Chrome/Edge.)`, "bad");
    $("start").disabled = false; $("sample").disabled = false;
  }
}

function stop() {
  running = false;
  node.port.postMessage({ type: "run", on: false });
  src && src.disconnect(); src = null;
  micStream && micStream.getTracks().forEach((t) => t.stop()); micStream = null;
  $("sample").disabled = false;
  $("start").textContent = "Έναρξη"; $("start").className = ""; $("bench").disabled = false;
  setStatus("Σταμάτησε. Η επόμενη έναρξη ξεκινά νέα συνομιλία.");
}

$("start").onclick = () => (running ? stop() : start(false));
$("sample").onclick = () => { if (!running) start(true); };
