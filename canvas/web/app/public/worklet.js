// Audio thread: mic -> gain -> noise gate -> 80 ms frames (1920 samples @ 24 kHz) for the encoder
// worker; decoder frames -> jitter buffer -> output volume -> speakers. Reports levels (dBFS) of the
// raw mic, of what the model actually hears, and of the output, so the UI meters show the effect
// of every control.
let FRAME = 1920;               // input frame (hop): 1920 / rate samples
const db = (ms) => 10 * Math.log10(ms + 1e-12);

class Duplex extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inBuf = new Float32Array(FRAME);
    this.inPos = 0;
    this.queue = [];
    this.cur = null;
    this.curPos = 0;
    this.playing = false;
    this.prefill = 3840;         // samples buffered before playback (re)starts (160 ms)
    this.underruns = 0;
    this.running = false;
    this.inGain = 1;             // mic gain (linear)
    this.outVol = 1;             // output volume (linear)
    this.gateDb = -Infinity;     // level (after gain) below which the model hears silence
    this.gateG = 1;              // smoothed gate gain 0..1
    this.holdUntil = 0;
    this.lv = { raw: 0, proc: 0, out: 0, model: 0 };   // peak mean-square per report window
    this.lastLevels = 0;
    this.lastStats = 0;
    this.sample = null;          // Float32Array: test input instead of the mic (then silence)
    this.samplePos = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "ports") {
        this.toEnc = m.toEnc;
        this.fromDec = m.fromDec;
        this.fromDec.onmessage = (ev) => {
          this.queue.push(ev.data);
          while (this.queued() > 23040) this.queue.shift();   // never let output lag grow (> 960 ms)
        };
      } else if (m.type === "run") {
        this.running = m.on;
        if (m.hop && m.hop !== FRAME) { FRAME = m.hop; this.inBuf = new Float32Array(FRAME); }
        this.queue = []; this.cur = null; this.playing = false; this.inPos = 0;
        this.sample = m.sample || null; this.samplePos = 0;
      } else if (m.type === "params") {
        if (m.inGain !== undefined) this.inGain = m.inGain;
        if (m.outVol !== undefined) this.outVol = m.outVol;
        if (m.gateDb !== undefined) this.gateDb = m.gateDb;
      }
    };
  }

  queued() { let n = 0; for (const q of this.queue) n += q.length; return n; }

  process(inputs, outputs) {
    const out = outputs[0][0];
    let raw = inputs[0] && inputs[0][0];
    let sampleBlock = null;
    if (this.sample) {                       // test mode: the sample (then silence) is the input
      sampleBlock = new Float32Array(out.length);
      const left = this.sample.length - this.samplePos;
      if (left > 0) sampleBlock.set(this.sample.subarray(this.samplePos, this.samplePos + Math.min(left, out.length)));
      this.samplePos += out.length;
      raw = sampleBlock;
    }

    // ---- input: gain + gate, then cut into frames
    if (raw && raw.length) {
      const n = raw.length;
      const x = new Float32Array(n);
      let sRaw = 0, sIn = 0;
      for (let k = 0; k < n; k++) {
        sRaw += raw[k] * raw[k];
        x[k] = raw[k] * this.inGain;
        sIn += x[k] * x[k];
      }
      if (this.gateDb > -Infinity) {
        if (db(sIn / n) >= this.gateDb) this.holdUntil = currentTime + 0.25;   // 250 ms hold
        const target = currentTime < this.holdUntil ? 1 : 0;
        for (let k = 0; k < n; k++) {
          this.gateG += (target - this.gateG) * (target ? 0.05 : 0.002);   // ~1 ms open, ~20 ms close
          x[k] *= this.gateG;
        }
      } else {
        this.gateG = 1;
      }
      let sProc = 0;
      for (let k = 0; k < n; k++) {
        if (x[k] > 1) x[k] = 1; else if (x[k] < -1) x[k] = -1;
        sProc += x[k] * x[k];
      }
      this.lv.raw = Math.max(this.lv.raw, sRaw / n);
      this.lv.proc = Math.max(this.lv.proc, sProc / n);

      if (this.running) {
        let i = 0;
        while (i < n) {
          const c = Math.min(n - i, FRAME - this.inPos);
          this.inBuf.set(x.subarray(i, i + c), this.inPos);
          this.inPos += c; i += c;
          if (this.inPos === FRAME) {
            const f = this.inBuf.slice();
            this.toEnc.postMessage(f, [f.buffer]);
            this.inPos = 0;
          }
        }
      }
    }

    // ---- output: jitter buffer + volume
    if (!this.running) {
      out.fill(0);
    } else {
      if (!this.playing && this.queued() >= this.prefill) this.playing = true;
      for (let i = 0; i < out.length; i++) {
        if (!this.cur || this.curPos >= this.cur.length) {
          this.cur = this.playing ? this.queue.shift() : null;
          this.curPos = 0;
          if (!this.cur) {
            if (this.playing) this.underruns++;
            this.playing = false;
            out.fill(0, i);
            break;
          }
        }
        out[i] = this.cur[this.curPos++] * this.outVol;
      }
      let sModel = 0;
      for (let k = 0; k < out.length; k++) sModel += out[k] * out[k];
      this.lv.model = Math.max(this.lv.model, sModel / out.length);
      if (sampleBlock) for (let k = 0; k < out.length; k++) out[k] += 0.7 * sampleBlock[k] * this.outVol;
      let sOut = 0;
      for (let k = 0; k < out.length; k++) sOut += out[k] * out[k];
      this.lv.out = Math.max(this.lv.out, sOut / out.length);
    }

    // ---- reports
    if (currentTime - this.lastLevels > 0.05) {
      this.lastLevels = currentTime;
      this.port.postMessage({ type: "levels", raw: db(this.lv.raw), proc: db(this.lv.proc),
                              out: db(this.lv.out), model: db(this.lv.model), gate: this.gateG });
      this.lv = { raw: 0, proc: 0, out: 0, model: 0 };
    }
    if (currentTime - this.lastStats > 1) {
      this.lastStats = currentTime;
      this.port.postMessage({ type: "stats", queued: this.queue.length, underruns: this.underruns });
    }
    return true;
  }
}

registerProcessor("duplex", Duplex);
