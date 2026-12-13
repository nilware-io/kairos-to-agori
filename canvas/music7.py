"""
Music for the ear (stage E0): the two family archives of KAIROS Υ7Α ("A" and "B"), read and decoded on demand,
never copied or expanded on disk (the KAIROS rule of 4/12/2026). The ~/projects/kairos modules are imported, not
modified: upsilon7alpha_audio (MPEG frame index + segment decoding) and upsilon7alpha_dedomena (the private
label -> index mapping and the frozen held-out part of B, which is excluded here so KAIROS's tests stay clean).

Nothing per file reaches this repository or the logs: the code knows only the labels A and B, and file
positions/paths stay inside the process.

Symbols: music has no phones or letters. Music has its own four symbols (Στεφ, 14/12/2026, replacing the earlier
"·"): ♩ (U+2669), ♪ (U+266A), ♫ (U+266B), ♬ (U+266C), chosen by how long the music has lasted so far (as the ear
heard it: from the start of the crop), and emitted repeatedly. Class k of an event at time t (s):
k = number of NOTE_EDGES <= t, i.e. by default ♩ [0, 1) s, ♪ [1, 3), ♫ [3, 8), ♬ >= 8 s (--music_note_edges).
Where the events sit is an option (--music_sym):
  period  (default; Στεφ 13/12/2026: "μάλλον περιοδικά η καλύτερη επιλογή") one note every --music_period s
          (default PERIOD = 0.5 s), from a random phase per crop
  onset   one note per detected onset (spectral flux, min gap MIN_GAP): rhythm in the symbol stream
  segment one note at the start of each music crop
MIT license.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

KAIROS = Path.home() / "projects/kairos/kairos"
SR = 24000
MIN_GAP = 0.10        # s between onset notes
PERIOD = 0.5
NOTES = ("♩", "♪", "♫", "♬")
NOTE_EDGES = (1.0, 3.0, 8.0)  # s of music heard so far: ♩ | ♪ | ♫ | ♬
HOP = 240             # 10 ms at 24 kHz, onset detection
VAL_MOD = 50          # files with sha256 % VAL_MOD == 0 are our own val (2%)


def _kairos():
    if str(KAIROS) not in sys.path:
        sys.path.insert(0, str(KAIROS))
    import upsilon7alpha_audio as A  # noqa: E402
    import upsilon7alpha_dedomena as D  # noqa: E402
    return A, D


def onsets(y: np.ndarray, sr: int = SR, min_gap: float = MIN_GAP) -> np.ndarray:
    """Onset times (s) of mono y: half-wave rectified log-spectral flux, adaptive median threshold, peak picking."""
    n = 1024
    if len(y) < n + HOP:
        return np.zeros(0)
    fr = np.lib.stride_tricks.sliding_window_view(y, n)[::HOP] * np.hanning(n)
    S = np.log1p(100 * np.abs(np.fft.rfft(fr, axis=-1)))
    fl = np.maximum(S[1:] - S[:-1], 0).sum(-1)
    fl = np.concatenate([[0], fl])
    k = 25
    pad = np.pad(fl, (k, k), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), -1)[: len(fl)]
    thr = med + 0.5 * fl.std() + 1e-6
    pk = np.where((fl > thr) & (fl >= np.roll(fl, 1)) & (fl >= np.roll(fl, -1)))[0]
    out, last = [], -1e9
    for i in pk:
        t = (i * HOP + n / 2) / sr
        if t - last >= min_gap:
            out.append(t); last = t
    return np.array(out)


def note_class(t, edges=NOTE_EDGES):
    """0..3 = ♩ ♪ ♫ ♬ for events at times t (s of music heard so far)"""
    return np.searchsorted(np.asarray(edges), np.asarray(t), side="right")


def symbol_times(y, mode: str, dur: float, period: float = PERIOD, rng=None):
    if mode == "onset":
        return onsets(y)
    if mode == "segment":
        return np.array([0.0])
    if mode == "period":
        ph = float(rng.uniform(0, period)) if rng is not None else 0.0
        return np.arange(ph, dur - 1e-6, period)
    raise ValueError(mode)


class Music:
    """Random crops from A and B (minus B's frozen held-out part). split 'train' or 'val' (our own 2%)."""

    def __init__(self, split: str, dur: float, mix=(("A", 0.85), ("B", 0.15)), sym="period", seed=0, period=PERIOD):
        A, D = _kairos()
        self.dur, self.sym, self.split, self.period = dur, sym, split, period
        hold_B = D.load_holdout_B()
        self.colls, self.files, self.w = [], [], []
        stats = {}
        for lab, frac in mix:
            c = A.Collection(D.coll(lab))
            keep = [i for i, f in enumerate(c.files)
                    if f["seconds"] > dur + 1 and not (lab == "B" and i in hold_B)
                    and ((int(f["sha256"], 16) % VAL_MOD == 0) == (split == "val"))]
            sec = np.array([c.files[i]["seconds"] for i in keep])
            self.colls.append(c); self.files.append(keep); self.w.append((frac, sec / sec.sum()))
            stats[lab] = {"files": len(keep), "hours": round(float(sec.sum()) / 3600, 2)}
        self.stats = stats
        self.rng = np.random.default_rng(seed)

    def crop(self, rng=None):
        """-> (mono float32 at 24 kHz, len = dur*SR; symbol times in s)"""
        rng = rng or self.rng
        for _ in range(20):
            k = 0 if rng.random() < self.w[0][0] / sum(w[0] for w in self.w) else 1
            c, keep, (_, p) = self.colls[k], self.files[k], self.w[k]
            i = keep[int(rng.choice(len(keep), p=p))]
            f = c.files[i]
            t0 = float(rng.uniform(0, f["seconds"] - self.dur - 0.5))
            x = c.seconds(i, t0, self.dur + 0.1).mean(1)
            y = resample_poly(x, 1, 2) if f["sr"] == 48000 else resample_poly(x, 80, 147)
            y = y[: int(self.dur * SR)].astype(np.float32)
            if len(y) < int(self.dur * SR) or np.sqrt((y ** 2).mean()) < 1e-3:
                continue
            y *= 10 ** (rng.uniform(-6, 3) / 20)
            np.clip(y, -1, 1, out=y)
            return y, symbol_times(y, self.sym, self.dur, self.period, rng)
        raise RuntimeError("no usable music crop in 20 tries")


class MusicStream(torch.utils.data.IterableDataset):
    """Background decoding: yields lists of crops (one batch each). Each worker opens its own index."""

    def __init__(self, split, dur, bs, sym, seed, mix, period=PERIOD):
        self.a = (split, dur, sym, mix, period)
        self.bs, self.seed = bs, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        split, dur, sym, mix, period = self.a
        m = Music(split, dur, mix=mix, sym=sym, period=period)
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        while True:
            yield [m.crop(rng) for _ in range(self.bs)]


def mix_arg(s: str):
    out = []
    for part in s.split(","):
        lab, w = part.split(":")
        out.append((lab, float(w)))
    return tuple(out)


def sha_short(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


if __name__ == "__main__":       # smoke: aggregate counts only
    m = Music("train", 15.0)
    v = Music("val", 15.0)
    print(json.dumps({"train": m.stats, "val": v.stats}))
    import time
    t = time.time()
    n = []
    for _ in range(8):
        y, ts = m.crop()
        n.append(len(ts) / 15.0)
    print(f"8 crops in {time.time() - t:.2f}s; notes per s: {np.round(n, 1).tolist()}")
