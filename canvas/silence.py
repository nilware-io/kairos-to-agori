"""Silence as the άνω τελεία (U+0387, phonetics.ANO): while a channel is silent, one '·' every PERIOD s.

Each dot is a timed event (ANO, t - PERIOD, t): "the last PERIOD s were silent" (heard: available at t + lat, so
nothing leaks from the future; as a thought / intention: emitted at t0 - lead = "I intend PERIOD s of silence").
The mind sees it with its time and duration like any event (duration injection + time RoPE), so runs of dots
carry how long the silence has lasted. Used on all sides: the ear (grapheme tier CTC targets), the mind's inflows
(heard other / self), outflows (thoughts to the cortex) and inner state (expected other / intended self).

Options (a decision is an option with a default): period 0.5 s; phase "gap" (first dot PERIOD after the
silence starts: pauses shorter than PERIOD get none) or "grid" (absolute multiples of PERIOD).
"""
import numpy as np

import phonetics as P

PERIOD = 0.5


def dots(spans, lo: float, hi: float, period: float = PERIOD, phase: str = "gap") -> list[tuple[int, float, float]]:
    """spans: (t0, t1) of one channel's speech events (any tier, any order) -> [(ANO, t - period, t)] for every
    silent stretch of [lo, hi]; a dot needs the whole (t - period, t] silent."""
    if period <= 0:
        return []
    sp = sorted((max(lo, a), min(hi, b)) for a, b in spans if b > lo and a < hi)
    out, cur = [], lo
    for a, b in sp + [(hi, hi)]:
        if a > cur:
            t = cur + period if phase == "gap" else (np.floor(cur / period + 1e-9) + 1) * period
            if phase != "gap" and t - period < cur - 1e-9:
                t += period
            while t <= a + 1e-9:
                out.append((P.ANO, float(round(t - period, 4)), float(round(t, 4))))
                t += period
        cur = max(cur, b)
    return out


def with_dots(ev: np.ndarray, lo: float, hi: float, c_tok: int, c_t0: int, c_t1: int, period=PERIOD, phase="gap",
              extra=None) -> np.ndarray:
    """ev: rows of one channel; returns ev + dot rows (other columns from `extra(t0, t1)` or 0), sorted by t0"""
    d = dots(ev[:, [c_t0, c_t1]].tolist() if len(ev) else [], lo, hi, period, phase)
    if not d:
        return ev
    rows = np.zeros((len(d), ev.shape[1]), ev.dtype)
    for k, (tok, t0, t1) in enumerate(d):
        if extra is not None:
            rows[k] = extra(t0, t1)
        rows[k, c_tok], rows[k, c_t0], rows[k, c_t1] = tok, t0, t1
    out = np.concatenate([ev, rows])
    return out[np.argsort(out[:, c_t0], kind="stable")]


if __name__ == "__main__":
    print(dots([(0.3, 0.9), (1.0, 1.5), (2.8, 3.0)], 0.0, 4.0))
    print(dots([(0.3, 0.9), (1.0, 1.5), (2.8, 3.0)], 0.0, 4.0, phase="grid"))


CFG = {"period": PERIOD, "phase": "gap"}        # set once per run by configure(); 0 = off


def add_args(p):
    p.add_argument("--silence_period", type=float, default=PERIOD, help="άνω τελεία every this many s of silence (0 = off)")
    p.add_argument("--silence_phase", default="gap", choices=("gap", "grid"), help="first dot PERIOD after the silence starts, or on the absolute grid")


def configure(a):
    CFG.update(period=a.silence_period, phase=a.silence_phase)


def cdots(spans, lo, hi):
    return dots(spans, lo, hi, CFG["period"], CFG["phase"])
