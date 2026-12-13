"""
Canvas geometry: slots with absolute time spans over the future, aligned dyadic blocks.

At frame t the canvas covers [t, t + H). Rule for every slot [a, a+size):  size <= max(1, a - t)
(a slot is never wider than its distance from now). Dynamics, one frame at a time:
  * consume: the slot [t, t+1) is the present; after step t it is gone
  * split:   a slot that violates the rule as t advances splits into its two aligned halves
  * spawn:   new slots appear at the far edge (largest aligned block that fits the rule/horizon)
Slots never move and never merge. The pattern is periodic in t (period = largest block), so the
whole schedule is a small lookup table that a CUDA graph (or candle) can index with t.
"""
from __future__ import annotations

import numpy as np

H_DEFAULT = 256          # frames (20.5 s)
MAX_BLOCK = 128          # 10.24 s


def _spawn(slots, t, H, max_block):
    """Soft horizon: while coverage ends before t+H, append the largest aligned block allowed at
    that distance (so the far edge grows in whole blocks instead of filling with 1-frame slots)."""
    end = slots[-1][0] + slots[-1][1] if slots else t
    while end < t + H:
        best, s = 1, 1
        while s <= max_block:
            if end % s == 0 and s <= max(1, end - t):
                best = s
            s *= 2
        slots.append((end, best))
        end += best
    return slots


def step_geometry(slots, t, H, max_block):
    """slots valid at time t-1 -> slots at time t, plus parent index (into the old list, -1 = new)."""
    out, parent = [], []
    for i, (a, s) in enumerate(slots):
        if a + s <= t:                      # entirely in the past (consumed)
            continue
        stack = [(a, s)]
        while stack:
            a2, s2 = stack.pop(0)
            if a2 + s2 <= t:
                continue
            if s2 > max(1, a2 - t):
                h = s2 // 2
                stack = [(a2, h), (a2 + h, h)] + stack
            else:
                out.append((a2, s2)); parent.append(i)
    n_old = len(out)
    out = _spawn(out, t, H, max_block)
    parent += [-1] * (len(out) - n_old)
    return out, parent


def build_tables(n_frames: int, H: int = H_DEFAULT, max_block: int = MAX_BLOCK):
    """Simulate t = 0..n_frames-1. Returns dict of arrays (n_frames, S) padded with valid mask."""
    slots, rows = _spawn([], 0, H, max_block), []
    rows.append((list(slots), [-1] * len(slots)))
    for t in range(1, n_frames):
        slots, parent = step_geometry(slots, t, H, max_block)
        rows.append((list(slots), parent))
    S = max(len(r[0]) for r in rows)
    start = np.zeros((n_frames, S), np.int64); size = np.ones((n_frames, S), np.int64)
    par = np.full((n_frames, S), -1, np.int64); valid = np.zeros((n_frames, S), bool)
    for t, (sl, pa) in enumerate(rows):
        for j, ((a, s), p) in enumerate(zip(sl, pa)):
            start[t, j], size[t, j], par[t, j], valid[t, j] = a, s, p, True
    return {"start": start, "size": size, "parent": par, "valid": valid, "S": S, "H": H}


def find_period(tab, t0: int):
    """smallest P such that relative geometry at t and t+P match for all t >= t0."""
    rel = tab["start"] - np.arange(len(tab["start"]))[:, None]
    for P in (32, 64, 128, 256, 512):
        ok = True
        for t in range(t0, len(rel) - P):
            if not (np.array_equal(rel[t], rel[t + P]) and np.array_equal(tab["size"][t], tab["size"][t + P])
                    and np.array_equal(tab["valid"][t], tab["valid"][t + P]) and np.array_equal(tab["parent"][t], tab["parent"][t + P])):
                ok = False
                break
        if ok:
            return P
    return None


if __name__ == "__main__":
    tab = build_tables(2048)
    n = tab["valid"].sum(1)
    print(f"slots per frame: min {n.min()} max {n.max()} mean {n.mean():.2f} (padded S={tab['S']})")
    for t in (0, 1, 2, 3, 600, 601, 602):
        sl = [(int(a - t), int(s)) for a, s, v in zip(tab["start"][t], tab["size"][t], tab["valid"][t]) if v]
        print(f"t={t:4d} (rel start, size): {sl}")
    # invariants
    for t in range(1, 2048):
        v = tab["valid"][t]; a = tab["start"][t][v]; s = tab["size"][t][v]
        assert a[0] == t and (a[1:] == a[:-1] + s[:-1]).all(), "contiguous from now"
        assert (s <= np.maximum(1, a - t)).all() and (a % s == 0).all()
        assert t + tab["H"] <= a[-1] + s[-1] <= t + tab["H"] + MAX_BLOCK
        for j in np.nonzero(v)[0]:
            p = tab["parent"][t, j]
            if p >= 0:
                pa, ps = tab["start"][t - 1, p], tab["size"][t - 1, p]
                assert pa <= tab["start"][t, j] and tab["start"][t, j] + tab["size"][t, j] <= pa + ps
            else:
                assert tab["start"][t, j] >= tab["start"][t - 1][tab["valid"][t - 1]][-1] + tab["size"][t - 1][tab["valid"][t - 1]][-1], "new only at far edge"
    print("invariants ok; period after warm-up:", find_period(tab, 512))
    far = [(tab["start"][t][tab["valid"][t]][-1] + tab["size"][t][tab["valid"][t]][-1] - t) for t in range(512, 2048)]
    print(f"horizon covered: {min(far)}..{max(far)} frames ({min(far)*0.08:.1f}..{max(far)*0.08:.1f} s)")
