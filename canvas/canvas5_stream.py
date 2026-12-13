"""
canvas5 streaming inference (reference semantics for the WebGPU port; also usable for offline dialogs).

Per frame t (now = t·f, f = 40 ms at rate 2), given the previous frame's codes u[t-1] (heard) and m[t-1] (own),
over the events known before this frame:
  3. mind trunk (Υ6Φ) over the event stream, readout at now -> r; extra = to_cortex(r) enters the cortex
  4. thought canvases: carried estimate (shifted by the events realised since the last frame, slots with
     mask prob >= mask_thr re-masked) -> think -> new estimate; SELF gate(slot 0) > gate_thr -> emit the
     SELF slot-0 token as a thought event (ch 2): av = now, t0 = now + lead, t1 = t0 + median duration
  5. cortex (canvas3) step with extra -> m[t]
  6. perception of frame t-1 for both channels -> CTC logits (phones, letters+punct) + hidden; online greedy
     CTC per (channel, tier): a symbol run starts at its first frame (t0 = j·f); it becomes an event when the
     next symbol of the same tier starts (t1 = that frame's start) or after `gap` s of blank (t1 = end of its
     last frame). Heard events get av = now and reach the mind at frame t+1 (the browser runs one submit per
     frame, so they come back with the frame's readback).

This reference recomputes perception / mind / readout over the whole history each frame (exactly the
training math); the browser port caches keys instead (same results, causal).

    .venv/bin/python canvas/canvas5_stream.py runs/canvas5_r2/ckpt_best.pt --frames 150 --ref out.json
MIT license.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import phonetics as P  # noqa: E402
from canvas4_model import MindConfig, time_median  # noqa: E402
from canvas_model import FRAME_S, CanvasConfig  # noqa: E402


@dataclass
class StreamOpts:
    gap: float = 0.2            # s of blank that closes a CTC symbol run
    mask_thr: float = 0.5       # carried slots with mask prob >= this are re-masked each frame
    gate_thr: float = 0.0       # SELF gate logit threshold for emitting a thought
    max_events: int = 4096
    blank_pen: float = 0.0      # subtracted from the CTC blank logit before the greedy argmax


@dataclass
class Ctc:
    """online greedy CTC of one (channel, tier)"""
    base: int                   # token id of class 1
    cur: int = 0                # current argmax class (0 = blank)
    pend: tuple | None = None   # (token, t0, last frame)

    def push(self, j: int, y: int, f: float, gap: float) -> list:
        out = []
        if y != 0 and y != self.cur:
            if self.pend is not None:
                out.append((self.pend[0], self.pend[1], j * f))
            self.pend = (self.base + y - 1, j * f, j)
        elif y != 0 and self.pend is not None:
            self.pend = (self.pend[0], self.pend[1], j)
        elif y == 0 and self.pend is not None and (j + 1) * f - (self.pend[2] + 1) * f >= gap - 1e-9:
            out.append((self.pend[0], self.pend[1], (self.pend[2] + 1) * f))
            self.pend = None
        self.cur = y
        return out


class Canvas5Stream:
    def __init__(self, model, opts: StreamOpts | None = None, sampling=None, gate_threshold: float = 0.5):
        self.m, self.o = model, opts or StreamOpts()
        mc, cfg = model.mcfg, model.cfg
        self.f = FRAME_S / cfg.rate
        self.dev = next(model.parameters()).device
        self.st = model.init_state(sampling, gate_threshold=gate_threshold)
        model._perc = None
        self.codes: list[np.ndarray] = []                       # (24,) per past frame
        self.ev = [(P.ID["<bos>"], 0, 0.0, 0.0, -1.0)]          # (tok, ch, t0, t1, av)
        self.ctc = [[Ctc(P.PH0), Ctc(P.GR0)] for _ in range(2)]
        self.MASK = P.ID["<mask>"]
        self.est = torch.full((2, mc.K), self.MASK, dtype=torch.long, device=self.dev)
        self.keep = (model.m_sched < self.o.mask_thr).to(self.dev)
        self.shift = [0, 0]
        self.t = 0
        self.last = None
        self.log: list[dict] = []

    def _events(self):
        n = len(self.ev)
        a = np.array([e[2:] for e in self.ev], np.float32)
        t = lambda x, dt: torch.tensor(x, dtype=dt, device=self.dev)[None]  # noqa: E731
        return {"tok": t([e[0] for e in self.ev], torch.long), "ch": t([e[1] for e in self.ev], torch.long),
                "t0": t(a[:, 0], torch.float32), "t1": t(a[:, 1], torch.float32), "av": t(a[:, 2], torch.float32),
                "valid": torch.ones(1, n, dtype=torch.bool, device=self.dev)}

    @torch.no_grad()
    def step(self, user_prev: np.ndarray | None):
        m, o, f, t = self.m, self.o, self.f, self.t
        now = t * f
        rec = {"t": t, "heard": [], "thought": None}
        self.ev = self.ev[: o.max_events]
        # 3 mind + readout
        ev = self._events()
        hev = m.mind(ev)
        r = m.readout(hev, ev, torch.tensor([now], device=self.dev))         # (1, 1, d)
        self.st["extra"] = m.to_cortex(r)
        # 4 thoughts
        x = torch.full_like(self.est, self.MASK)
        for c in range(2):
            s = self.shift[c]
            if s < m.mcfg.K:
                x[c, : m.mcfg.K - s] = self.est[c, s:]
        x = torch.where(self.keep[None], x, torch.full_like(x, self.MASK))
        logits, traw, glog, _ = m.think(x[None], r[0])
        self.est = logits[0].float().argmax(-1)
        self.shift = [0, 0]
        g = float(glog[0, 0])
        tok = int(self.est[1, 0])
        if g > o.gate_thr and P.TOKENS[tok] not in ("<pad>", "<bos>", "<eos>", "<unk>", "<mask>"):
            du = float(time_median(traw[0, 1, 0, 1], m.mcfg.mix))
            self.ev.append((tok, 2, now + m.mcfg.lead, now + m.mcfg.lead + du, now))
            self.shift[1] = 1
            rec["thought"] = P.TOKENS[tok]
        rec.update(r6=[round(v, 5) for v in r[0, 0, :6].tolist()], x_in=x.flatten().tolist(), gate_thought=g, other=[P.TOKENS[i] for i in self.est[0].tolist()],
                   self=[P.TOKENS[i] for i in self.est[1].tolist()], n_events=len(self.ev))
        # 5 cortex
        prev_self = self.last
        frame, p, s = m.step(self.st, None if user_prev is None else torch.as_tensor(np.asarray(user_prev))[None].to(self.dev))
        self.last = frame[0].cpu().numpy().astype(np.int64)
        rec.update(frame=self.last.tolist(), gate=float(p[0]), surprise=float(s[0]), soon=float(self.st["soon"][0]),
                   extra_rms=float(self.st["extra"].float().pow(2).mean().sqrt()))
        # 6 perception of frame t-1 -> heard events (visible to the mind from the next frame: one submit per frame)
        if t > 0:
            u = np.asarray(user_prev, np.int64)
            self.codes.append(np.concatenate([u, prev_self]))
            codes = torch.from_numpy(np.stack(self.codes))[None].to(self.dev)
            m._perc = m.perceive(codes)
            j = t - 1
            new = []
            for c in range(2):
                lph, lgr, _ = m._perc[c]
                for k, lg in enumerate((lph, lgr)):
                    l = lg[0, j].float().clone()
                    l[0] -= o.blank_pen
                    y = int(l.argmax())
                    for tok, t0, t1 in self.ctc[c][k].push(j, y, f, o.gap):
                        new.append((tok, c, t0, t1, now))
            new.sort(key=lambda e: (e[3], e[2]))
            self.ev += new
            self.shift[0] += sum(e[1] == 0 for e in new)
            rec["heard"] = [(e[1], P.TOKENS[e[0]], round(e[2], 3), round(e[3], 3)) for e in new]
        self.t += 1
        self.log.append(rec)
        return self.last, rec


def load(path, dev="cpu", half_round=True):
    from canvas5_model import Canvas5Model
    from canvas6_model import Canvas6Model
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg, mc = CanvasConfig(**ck["config"]), MindConfig(**ck["mind"])
    m = (Canvas6Model if ck.get("arch") == "canvas6" else Canvas5Model)(cfg, mc, silence_frame=ck["silence_frame"], silence_keys=ck["model"]["silence_keys"].numpy())
    from vocab_upgrade import upgrade
    m.load_state_dict(upgrade(dict(ck["model"]), m), strict=False)
    m = m.eval()
    if half_round:                                           # the browser gets f16 weights (buffers stay exact:
        with torch.no_grad():                                # rotary / φ frequencies, mu_z)
            for q in m.parameters():
                q.copy_(q.half().float())
    return m.to(dev), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--window", type=int, default=1, help="val window whose user channel is heard")
    ap.add_argument("--blank_pen", type=float, default=0.0)
    ap.add_argument("--thought_thr", type=float, default=0.0)
    ap.add_argument("--ref", default="", help="write a WebGPU parity reference (greedy, no noise, gate open)")
    a = ap.parse_args()
    from model import Sampling
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, ck = load(a.ckpt, dev)
    root = HERE.parent
    val = np.memmap(root / f"data_v3_r{m.cfg.rate}" / "val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
    users = np.asarray(val[a.window, : a.frames, :12]).astype(np.int64)
    if a.ref:
        torch.randn_like = lambda x, **k: torch.zeros_like(x)   # noqa: E731  noise 0
        s = Canvas5Stream(m, StreamOpts(blank_pen=a.blank_pen, gate_thr=a.thought_thr), sampling=Sampling(0, 0, 0, 0), gate_threshold=-1.0)
    else:
        s = Canvas5Stream(m, StreamOpts(blank_pen=a.blank_pen, gate_thr=a.thought_thr), sampling=Sampling())
    for i in range(a.frames):
        s.step(None if i == 0 else users[i - 1])
    heard = [h for r in s.log for h in r["heard"]]
    th = [r["thought"] for r in s.log if r["thought"]]
    print(f"{a.frames} frames: {len(heard)} heard events, {len(th)} thoughts, events {s.log[-1]['n_events']}")
    print("heard other:", " ".join(h[1] for h in heard if h[0] == 0)[:300])
    print("heard self :", " ".join(h[1] for h in heard if h[0] == 1)[:300])
    print("thoughts   :", " ".join(th)[:300])
    print("last canvases: other", " ".join(s.log[-1]["other"]), "| self", " ".join(s.log[-1]["self"]))
    print("speaks (gate > .5) %.2f" % np.mean([r["gate"] > 0.5 for r in s.log]))
    print("extra rms mean", np.mean([r["extra_rms"] for r in s.log]), "gate mean", np.mean([r["gate"] for r in s.log]))
    if a.ref:
        out = {"users": users.tolist(), "log": s.log, "opts": {"blankPen": a.blank_pen, "thoughtThr": a.thought_thr, "gap": s.o.gap, "maskThr": s.o.mask_thr},
               "frames": [r["frame"] for r in s.log], "gates": [r["gate"] for r in s.log], "surprise": [r["surprise"] for r in s.log],
               "soon": [r["soon"] for r in s.log]}
        Path(a.ref).write_text(json.dumps(out))
        print("wrote", a.ref)


if __name__ == "__main__":
    main()
