"""
canvas6 decoder pretraining (symbols -> speech): the frozen canvas3 auditory cortex learns nothing; the mind
path (Υ6Φ trunk + readout + to_cortex) learns to make the cortex say what it intends.

Data: data_v6_greek_dec (canvas/prep_v6_greek.py): the child's own voice (VoxCPM) saying single lines, with
MMS-aligned events. Windows: several utterances packed into the MODEL channel with random silences between
them; the USER channel is silent. Mind input: <bos> + one "thought" (ch 2) per aligned symbol of the model's
speech, available at t0 - lead (exactly the canvas4/5 thought events). Heard events are left out (default), so
the cortex cannot just copy what it hears of itself.

Metric: the cortex's c0 cross-entropy on the model channel with the mind vs with the mind zeroed
(same windows): the gap is what the symbols tell the cortex.

    .venv/bin/python canvas/train_dec6.py --init_mind runs/canvas6_A/ckpt_best.pt --out_dir runs/canvas6_D
MIT license.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import phonetics as P  # noqa: E402
import silence  # noqa: E402
from canvas4_model import MindConfig  # noqa: E402
from canvas6_model import Canvas6Model  # noqa: E402
from canvas_model import CanvasConfig, CanvasModel  # noqa: E402

MIND_KEYS = ("trunk.", "new_", "r_", "to_cortex")


class Packed:
    """utterances of a data_v6_greek_dec split packed into windows of W frames (model channel)"""

    def __init__(self, d: Path, split: str, W: int, silence: np.ndarray, gap=(0.3, 1.5), seed=0):
        self.codes = np.memmap(d / f"codes_{split}.bin", dtype=np.int16, mode="r").reshape(-1, 12)
        self.man = [json.loads(l) for l in open(d / f"manifest_{split}.jsonl")]
        self.W, self.sil, self.gap, self.f = W, silence.astype(np.int64), gap, 0.04
        self.rng = np.random.default_rng(seed)

    def window(self, rng):
        x = np.tile(self.sil, (self.W, 1))                                # (W, 24): user | model silence
        ev = []
        t = int(rng.integers(0, 25))
        while True:
            u = self.man[int(rng.integers(len(self.man)))]
            if t + u["T"] > self.W:
                break
            x[t: t + u["T"], 12:] = self.codes[u["off"]: u["off"] + u["T"]]
            ev += [(e[0], e[1] + t * self.f, e[2] + t * self.f) for e in u["events"]]
            t += u["T"] + int(rng.uniform(*self.gap) / self.f)
        ev += silence.cdots([(e[1], e[2]) for e in ev], 0.0, self.W * self.f)   # outflow: άνω τελεία = stay silent
        return x, sorted(ev, key=lambda e: e[1])

    def batch(self, B, rng, dev, lead):
        xs, evs = zip(*(self.window(rng) for _ in range(B)))
        N = 1 + max(len(e) for e in evs)
        ev = {k: np.zeros((B, N), dt) for k, dt in (("tok", np.int64), ("ch", np.int64), ("t0", np.float32),
                                                     ("t1", np.float32), ("av", np.float32), ("valid", bool))}
        for b, e in enumerate(evs):
            e = sorted(e, key=lambda z: (z[1] - lead, z[1]))
            n = len(e)
            ev["tok"][b, 0], ev["av"][b, 0], ev["valid"][b, : n + 1] = P.ID["<bos>"], -1.0, True
            if n:
                a = np.array(e, np.float64)
                ev["tok"][b, 1: n + 1], ev["t0"][b, 1: n + 1], ev["t1"][b, 1: n + 1] = a[:, 0], a[:, 1], a[:, 2]
                ev["av"][b, 1: n + 1], ev["ch"][b, 1: n + 1] = a[:, 1] - lead, 2
            ev["av"][b, n + 1:] = 1e9
        t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        return t(np.stack(xs)), {k: t(v) for k, v in ev.items()}


def run(model, x, ev, zero_mind=False, depth_frac=1.0, den_frac=0.5):
    T = x.shape[1]
    now = torch.arange(T, device=x.device).float() * (0.08 / model.cfg.rate)
    model._perc = None                                                   # no heard events: no adapter
    hev = model.mind(ev)
    r = model.readout(hev, ev, now)
    extra = model.to_cortex(r)
    if zero_mind:
        extra = torch.zeros_like(extra)
    return CanvasModel.forward(model, x, depth_frac=depth_frac, den_frac=den_frac, extra=extra)    # the cortex alone


@torch.no_grad()
def evaluate(model, va, a, dev, n=8):
    model.eval()
    rng = np.random.default_rng(123)
    agg = {"c0": 0.0, "c0_nomind": 0.0, "loss": 0.0}
    for _ in range(n):
        x, ev = va.batch(a.batch_size, rng, dev, model.mcfg.lead)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = run(model, x, ev)
            z = run(model, x, ev, zero_mind=True)
        agg["c0"] += float(o["c0"]) / n; agg["loss"] += float(o["loss"]) / n; agg["c0_nomind"] += float(z["c0"]) / n
    model.train()
    agg["gain"] = agg["c0_nomind"] - agg["c0"]
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(ROOT / "data_v6_greek_dec"))
    p.add_argument("--cortex", default=str(ROOT / "runs/canvas3_r2/ckpt_best.pt"), help="frozen auditory cortex")
    p.add_argument("--init_mind", default=str(ROOT / "runs/canvas5_r2/ckpt_best.pt"), help="trunk (+ new_*) from here")
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas6_D"))
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=4000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr", type=float, default=2e-5)
    p.add_argument("--trunk_lr_mult", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--unfreeze", default="", help="comma list of cortex prefixes to train too (default: none)")
    silence.add_args(p)
    a = p.parse_args()
    silence.configure(a)
    dev = "cuda"
    torch.manual_seed(0)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cx = torch.load(a.cortex, map_location="cpu", weights_only=False)
    mi = torch.load(a.init_mind, map_location="cpu", weights_only=False)
    cfg, mc = CanvasConfig(**cx["config"]), MindConfig(**mi["mind"])
    model = Canvas6Model(cfg, mc, silence_frame=cx["silence_frame"], silence_keys=cx["model"]["silence_keys"].numpy())
    model.load_state_dict(cx["model"], strict=False)
    take = {k: v for k, v in mi["model"].items() if k.startswith(MIND_KEYS) and not k.startswith("to_cortex")}
    r = model.load_state_dict(take, strict=False)
    print(f"cortex {a.cortex}; mind tensors from {a.init_mind}: {len(take)} (to_cortex zero-init)")
    model = model.to(dev).train()
    unf = tuple(x for x in a.unfreeze.split(",") if x)
    train = [(n, q) for n, q in model.named_parameters() if n.startswith(MIND_KEYS) or (unf and n.startswith(unf))]
    names = {n for n, _ in train}
    for n, q in model.named_parameters():
        q.requires_grad_(n in names)
    tp = [q for n, q in train if n.startswith("trunk.")]
    op = [q for n, q in train if not n.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": op, "m": 1.0}, {"params": tp, "m": a.trunk_lr_mult}], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    print(f"training {sum(q.numel() for q in op) / 1e6:.2f}M + trunk {sum(q.numel() for q in tp) / 1e6:.2f}M; frozen {sum(q.numel() for q in model.parameters() if not q.requires_grad) / 1e6:.2f}M")
    sil = np.array(cx["silence_frame"])
    tr, va = Packed(Path(a.data_dir), "train", a.window, sil), Packed(Path(a.data_dir), "val", a.window, sil)
    print(f"train {len(tr.man)} utts, val {len(va.man)}")
    (out / "config.json").write_text(json.dumps({"args": vars(a), "model": cfg.to_dict(), "mind": mc.to_dict()}, indent=1))
    rng = np.random.default_rng(0)
    best, t0, log = -1e9, time.time(), open(out / "log.jsonl", "a")
    for step in range(a.max_steps + 1):
        if step % a.eval_every == 0:
            e = evaluate(model, va, a, dev)
            print(f"EVAL {step}: " + " ".join(f"{k} {v:.4f}" for k, v in e.items()), flush=True)
            log.write(json.dumps({"step": step, "eval": e}) + "\n"); log.flush()
            sd = {"model": model.state_dict(), "config": cfg.to_dict(), "mind": mc.to_dict(), "arch": "canvas6", "stage": "D",
                  "step": step, "eval": e, "silence_frame": cx["silence_frame"]}
            torch.save(sd, out / "ckpt_last.pt")
            if e["gain"] > best:
                best = e["gain"]; torch.save(sd, out / "ckpt_best.pt")
        if step == a.max_steps:
            break
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.max_steps - a.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr * g["m"]
        x, ev = tr.batch(a.batch_size, rng, dev, mc.lead)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = run(model, x, ev)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_([q for _, q in train], 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} lr {lr:.2e} loss {float(o['loss']):.3f} c0 {float(o['c0']):.3f} | {time.time() - t0:.0f}s", flush=True)
    print(f"done. best c0 gain {best:.4f}")


if __name__ == "__main__":
    main()
