"""
canvas6 symbol bridge pretraining on a FROZEN auditory cortex (canvas3_r2): the writer learns to put intent
symbols into the diffusion space so that the cortex says them; the reader learns to read the next symbol of
each channel out of the denoised canvas (see canvas6_bridge.py for the positional scheme).

Data: dialog windows packed from data_v6_greek_enc (+ optionally data_v6_greek_dec): utterances alternate
between the user and the model channel with random gaps. Writer input = the model channel's symbols,
available at word start - lead. Reader targets = the next symbol (and its delay) on each channel.

Metrics: writer gain = cortex c0 / self-canvas loss without the writer minus with it; reader accuracy of the
next symbol per channel vs the same reader given a blank canvas (the gain is what the canvas tells it).

    .venv/bin/python canvas/train_bridge6.py --out_dir runs/canvas6_bridge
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import phonetics as P  # noqa: E402
import silence  # noqa: E402
from canvas6_bridge import BUCKETS, SymbolReader, SymbolWriter, bucket_of, reader_targets  # noqa: E402
from canvas_model import CanvasConfig, CanvasModel  # noqa: E402

TIERS = {"phone": (P.PH0, P.PH1), "letter": (P.GR0, P.GR1), "punct": (P.PU0, P.PU1), "music": (P.MU0, P.MU1)}
F_S = 0.04


def tier_mask(tok, names):
    m = np.zeros(len(tok), bool)
    for n in names:
        lo, hi = TIERS[n]
        m |= (tok >= lo) & (tok < hi)
    return m


class Dialog:
    def __init__(self, dirs, split, W, silence, gap=(0.2, 1.5)):
        self.src = []
        for d in dirs:
            d = Path(d)
            codes = np.memmap(d / f"codes_{split}.bin", dtype=np.int16, mode="r").reshape(-1, 12)
            man = [json.loads(l) for l in open(d / f"manifest_{split}.jsonl")]
            self.src += [(codes, u) for u in man if u["T"] < W - 30]
        self.W, self.sil, self.gap = W, silence.astype(np.int64), gap

    def window(self, rng):
        x = np.tile(self.sil, (self.W, 1))                                # (W, 24): user | model
        ev = [[], []]                                                     # per channel: (tok, t0, t1, word)
        t, ch, nw = int(rng.integers(0, 25)), int(rng.integers(2)), 0
        while True:
            codes, u = self.src[int(rng.integers(len(self.src)))]
            if t + u["T"] > self.W:
                break
            x[t: t + u["T"], 12 * ch: 12 * ch + 12] = codes[u["off"]: u["off"] + u["T"]]
            ev[ch] += [(e[0], e[1] + t * F_S, e[2] + t * F_S, nw + e[3]) for e in u["events"]]
            nw += 1 + max([e[3] for e in u["events"]], default=0)
            t += u["T"] + int(rng.uniform(*self.gap) / F_S)
            ch = 1 - ch
        out = []
        for c in (0, 1):
            e = np.array(ev[c], np.float64).reshape(-1, 4)
            d = silence.cdots(e[:, 1:3].tolist(), 0.0, self.W * F_S)
            if d:                                                         # άνω τελεία in silence: each its own "word"
                e = np.concatenate([e, np.array([[k, t0, t1, nw + 1 + n] for n, (k, t0, t1) in enumerate(d)], np.float64)])
                e = e[np.argsort(e[:, 1], kind="stable")]
            out.append(e)
        return x, out


def make_batch(ds, B, rng, dev, a):
    xs, evs = zip(*(ds.window(rng) for _ in range(B)))
    # writer: model channel symbols, sorted by onset, available at word start - lead
    wt = a.writer_tiers.split(",")
    rows = []
    for e in evs:
        e1 = e[1][tier_mask(e[1][:, 0].astype(int), wt)] if len(e[1]) else e[1]
        e1 = e1[np.argsort(e1[:, 1], kind="stable")] if len(e1) else e1
        av = np.zeros(len(e1))
        for w in np.unique(e1[:, 3]) if len(e1) else []:
            m = e1[:, 3] == w
            av[m] = e1[m, 1].min() - a.lead
        rows.append((e1, av))
    N = max(1, max(len(r[0]) for r in rows))
    ev = {"tok": np.zeros((B, N), np.int64), "t0": np.full((B, N), 1e4, np.float32), "t1": np.full((B, N), 1e4, np.float32),
          "av": np.full((B, N), 1e9, np.float32), "valid": np.zeros((B, N), bool)}
    for b, (e1, av) in enumerate(rows):
        n = len(e1)
        if n:
            ev["tok"][b, :n], ev["t0"][b, :n], ev["t1"][b, :n] = e1[:, 0], e1[:, 1], e1[:, 2]
            ev["av"][b, :n], ev["valid"][b, :n] = av, True
    t_ = lambda z: torch.from_numpy(z).to(dev)  # noqa: E731
    return t_(np.stack(xs)), {k: t_(v) for k, v in ev.items()}, evs


def reader_batch(cortex, o, evs, T, a, rng, dev, blank=False):
    """per channel: K sampled denoised frames -> reader inputs and targets"""
    sel = o["sel"].cpu().numpy()
    k = rng.choice(len(sel), min(a.read_frames, len(sel)), replace=False)
    b_, t_ = sel[k] // T, sel[k] % T
    now = (t_ * F_S).astype(np.float32)
    src = o["x0"] if a.read_src == "x0" or (a.read_src == "mix" and rng.random() < 0.5) else o["tgt"]
    x0all = src.detach()[torch.from_numpy(k).to(dev)].float()            # (K,S,2,L)
    rt = a.reader_tiers.split(",")
    out = []
    for c in (0, 1):
        cols = [[] for _ in range(6)]
        for bb in np.unique(b_):
            e = evs[bb][c]
            e = e[tier_mask(e[:, 0].astype(int), rt)] if len(e) else e
            e = e[np.argsort(e[:, 1], kind="stable")] if len(e) else np.zeros((0, 4))
            m = b_ == bb
            r = reader_targets(e[:, 1].astype(np.float32), e[:, 2].astype(np.float32), e[:, 0].astype(np.int64), now[m], a.stack)
            for i, z in enumerate(r):
                cols[i].append((np.nonzero(m)[0], z))
        full = []
        for i, dt in enumerate((np.int64, np.float32, np.float32, np.int64, np.int64, np.float32)):
            shape = (len(k), a.stack) if i < 3 else (len(k),)
            z = np.zeros(shape, dt)
            for idx, v in cols[i]:
                z[idx] = v
            full.append(torch.from_numpy(z).to(dev))
        st_tok, st0, st1, n_st, nxt, dlt = full
        x0 = x0all[:, :, c] * (0.0 if blank else 1.0)
        tt = torch.from_numpy(t_).to(dev)
        out.append(dict(x0=x0, tsec=cortex.g_tsec[tt], valid=cortex.g_valid[tt], ch=torch.full_like(tt, c),
                        stack_tok=st_tok, stack_t0=st0, stack_t1=st1, n_stack=n_st, now=torch.from_numpy(now).to(dev),
                        nxt=nxt, dlt=dlt))
    return out


def reader_loss(reader, rb):
    nb = len(BUCKETS)
    sym, when = reader(rb["x0"], rb["tsec"], rb["valid"], rb["ch"], rb["stack_tok"], rb["stack_t0"], rb["stack_t1"],
                       rb["n_stack"], rb["now"])
    bk = bucket_of(rb["dlt"])
    none = (rb["nxt"] < 0) | (bk >= nb)
    tgt = torch.where(none, torch.full_like(rb["nxt"], reader.n_tok), rb["nxt"])
    l_sym = F.cross_entropy(sym.float(), tgt)
    l_when = F.cross_entropy(when.float()[~none], bk[~none]) if (~none).any() else sym.sum() * 0
    with torch.no_grad():
        ok = sym.argmax(-1) == tgt
        acc = ok[~none].float().mean() if (~none).any() else ok.float().mean()
        near = (~none) & (bk <= 2)                                        # next symbol within 160 ms
        acc_near = ok[near].float().mean() if near.any() else acc
        acc_when = (when.argmax(-1) == bk)[~none].float().mean() if (~none).any() else acc
    return l_sym + l_when, {"acc": acc, "acc_near": acc_near, "acc_when": acc_when}


def run(cortex, writer, x, ev, a, use_writer=True):
    T = x.shape[1]
    now = torch.arange(T, device=x.device).float() * F_S
    tsec = cortex.g_tsec[:T]
    add = None
    if use_writer:
        kv = writer.keys(ev)
        add = lambda tok: writer(tok, ev, now, tsec, kv=kv)  # noqa: E731
    return CanvasModel.forward(cortex, x, depth_frac=a.depth_frac, den_frac=a.den_frac, slot_add=add)


@torch.no_grad()
def evaluate(cortex, writer, reader, va, a, dev, n=6):
    writer.eval(); reader.eval()
    rng = np.random.default_rng(123)
    agg = {}
    def add(k, v):
        agg[k] = agg.get(k, 0.0) + float(v) / n
    for _ in range(n):
        x, ev, evs = make_batch(va, a.batch_size, rng, dev, a)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(7); o = run(cortex, writer, x, ev, a)
            torch.manual_seed(7); z = run(cortex, writer, x, ev, a, use_writer=False)
            add("c0", o["c0"]); add("c0_nowriter", z["c0"])
            add("self", o["loss_self"]); add("self_nowriter", z["loss_self"])
            st = rng.bit_generator.state
            for blank in (False, True):
                rng.bit_generator.state = st
                rbs = reader_batch(cortex, o, evs, x.shape[1], a, rng, dev, blank=blank)
                for c, rb in enumerate(rbs):
                    _, m = reader_loss(reader, rb)
                    for k_, v in m.items():
                        add(f"{k_}{c}" + ("_blank" if blank else ""), v)
    writer.train(); reader.train()
    agg["gain_c0"] = agg["c0_nowriter"] - agg["c0"]
    agg["gain_self"] = agg["self_nowriter"] - agg["self"]
    for c in (0, 1):
        agg[f"read_gain{c}"] = agg[f"acc{c}"] - agg[f"acc{c}_blank"]
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data_v6_greek_enc"), help="comma list of data_v6_greek_* dirs")
    p.add_argument("--cortex", default=str(ROOT / "runs/canvas3_r2/ckpt_best.pt"), help="frozen auditory cortex")
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas6_bridge"))
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr", type=float, default=2e-5)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--lead", type=float, default=0.4, help="intent of a word is available this long before it starts (s)")
    p.add_argument("--writer_tiers", default="phone,punct", help="symbols the writer gets (phone,letter,punct)")
    p.add_argument("--reader_tiers", default="phone", help="symbols the reader predicts")
    p.add_argument("--read_src", default="x0", choices=["x0", "tgt", "mix"], help="canvas the reader sees in training")
    p.add_argument("--read_frames", type=int, default=512, help="denoised frames per step for the reader (per channel)")
    p.add_argument("--stack", type=int, default=16, help="reader history depth (last outputs, newest first)")
    p.add_argument("--w_read", type=float, default=1.0)
    p.add_argument("--depth_frac", type=float, default=0.5)
    p.add_argument("--den_frac", type=float, default=0.5)
    silence.add_args(p)
    a = p.parse_args()
    silence.configure(a)
    dev = "cuda"
    torch.manual_seed(0)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cx = torch.load(a.cortex, map_location="cpu", weights_only=False)
    cfg = CanvasConfig(**cx["config"])
    cortex = CanvasModel(cfg, silence_frame=cx["silence_frame"], silence_keys=cx["model"]["silence_keys"].numpy())
    cortex.load_state_dict(cx["model"])
    cortex = cortex.to(dev).train()
    for q in cortex.parameters():
        q.requires_grad_(False)
    n_tok = len(P.TOKENS)
    writer = SymbolWriter(n_tok, cfg.d_can).to(dev)
    reader = SymbolReader(n_tok, cfg.d_lat, cfg.d_can, M=a.stack).to(dev)
    params = list(writer.parameters()) + list(reader.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    print(f"cortex {a.cortex} frozen; writer {sum(q.numel() for q in writer.parameters()) / 1e6:.2f}M, "
          f"reader {sum(q.numel() for q in reader.parameters()) / 1e6:.2f}M")
    sil = np.array(cx["silence_frame"])
    dirs = a.data.split(",")
    tr, va = Dialog(dirs, "train", a.window, sil), Dialog(dirs, "val", a.window, sil)
    print(f"train {len(tr.src)} utts, val {len(va.src)}")
    (out / "config.json").write_text(json.dumps({"args": vars(a), "cortex": cfg.to_dict()}, indent=1))
    rng = np.random.default_rng(0)
    best, t0, log = -1e9, time.time(), open(out / "log.jsonl", "a")
    for step in range(a.max_steps + 1):
        if step % a.eval_every == 0:
            e = evaluate(cortex, writer, reader, va, a, dev)
            print(f"EVAL {step}: " + " ".join(f"{k} {v:.4f}" for k, v in sorted(e.items())), flush=True)
            log.write(json.dumps({"step": step, "eval": e}) + "\n"); log.flush()
            sd = {"writer": writer.state_dict(), "reader": reader.state_dict(), "args": vars(a), "cortex": a.cortex,
                  "step": step, "eval": e}
            torch.save(sd, out / "ckpt_last.pt")
            score = e["gain_c0"] + e["read_gain0"] + e["read_gain1"]
            if score > best:
                best = score; torch.save(sd, out / "ckpt_best.pt")
        if step == a.max_steps:
            break
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.max_steps - a.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, ev, evs = make_batch(tr, a.batch_size, rng, dev, a)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = run(cortex, writer, x, ev, a)
            lr_, ms = 0, {}
            for c, rb in enumerate(reader_batch(cortex, o, evs, x.shape[1], a, rng, dev)):
                l, m = reader_loss(reader, rb)
                lr_ = lr_ + l
                ms.update({f"{k}{c}": v for k, v in m.items()})
            loss = o["loss"] + a.w_read * lr_
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} lr {lr:.2e} c0 {float(o['c0']):.3f} self {float(o['loss_self']):.3f} read {float(lr_):.3f} "
                  + " ".join(f"{k} {float(v):.3f}" for k, v in ms.items()) + f" | {time.time() - t0:.0f}s", flush=True)
    print(f"done. best {best:.4f}")


if __name__ == "__main__":
    main()
