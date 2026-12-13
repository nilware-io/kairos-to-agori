#!/usr/bin/env python3
"""
train.py — train the dual-stream RQ-Transformer (model.py) on windows packed by prepare_data.py.

  python train.py --data_dir data --out_dir runs/poc1                     # defaults, batch 16 x 1024 frames
  python train.py --data_dir data --out_dir runs/poc1 --auto_batch        # probe largest batch that fits
  python train.py --data_dir data --out_dir runs/poc1 --resume            # continue from ckpt_last.pt

Stack: bf16 autocast with fp32 master weights, torch.compile, SDPA (FlashAttention kernels
where available), fused AdamW, linear warmup + cosine decay, gradient clipping, background
prefetch from the uint16 memmap. Checkpoints: ckpt_last.pt (every --save_every and on Ctrl-C),
ckpt_best.pt (lowest val loss), plus ckpt_step{N}.pt snapshots (--keep_snapshots most recent).
Metrics are printed and appended to <out_dir>/log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, RQTransformer


# =========================================================================== data


def open_split(data_dir: Path, split: str) -> np.memmap | None:
    meta = json.loads((data_dir / "meta.json").read_text())
    path = data_dir / f"{split}.bin"
    if not path.exists() or path.stat().st_size == 0:
        return None
    W, S = meta["window"], meta["streams"]
    return np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, W, S)


class Batcher:
    """Random windows from a memmap, prepared on a background thread into pinned memory."""

    def __init__(self, arr: np.memmap, batch: int, device: torch.device, seed: int, prefetch: int = 6):
        self.arr, self.batch, self.device = arr, batch, device
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.pin = device.type == "cuda"
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            idx = np.sort(self.rng.integers(0, len(self.arr), self.batch))   # sorted = memmap-friendly
            x = torch.from_numpy(self.arr[idx].astype(np.int32))
            self.q.put(x.pin_memory() if self.pin else x)

    def next(self) -> torch.Tensor:
        return self.q.get().to(self.device, non_blocking=True)


def eval_batches(arr: np.memmap, batch: int, max_batches: int):
    """Fixed, deterministic val batches (first max_batches*batch windows)."""
    n = min(len(arr), batch * max_batches)
    n = (n // batch) * batch or n          # whole batches only: avoids a recompile for a ragged tail
    for s in range(0, n, batch):
        yield torch.from_numpy(arr[s: min(s + batch, n)].astype(np.int32))


# =========================================================================== helpers


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def make_optimizer(model: torch.nn.Module, args, device: torch.device) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        # no weight decay on norms, embedding tables and learned positions
        if p.dim() < 2 or ".emb." in name or name.endswith(".pos"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8,
                             fused=device.type == "cuda")


def autocast(device: torch.device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def probe_batch_size(cfg: ModelConfig, device: torch.device, args, candidates=(96, 80, 64, 48, 40, 32, 24, 16, 8)) -> int:
    """Largest batch whose eager fwd+bwd+optimizer step fits in ~90% of VRAM.
    Eager uses more activation memory than the compiled graph, so the pick is conservative."""
    total = torch.cuda.get_device_properties(device).total_memory
    for b in candidates:
        model = RQTransformer(cfg).to(device)
        opt = make_optimizer(model, args, device)
        try:
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randint(0, cfg.card, (b, cfg.context, cfg.n_streams), device=device)
            for _ in range(2):                                  # 2nd step includes optimizer state
                with autocast(device):
                    loss = model(x, depth_frac=args.depth_frac)["loss"]
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated(device)
            ok = peak < 0.9 * total
            print(f"  batch {b:3d}: peak {peak / 2**30:.1f} GiB {'ok' if ok else 'too close to limit'}")
        except torch.OutOfMemoryError:
            ok = False
            print(f"  batch {b:3d}: OOM")
        del model, opt
        torch.cuda.empty_cache()
        if ok:
            return b
    raise RuntimeError("even the smallest batch does not fit")


def save_ckpt(path: Path, model, opt, step: int, best_val: float, args, cfg: ModelConfig):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                "best_val": best_val, "config": cfg.to_dict(), "args": vars(args)}, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model_fwd, model, arr, args, device) -> dict:
    model.eval()
    tot, tot_c0, tot_ac, n = 0.0, 0.0, None, 0
    for x in eval_batches(arr, args.batch_size, args.eval_batches):
        x = x.to(device, non_blocking=True)
        with autocast(device):
            out = model_fwd(x)
        w = x.shape[0]
        tot += out["loss"].item() * w
        tot_c0 += out["loss_c0"].item() * w
        ac = out["loss_acoustic"].float().cpu() * w
        tot_ac = ac if tot_ac is None else tot_ac + ac
        n += w
    model.train()
    return {"val_loss": tot / n, "val_c0": tot_c0 / n,
            "val_acoustic": [round(v, 4) for v in (tot_ac / n).tolist()]}


# =========================================================================== main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--resume", action="store_true", help="continue from <out_dir>/ckpt_last.pt")
    p.add_argument("--init_from", default=None, help="start from these weights (fresh optimizer/step)")
    # optimisation
    p.add_argument("--batch_size", type=int, default=16, help="windows (of meta window frames) per micro-batch")
    p.add_argument("--auto_batch", action="store_true", help="probe the largest batch that fits")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=60_000)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--depth_frac", type=float, default=0.5,
                   help="fraction of frames that train the Depth Transformer each step")
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    # bookkeeping
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=1_000)
    p.add_argument("--eval_batches", type=int, default=40)
    p.add_argument("--save_every", type=int, default=1_000)
    p.add_argument("--snapshot_every", type=int, default=10_000)
    p.add_argument("--keep_snapshots", type=int, default=3)
    # model overrides (any ModelConfig field), e.g. --n_layers 12 --dropout 0.1
    for f in fields(ModelConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=None)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- config: checkpoint config wins on resume, CLI overrides otherwise
    ckpt = None
    if args.resume:
        path = out / "ckpt_last.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["config"])
    else:
        overrides = {f.name: getattr(args, f.name) for f in fields(ModelConfig) if getattr(args, f.name) is not None}
        cfg = ModelConfig(**overrides)

    meta = json.loads((data_dir / "meta.json").read_text())
    if meta["window"] > cfg.context or meta["n_q"] != cfg.n_q or meta["card"] != cfg.card:
        raise ValueError(f"data (window={meta['window']}, n_q={meta['n_q']}) incompatible with model config")
    train_arr, val_arr = open_split(data_dir, "train"), open_split(data_dir, "val")
    if train_arr is None:
        raise RuntimeError("no training windows")
    if val_arr is None:
        print("warning: no validation windows; eval disabled")

    if args.auto_batch and device.type == "cuda" and ckpt is None:
        print("probing batch size ...")
        args.batch_size = probe_batch_size(cfg, device, args)

    model = RQTransformer(cfg).to(device)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["model"])
    opt = make_optimizer(model, args, device)
    step, best_val = 0, float("inf")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed at step {step} (best val {best_val:.4f})")
        del ckpt

    model_fwd = model if args.no_compile or device.type != "cuda" else torch.compile(model)

    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "train": vars(args)}, indent=2))
    rep = model.param_report()
    frames_per_step = args.batch_size * args.grad_accum * meta["window"]
    print("params: " + ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in rep.items()))
    print(f"train windows {len(train_arr):,} | val {0 if val_arr is None else len(val_arr):,} | "
          f"batch {args.batch_size}x{args.grad_accum} = {frames_per_step:,} frames/step "
          f"({frames_per_step / 12.5 / 3600:.2f} h audio) | 1 epoch ~ {len(train_arr) / (args.batch_size * args.grad_accum):,.0f} steps")

    batcher = Batcher(train_arr, args.batch_size, device, seed=args.seed + step)
    log_f = open(out / "log.jsonl", "a")

    def log(rec: dict):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    def snapshot_cleanup():
        snaps = sorted(out.glob("ckpt_step*.pt"), key=lambda q: int(q.stem[9:]))
        for old in snaps[: max(0, len(snaps) - args.keep_snapshots)]:
            old.unlink()

    model.train()
    t_last, frames_since = time.time(), 0
    acc_loss = acc_c0 = 0.0
    acc_ac = None
    try:
        while step < args.max_steps:
            lr = lr_at(step, args)
            for g in opt.param_groups:
                g["lr"] = lr

            for _ in range(args.grad_accum):
                x = batcher.next()
                with autocast(device):
                    res = model_fwd(x, depth_frac=args.depth_frac)
                (res["loss"] / args.grad_accum).backward()
                acc_loss += res["loss"].detach()
                acc_c0 += res["loss_c0"]
                acc_ac = res["loss_acoustic"] if acc_ac is None else acc_ac + res["loss_acoustic"]
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            frames_since += frames_per_step

            if step % args.log_every == 0:
                k = args.log_every * args.grad_accum
                dt = time.time() - t_last
                rec = {"step": step, "lr": lr, "loss": float(acc_loss) / k, "c0": float(acc_c0) / k,
                       "acoustic_mean": float(acc_ac.mean()) / k, "grad_norm": float(gnorm),
                       "frames_per_s": frames_since / dt,
                       "vram_gib": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0}
                print(f"step {step:6d} | loss {rec['loss']:.4f} | c0 {rec['c0']:.4f} | ac {rec['acoustic_mean']:.4f} "
                      f"| gn {rec['grad_norm']:.2f} | lr {lr:.2e} | {rec['frames_per_s']:,.0f} fr/s "
                      f"({rec['frames_per_s'] / 12.5:,.0f}x realtime) | {rec['vram_gib']:.1f} GiB")
                log(rec)
                t_last, frames_since = time.time(), 0
                acc_loss = acc_c0 = 0.0
                acc_ac = None

            if val_arr is not None and (step % args.eval_every == 0 or step == args.max_steps):
                ev = evaluate(model_fwd, model, val_arr, args, device)
                improved = ev["val_loss"] < best_val
                if improved:
                    best_val = ev["val_loss"]
                    save_ckpt(out / "ckpt_best.pt", model, opt, step, best_val, args, cfg)
                print(f"  eval @ {step}: loss {ev['val_loss']:.4f} | c0 {ev['val_c0']:.4f} | "
                      f"acoustic {ev['val_acoustic']}{'  * best' if improved else ''}")
                log({"step": step, **ev})
                t_last = time.time()

            if step % args.save_every == 0 or step == args.max_steps:
                save_ckpt(out / "ckpt_last.pt", model, opt, step, best_val, args, cfg)
            if step % args.snapshot_every == 0:
                save_ckpt(out / f"ckpt_step{step}.pt", model, opt, step, best_val, args, cfg)
                snapshot_cleanup()
    except KeyboardInterrupt:
        print(f"\ninterrupted at step {step}; saving ckpt_last.pt")
        save_ckpt(out / "ckpt_last.pt", model, opt, step, best_val, args, cfg)
    finally:
        log_f.close()
    print(f"done. best val loss {best_val:.4f}")


if __name__ == "__main__":
    main()
