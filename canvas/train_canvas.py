"""
Train the canvas model on poc1's data (data/train.bin), poc1 untouched.

    python canvas/train_canvas.py --out_dir runs/canvas1 --max_steps 12000
Fine-tune (canvas2 = canvas1 on the v2 child dialogues):
    python canvas/train_canvas.py --data_dir data_v2 --out_dir runs/canvas2 --init runs/canvas1/ckpt_best.pt \
        --lr 1e-4 --min_lr 1e-5 --warmup 50 --max_steps 1500 --eval_every 100 --eval_batches 8 --batch_size 8
"""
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
from train import Batcher, eval_batches, open_split  # noqa: E402  (poc1 helpers, unchanged)
from canvas_model import CanvasConfig, CanvasModel, param_report  # noqa: E402


def silence_keys(arr, n_windows=400, min_count=100):
    """Mimi digital silence on the (clean TTS) model stream = a few exact code patterns."""
    x = np.asarray(arr[:n_windows])[..., 12:16].reshape(-1, 4).astype(np.int64)
    key = ((x[:, 0] * 2048 + x[:, 1]) * 2048 + x[:, 2]) * 2048 + x[:, 3]
    vals, cnt = np.unique(key, return_counts=True)
    keys = vals[cnt >= min_count]
    print(f"silence patterns: {len(keys)} cover {cnt[cnt >= min_count].sum() / len(key):.3f} of model frames")
    return keys


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))


def summarize(out: dict) -> dict:
    r = {}
    for k, v in out.items():
        if torch.is_tensor(v):
            r[k] = v.float().tolist() if v.numel() > 1 else float(v)
    return r


@torch.no_grad()
def evaluate(model, arr, a, dev):
    model.eval()
    acc, n = {}, 0
    torch.manual_seed(1234)
    for x in eval_batches(arr, a.batch_size, a.eval_batches):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = summarize(model(x.to(dev), depth_frac=1.0))
        for k, v in o.items():
            acc[k] = np.add(acc.get(k, 0), v)
        n += 1
    model.train()
    return {k: (np.asarray(v) / n).tolist() for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(ROOT / "data"))
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas1"))
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=12000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--depth_frac", type=float, default=1.0, help="of speaking frames within the denoised subset")
    p.add_argument("--den_frac", type=float, default=0.5, help="frames per step that run the denoiser with grad")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=40)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bench", type=int, default=0, help="only time N steps")
    p.add_argument("--gate_trans_w", type=float, default=None, help="weight of gate on/off transition frames")
    p.add_argument("--rate", type=int, default=None, help="canvas3: frames per 80 ms (default: data meta 'rate' or 1)")
    p.add_argument("--w_onset", type=float, default=None, help="canvas3: weight of the when-will-I-speak head")
    p.add_argument("--init", default="", help="fine-tune: start from this checkpoint (keeps its silence keys)")
    a = p.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data_dir)
    meta = json.loads((data / "meta.json").read_text())
    tr, va = open_split(data, "train"), open_split(data, "val")
    init = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if init is not None:            # keep the init's silence patterns, add the ones of the new data (new voice)
        old = init["model"]["silence_keys"].numpy()
        keys = np.union1d(old, silence_keys(tr))
        x = np.asarray(tr[:400])[..., 12:16].reshape(-1, 4).astype(np.int64)
        k = ((x[:, 0] * 2048 + x[:, 1]) * 2048 + x[:, 2]) * 2048 + x[:, 3]
        print(f"init {a.init} (step {init['step']}): silence patterns {len(old)} -> {len(keys)}, "
              f"cover {np.isin(k, old).mean():.3f} -> {np.isin(k, keys).mean():.3f} of model frames")
        init["model"]["silence_keys"] = torch.from_numpy(keys.astype(np.int64))
    else:
        keys = silence_keys(tr)
    np.save(out / "silence_keys.npy", keys)

    cfg = CanvasConfig(**init["config"]) if init is not None else CanvasConfig()
    if a.gate_trans_w is not None:
        cfg.gate_trans_w = a.gate_trans_w
    cfg.rate = a.rate if a.rate is not None else meta.get("rate", cfg.rate)
    assert meta.get("rate", 1) == cfg.rate, f"data rate {meta.get('rate', 1)} != model rate {cfg.rate}"
    if a.w_onset is not None:
        cfg.w_onset = a.w_onset
    model = CanvasModel(cfg, silence_frame=meta["silence_frame"], silence_keys=keys).to(dev)
    if init is not None:
        missing, unexpected = model.load_state_dict(init["model"], strict=False)
        print(f"init: new (zero-init) params {missing}, unused {unexpected}")
        assert all(k.startswith(("time_phi", "onset_head")) for k in missing) and not unexpected
    print("params:", {k: f"{v / 1e6:.2f}M" for k, v in param_report(model).items()})
    print(f"canvas slots: S={model.S} (padded)")
    if a.compile:
        for b in list(model.layers) + list(model.den_layers) + list(model.dep_layers):
            b.compile()

    decay, no_decay = [], []
    for n, q in model.named_parameters():
        if not q.requires_grad:
            continue
        (no_decay if q.dim() < 2 or "emb" in n or n.endswith("_pos") or "query" in n else decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "args": vars(a)}, indent=2))

    batcher = Batcher(tr, a.batch_size, dev, seed=0)
    log = open(out / "log.jsonl", "a")
    best = float("inf")
    t0, frames = time.time(), 0
    for step in range(a.max_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        x = batcher.next()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x, depth_frac=a.depth_frac, den_frac=a.den_frac)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        model.ema_update()
        frames += x.shape[0] * x.shape[1]
        if a.bench and step == 2:
            torch.cuda.synchronize(); t0, frames = time.time(), 0
        if a.bench and step == a.bench + 2:
            torch.cuda.synchronize()
            print(f"bench: {frames / (time.time() - t0):,.0f} frames/s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                  f"loss {float(o['loss']):.3f}")
            return
        if step % a.log_every == 0:
            r = summarize(o)
            r.update(step=step, lr=lr_at(step, a), grad_norm=float(gn),
                     frames_per_s=frames / max(1e-9, time.time() - t0))
            r.pop("slot_err", None)
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"step {step} loss {r['loss']:.3f} c0 {r['c0']:.3f} gate {r['gate']:.3f} ({r['gate_acc']:.3f}) onset {r.get('onset', 0):.3f} "
                  f"canvas {r['canvas']:.3f} [o {r['canvas_other']:.3f} s {r['canvas_self']:.3f}] surprise {r['surprise']:.3f} "
                  f"enc_std {r['enc_std']:.2f} tgt_std {r['tgt_std']:.2f} | {r['frames_per_s']:,.0f} fr/s", flush=True)
            t0, frames = time.time(), 0
        if step > 0 and (step % a.eval_every == 0 or step == a.max_steps):
            ev = evaluate(model, va, a, dev)
            ev["step"] = step
            log.write(json.dumps({"eval": ev}) + "\n"); log.flush()
            print(f"EVAL {step}: loss {ev['loss']:.4f} c0 {ev['c0']:.4f} gate_acc {ev['gate_acc']:.4f} onset {ev.get('onset', 0):.4f} canvas {ev['canvas']:.4f} "
                  f"surprise {ev['surprise']:.4f}", flush=True)
            ck = {"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "eval": ev,
                  "silence_frame": meta["silence_frame"]}
            torch.save(ck, out / "ckpt_last.pt")
            if ev["loss"] < best:
                best = ev["loss"]
                torch.save(ck, out / "ckpt_best.pt")
    print(f"done. best val loss {best:.4f}")


if __name__ == "__main__":
    main()
