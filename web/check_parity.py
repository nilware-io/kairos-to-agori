"""Greedy parity between model.py (PyTorch, fp32 CPU) and the Rust/WASM port.

    python web/check_parity.py make  --ckpt runs/poc1/ckpt_last.pt --out /tmp/check.json
    (cargo run --release --example check -- web/www/assets /tmp/check.json > /tmp/rust.json)
    python web/check_parity.py compare --out /tmp/check.json --rust /tmp/rust.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import ModelConfig, RQTransformer, Sampling  # noqa: E402
from prepare_data import load_split  # noqa: E402


def make(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"] if isinstance(ck["config"], ModelConfig) else ModelConfig(**ck["config"])
    model = RQTransformer(cfg).eval()
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    # f16 round-trip, as the browser gets f16 weights
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
    val = load_split(str(ROOT / "data"), "val")
    user = np.asarray(val[0, : a.frames, : cfg.n_q]).astype(np.int64)
    st = model.init_state(1, Sampling(temp=0, top_k=0, temp_ac=0, top_k_ac=0))
    model.step(st, None)
    frames = []
    for u in user:
        _, f = model.step(st, torch.from_numpy(u)[None])
        frames.append(f[0].tolist())
    Path(a.out).write_text(json.dumps({"user": user.tolist(), "expected": frames}))
    print(f"wrote {a.out}: {len(frames)} frames")


def compare(a):
    exp = np.array(json.loads(Path(a.out).read_text())["expected"])
    got = np.array(json.loads(Path(a.rust).read_text())["frames"])
    first = next((i for i in range(len(exp)) if not (exp[i] == got[i]).all()), None)
    print(f"frames identical: {(exp == got).all(1).sum()}/{len(exp)} | token agreement {(exp == got).mean():.4f}"
          f" | c0 agreement {(exp[:, 0] == got[:, 0]).mean():.4f} | first divergence: {first}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["make", "compare"])
    p.add_argument("--ckpt", default=str(ROOT / "runs/poc1/ckpt_last.pt"))
    p.add_argument("--out", default="/tmp/check.json")
    p.add_argument("--rust", default="/tmp/rust.json")
    p.add_argument("--frames", type=int, default=100)
    a = p.parse_args()
    make(a) if a.cmd == "make" else compare(a)
