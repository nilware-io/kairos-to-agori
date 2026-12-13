"""
Export weights for the browser (WASM) demo.

    python web/export_weights.py --ckpt runs/poc1/ckpt_last.pt --out web/www/assets

Writes:
  model.safetensors   RQTransformer weights (f16; upcast to f32 when loaded)
  model.json          ModelConfig
  mimi.safetensors    kyutai/mimi, only the 12 codebooks we use (f16, quantizer kept f32)
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import ModelConfig  # noqa: E402

N_Q = 12


def export_model(ckpt_path: str, out: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    tensors = {k: v.detach().to(torch.float16).contiguous() for k, v in sd.items()}
    save_file(tensors, str(out / "model.safetensors"))
    cfg = ck["config"]
    cfg = cfg if isinstance(cfg, dict) else cfg.to_dict()
    cfg = {**ModelConfig().to_dict(), **cfg}
    cfg["step"] = int(ck.get("step", 0))
    (out / "model.json").write_text(json.dumps(cfg, indent=2))
    n = sum(v.numel() for v in tensors.values())
    print(f"model: {n / 1e6:.1f}M params, step {cfg['step']} -> {out / 'model.safetensors'}")


def export_mimi(out: Path):
    hub = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    files = glob.glob(f"{hub}/hub/models--kyutai--mimi/snapshots/*/model.safetensors")
    if not files:
        from huggingface_hub import hf_hub_download
        files = [hf_hub_download("kyutai/mimi", "model.safetensors")]
    keep = {}
    with safe_open(files[0], "pt") as f:
        for k in f.keys():
            if ".layers." in k and "residual_vector_quantizer" in k:
                idx = int(k.split(".layers.")[1].split(".")[0])
                limit = 1 if "semantic" in k else N_Q - 1
                if idx >= limit:
                    continue
            t = f.get_tensor(k)
            if not k.startswith("quantizer") and t.is_floating_point():
                t = t.to(torch.float16)       # codebook sums/usages stay f32 (large values)
            keep[k] = t.contiguous()
    save_file(keep, str(out / "mimi.safetensors"))
    print(f"mimi: {len(keep)} tensors -> {out / 'mimi.safetensors'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "runs/poc1/ckpt_last.pt"))
    p.add_argument("--out", default=str(ROOT / "web/www/assets"))
    p.add_argument("--skip_mimi", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    export_model(a.ckpt, out)
    if not a.skip_mimi:
        export_mimi(out)
    for f in sorted(out.iterdir()):
        print(f"  {f.name:20s} {f.stat().st_size / 2**20:7.1f} MB")


if __name__ == "__main__":
    main()
