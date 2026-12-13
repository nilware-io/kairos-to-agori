"""canvas ckpt -> www/assets/model.safetensors (f16) + model.json   (Mimi weights reused from poc1)."""
import argparse, json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=str(ROOT / "runs/canvas1/ckpt_best.pt"))
p.add_argument("--out", default=str(Path(__file__).parent / "www/assets"))
p.add_argument("--f32", action="store_true")
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
out = {}
for k, v in sd.items():
    if k.startswith("tgt_self.") or k == "silence_keys":
        continue
    v = v.float() if k == "silence_frame" or a.f32 else v.half()
    out[k] = v.contiguous()
o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
save_file(out, o / "model.safetensors")
cfg = dict(ck["config"]); cfg["step"] = ck["step"]
(o / "model.json").write_text(json.dumps(cfg, indent=1))
mimi = ROOT / "web/www/assets/mimi.safetensors"
if not (o / "mimi.safetensors").exists():
    shutil.copy(mimi, o / "mimi.safetensors")
print(f"exported step {ck['step']}: {sum(v.numel() for v in out.values())/1e6:.2f}M values -> {o}")
