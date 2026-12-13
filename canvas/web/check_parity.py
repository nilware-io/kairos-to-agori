"""greedy, noise-free reference frames from PyTorch (f16-rounded weights, f32 math) for canvas_check.rs"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "canvas")); sys.path.insert(0, str(ROOT))
from canvas_model import CanvasConfig, CanvasModel
from model import Sampling
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = CanvasConfig(**ck["config"])
sd0 = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
m = CanvasModel(cfg, silence_frame=ck["silence_frame"], silence_keys=sd0["silence_keys"].numpy())
sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
m.load_state_dict({k: (v.half().float() if v.is_floating_point() else v) for k, v in sd.items()})
m.eval()
torch.randn_like = lambda x, **k: torch.zeros_like(x)        # noise-free for comparison
val = np.memmap(ROOT / "data/val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
users = val[3, :120, :12].astype(np.int64)
st = m.init_state(Sampling(temp=0, top_k=0, temp_ac=0, top_k_ac=0), gate_threshold=-1.0)
frames, gates = [], []
for i in range(len(users)):
    f, g, s = m.step(st, None if i == 0 else torch.from_numpy(users[i])[None])
    frames.append(f[0].tolist()); gates.append(float(g))
json.dump({"users": users.tolist(), "frames": frames, "gates": gates}, open(sys.argv[2], "w"))
print("ref written; gate range", min(gates), max(gates))
