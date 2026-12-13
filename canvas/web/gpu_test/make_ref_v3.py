"""Reference frames for the WebGPU canvas3/canvas4 port: python streaming step, greedy, no noise, gate open.
    .venv/bin/python canvas/web/gpu_test/make_ref_v3.py runs/canvas3_r2/ckpt_best.pt canvas3"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "canvas"))
from canvas_model import CanvasConfig, CanvasModel
from model import Sampling
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
name = sys.argv[2]
cfg = CanvasConfig(**ck["config"])
m = CanvasModel(cfg, silence_frame=ck["silence_frame"], silence_keys=ck["model"]["silence_keys"].numpy()).eval()
m.load_state_dict(ck["model"], strict=False)
m = m.half().float()                                    # the browser gets f16 weights
data = ROOT / f"data_v3_r{cfg.rate}"
val = np.memmap(data / "val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
users = np.asarray(val[1, :150, :12]).astype(np.int64)
torch.randn_like = lambda x, **k: torch.zeros_like(x)    # noise 0
st = m.init_state(Sampling(0, 0, 0, 0), gate_threshold=-1.0)
frames, gates, sur, soon = [], [], [], []
with torch.no_grad():
    for i in range(150):
        f, g, s = m.step(st, None if i == 0 else torch.from_numpy(users[i - 1])[None])
        frames.append(f[0].tolist()); gates.append(float(g[0])); sur.append(float(s[0])); soon.append(float(st["soon"][0]))
out = {"users": users.tolist(), "frames": frames, "gates": gates, "surprise": sur, "soon": soon}
(Path(__file__).parent / "ref" / f"{name}_ref.json").write_text(json.dumps(out))
print(name, "gate mean", np.mean(gates), "soon mean", np.mean(soon), "distinct frames", len({tuple(f) for f in frames}))
