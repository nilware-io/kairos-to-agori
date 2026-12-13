"""Streaming self-test: eager vs CUDA graph (greedy), per-frame latency."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from canvas_model import CanvasConfig, CanvasModel
from model import Sampling

torch.manual_seed(0)
meta = json.load(open("data/meta.json"))
m = CanvasModel(CanvasConfig(), silence_frame=meta["silence_frame"], silence_keys=np.array([0])).cuda().to(torch.bfloat16).eval()
g = Sampling(temp=0, top_k=0, temp_ac=0, top_k_ac=0)
se, sg = m.init_state(g, gate_threshold=-1.0), m.init_state(g, cuda_graph=True, gate_threshold=-1.0)   # gate always on: exercise depth
users = torch.randint(0, 2048, (80, 1, 12), device="cuda")
same = 0
for i in range(80):
    torch.manual_seed(i); fe, pe, ue = m.step(se, None if i == 0 else users[i])
    torch.manual_seed(i); fg, pg, ug = m.step(sg, None if i == 0 else users[i])
    same += int(torch.equal(fe, fg))
print(f"eager vs graph frames identical (noise differs per path, so not all expected): {same}/80; "
      f"p_speak eager {pe.item():.3f} graph {pg.item():.3f}; surprise {ue.item():.3f}")
def bench(st, n=200):
    for i in range(10): m.step(st, users[i % 80])
    torch.cuda.synchronize(); t = time.perf_counter()
    for i in range(n): m.step(st, users[i % 80])
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3
print(f"per-frame: eager {bench(se, 50):.1f} ms | cuda graph {bench(sg):.2f} ms (target ~2 ms, budget 80 ms)")
# run past the context and deep into the geometry table
st = m.init_state(g, cuda_graph=True)
for i in range(1500): m.step(st, users[i % 80])
print("1500 frames ok (ring buffer wrap + geometry table)")
