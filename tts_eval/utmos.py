"""utmos.py DIR [DIR...]: add UTMOS (SpeechMOS utmos22_strong, torch.hub) to DIR/scores.json-style output"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
for d in map(Path, sys.argv[1:]):
    mos = {}
    for f in sorted(d.glob("*.wav")):
        y, sr = sf.read(f, dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        y16 = resample_poly(y, 16000, sr).astype(np.float32)
        with torch.no_grad():
            mos[f.stem] = round(float(m(torch.from_numpy(y16)[None].cuda(), 16000)), 3)
    json.dump(mos, open(d / "utmos.json", "w"), indent=1)
    print(d.name, f"UTMOS mean {np.mean(list(mos.values())):.2f}", flush=True)
