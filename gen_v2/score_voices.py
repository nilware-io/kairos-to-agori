"""score child-voice candidates: Whisper CER + median F0 (no remote code)"""
import re, sys, unicodedata, json
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
TEXT = "Μαμά! Κοίτα τι έφτιαξα! Ένα μεγάλο κόκκινο τρενάκι. Θέλεις να παίξουμε μαζί;"
def norm(s):
    s = unicodedata.normalize("NFD", s.lower()); s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w ]", "", re.sub(r"\s+", " ", s)).strip()
def cer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))
def f0(y, sr=16000):
    fr, hop = 640, 160; out = []
    for a in range(0, len(y) - fr, hop):
        x = y[a:a + fr] - y[a:a + fr].mean()
        if (x ** 2).mean() < 1e-4: continue
        ac = np.correlate(x, x, "full")[fr - 1:]
        lo, hi = sr // 600, sr // 80
        k = lo + np.argmax(ac[lo:hi])
        if ac[k] > 0.4 * ac[0]: out.append(sr / k)
    return float(np.median(out)) if out else 0.0
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device="cuda")
rows = []
for f in sorted(Path(sys.argv[1]).glob("*.wav")):
    y, sr = sf.read(f, dtype="float32")
    y16 = resample_poly(y, 16000, sr).astype(np.float32)
    h = asr(y16, generate_kwargs={"language": "greek", "task": "transcribe"})["text"]
    rows.append({"voice": f.stem, "cer": round(cer(norm(TEXT), norm(h)), 3), "f0_hz": round(f0(y16)), "hyp": h})
for r in sorted(rows, key=lambda r: (r["cer"], -r["f0_hz"])): print(r)
json.dump(rows, open(Path(sys.argv[1]) / "scores.json", "w"), ensure_ascii=False, indent=1)
