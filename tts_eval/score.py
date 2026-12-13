"""score.py: Whisper CER for tts_eval/out_<engine>/ (run in the main venv)"""
import glob, json, re, sys, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
HERE = Path(__file__).parent
S = json.load(open(HERE / "sentences.json"))

def piper_baseline():
    out = HERE / "out_piper"; out.mkdir(exist_ok=True)
    from piper import PiperVoice
    from piper import SynthesisConfig
    for v, name in (("el_GR-joy-medium", "joy"), ("el_GR-rapunzelina-low", "rap")):
        pv = PiperVoice.load(str(HERE.parent / f"voices/{v}.onnx"))
        for i, t in enumerate(S):
            ch = list(pv.synthesize(t, syn_config=SynthesisConfig(length_scale=1.0)))
            y = np.concatenate([c.audio_float_array for c in ch]); sf.write(out / f"{name}_{i:02d}.wav", y, ch[0].sample_rate)

def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w ]", "", re.sub(r"\s+", " ", s)).strip()

def cer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))

if not (HERE / "out_piper").exists():
    piper_baseline()
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device="cuda")
res = {}
for d in sorted(HERE.glob("out_*")):
    files = sorted(d.glob("*.wav"))
    if not files: continue
    cers, mos, per = [], [], []
    for f in files:
        y, sr = sf.read(f, dtype="float32")
        y16 = resample_poly(y, 16000, sr).astype(np.float32) if sr != 16000 else y
        i = int(f.stem.split("_")[-1])
        hyp = asr(y16, generate_kwargs={"language": "greek", "task": "transcribe"})["text"]
        c = cer(norm(S[i]), norm(hyp)); cers.append(c)
        per.append({"file": f.name, "cer": round(c, 3), "hyp": hyp})
    res[d.name] = {"n": len(files), "cer": float(np.mean(cers)), "cer_median": float(np.median(cers)),
                   "bad(>20%)": int(sum(c > 0.2 for c in cers))}
    json.dump(per, open(d / "scores.json", "w"), ensure_ascii=False, indent=1)
    print(d.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[d.name].items()}, flush=True)
json.dump(res, open(HERE / "scores.json", "w"), indent=1)
