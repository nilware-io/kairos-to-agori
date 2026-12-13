"""clone gen_v2/voices/kairos.wav with an engine; writes out_child_<engine>/"""
import sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
eng = sys.argv[1]; out = Path(f"out_child_{eng}"); out.mkdir(exist_ok=True)
REF = "../gen_v2/voices/kairos.wav"
S = ["Μαμά! Κοίτα τι έφτιαξα!", "Γιατί ο ουρανός είναι μπλε;", "Εεεί, μίλα μου!", "Βαριέμαι... παίζουμε;",
     "Θέλω το κόκκινο αυτοκινητάκι!", "Καλά... θα παίξω μόνος μου.", "Και μετά; Τι έκανε ο λύκος;", "Ναι! Εγώ μόνος μου!"]
if eng == "zonos":
    from transformers import AutoModel
    m = AutoModel.from_pretrained("Zyphra/ZONOS3-Mini-hf", trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    w, s = sf.read(REF); emb = m.embed_speaker(torch.tensor(w, dtype=torch.float32), s)
    def say(t):
        o = m.generate(t, speaker_embedding=emb, language="el", seed=0); return o.waveform.float().numpy(), o.sampling_rate
else:
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    def say(t): return m.generate(text=t, reference_wav_path=REF, cfg_value=2.0, inference_timesteps=10), m.tts_model.sample_rate
t0 = time.time()
for i, t in enumerate(S):
    y, sr = say(t); sf.write(out / f"kairos_{i:02d}.wav", np.asarray(y).squeeze(), sr)
print(eng, f"{time.time()-t0:.0f}s")
