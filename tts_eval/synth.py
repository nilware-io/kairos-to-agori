"""synth.py ENGINE OUTDIR : synthesize sentences.json for 4 reference voices; writes wavs + times.json"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
eng, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
S = json.load(open("sentences.json"))
refs = ["m0", "m1", "f0", "f1"]
if eng == "chatterbox":
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    m = ChatterboxMultilingualTTS.from_pretrained(device="cuda"); sr = m.sr
    def say(t, r): return m.generate(t, language_id="el", audio_prompt_path=f"refs/fleurs_{r}.wav").squeeze().cpu().numpy()
elif eng == "voxcpm":
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate
    def say(t, r): return m.generate(text=t, reference_wav_path=f"refs/fleurs_{r}.wav", cfg_value=2.0, inference_timesteps=10)
elif eng == "zonos":
    from transformers import AutoModel
    m = AutoModel.from_pretrained("Zyphra/ZONOS3-Mini-hf", trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    cache = {}
    def say(t, r):
        if r not in cache:
            y, s = sf.read(f"refs/fleurs_{r}.wav"); cache[r] = m.embed_speaker(torch.tensor(y, dtype=torch.float32), s)
        o = m.generate(t, speaker_embedding=cache[r], language="el", seed=0)
        say.sr = o.sampling_rate
        return o.waveform.float().numpy()
    sr = None
times = []
say(S[0], refs[0])  # warm-up
for r in refs:
    for i, t in enumerate(S):
        torch.cuda.synchronize(); t0 = time.time()
        y = np.asarray(say(t, r), dtype=np.float32).squeeze()
        torch.cuda.synchronize(); dt = time.time() - t0
        s = sr or say.sr
        sf.write(out / f"{r}_{i:02d}.wav", y, s)
        times.append({"ref": r, "i": i, "sec": dt, "dur": len(y) / s})
json.dump(times, open(out / "times.json", "w"))
tot = sum(x["sec"] for x in times); dur = sum(x["dur"] for x in times)
print(f"{eng}: RTF {tot/dur:.3f} ({dur:.0f} s audio in {tot:.0f} s), VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
