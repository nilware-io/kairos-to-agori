"""make_voice.py: VoxCPM2 voice design -> candidate child voices for Kairos (run in tts_eval/venv_voxcpm)"""
import json
from pathlib import Path
import numpy as np, soundfile as sf, torch
from voxcpm import VoxCPM
OUT = Path(__file__).parent / "voices/candidates"
DESCS = {
    "boy_cheerful": "A four-year-old little boy, cheerful and playful, high-pitched childlike voice",
    "boy_soft": "A five-year-old boy, soft, curious and sweet child voice",
    "boy_lively": "A three-year-old toddler boy, excited and lively, very young child voice",
    "girl_cheerful": "A four-year-old little girl, cheerful and playful, high-pitched childlike voice",
}
TEXT = "Μαμά! Κοίτα τι έφτιαξα! Ένα μεγάλο κόκκινο τρενάκι. Θέλεις να παίξουμε μαζί;"
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
sr = m.tts_model.sample_rate
for name, d in DESCS.items():
    for seed in range(3):
        torch.manual_seed(seed); np.random.seed(seed)
        y = m.generate(text=f"({d}){TEXT}", cfg_value=2.0, inference_timesteps=10)
        sf.write(OUT / f"{name}_{seed}.wav", y, sr)
        print(name, seed, f"{len(y)/sr:.1f}s", flush=True)
