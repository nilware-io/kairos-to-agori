"""
v2 stereo episodes (gen_v2 render: L = adult + noise, R = Kairos) -> Mimi codes in poc1's packed format.

    .venv/bin/python canvas/prep_v2.py --wav_dirs gen_v2/mix_s0,gen_v2/mix_s1 --out data_v2

Same layout as data/ (window 1024, 24 streams: user c0..c11, model c0..c11). Validation = whole episodes
(by id, so all noise variants of an episode land in the same split). poc1's prepare_data.py is only imported.
"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prepare_data import FRAME, MimiCodec, Packer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wav_dirs", required=True)
    p.add_argument("--out", default=str(ROOT / "data_v2"))
    p.add_argument("--val_eps", type=int, default=6, help="episodes held out (all their variants)")
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in a.wav_dirs.split(",") for f in glob.glob(f"{ROOT / d}/*.wav"))
    ids = sorted({Path(f).stem for f in files}, key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    val_ids = set(ids[: a.val_eps])
    mimi = MimiCodec("cuda")
    silence = np.asarray(json.loads((ROOT / "data/meta.json").read_text())["silence_frame"], np.uint16)
    packers = {s: Packer(out / f"{s}.bin", a.window, a.stride, silence) for s in ("train", "val")}
    for i, f in enumerate(files):
        y, sr = sf.read(f, dtype="float32")
        assert sr == 24000 and y.ndim == 2
        T = len(y) // FRAME * FRAME
        codes = mimi.encode(np.ascontiguousarray(y[:T].T))                     # (F, 24): user, model
        tag = f"{Path(f).parent.name}/{Path(f).stem}"
        packers["val" if Path(f).stem in val_ids else "train"].add(tag, codes)
        if i % 20 == 0:
            print(f"{i}/{len(files)} {tag} {len(codes)} frames", flush=True)
    stats = {s: pk.close() for s, pk in packers.items()}
    meta = json.loads((ROOT / "data/meta.json").read_text())
    meta.update({"format": "kairos-lite/v2", "shape": {s: [st["windows"], a.window, 24] for s, st in stats.items()},
                 "stats": stats, "val_ids": sorted(val_ids), "sources": a.wav_dirs})
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
