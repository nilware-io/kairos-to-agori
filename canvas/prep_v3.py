"""
canvas3 data: polyphase Mimi at k x 12.5 Hz.

Mimi is fixed at 80 ms frames. For rate k we encode the same stereo audio k times, phase p delayed by
p*1920/k samples, and interleave by window end time: output frame n*k + (k-1-p) is the Mimi token of phase p
for its n-th 80 ms window, so frame i covers the 80 ms ending at (i+1)*80/k ms: a fresh token every 80/k ms
(each token stays in Mimi's own distribution). Phase 0 (no delay) = frames k-1, 2k-1, ...

    .venv/bin/python canvas/prep_v3.py --rate 2 --wav_dirs gen_v2/mix_s0,gen_v2/mix_s1,gen_v2/mix_s2 --out data_v3_r2

Layout as data/ (24 streams: user c0..c11, model c0..c11); meta.json gets "rate" and "frame_ms".
Validation split = same episode ids as prep_v2 (hash order), so v2/v3 results are comparable.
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


def polyphase_codes(mimi: MimiCodec, y: np.ndarray, k: int) -> np.ndarray:
    """y (C, T) -> (F*k, C*12): phase-interleaved Mimi codes."""
    hop = FRAME // k
    F_ = y.shape[1] // FRAME
    phases = []
    for p in range(k):
        yp = np.concatenate([np.zeros((y.shape[0], p * hop), np.float32), y], axis=1)[:, : F_ * FRAME]
        phases.append(mimi.encode(np.ascontiguousarray(yp)))                     # (F, C*12)
    # phase p is delayed by p*hop, i.e. its n-th window ends p*hop EARLIER: order by end time, so that
    # frame i = n*k + (k-1-p) ends at (i+1)*80/k ms (causal streaming order)
    return np.stack(phases[::-1], 1).reshape(F_ * k, -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=int, required=True, help="frames per 80 ms (1, 2, 3, 4 ... 8)")
    p.add_argument("--wav_dirs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val_eps", type=int, default=6)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    a = p.parse_args()
    assert FRAME % a.rate == 0
    out = Path(ROOT / a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in a.wav_dirs.split(",") for f in glob.glob(f"{ROOT / d}/*.wav"))
    ids = sorted({Path(f).stem for f in files}, key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    val_ids = set(ids[: a.val_eps])
    mimi = MimiCodec("cuda")
    meta = json.loads((ROOT / "data/meta.json").read_text())
    silence = np.asarray(meta["silence_frame"], np.uint16)
    packers = {s: Packer(out / f"{s}.bin", a.window, a.stride, silence) for s in ("train", "val")}
    for i, f in enumerate(files):
        y, sr = sf.read(f, dtype="float32")
        assert sr == 24000 and y.ndim == 2
        codes = polyphase_codes(mimi, np.ascontiguousarray(y.T), a.rate)
        tag = f"{Path(f).parent.name}/{Path(f).stem}"
        packers["val" if Path(f).stem in val_ids else "train"].add(tag, codes)
        if i % 20 == 0:
            print(f"{i}/{len(files)} {tag} {len(codes)} frames", flush=True)
    stats = {s: pk.close() for s, pk in packers.items()}
    meta.update({"format": "kairos-lite/v3", "rate": a.rate, "frame_ms": 80 / a.rate, "frame_rate": 12.5 * a.rate,
                 "shape": {s: [st["windows"], a.window, 24] for s, st in stats.items()},
                 "stats": stats, "val_ids": sorted(val_ids), "sources": a.wav_dirs})
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
