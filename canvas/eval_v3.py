"""
canvas3 (rate k) vs canvas2 (80 ms) on the same held-out audio (data_v3_r{k}/val.bin).

Phase 0 of the polyphase stream has no delay, so val[e, k-1::k] is exactly the 80 ms Mimi stream of the same
span: canvas2 runs on that, canvas3 on the full interleaved stream. canvas3's output is brought back to the
80 ms grid for scoring: audio = mean of the k phase decodes (each re-aligned), speech mask = any phase speaks.
Then the same timing + Whisper metrics as eval_v2.

    .venv/bin/python canvas/eval_v3.py --rate 2 --ckpt3 runs/canvas3_r2/ckpt_best.pt --thr 0.4
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from eval_compare import DEV, FR, clean, is_sil, load, rollout, runs, timing, turn_ends, user_activity  # noqa: E402
from eval_v2 import episode_texts  # noqa: E402
from model import Sampling  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=int, default=2)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--ckpt2", default=str(ROOT / "runs/canvas2/ckpt_best.pt"))
    p.add_argument("--ckpt3", default=None)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--thr", default="0.4", help="gate thresholds (comma list), applied to both models")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    k = a.rate
    data = Path(a.data_dir or ROOT / f"data_v3_r{k}")
    ckpt3 = a.ckpt3 or str(ROOT / f"runs/canvas3_r{k}/ckpt_best.pt")
    out = Path(a.out or ROOT / f"runs/compare_v3_r{k}"); (out / "wav").mkdir(parents=True, exist_ok=True)
    val = np.memmap(data / "val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
    segs = [json.loads(l)["segments"][0] for l in open(data / "manifest_val.jsonl")]
    lens = [min(1024, s["frames"]) // k * k for s in segs]
    ids = [s["id"] for s in segs]
    texts = episode_texts()
    keys = torch.load(ckpt3, map_location="cpu", weights_only=False)["model"]["silence_keys"].to(DEV)
    samp = Sampling(temp=0.8, top_k=250, temp_ac=0.7, top_k_ac=250)
    E = len(lens)

    import functools
    gens = {}
    for mname, path, sub in [("canvas2", a.ckpt2, True), (f"canvas3x{k}", ckpt3, False)]:
        m, step = load("canvas", path)
        assert m.cfg.rate == (1 if sub else k), (mname, m.cfg.rate)
        m = m.to(torch.bfloat16)
        base_init = m.init_state
        for thr in map(float, a.thr.split(",")):
            m.init_state = functools.partial(base_init, gate_threshold=thr)
            name = f"{mname}@{thr:g}"
            gens[name] = [[rollout("canvas", m, val[e, k - 1:lens[e]:k, :12] if sub else val[e, :lens[e], :12], samp,
                                   seed=e * 10 + s)[0] for s in range(a.seeds)] for e in range(E)]
            print(name, "step", step, "rollouts done", flush=True)
        del m; torch.cuda.empty_cache()

    from prepare_data import MimiCodec
    codec = MimiCodec(str(DEV))
    sil = lambda c: ~is_sil(torch.from_numpy(np.asarray(c).astype(np.int64)).to(DEV), keys).cpu().numpy()

    def model_audio_80(c):
        """(T*k, 12) polyphase model codes -> 80 ms-grid audio + speech mask"""
        hop = FR // k
        n80 = len(c) // k
        ws = []
        for j in range(k):                       # stream slot j = phase k-1-j (prep_v3: ordered by end time)
            ph = k - 1 - j
            w = codec.decode(np.concatenate([np.zeros((n80, 12), np.uint16), c[j::k][:n80]], 1))[1]
            ws.append(np.concatenate([w[ph * hop:], np.zeros(ph * hop, np.float32)]))
        sp = sil(c)[: n80 * k].reshape(n80, k).any(1)
        return np.mean(ws, 0), sp

    user_w, ref_w, acts, ref_speak = [], [], [], []
    for e in range(E):
        v80 = np.asarray(val[e, k - 1:lens[e]:k])
        w = codec.decode(v80)
        user_w.append(w[0]); ref_w.append(w[1]); acts.append(user_activity(w[0])); ref_speak.append(sil(v80[:, 12:]))
    ends = [turn_ends(acts[e], ref_speak[e]) for e in range(E)]
    systems = {"reference": [[(ref_w[e], ref_speak[e])] for e in range(E)]}
    for name, g in gens.items():
        systems[name] = []
        for e in range(E):
            row = []
            for s, c in enumerate(g[e]):
                if name.startswith("canvas2"):
                    w, sp = codec.decode(np.concatenate([np.asarray(val[e, :lens[e]:k, :12])[:len(c)], c], 1))[1], sil(c)
                else:
                    w, sp = model_audio_80(c)
                row.append((w, sp))
                if s == 0:
                    n = min(len(user_w[e]), len(w))
                    sf.write(out / "wav" / f"{ids[e].replace('/', '_')}_{name}.wav", np.stack([user_w[e][:n], w[:n]], 1), 24000)
            systems[name].append(row)
    for e in range(E):
        sf.write(out / "wav" / f"{ids[e].replace('/', '_')}_reference.wav", np.stack([user_w[e], ref_w[e]], 1), 24000)
    del codec; torch.cuda.empty_cache()

    from scipy.signal import resample_poly
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device=DEV)
    HALLU = re.compile(r"υπ[οό]τιτλ\w*|authorwave|subtitles?\b.*|ευχαριστώ που παρακολουθήσατε", re.I)
    norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    vocab = {w for says in texts.values() for t in says for w in norm(t).split()}

    def transcribe(w, speak):
        sg = [(x, y) for x, y in runs(clean(speak, min_on=4, min_off=6)) if y - x >= 4]
        sg = [(c, min(c + 300, y)) for x, y in sg for c in range(x, y, 300)]
        if not sg:
            return ""
        clips = [resample_poly(w[max(0, x * FR - 4800): y * FR + 4800], 2, 3).astype(np.float32) for x, y in sg]
        outs = asr(clips, batch_size=16, generate_kwargs={"language": "greek", "task": "transcribe"})
        return norm(" ".join(HALLU.sub(" ", o["text"]) for o in outs))

    res = {}
    for name, rows in systems.items():
        tl, words, invoc, ex = [], 0, 0, []
        for e, row in enumerate(rows):
            for s, (w, speak) in enumerate(row):
                tl.append(timing(acts[e], speak, ends[e]))
                hyp = transcribe(w, speak)
                ws = hyp.split(); words += len(ws); invoc += sum(x in vocab for x in ws)
                if s == 0 and e < 6:
                    ex.append({"id": ids[e], "said": hyp[:200]})
        lat = sum((t["latencies_ms"] for t in tl), [])
        mins = sum(t["minutes"] for t in tl)
        res[name] = {"latency_ms_median": float(np.median(lat)) if lat else None,
                     "responded_frac": len(lat) / max(1, sum(t["turn_ends"] for t in tl)),
                     "false_interruptions_per_min": sum(t["false_interruptions"] for t in tl) / mins,
                     "speech_frac": float(np.mean([t["model_speech_frac"] for t in tl])),
                     "words": words, "in_vocab_frac": invoc / max(1, words), "examples": ex}
        print(name, {kk: v for kk, v in res[name].items() if kk != "examples"}, flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
