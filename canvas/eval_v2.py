"""
canvas1 vs canvas2 on held-out v2 episodes (data_v2/val.bin): the model hears the real adult channel and
generates Kairos' channel. Timing (latency, responded, false interruptions) + Whisper content of Kairos' speech.

    .venv/bin/python canvas/eval_v2.py --ckpt2 runs/canvas2/ckpt_best.pt
Writes runs/compare_v2/{results.json, wav/*.wav}. eval_compare.py is only imported.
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
from model import Sampling  # noqa: E402

OUT = ROOT / "runs/compare_v2"


def episode_texts():
    t = {}
    for f in ["gen_v2/child_episodes.jsonl", "gen_v2/story_episodes.jsonl"]:   # (v2_daily reuses these ids)
        if (ROOT / f).exists():
            for l in open(ROOT / f):
                e = json.loads(l)
                says = [ev["text"] for ev in e["events"] if ev.get("ch") == "model" and ev["kind"] == "say"]
                says += [ev["text"] for ev in e["events"] if ev["kind"] == "barge" and ev.get("by") == "model"]
                t[e["id"]] = says
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(ROOT / "data_v2"))
    p.add_argument("--ckpt1", default=str(ROOT / "runs/canvas1/ckpt_best.pt"))
    p.add_argument("--ckpt2", default=str(ROOT / "runs/canvas2/ckpt_best.pt"))
    p.add_argument("--seeds", type=int, default=2, help="rollouts per episode")
    p.add_argument("--thr", default="0.5", help="gate thresholds, comma list -> one system per (model, thr)")
    p.add_argument("--models", default="canvas1,canvas2")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "wav").mkdir(exist_ok=True)
    data = Path(a.data_dir)
    val = np.memmap(data / "val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
    segs = [json.loads(l)["segments"][0] for l in open(data / "manifest_val.jsonl")]
    lens = [min(1024, s["frames"]) for s in segs]
    ids = [s["id"] for s in segs]
    texts = episode_texts()
    keys = torch.load(a.ckpt2, map_location="cpu", weights_only=False)["model"]["silence_keys"].to(DEV)
    samp = Sampling(temp=0.8, top_k=250, temp_ac=0.7, top_k_ac=250)

    import functools
    gens = {}
    for mname, path in [("canvas1", a.ckpt1), ("canvas2", a.ckpt2)]:
        if mname not in a.models.split(","):
            continue
        m, step = load("canvas", path)
        m = m.to(torch.bfloat16)
        base_init = m.init_state
        for thr in map(float, a.thr.split(",")):
            m.init_state = functools.partial(base_init, gate_threshold=thr)
            name = f"{mname}@{thr:g}"
            gens[name] = [[rollout("canvas", m, val[e, :lens[e], :12], samp, seed=e * 10 + s)[0] for s in range(a.seeds)]
                          for e in range(len(lens))]
            print(name, "step", step, "rollouts done", flush=True)
        del m; torch.cuda.empty_cache()

    from prepare_data import MimiCodec
    codec = MimiCodec(str(DEV))
    user_w, ref_w, acts = [], [], []
    for e in range(len(lens)):
        w = codec.decode(val[e, :lens[e]])
        user_w.append(w[0]); ref_w.append(w[1]); acts.append(user_activity(w[0]))
    sil = lambda c: ~is_sil(torch.from_numpy(np.asarray(c).astype(np.int64)).to(DEV), keys).cpu().numpy()
    ref_speak = [sil(val[e, :lens[e], 12:]) for e in range(len(lens))]
    ends = [turn_ends(acts[e], ref_speak[e]) for e in range(len(lens))]
    systems = {"reference": [[(ref_w[e], ref_speak[e])] for e in range(len(lens))]}
    for name, g in gens.items():
        systems[name] = []
        for e in range(len(lens)):
            row = []
            for s, c in enumerate(g[e]):
                w = codec.decode(np.concatenate([val[e, :len(c), :12], c], 1))[1]
                row.append((w, sil(c)))
                if s == 0:
                    n = min(len(user_w[e]), len(w))
                    sf.write(OUT / "wav" / f"{ids[e].replace('/', '_')}_{name}.wav", np.stack([user_w[e][:n], w[:n]], 1), 24000)
            systems[name].append(row)
    for e in range(len(lens)):
        sf.write(OUT / "wav" / f"{ids[e].replace('/', '_')}_reference.wav", np.stack([user_w[e], ref_w[e]], 1), 24000)
    del codec; torch.cuda.empty_cache()

    from scipy.signal import resample_poly
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device=DEV)
    HALLU = re.compile(r"υπ[οό]τιτλ\w*|authorwave|subtitles?\b.*|ευχαριστώ που παρακολουθήσατε", re.I)
    norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    vocab = {w for says in texts.values() for t in says for w in norm(t).split()}

    def transcribe(w, speak):
        sg = [(x, y) for x, y in runs(clean(speak, min_on=4, min_off=6)) if y - x >= 4]
        sg = [(c, min(c + 300, y)) for x, y in sg for c in range(x, y, 300)]      # Whisper: <= 24 s per clip
        if not sg:
            return ""
        clips = [resample_poly(w[max(0, x * FR - 4800): y * FR + 4800], 2, 3).astype(np.float32) for x, y in sg]
        outs = asr(clips, batch_size=16, generate_kwargs={"language": "greek", "task": "transcribe"})
        return norm(" ".join(HALLU.sub(" ", o["text"]) for o in outs))

    def wer(r, h):
        r, h = r.split(), h.split()
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
        return d[len(h)] / max(1, len(r))

    res = {}
    for name, rows in systems.items():
        tl, words, invoc, wers, ex = [], 0, 0, [], []
        for e, row in enumerate(rows):
            script = norm(" ".join(texts.get(ids[e].split("/")[-1], [])))
            for s, (w, speak) in enumerate(row):
                tl.append(timing(acts[e], speak, ends[e]))
                hyp = transcribe(w, speak)
                ws = hyp.split(); words += len(ws); invoc += sum(x in vocab for x in ws)
                wers.append(wer(script, hyp))
                if s == 0 and e < 6:
                    ex.append({"id": ids[e], "said": hyp[:240], "script": script[:240]})
        lat = sum((t["latencies_ms"] for t in tl), [])
        mins = sum(t["minutes"] for t in tl)
        res[name] = {"latency_ms_median": float(np.median(lat)) if lat else None,
                     "responded_frac": len(lat) / max(1, sum(t["turn_ends"] for t in tl)),
                     "false_interruptions_per_min": sum(t["false_interruptions"] for t in tl) / mins,
                     "speech_frac": float(np.mean([t["model_speech_frac"] for t in tl])),
                     "words": words, "in_vocab_frac": invoc / max(1, words), "wer_vs_script": float(np.mean(wers)),
                     "examples": ex}
        print(name, {k: v for k, v in res[name].items() if k != "examples"}, flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
