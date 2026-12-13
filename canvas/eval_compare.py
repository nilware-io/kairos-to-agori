"""
Compare the canvas model with poc1 on held-out val episodes:
  1. loss  — teacher-forced CE per codebook on the frames where the model speaks
  2. content — free-running rollouts (real user audio codes in, model generates), Whisper on the output
  3. timing — response latency after user turn ends, false interruptions, missed responses

    python canvas/eval_compare.py [--stage all|loss|rollout|whisper|report]
Outputs in runs/compare/: results.json, rollouts_<name>.npz, wav/, timing plots.  MIT license.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from model import ModelConfig, RQTransformer, Sampling, build_streams  # noqa: E402
from canvas_model import CanvasConfig, CanvasModel  # noqa: E402

OUT = ROOT / "runs/compare"
DEV = torch.device("cuda")
FR = 1920
MODELS = {
    "poc1 (68.7M)": ("poc1", ROOT / "runs/poc1/ckpt_best.pt"),
    "poc1-small (30M)": ("poc1", ROOT / "runs/poc1_small/ckpt_best.pt"),
    "canvas (24.6M)": ("canvas", ROOT / "runs/canvas1/ckpt_best.pt"),
}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load(kind, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    if kind == "poc1":
        m = RQTransformer(ModelConfig(**ck["config"]))
    else:
        m = CanvasModel(CanvasConfig(**ck["config"]), silence_frame=ck["silence_frame"],
                        silence_keys=sd["silence_keys"].numpy())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    # canvas2 checkpoints predate canvas3's zero-initialised time/onset parameters
    assert not unexpected and all(k.startswith(("time_phi", "onset_head")) for k in missing), (missing, unexpected)
    return m.to(DEV).eval(), ck.get("step")


def silence_keys():
    return torch.from_numpy(np.load(ROOT / "runs/canvas1/silence_keys.npy")).to(DEV)


def is_sil(codes, keys):
    c = codes.long()
    key = ((c[..., 0] * 2048 + c[..., 1]) * 2048 + c[..., 2]) * 2048 + c[..., 3]
    return torch.isin(key, keys)


# =========================================================================== 1. loss


@torch.no_grad()
def poc1_loss(m, x, keys):
    """per-codebook CE on speaking frames of the model stream (same frames as the canvas metric)."""
    cfg = m.cfg
    x = x.long()
    inputs, delayed = build_streams(x, cfg.bos)
    B, T, _ = x.shape
    h = m.temporal(inputs, torch.arange(T, device=DEV))
    speak = ~is_sil(x[..., 12:], keys)                                   # (B, T) for m[t]
    ce0 = F.cross_entropy(m.head0(h).float().transpose(1, 2), delayed[..., 0], reduction="none")  # c0 of m[t] at row t
    # acoustic of m[t] lives in row t+1 (delayed by one frame)
    hf, df = h[:, 1:].flatten(0, 1), delayed[:, 1:].flatten(0, 1)
    sp = speak[:, :-1].flatten()
    idx = sp.nonzero().squeeze(1)
    lg = m.depth(hf[idx], df[idx, :-1]).float()
    ce_ac = F.cross_entropy(lg.transpose(1, 2), df[idx, 1:], reduction="none").mean(0)   # (11,)
    # speak/silence decision implied by c0: probability mass on c0 values of the silence patterns
    sil_c0 = torch.unique(keys // (2048 ** 3))
    p_sil = m.head0(h).float().softmax(-1)[..., sil_c0].sum(-1)
    acc = ((p_sil < 0.5) == speak).float().mean()
    return ce0[speak].mean(), ce_ac, acc, speak.float().mean()


def stage_loss(val, n_batches, bs=8):
    keys = silence_keys()
    res = {}
    for name, (kind, path) in MODELS.items():
        m, step = load(kind, path)
        acc = {"c0": 0.0, "ac": np.zeros(11), "speak_acc": 0.0}
        torch.manual_seed(0)
        for b in range(n_batches):
            x = torch.from_numpy(val[b * bs:(b + 1) * bs].astype(np.int64)).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if kind == "poc1":
                    c0, ac, sa, _ = poc1_loss(m, x, keys)
                else:
                    o = m(x, depth_frac=1.0, den_frac=1.0)
                    c0, ac, sa = o["c0"], o["acoustic"], o["gate_acc"]
            acc["c0"] += float(c0) / n_batches
            acc["ac"] += np.asarray(ac.float().cpu()) / n_batches
            acc["speak_acc"] += float(sa) / n_batches
        res[name] = {"step": step, "params_M": sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6,
                     "ce_c0_speaking": acc["c0"], "ce_acoustic_mean": float(acc["ac"].mean()),
                     "loss_speaking": acc["c0"] + 0.25 * float(acc["ac"].sum()),
                     "speak_silence_acc": acc["speak_acc"]}
        if kind == "canvas":
            ev = []
            torch.manual_seed(0)
            for b in range(n_batches):
                x = torch.from_numpy(val[b * bs:(b + 1) * bs].astype(np.int64)).to(DEV)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m(x, depth_frac=1.0, den_frac=1.0)
                ev.append([float(o["canvas_other"]), float(o["canvas_self"]), float(o["surprise"]), float(o["tgt_std"])]
                          + o["slot_err"].float().cpu().tolist())
            ev = np.mean(ev, 0)
            res[name].update(canvas_other=ev[0], canvas_self=ev[1], surprise=ev[2], target_std=ev[3],
                             slot_err_by_index=ev[4:].tolist())
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if k != "slot_err_by_index"})
        del m
        torch.cuda.empty_cache()
    return res


# =========================================================================== 2. rollouts


@torch.no_grad()
def rollout(kind, m, user, samp, seed):
    """user (T, 12) real codes -> generated model stream (T, 12) [+ gate, surprise for canvas]"""
    torch.manual_seed(seed)
    T = len(user)
    u = torch.from_numpy(user.astype(np.int64)).to(DEV)
    frames, gates, sur = [], [], []
    if kind == "poc1":
        st = m.init_state(1, samp, cuda_graph=True)
        for t in range(T + 1):
            _, f = m.step(st, None if t == 0 else u[t - 1:t])
            if f is not None:
                frames.append(f[0])
        return torch.stack(frames).cpu().numpy(), None, None
    st = m.init_state(samp, cuda_graph=True)
    for t in range(T):
        f, g, s = m.step(st, None if t == 0 else u[t - 1:t])
        frames.append(f[0]); gates.append(g[0]); sur.append(s[0])
    return (torch.stack(frames).cpu().numpy(), torch.stack(gates).float().cpu().numpy(),
            torch.stack(sur).float().cpu().numpy())


def stage_rollout(val, lens, n_eps):
    samp = Sampling(temp=0.8, top_k=250, temp_ac=0.7, top_k_ac=250)
    for name, (kind, path) in MODELS.items():
        m, _ = load(kind, path)
        m = m.to(torch.bfloat16)
        gen, gates, surs = [], [], []
        for e in range(n_eps):
            T = int(lens[e])
            f, g, s = rollout(kind, m, val[e, :T, :12], samp, seed=e)
            gen.append(f); gates.append(g if g is not None else np.zeros(0)); surs.append(s if s is not None else np.zeros(0))
        np.savez(OUT / f"rollouts_{slug(name)}.npz", lens=lens[:n_eps], gen=np.concatenate(gen),
                 gate=np.concatenate(gates), surprise=np.concatenate(surs))
        print("rollouts done:", name)
        del m
        torch.cuda.empty_cache()


# =========================================================================== 3. timing


def runs(mask):
    """bool (T,) -> list of (start, end) half-open runs of True"""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def clean(mask, min_on=3, min_off=4):
    """close gaps < min_off frames, drop bursts < min_on frames"""
    mask = mask.copy()
    for a, b in runs(~mask):
        if b - a < min_off and a > 0 and b < len(mask):
            mask[a:b] = True
    for a, b in runs(mask):
        if b - a < min_on:
            mask[a:b] = False
    return mask


def user_activity(wav_user):
    f = wav_user[: len(wav_user) // FR * FR].reshape(-1, FR)
    db = 10 * np.log10((f ** 2).mean(1) + 1e-10)
    thr = max(np.percentile(db, 20) + 12, -50)
    return clean(db > thr, min_on=4, min_off=6)


def turn_ends(user_act, ref_speak, max_lat=40):
    """user turn ends where a response is expected: user segment >= 1 s, then >= 0.5 s quiet,
    and the reference (data) model started speaking within 3.2 s."""
    T = min(len(user_act), len(ref_speak))
    ua, rs = user_act[:T], clean(ref_speak[:T])
    on = [a for a, b in runs(rs)]
    ends = []
    for a, b in runs(ua):
        if b - a < 12 or b >= T - 6 or ua[b:b + 6].any():
            continue
        if any(b - 2 <= o <= b + max_lat for o in on):
            ends.append(b)
    return ends


def timing(user_act, model_speak, ends, max_lat=60):
    """latency from each expected user turn end to the first model onset after it."""
    T = min(len(user_act), len(model_speak))
    ua, ms = user_act[:T], clean(model_speak[:T])
    onsets = [a for a, b in runs(ms)]
    lat, missed = [], 0
    for b in ends:
        nxt = [o for o in onsets if o >= b - 2]            # onset just before the end counts (anticipation)
        if nxt and nxt[0] - b <= max_lat:
            lat.append((nxt[0] - b) * 80)
        else:
            missed += 1
    # false interruptions: model starts while the user is speaking and the user keeps going >= 0.5 s
    false_int = sum(1 for o in onsets if o + 6 < T and ua[o] and ua[o:o + 6].all() and o > 0)
    overlap = float((ua & ms).sum() / max(1, ms.sum()))
    return {"turn_ends": len(ends), "latencies_ms": lat, "missed": missed, "onsets": len(onsets),
            "false_interruptions": false_int, "model_speech_frac": float(ms.mean()), "overlap_frac": overlap,
            "minutes": T * 0.08 / 60}


def stage_timing_and_whisper(val, lens, n_eps, do_whisper=True):
    from prepare_data import MimiCodec
    keys = silence_keys()
    codec = MimiCodec(str(DEV))
    eps = {json.loads(l)["window"]: json.loads(l)["segments"][0]["id"] for l in open(ROOT / "data/manifest_val.jsonl")}
    texts = {}
    for l in open(ROOT / "episodes.jsonl"):
        d = json.loads(l)
        texts[d["id"]] = d["turns"]
    wavdir = OUT / "wav"; wavdir.mkdir(exist_ok=True)
    # user audio (decoded from the real codes) + reference model audio, per episode
    user_wavs, ref_wavs, user_acts = [], [], []
    for e in range(n_eps):
        T = int(lens[e])
        w = codec.decode(val[e, :T])                                    # (2, samples)
        user_wavs.append(w[0]); ref_wavs.append(w[1]); user_acts.append(user_activity(w[0]))
    systems = {"reference (data)": [~is_sil(torch.from_numpy(val[e, :int(lens[e]), 12:].astype(np.int64)).to(DEV), keys).cpu().numpy()
                                    for e in range(n_eps)]}
    gen_codes = {}
    for name in MODELS:
        r = np.load(OUT / f"rollouts_{slug(name)}.npz")
        off = np.concatenate([[0], np.cumsum(r["lens"])])
        gen_codes[name] = [r["gen"][off[e]:off[e + 1]] for e in range(n_eps)]
        systems[name] = [~is_sil(torch.from_numpy(g.astype(np.int64)).to(DEV), keys).cpu().numpy() for g in gen_codes[name]]
    res = {}
    ends = [turn_ends(user_acts[e], systems["reference (data)"][e]) for e in range(n_eps)]
    for name, speak in systems.items():
        tl = [timing(user_acts[e], speak[e], ends[e]) for e in range(n_eps)]
        lat = sum((t["latencies_ms"] for t in tl), [])
        mins = sum(t["minutes"] for t in tl)
        res[name] = {"latency_ms_median": float(np.median(lat)) if lat else None,
                     "latency_ms_p25_p75": [float(np.percentile(lat, 25)), float(np.percentile(lat, 75))] if lat else None,
                     "responded_frac": len(lat) / max(1, sum(t["turn_ends"] for t in tl)),
                     "false_interruptions_per_min": sum(t["false_interruptions"] for t in tl) / mins,
                     "onsets_per_min": sum(t["onsets"] for t in tl) / mins,
                     "model_speech_frac": float(np.mean([t["model_speech_frac"] for t in tl])),
                     "overlap_frac": float(np.mean([t["overlap_frac"] for t in tl])),
                     "latencies_ms": lat}
        print(name, {k: v for k, v in res[name].items() if k != "latencies_ms"})
    # audio
    import soundfile as sf
    gen_wavs = {}
    for name in MODELS:
        gen_wavs[name] = []
        for e in range(n_eps):
            g = gen_codes[name][e]
            w = codec.decode(np.concatenate([val[e, :len(g), :12], g], 1))[1]
            gen_wavs[name].append(w)
            if e < 6:
                n = min(len(user_wavs[e]), len(w))
                sf.write(wavdir / f"ep{e}_{slug(name)}.wav", np.stack([user_wavs[e][:n], w[:n]], 1), 24000)
    for e in range(min(6, n_eps)):
        sf.write(wavdir / f"ep{e}_reference.wav", np.stack([user_wavs[e], ref_wavs[e]], 1), 24000)
    del codec
    torch.cuda.empty_cache()
    if not do_whisper:
        return res, None
    # content: Whisper on the model channel only
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
                   device=DEV)
    vocab = set()
    for turns in texts.values():
        for t in turns:
            vocab.update(re.findall(r"\w+", t["text"].lower()))

    HALLU = re.compile(r"υπότιτλ\w*|authorwave|subtitles?\b.*|ευχαριστώ που παρακολουθήσατε", re.I)

    def transcribe(w, speak):
        """Whisper per speech segment (model-speaking runs, merged across gaps < 0.5 s)."""
        from scipy.signal import resample_poly
        segs = [(a, b) for a, b in runs(clean(speak, min_on=4, min_off=6)) if b - a >= 4]
        if not segs:
            return ""
        clips = []
        for a, b in segs:
            y = w[max(0, a * FR - 4800): b * FR + 4800].astype(np.float32)
            clips.append(resample_poly(y, 2, 3).astype(np.float32))
        outs = asr(clips, batch_size=16, generate_kwargs={"language": "greek", "task": "transcribe"})
        return " ".join(HALLU.sub(" ", o["text"]) for o in outs)

    def wer(ref, hyp):
        r, h = ref.split(), hyp.split()
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
                prev, d[j] = d[j], cur
        return d[len(h)] / max(1, len(r))

    norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    content = {}
    srcs = {"reference (data)": ref_wavs, **gen_wavs}
    examples = {}
    for name, wl in srcs.items():
        words = invoc = 0
        wers, speech_min = [], 0.0
        examples[name] = []
        for e, w in enumerate(wl):
            hyp = norm(transcribe(w, systems[name][e]))
            ws = hyp.split()
            words += len(ws); invoc += sum(x in vocab for x in ws)
            ref_text = norm(" ".join(t["text"] for t in texts[eps[e]] if t["role"] == "model"))
            wers.append(wer(ref_text, hyp))
            speech_min += systems[name][e].sum() * 0.08 / 60
            if e < 4:
                examples[name].append(hyp[:300])
        content[name] = {"words_per_speech_min": words / max(1e-6, speech_min), "in_vocab_frac": invoc / max(1, words),
                         "wer_vs_script": float(np.mean(wers)), "examples": examples[name]}
        print(name, {k: v for k, v in content[name].items() if k != "examples"})
    return res, content


# =========================================================================== plot


def plot_demo(val, lens, ep=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.load(OUT / f"rollouts_{slug('canvas (24.6M)')}.npz")
    off = int(np.sum(r["lens"][:ep]))
    T = int(r["lens"][ep])
    keys = silence_keys()
    ref = ~is_sil(torch.from_numpy(val[ep, :T, 12:].astype(np.int64)).to(DEV), keys).cpu().numpy()
    gen = ~is_sil(torch.from_numpy(r["gen"][off:off + T].astype(np.int64)).to(DEV), keys).cpu().numpy()
    import soundfile as sf
    u, _ = sf.read(OUT / "wav" / f"ep{ep}_canvas_24_6m.wav")
    ua = user_activity(u[:, 0].astype(np.float32))[:T]
    t = np.arange(T) * 0.08
    fig, ax = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    ax[0].fill_between(t[:len(ua)], 0, ua, step="mid", color="#888", alpha=.6, label="user speaking")
    ax[0].fill_between(t, 0, -ref.astype(float), step="mid", color="#2a7", alpha=.6, label="reference model turns")
    ax[0].fill_between(t, 0, -gen.astype(float) * 0.5, step="mid", color="#2f6fde", alpha=.8, label="canvas speaks (generated)")
    ax[0].legend(loc="upper right", fontsize=8); ax[0].set_yticks([])
    ax[1].plot(t, r["gate"][off:off + T], color="#2f6fde", lw=1); ax[1].axhline(0.5, color="#aaa", lw=.5)
    ax[1].set_ylabel("p(speak)")
    ax[2].plot(t, r["surprise"][off:off + T], color="#d98e04", lw=1); ax[2].set_ylabel("surprise"); ax[2].set_xlabel("s")
    fig.suptitle(f"canvas: val episode {ep} — gate and surprise while listening to a held-out user")
    fig.tight_layout(); fig.savefig(OUT / f"canvas_gate_surprise_ep{ep}.png", dpi=110)
    print("plot saved")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("--n_eps", type=int, default=40)
    p.add_argument("--loss_batches", type=int, default=40)
    p.add_argument("--only", default="", help="comma-separated substrings of model names")
    a = p.parse_args()
    if a.only:
        for k in list(MODELS):
            if not any(o in k for o in a.only.split(",")):
                MODELS.pop(k)
    OUT.mkdir(parents=True, exist_ok=True)
    val = np.memmap(ROOT / "data/val.bin", dtype=np.uint16, mode="r").reshape(-1, 1024, 24)
    lens = np.array([min(1024, json.loads(l)["segments"][0]["frames"]) for l in open(ROOT / "data/manifest_val.jsonl")])
    resf = OUT / "results.json"
    results = json.loads(resf.read_text()) if resf.exists() else {}
    if a.stage in ("all", "loss"):
        results["loss"] = stage_loss(val, a.loss_batches)
        resf.write_text(json.dumps(results, indent=1, default=float))
    if a.stage in ("all", "rollout"):
        stage_rollout(val, lens, a.n_eps)
    if a.stage in ("all", "whisper", "timing"):
        t, c = stage_timing_and_whisper(val, lens, a.n_eps, do_whisper=a.stage != "timing")
        results["timing"] = t
        if c is not None:
            results["content"] = c
        resf.write_text(json.dumps(results, indent=1, default=float))
    if a.stage in ("all", "plot", "whisper", "timing"):
        for ep in range(min(6, a.n_eps)):
            plot_demo(val, lens, ep)


if __name__ == "__main__":
    main()
