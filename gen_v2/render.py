#!/usr/bin/env python3
"""
render.py — timed child/adult scripts (generate_child.py) -> two-channel 24 kHz audio.  MIT license.

  channel 0 = USER  = the grown-up: cloned from varied real voices (FLEURS), room reverb, a continuous
                      noise bed at a random SNR (clean … -3 dB: appliances, street, kitchen, music, TV/babble),
                      and sometimes the child's own voice leaking back (speaker echo)
  channel 1 = MODEL = Kairos, the child: one fixed voice, always clean

The noise bed runs through the whole episode, silences included, so "silence" for the model means
"nobody is talking to me", not "digital zero".

Stages (each TTS lives in its own venv; clips are cached per engine, up to 3 attempts per line):
  tts_eval/venv_voxcpm/bin/python gen_v2/render.py --stage synth --channel model --engine voxcpm
  tts_eval/venv_zonos/bin/python  gen_v2/render.py --stage synth --channel user  --engine zonos
  .venv/bin/python gen_v2/render.py --stage check        # Whisper CER for every new clip
  (repeat synth: lines whose best CER > --max_cer get another attempt, then check again)
  .venv/bin/python gen_v2/render.py --stage mix           # timeline + noise -> stereo wavs
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

SR = 24000
ROOT = Path(__file__).resolve().parent.parent
FEMALE_ADULTS = ("η μαμά", "η γιαγιά", "η νηπιαγωγός", "η θεία")


# --------------------------------------------------------------------------- TTS backends


class Cache:
    """clips on disk: <engine>/<key>_a<n>.npy ; Whisper scores in <engine>/scores.json"""

    def __init__(self, root: Path, engine: str):
        self.dir = root / engine
        self.dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        f = self.dir / "scores.json"
        self.scores = json.loads(f.read_text()) if f.exists() else {}

    def key(self, text, ref, style):
        return hashlib.sha1(f"{self.engine}|{Path(ref).name}|{style}|{text}".encode()).hexdigest()[:20]

    def attempts(self, key):
        return sorted(self.dir.glob(f"{key}_a*.npy"))

    def best(self, key):
        a = self.attempts(key)
        if not a:
            return None
        return min(a, key=lambda f: self.scores.get(f.name, 0.5))

    def save_scores(self):
        (self.dir / "scores.json").write_text(json.dumps(self.scores, indent=0))


class TTS:
    def __init__(self, engine: str):
        import torch
        self.engine = engine
        if engine == "voxcpm":
            from voxcpm import VoxCPM
            self.m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=True)
            self.sr = self.m.tts_model.sample_rate
        elif engine == "chatterbox":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            self.m = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
            self.sr = self.m.sr
        elif engine == "zonos":
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained("Zyphra/ZONOS3-Mini-hf", trust_remote_code=True,
                                               dtype=torch.bfloat16).to("cuda")
            self.emb = {}
            self.sr = None
        else:
            raise ValueError(engine)

    def __call__(self, text: str, ref: str, style: str = "", seed: int = 0) -> np.ndarray:
        """-> mono float32 @ 24 kHz, silence-trimmed"""
        import torch
        torch.manual_seed(seed); np.random.seed(seed)
        if self.engine == "voxcpm":
            t = f"({style}){text}" if style else text
            y, sr = self.m.generate(text=t, reference_wav_path=ref, cfg_value=2.0, inference_timesteps=10), self.sr
        elif self.engine == "chatterbox":
            y = self.m.generate(text, language_id="el", audio_prompt_path=ref).squeeze().cpu().numpy()
            sr = self.sr
        else:
            import torch
            if ref not in self.emb:
                w, s = sf.read(ref)
                self.emb[ref] = self.m.embed_speaker(torch.tensor(w, dtype=torch.float32), s)
            o = self.m.generate(text, speaker_embedding=self.emb[ref], language="el", seed=seed)
            y, sr = o.waveform.float().numpy(), o.sampling_rate
        return trim(resample(np.asarray(y, dtype=np.float32).squeeze(), sr))


# --------------------------------------------------------------------------- audio utils


def resample(y, sr):
    if sr == SR:
        return y.astype(np.float32)
    from math import gcd
    g = gcd(int(sr), SR)
    return resample_poly(y, SR // g, int(sr) // g).astype(np.float32)


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(y.mean(1), sr)


def trim(y, thr_db=-40, pad=0.05):
    if len(y) < 480:
        return y
    f = y[: len(y) // 480 * 480].reshape(-1, 480)
    e = 10 * np.log10((f ** 2).mean(1) + 1e-10)
    on = np.nonzero(e > e.max() + thr_db)[0]
    if not len(on):
        return y
    a, b = max(0, on[0] * 480 - int(pad * SR)), min(len(y), (on[-1] + 1) * 480 + int(pad * SR))
    return y[a:b]


def rms_db(y):
    return 10 * np.log10((y.astype(np.float64) ** 2).mean() + 1e-12)


def set_db(y, db):
    return (y * 10 ** ((db - rms_db(y)) / 20)).astype(np.float32)


def fade(y, ms=15):
    n = min(len(y) // 2, int(ms * SR / 1000))
    if n > 0:
        y = y.copy()
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
    return y


class Noises:
    def __init__(self, root: Path, rng: random.Random):
        self.rng = rng
        m = root / "musan"
        self.noise = sorted(glob.glob(str(m / "noise/**/*.wav"), recursive=True))
        self.music = sorted(glob.glob(str(m / "music/**/*.wav"), recursive=True))
        self.speech = sorted(glob.glob(str(m / "speech/**/*.wav"), recursive=True))
        self.rirs = sorted(glob.glob(str(root / "RIRS_NOISES/simulated_rirs/*room/**/*.wav"), recursive=True))
        print(f"noise files: {len(self.noise)} noise, {len(self.music)} music, {len(self.speech)} speech, {len(self.rirs)} RIRs")

    def bed(self, n: int) -> tuple[np.ndarray, str]:
        """continuous background of n samples (looped/concatenated), returns (signal, description)"""
        r = self.rng.random()
        if r < 0.55 or not (self.music and self.speech):
            pool, kind = self.noise, "noise"
        elif r < 0.75:
            pool, kind = self.music, "music"
        else:
            pool, kind = self.speech, "tv"                   # other voices the child must not answer
        out = np.zeros(n, np.float32)
        pos = 0
        while pos < n:
            y = load(self.rng.choice(pool))
            if kind == "tv":                                  # TV-ish: band-limited, roomy
                y = np.convolve(y, np.ones(3) / 3, mode="same")
            if len(y) > 30 * SR:                              # random 30 s excerpt of long files
                a = self.rng.randrange(0, len(y) - 30 * SR)
                y = y[a: a + 30 * SR]
            y = fade(y, 200)
            k = min(len(y), n - pos)
            out[pos: pos + k] += y[:k]
            pos += k
        if self.rng.random() < 0.3 and kind != "noise" and self.noise:   # layer a second, noise-type source
            extra, _ = Noises.bed_from(self, self.noise, n)
            out += set_db(extra, rms_db(out) - self.rng.uniform(3, 12))
        return out, kind

    def bed_from(self, pool, n):
        out = np.zeros(n, np.float32)
        pos = 0
        while pos < n:
            y = fade(load(self.rng.choice(pool)), 200)
            k = min(len(y), n - pos)
            out[pos: pos + k] += y[:k]
            pos += k
        return out, "noise"

    def rir(self):
        if not self.rirs:
            return None
        h = load(self.rng.choice(self.rirs))
        return h / (np.abs(h).max() + 1e-9)


def reverb(y, h, wet):
    if h is None:
        return y
    r = fftconvolve(y, h)[: len(y)].astype(np.float32)
    r = set_db(r, rms_db(y))
    return (1 - wet) * y + wet * r


# --------------------------------------------------------------------------- timeline


def lognorm(rng, median, sigma, lo, hi):
    return min(hi, max(lo, median * float(rng.lognormvariate(0, sigma))))


def episode_refs(ep, a):
    """deterministic voices per episode (same in every stage)"""
    fem = sorted(glob.glob(f"{a.adult_refs}/*_f*.wav"))
    mal = sorted(glob.glob(f"{a.adult_refs}/*_m*.wav"))
    pool = fem if ep.get("adult", "η μαμά") in FEMALE_ADULTS else mal
    h = int(hashlib.sha1(ep["id"].encode()).hexdigest(), 16)
    return {"model": a.child_ref, "user": pool[h % len(pool)]}


def requests(ep):
    """all (channel, text, tag) lines an episode can need"""
    out = []
    for e in ep["events"]:
        if e["kind"] == "say":
            out.append((e["ch"], e["text"], e.get("tag", "")))
        elif e["kind"] == "backchannel":
            out.append((e["ch"], e["text"], "backchannel"))
        elif e["kind"] == "barge":
            other = "user" if e["by"] == "model" else "model"
            out += [(e["by"], e["text"], "barge"), (other, e["reply"], "yield")]
    return out


def place(ep, tts, refs, rng):
    """events -> list of segments {ch, start, audio, text, tag}; returns (segments, total_len)"""
    segs = []
    cursor = 0.0
    last = {"user": [], "model": []}            # segment indices of the current/last turn per channel
    last_ch = None

    def add(ch, text, start, tag, style=""):
        y = tts(text, refs[ch], style)
        segs.append({"ch": ch, "start": max(0.0, start), "audio": y, "text": text, "tag": tag})
        return len(segs) - 1

    for e in ep["events"]:
        k = e["kind"]
        if k == "silence":
            cursor += e["sec"]
            last_ch = None
        elif k == "say":
            ch = e["ch"]
            prev_start = segs[-1]["start"] if segs else 0.0
            start = max(cursor + e["gap"], prev_start + 0.3)
            style = refs.get("style_" + e.get("tag", ""), "") if ch == "model" else ""
            i = add(ch, e["text"], start, e["tag"], style)
            if e["tag"] == "after_hesitation" and last_ch == ch:
                last[ch].append(i)
            else:
                last[ch] = [i]
            last_ch = ch
            cursor = max(cursor, start + len(segs[i]["audio"]) / SR)
        elif k == "backchannel":                 # listener speaks over the other side's last turn
            other = "model" if e["ch"] == "user" else "user"
            if not last[other]:
                continue
            s = segs[last[other][-1]]
            dur = len(s["audio"]) / SR
            if dur < 1.2:
                continue
            add(e["ch"], e["text"], s["start"] + rng.uniform(0.4, 0.7) * dur, "backchannel")
        elif k == "barge":                        # `by` cuts into the other side's last turn
            by = e["by"]
            other = "user" if by == "model" else "model"
            if not last[other]:
                continue
            idx = last[other]
            t0 = segs[idx[0]]["start"]
            t1 = segs[idx[-1]]["start"] + len(segs[idx[-1]]["audio"]) / SR
            if t1 - t0 < 1.5:
                continue
            tb = t0 + e["frac"] * (t1 - t0)
            cut = tb + e["stop"]
            for j in idx:                         # truncate the interrupted turn
                s = segs[j]
                if s["start"] >= cut:
                    s["audio"] = s["audio"][:0]
                else:
                    n = int((cut - s["start"]) * SR)
                    if n < len(s["audio"]):
                        s["audio"] = fade(s["audio"][:n], 30)
                        s["tag"] += "+interrupted"
            i = add(by, e["text"], tb, "barge")
            cursor = tb + len(segs[i]["audio"]) / SR
            j = add(other, e["reply"], cursor + lognorm(rng, 0.35, 0.4, 0.1, 0.9), "yield")
            cursor = segs[j]["start"] + len(segs[j]["audio"]) / SR
            last[other], last[by] = [j], [i]
            last_ch = other
    segs = [s for s in segs if len(s["audio"])]
    total = max(s["start"] + len(s["audio"]) / SR for s in segs) + 0.5
    return segs, total


def render(ep, tts, refs, noises, rng, args):
    """tts: callable(text, ref, style) -> audio (here: cache lookup)"""
    segs, total = place(ep, tts, refs, rng)
    n = int(total * SR)
    user, model = np.zeros(n, np.float32), np.zeros(n, np.float32)
    adult_db = rng.uniform(-30, -18)
    for s in segs:
        a = int(s["start"] * SR)
        y = s["audio"][: n - a]
        if s["ch"] == "model":
            model[a: a + len(y)] += set_db(y, -20.0) if len(y) > 2400 else y * 10 ** ((-20 - rms_db(y)) / 20) * 0.8
        else:
            user[a: a + len(y)] += set_db(y, adult_db)
    meta = {"snr_db": None, "noise": None, "reverb": False, "echo_db": None}
    # room
    if rng.random() < 0.5:
        user = reverb(user, noises.rir(), rng.uniform(0.2, 0.6))
        meta["reverb"] = True
    # the child's voice leaking back into the grown-up's mic (speakerphone echo)
    if rng.random() < args.echo_prob:
        d = int(rng.uniform(0.04, 0.2) * SR)
        echo = reverb(np.concatenate([np.zeros(d, np.float32), model[:-d]]), noises.rir(), 0.7)
        g = rng.uniform(-35, -15)
        user += echo * 10 ** (g / 20)
        meta["echo_db"] = round(g, 1)
    # noise bed at a target SNR relative to the adult speech level
    snr = rng.choices([None, 20, 10, 5, 0, -3], weights=[0.12, 0.2, 0.25, 0.2, 0.15, 0.08])[0]
    if snr is not None:
        bed, kind = noises.bed(n)
        speech_db = adult_db
        # the voice 2-4x (amplitude) above the bed of the SNR draw, so it is heard over the ambience (Στεφ 13/12/2026)
        lo, hi = args.voice_boost
        brng = random.Random(f"{args.seed}:{ep['id']}:voice_boost")   # own stream: the other draws stay as before
        boost = 20 * np.log10(brng.uniform(lo, hi)) if hi > 1 else 0.0
        user += set_db(bed, speech_db - snr - boost)
        meta.update(snr_db=round(snr + boost, 1), snr_draw=snr, noise=kind)
    else:                                        # "clean": still a faint mic floor, never digital zero
        user += set_db(np.random.default_rng(rng.randrange(2**31)).standard_normal(n).astype(np.float32), -72)
    peak = np.abs(user).max()
    if peak > 0.98:
        user *= 0.98 / peak
    tl = [{"ch": s["ch"], "start": round(s["start"], 3), "end": round(s["start"] + len(s["audio"]) / SR, 3),
           "text": s["text"], "tag": s["tag"]} for s in segs]
    return np.stack([user, model], 1), {"id": ep["id"], "seconds": round(total, 2), "timeline": tl, **meta}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["synth", "check", "mix"])
    p.add_argument("--episodes", default=f"{ROOT}/gen_v2/child_episodes.jsonl,{ROOT}/gen_v2/story_episodes.jsonl")
    p.add_argument("--out", default=str(ROOT / "gen_v2/preview"))
    p.add_argument("--cache", default=str(ROOT / "gen_v2/tts_cache"))
    p.add_argument("--engine", default="voxcpm", help="synth: engine for --channel")
    p.add_argument("--channel", default="model", choices=["model", "user"])
    p.add_argument("--engines", default="model=voxcpm,user=zonos", help="check/mix: engine per channel")
    p.add_argument("--child_ref", default=str(ROOT / "gen_v2/voices/kairos.wav"))
    p.add_argument("--adult_refs", default=str(ROOT / "tts_eval/refs"))
    p.add_argument("--noise_root", default=str(ROOT / "noise"))
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--shard", default="0/1", help="synth: i/n -> only lines with hash %% n == i (run n processes)")
    p.add_argument("--max_cer", type=float, default=0.15)
    p.add_argument("--max_attempts", type=int, default=3)
    p.add_argument("--echo_prob", type=float, default=0.3)
    p.add_argument("--voice_boost", default="2,4", help="mix: voice amplitude factor range over the bed of the SNR draw (1,1 = old mixes)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.voice_boost = tuple(float(v) for v in a.voice_boost.split(","))
    eps = []
    for f in a.episodes.split(","):
        if Path(f).exists():
            eps += [json.loads(l) for l in open(f)][: a.n]
    engines = dict(kv.split("=") for kv in a.engines.split(","))
    root = Path(a.cache)

    if a.stage == "synth":
        cache = Cache(root, a.engine)
        tts = TTS(a.engine)
        todo = {}
        for ep in eps:
            ref = episode_refs(ep, a)[a.channel]
            for ch, text, tag in requests(ep):
                if ch == a.channel:
                    todo[cache.key(text, ref, "")] = (text, ref)
        si, sn = map(int, a.shard.split("/"))
        todo = {k: v for k, v in todo.items() if int(k, 16) % sn == si}
        made = 0
        for k, (text, ref) in todo.items():
            att = cache.attempts(k)
            if att and (len(att) >= a.max_attempts or any(cache.scores.get(f.name, 0.0) <= a.max_cer for f in att)):
                continue                                   # good enough, unscored, or out of attempts
            if att and any(f.name not in cache.scores for f in att):
                continue                                   # waiting for `check`
            n = len(att)
            np.save(cache.dir / f"{k}_a{n}.npy", tts(text, ref, "", seed=n))
            with open(cache.dir / "index.jsonl", "a") as f:
                f.write(json.dumps({"file": f"{k}_a{n}.npy", "text": text}, ensure_ascii=False) + "\n")
            made += 1
            if made % 50 == 0:
                print(f"{a.engine}: {made} clips", flush=True)
        print(f"{a.engine}/{a.channel}: synthesized {made} clips ({len(todo)} distinct lines)")
        return

    if a.stage == "check":
        import re, unicodedata, torch
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device="cuda")

        def norm(t):
            t = unicodedata.normalize("NFD", t.lower())
            t = "".join(c for c in t if unicodedata.category(c) != "Mn")
            return re.sub(r"[^\w ]", "", re.sub(r"\s+", " ", t)).strip()

        def cer(r, h):
            d = list(range(len(h) + 1))
            for i in range(1, len(r) + 1):
                prev, d[0] = d[0], i
                for j in range(1, len(h) + 1):
                    cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
            return d[len(h)] / max(1, len(r))

        for eng in set(engines.values()):
            cache = Cache(root, eng)
            idx = cache.dir / "index.jsonl"
            if not idx.exists():
                continue
            items = [json.loads(l) for l in open(idx)]
            new = [it for it in items if it["file"] not in cache.scores]
            for it in new:
                y = np.load(cache.dir / it["file"])
                y16 = resample_poly(y, 2, 3).astype(np.float32)
                h = asr(y16, generate_kwargs={"language": "greek", "task": "transcribe"})["text"]
                cache.scores[it["file"]] = round(min(1.0, cer(norm(it["text"]), norm(h))), 3)
            cache.save_scores()
            sc = list(cache.scores.values())
            print(f"{eng}: scored {len(new)} new; all clips: mean CER {np.mean(sc):.3f}, > {a.max_cer}: {sum(x > a.max_cer for x in sc)}/{len(sc)}")
        return

    # mix
    rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    noises = Noises(Path(a.noise_root), rng)
    caches = {ch: Cache(root, eng) for ch, eng in engines.items()}
    ch_of_ref = {}

    def lookup(text, ref, style=""):
        c = caches[ch_of_ref[ref]]
        f = c.best(c.key(text, ref, ""))
        if f is None:
            raise KeyError(f"missing clip for {text!r} ({ch_of_ref[ref]}); run --stage synth")
        return np.load(f)

    metas = []
    for ep in eps:
        refs = episode_refs(ep, a)
        ch_of_ref.update({refs["model"]: "model", refs["user"]: "user"})
        audio, meta = render(ep, lookup, refs, noises, rng, a)
        meta["adult_voice"] = Path(refs["user"]).stem
        sf.write(out / f"{ep['id']}.wav", audio, SR)
        metas.append(meta)
        print(f"{ep['id']}: {meta['seconds']:.1f} s, snr {meta['snr_db']}, {meta['noise']}, voice {meta['adult_voice']}", flush=True)
    with open(out / "meta.jsonl", "w") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
