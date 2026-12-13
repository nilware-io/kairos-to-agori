"""
canvas6 Greek data: polyphase Mimi codes (rate 2, one frame per 40 ms) + MMS-aligned phonetic events (phonetics.TOKENS).

Two datasets, same format:

  ENCODER (audio -> symbols), data_v6_greek_enc/:
    fleurs      google/fleurs el_gr, all splits (raw_transcription; FLEURS has no speaker ids -> speaker null, gender kept)
    tts_voxcpm  every clip in gen_v2/tts_cache/voxcpm (child voice "kairos")
    tts_zonos   every clip in gen_v2/tts_cache/zonos (voice = the tts_eval/refs/<stem>.wav whose render.Cache key matches)
    (TTS clips keep their render.py Whisper CER as "cer", null if never scored; nothing is filtered)

  DECODER (symbols -> audio in the child's voice), data_v6_greek_dec/:
    new VoxCPM clips (render.TTS, reference gen_v2/voices/kairos.wav) of every distinct line (both roles) in
    gen_v2/v2_daily.jsonl + gen_v2/child_episodes*.jsonl, Whisper-checked like render.py --stage check;
    clips with CER > --max_cer are dropped. Child lines first, then adult lines (each in sha1 order).

Stages:
  .venv/bin/python canvas/prep_v6_greek.py enc [--limit 20 --out data_v6_greek_enc_smoke]     # encode + align + verify
  tts_eval/venv_voxcpm/bin/python canvas/prep_v6_greek.py synth --out data_v6_greek_dec [--attempt n]   # TTS -> clips
  .venv/bin/python canvas/prep_v6_greek.py check --out data_v6_greek_dec                     # Whisper CER (run after synth)
  .venv/bin/python canvas/prep_v6_greek.py dec --out data_v6_greek_dec                       # encode + align + verify
  .venv/bin/python canvas/prep_v6_greek.py verify --out <dir>

Codes: audio -> 24 kHz mono -> zero-padded to a multiple of 1920 samples -> prep_v3.polyphase_codes(k=2): frame i =
Mimi token of the 80 ms window ending at (i+1)*40 ms (phase order exactly as prep_v3). T = 2 * ceil(n_24k / 1920).

Events: align_v4.Aligner (MMS-1b-all, ell, own Viterbi) on the 16 kHz audio with PAD_S of zero padding on each side,
then align_v4.line_events: [tok, t0_s, t1_s, word_index], phones (tier ph) and letters (tier gr, lasting until the next
letter of their word) as separate events, punctuation/space as instant events (t0 == t1); times relative to the
utterance start, clamped to [0, dur_s]; sorted by (t0, phones before letters). word_index indexes "words" =
[w["text"] for w in phonetics.g2p(text)] (spaces and punctuation are words too).

Output: codes_{train,val}.bin int16 (T_i, 12) concatenated; manifest_{train,val}.jsonl
{id, source, speaker, off, T, text, words, events, dur_s, ...}; meta.json.
Val = sentences whose sha1(sentence key) falls in the lowest --val_frac (FLEURS: sentence id, so every reading of a
held-out sentence is in val; TTS: the text). Resumable: chunks in <out>/parts/ with .done markers; the item list is
frozen in <out>/items.json on the first run.
MIT license.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "canvas"))
import phonetics as P  # noqa: E402

RATE = 2
FRAME_S = 0.08 / RATE
FRAME24 = 1920
PAD_S = 0.25
CACHE = ROOT / "gen_v2/tts_cache"
CHILD_REF = ROOT / "gen_v2/voices/kairos.wav"
ADULT_REFS = ROOT / "tts_eval/refs"
FLEURS_GLOB = str(Path.home() / ".cache/huggingface/hub/datasets--google--fleurs/snapshots/*/parquet-data/el_gr")
FLEURS_SPLITS = ("train", "validation", "test")
FLEURS_WAV = Path.home() / ".cache/kairos/datasets/fleurs_el_gr"
TEXT_SOURCES = [ROOT / "gen_v2/v2_daily.jsonl"] + sorted(Path(p) for p in glob.glob(str(ROOT / "gen_v2/child_episodes*.jsonl")))


def sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def rss_gb():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"):
            return int(l.split()[1]) / 2**20
    return 0.0


def peak_rss_gb():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM:"):
            return int(l.split()[1]) / 2**20
    return 0.0


def write_json_atomic(path: Path, obj, **kw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, **kw))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- item lists


def fleurs_extract():
    """One-time, streaming: FLEURS el_gr parquet -> FLEURS_WAV/<split>/<stem>.wav (the original 16 kHz wav bytes,
    untouched) + FLEURS_WAV/<split>.jsonl metadata. Reads 16-row batches (pyarrow iter_batches), so RAM stays at
    roughly one row group's compressed column (< 1 GB) instead of the whole 2.3 GB train file."""
    import pyarrow.parquet as pq
    d = sorted(glob.glob(FLEURS_GLOB))
    for s in FLEURS_SPLITS:
        meta_f = FLEURS_WAV / f"{s}.jsonl"
        if meta_f.exists():
            continue
        f = [x for dd in d for x in glob.glob(f"{dd}/{s}-*.parquet")]
        assert f, f"FLEURS el_gr {s} parquet missing"
        (FLEURS_WAV / s).mkdir(parents=True, exist_ok=True)
        rows = []
        pf = pq.ParquetFile(f[0])
        for batch in pf.iter_batches(batch_size=16, columns=["id", "path", "audio", "raw_transcription", "gender",
                                                              "num_samples"]):
            for r in batch.to_pylist():
                stem = Path(r["path"]).stem
                wav = FLEURS_WAV / s / f"{stem}.wav"
                if not wav.exists():
                    wav.with_suffix(".tmp").write_bytes(r["audio"]["bytes"])
                    os.replace(wav.with_suffix(".tmp"), wav)
                rows.append({"id": r["id"], "stem": stem, "text": r["raw_transcription"], "gender": r["gender"],
                             "num_samples": r["num_samples"]})
            del batch
        with open(meta_f.with_suffix(".tmp"), "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(meta_f.with_suffix(".tmp"), meta_f)
        print(f"FLEURS {s}: extracted {len(rows)} wavs", flush=True)


def fleurs_items():
    fleurs_extract()
    out = []
    for s in FLEURS_SPLITS:
        for l in open(FLEURS_WAV / f"{s}.jsonl"):
            r = json.loads(l)
            out.append({"id": f"fleurs_{s}_{r['stem']}", "source": "fleurs", "speaker": None,
                        "gender": "mf"[r["gender"]] if r["gender"] in (0, 1) else None, "text": r["text"],
                        "key": f"fleurs:{r['id']}", "loc": str(FLEURS_WAV / s / f"{r['stem']}.wav"),
                        "fleurs_split": s, "sentence_id": r["id"]})
    return out


def zonos_voice_of(texts_files):
    """render.Cache key = sha1('zonos|<ref name>||<text>')[:20] -> ref stem"""
    refs = sorted(Path(p).name for p in glob.glob(str(ADULT_REFS / "*.wav")))
    out = {}
    for f, text in texts_files:
        k = f.split("_a")[0]
        for r in refs:
            if sha(f"zonos|{r}||{text}")[:20] == k:
                out[f] = Path(r).stem
                break
    return out


def tts_items():
    out = []
    for eng in ("voxcpm", "zonos"):
        d = CACHE / eng
        idx = [json.loads(l) for l in open(d / "index.jsonl")]
        scores = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
        if eng == "zonos":
            voice = zonos_voice_of([(x["file"], x["text"]) for x in idx])
        for x in sorted(idx, key=lambda x: x["file"]):
            if eng == "voxcpm":
                assert sha(f"voxcpm|{CHILD_REF.name}||{x['text']}")[:20] == x["file"].split("_a")[0], x
                spk = "kairos"
            else:
                spk = voice.get(x["file"])
            out.append({"id": f"tts_{eng}_{Path(x['file']).stem}", "source": f"tts_{eng}", "speaker": spk,
                        "text": x["text"], "key": f"text:{x['text'].strip()}", "loc": str(d / x["file"]),
                        "cer": scores.get(x["file"])})
    return out


def dec_items(out: Path, max_cer: float):
    """best Whisper-passing attempt per line from <out>/clips"""
    clips = out / "clips"
    idx = [json.loads(l) for l in open(clips / "index.jsonl")]
    scores = json.loads((clips / "scores.json").read_text())
    best = {}
    for x in idx:
        c = scores.get(x["file"])
        if c is None or c > max_cer:
            continue
        if x["key"] not in best or c < best[x["key"]][1]:
            best[x["key"]] = (x, c)
    items = []
    for k in sorted(best):
        x, c = best[k]
        items.append({"id": f"dec_{Path(x['file']).stem}", "source": "tts_voxcpm_dec", "speaker": "kairos",
                      "text": x["text"], "key": f"text:{x['text'].strip()}", "loc": str(clips / x["file"]),
                      "cer": c, "role": x.get("role"), "origin": x.get("origin", "synth")})
    return items


# --------------------------------------------------------------------------- audio


def load_audio(it):
    """-> (y24 float32 unpadded, y16 float32)"""
    if it["source"] == "fleurs":
        y, sr = sf.read(it["loc"], dtype="float32", always_2d=True)
        y = y.mean(1)
        assert sr == 16000, sr
        return resample_poly(y, 3, 2).astype(np.float32), y
    y = np.load(it["loc"]).astype(np.float32).squeeze()          # render.py clips: mono 24 kHz
    assert y.ndim == 1
    return y, resample_poly(y, 2, 3).astype(np.float32)


def prefetch(items, fn, depth=16, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        q, it = [], iter(items)
        for x in it:
            q.append((x, ex.submit(fn, x)))
            if len(q) >= depth:
                break
        while q:
            x, f = q.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(fn, nxt)))
            try:
                yield x, f.result(), None
            except Exception as e:  # noqa: BLE001
                yield x, None, e


# --------------------------------------------------------------------------- alignment helpers


def viterbi_np(lp, tgt, blank):
    """align_v4.viterbi, same algorithm and tie-breaking, in float32 numpy (~20x faster than per-frame torch ops on
    CPU). Checked to give identical spans (`selftest`); patched into align_v4 at run time."""
    import torch
    e_all = lp.numpy() if isinstance(lp, torch.Tensor) else np.asarray(lp)
    T, S = e_all.shape[0], 2 * len(tgt) + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = np.asarray(tgt, dtype=np.int64)
    e = np.ascontiguousarray(e_all[:, ext], dtype=np.float32)
    NEG = np.float32(-1e30)
    dp = np.full(S, NEG, np.float32)
    dp[0] = e[0, 0]
    if S > 1:
        dp[1] = e[0, 1]
    can2 = np.zeros(S, dtype=bool)
    can2[3::2] = ext[3::2] != ext[1:-2:2]
    back = np.zeros((T, S), dtype=np.int8)
    stk = np.empty((3, S), np.float32)
    for t in range(1, T):
        stk[0] = dp
        stk[1, 0] = NEG
        stk[1, 1:] = dp[:-1]
        stk[2, :2] = NEG
        stk[2, 2:] = dp[:-2]
        stk[2][~can2] = NEG
        arg = stk.argmax(0)
        dp = np.take_along_axis(stk, arg[None], 0)[0] + e[t]
        back[t] = arg
    s = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    path = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = [[-1, -1] for _ in tgt]
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = s // 2
            if spans[k][0] < 0:
                spans[k][0] = t
            spans[k][1] = t
    return [tuple(x) for x in spans]


def make_aligner(dev="cuda"):
    """align_v4.Aligner, but the 1B MMS weights load in fp16 before moving to the GPU (CPU RSS ~2 GB lower than
    Aligner.__init__'s fp32 CPU load); align_line / logprobs are align_v4's own."""
    import torch
    import align_v4
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    align_v4.viterbi = viterbi_np
    al = align_v4.Aligner.__new__(align_v4.Aligner)
    al.proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="ell")
    al.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="ell", ignore_mismatched_sizes=True,
                                              dtype=torch.float16).to(dev).eval()
    al.vocab = al.proc.tokenizer.get_vocab()
    al.blank, al.wsep, al.dev = al.vocab["<pad>"], al.vocab["|"], dev
    return al


def selftest_viterbi(n=30):
    import torch
    import align_v4
    rng = np.random.default_rng(0)
    for i in range(n):
        T = int(rng.integers(5, 400))
        L = int(rng.integers(1, max(2, T // 2)))
        lp = torch.from_numpy(rng.standard_normal((T, 40)).astype(np.float32) * (1 + i % 4)).log_softmax(-1)
        tgt = [int(x) for x in rng.integers(1, 6 if i % 2 else 40, L)]      # repeats -> blank-skip rule exercised
        assert align_v4.viterbi(lp, tgt, 0) == viterbi_np(lp, tgt, 0), i
    return n


# --------------------------------------------------------------------------- encode + align


GREEK_CHARS = set(P.LOWER + P.UPPER)


def fix_events(text, ev, dur_s):
    """events [[tok, t0, t1, wi]] (sorted) -> cleaned:
    - phonetics.char_id maps a Latin letter that happens to equal a phone name (v n g r s t k ...) to that PHONE id;
      characters of non-Greek words become <unk> instead (their CTC timing is kept);
    - times clamped to [0, floor(dur_s, 1 ms)] (rounding to 3 decimals could overshoot dur_s by < 0.5 ms)."""
    words = P.g2p(text)
    hi = math.floor(dur_s * 1000) / 1000
    out = []
    for tok, t0, t1, wi in ev:
        w = words[wi]
        if w["kind"] == "word" and not any(ch in GREEK_CHARS for ch in w["text"]) and P.tier_of(tok) != "pu":
            tok = P.ID["<unk>"]
        t0 = min(max(round(t0, 3), 0.0), hi)
        t1 = min(max(round(t1, 3), t0), hi)
        out.append([int(tok), t0, t1, int(wi)])
    return out


def utterance_events(al, y16, text, dur_s):
    """-> events [[tok, t0, t1, word_index]] or None (alignment failed)"""
    from align_v4 import line_events
    pad = np.zeros(int(PAD_S * 16000), np.float32)
    lets = al.align_line(np.concatenate([pad, y16, pad]), text)
    if not lets:
        return None
    ev = line_events(text, lets, -PAD_S, 0)
    ev.sort(key=lambda e: (e[2], e[0], P.tier_of(e[1]) != "ph"))
    return fix_events(text, [e[1:] for e in ev], dur_s)


def stage_refix(a):
    """re-apply fix_events to finished parts (no re-encoding), then merge + verify again"""
    out = ROOT / a.out
    parts = out / "parts"
    n_chunks = len(list(parts.glob("c*.done")))
    changed = 0
    for f in sorted(parts.glob("c*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        for r in rows:
            ev = fix_events(r["text"], r["events"], r["dur_s"])
            changed += ev != r["events"]
            r["events"] = ev
        with open(f.with_suffix(".jsonl.tmp"), "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(f.with_suffix(".jsonl.tmp"), f)
    print(f"refix: {changed} utterances changed", flush=True)
    res = merge(out, parts, n_chunks)
    meta = json.loads((out / "meta.json").read_text())
    meta["counts"] = res
    meta["refix"] = "fix_events applied to existing parts (Latin letters -> <unk>, times <= floor(dur, 1 ms))"
    write_json_atomic(out / "meta.json", meta, indent=1)
    st, bad = verify(out)
    write_json_atomic(out / "verify.json", {"stats": st, "bad": bad[:500], "n_bad": len(bad)}, indent=1)
    print("verify:", json.dumps(st, ensure_ascii=False), "| bad:", len(bad), bad[:20], flush=True)


def process_chunk(mimi, al, loader, items, parts, ci, stats):
    from prep_v3 import polyphase_codes
    rows = {"train": [], "val": []}
    codes = {"train": [], "val": []}
    off = {"train": 0, "val": 0}
    for it, res, err in prefetch(items, loader):
        src = it["source"]
        if err is not None:
            stats[f"skip_load:{src}"] += 1
            print("load error", it["id"], repr(err), flush=True)
            continue
        y24, y16 = res
        n24 = len(y24)
        if n24 < FRAME24 or not it["text"].strip():
            stats[f"skip_empty:{src}"] += 1
            continue
        dur = n24 / 24000
        ev = utterance_events(al, y16, it["text"], dur)
        if not ev:
            stats[f"skip_align:{src}"] += 1
            continue
        y = np.concatenate([y24, np.zeros(-n24 % FRAME24, np.float32)])[None]
        c = polyphase_codes(mimi, y, RATE)
        assert c.shape == (2 * math.ceil(n24 / FRAME24), 12) and c.max() < 2048, c.shape
        split = it["split"]
        r = {"id": it["id"], "source": src, "speaker": it["speaker"], "off": off[split], "T": int(len(c)),
             "text": it["text"], "words": [w["text"] for w in P.g2p(it["text"])], "events": ev, "dur_s": round(dur, 4)}
        for k in ("gender", "cer", "fleurs_split", "sentence_id", "role", "origin"):
            if k in it:
                r[k] = it[k]
        rows[split].append(r)
        codes[split].append(c.astype(np.int16))
        off[split] += len(c)
        stats[f"ok:{src}"] += 1
        stats[f"sec:{src}:{split}"] += dur
        stats["audio_s"] += dur
    for s in ("train", "val"):
        arr = np.concatenate(codes[s]) if codes[s] else np.zeros((0, 12), np.int16)
        np.save(parts / f"c{ci:04d}.{s}.tmp.npy", arr)
        os.replace(parts / f"c{ci:04d}.{s}.tmp.npy", parts / f"c{ci:04d}.{s}.npy")
        with open(parts / f"c{ci:04d}.{s}.jsonl.tmp", "w") as f:
            for r in rows[s]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(parts / f"c{ci:04d}.{s}.jsonl.tmp", parts / f"c{ci:04d}.{s}.jsonl")
    (parts / f"c{ci:04d}.done").write_text(json.dumps(dict(stats)))


def merge(out, parts, n_chunks):
    res = {}
    for s in ("train", "val"):
        n, frames, by = 0, 0, {}
        with open(out / f"codes_{s}.bin", "wb") as fb, open(out / f"manifest_{s}.jsonl", "w") as fm:
            for ci in range(n_chunks):
                arr = np.load(parts / f"c{ci:04d}.{s}.npy")
                assert arr.dtype == np.int16 and arr.shape[1] == 12
                fb.write(np.ascontiguousarray(arr).tobytes())
                for line in open(parts / f"c{ci:04d}.{s}.jsonl"):
                    r = json.loads(line)
                    r["off"] += frames
                    fm.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n += 1
                    b = by.setdefault(r["source"], {"utterances": 0, "hours": 0.0, "speakers": set()})
                    b["utterances"] += 1
                    b["hours"] += r["dur_s"] / 3600
                    b["speakers"].add(r["speaker"])
                frames += len(arr)
        for b in by.values():
            b["hours"] = round(b["hours"], 3)
            b["speakers"] = len(b["speakers"] - {None})
        res[s] = {"utterances": n, "frames": frames, "hours": round(sum(b["hours"] for b in by.values()), 3), "by_source": by}
    return res


def verify(out, max_check=None):
    """numeric checks of the merged output (no listening)"""
    bad, st = [], Counter()
    ph_ratio, cover_end, cover_start = [], [], []
    for s in ("train", "val"):
        codes = np.memmap(out / f"codes_{s}.bin", np.int16, "r").reshape(-1, 12)
        nxt = 0
        for k, line in enumerate(open(out / f"manifest_{s}.jsonl")):
            if max_check and k >= max_check:
                break
            r = json.loads(line)
            st["utts"] += 1
            if r["off"] != nxt:
                bad.append((r["id"], "offset"))
            nxt = r["off"] + r["T"]
            c = codes[r["off"]: r["off"] + r["T"]]
            if len(c) != r["T"] or c.min() < 0 or c.max() >= 2048:
                bad.append((r["id"], "codes range"))
            ev = r["events"]
            toks = np.array([e[0] for e in ev])
            tt = np.array([e[1:3] for e in ev], dtype=np.float64)
            wi = np.array([e[3] for e in ev])
            if (toks < P.N_SPECIAL).any():
                n_unk = int((toks == P.ID["<unk>"]).sum())
                st["unk_events"] += n_unk
                st["utts_with_unk"] += 1
                if ((toks < P.N_SPECIAL) & (toks != P.ID["<unk>"])).any():
                    bad.append((r["id"], "special token"))
            if (toks >= P.V).any() or (toks < 0).any():
                bad.append((r["id"], "token range"))
            if tt.min() < 0 or tt.max() > r["T"] * FRAME_S + 1e-9 or tt.max() > r["dur_s"] + 1e-6 or (tt[:, 1] < tt[:, 0]).any():
                bad.append((r["id"], "event range"))
            if (np.diff(tt[:, 0]) < 0).any():
                bad.append((r["id"], "event order"))
            if wi.min() < 0 or wi.max() >= len(r["words"]):
                bad.append((r["id"], "word index"))
            exp_T = 2 * math.ceil(round(r["dur_s"] * 24000) / FRAME24)
            if r["T"] != exp_T or abs(r["T"] - r["dur_s"] / FRAME_S) > 2:
                bad.append((r["id"], f"T {r['T']} vs dur/0.04 {r['dur_s'] / FRAME_S:.1f}"))
            st["T_minus_dur_frames_max"] = max(st["T_minus_dur_frames_max"], round(r["T"] - r["dur_s"] / FRAME_S, 3))
            # phones vs g2p of the text
            words = P.g2p(r["text"])
            if [w["text"] for w in words] != r["words"]:
                bad.append((r["id"], "words"))
            n_g2p = sum(len(w["phones"]) for w in words)
            is_ph = np.array([P.tier_of(t) == "ph" for t in toks])
            n_ph = int(is_ph.sum())
            st["phones_g2p"] += n_g2p
            st["phones_aligned"] += n_ph
            st["utts_phone_count_exact"] += int(n_ph == n_g2p)
            ph_ratio.append(n_ph / max(1, n_g2p))
            # per word: aligned phone tokens == g2p phone tokens (same ids, same order)
            for j, w in enumerate(words):
                if w["kind"] != "word":
                    continue
                got = [int(t) for t, m, q in zip(toks, is_ph, wi) if m and q == j]
                st["words_checked"] += 1
                if got == [p for p, _, _ in w["phones"]]:
                    st["words_phones_exact"] += 1
            if n_ph:
                pt = tt[is_ph]
                ph_ord = pt[np.argsort(pt[:, 0], kind="stable")]
                if (ph_ord[:, 1] <= ph_ord[:, 0]).any():
                    st["zero_len_phones"] += int((ph_ord[:, 1] <= ph_ord[:, 0]).sum())
                cover_start.append(pt[:, 0].min() / r["dur_s"])
                cover_end.append(pt[:, 1].max() / r["dur_s"])
            st[f"utts:{r['source']}"] += 1
    q = lambda a: [round(float(x), 3) for x in np.quantile(a, [0.01, 0.1, 0.5, 0.9, 0.99])] if len(a) else []  # noqa: E731
    st = dict(st)
    st["phone_ratio_q01_10_50_90_99"] = q(ph_ratio)
    st["first_phone_t0_over_dur_q"] = q(cover_start)
    st["last_phone_t1_over_dur_q"] = q(cover_end)
    return st, bad


def run_encode(a, out: Path, items, fmt, extra_meta):
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    keys = sorted({it["key"] for it in items}, key=sha)
    val_keys = set(keys[: round(a.val_frac * len(keys))])
    for it in items:
        it["split"] = "val" if it["key"] in val_keys else "train"
    chunks = [items[i: i + a.chunk] for i in range(0, len(items), a.chunk)]
    print(f"{len(items)} items {dict(Counter(i['source'] for i in items))}, {len(chunks)} chunks, "
          f"val keys {len(val_keys)}/{len(keys)}", flush=True)
    import torch  # noqa: F401
    import prepare_data
    mimi = prepare_data.MimiCodec("cuda")
    al = make_aligner()
    loader = load_audio
    total, t_start, done_audio = Counter(), time.time(), 0.0
    for ci, its in enumerate(chunks):
        if (parts / f"c{ci:04d}.done").exists():
            total.update(json.loads((parts / f"c{ci:04d}.done").read_text()))
            continue
        t0 = time.time()
        st = Counter()
        process_chunk(mimi, al, loader, its, parts, ci, st)
        total.update(st)
        done_audio += st["audio_s"]
        dt = time.time() - t0
        left = sum(1 for cj in range(ci + 1, len(chunks)) if not (parts / f"c{cj:04d}.done").exists())
        ok = sum(v for k, v in st.items() if k.startswith("ok:"))
        print(f"chunk {ci + 1}/{len(chunks)}: ok {ok}/{len(its)} {st['audio_s'] / 60:.1f} min audio in {dt:.0f} s "
              f"({st['audio_s'] / dt:.0f}x rt) | RSS {rss_gb():.1f} GB peak {peak_rss_gb():.1f} | skips {[k for k in st if k.startswith('skip')]} | ETA {left * dt / 60:.0f} min",
              flush=True)
    res = merge(out, parts, len(chunks))
    skips = {k: v for k, v in total.items() if k.startswith("skip")}
    meta = {"format": fmt, "rate": RATE, "frame_ms": 40, "frame_rate": 25.0, "codebooks": 12, "dtype": "int16",
            "sample_rate_mimi": 24000,
            "frame_convention": "prep_v3.polyphase_codes k=2: frame i = Mimi token of the 80 ms window ending at "
                                "(i+1)*40 ms; audio zero-padded at the end to a multiple of 1920 samples (24 kHz)",
            "n": {s: r["utterances"] for s, r in res.items()}, "hours": {s: r["hours"] for s, r in res.items()},
            "counts": res, "skipped": skips,
            "val_rule": f"lowest {a.val_frac:.0%} of sentence keys by sha1 (fleurs: sentence id; tts: text)",
            "vocab_size": P.V, "vocab": P.TOKENS,
            "vocab_tiers": {"special": [0, P.PH0], "phone": [P.PH0, P.PH1], "letter_digit": [P.GR0, P.GR1],
                            "punct_space": [P.PU0, P.PU1]},
            "events": "[tok, t0_s, t1_s, word_index]; tok in vocab (phonetics.TOKENS); phones and letters timed, "
                      "punctuation/space instant (t0 == t1); <unk> = a character outside the vocab (e.g. Latin "
                      "letters), instant; word_index into 'words' = [w['text'] for w in phonetics.g2p(text)]",
            "alignment": "align_v4.Aligner: facebook/mms-1b-all target_lang ell, CTC Viterbi, letters last until the "
                         "next letter of their word; phones take the span of their letters (ξ ψ split in half)",
            "limit": a.limit, **extra_meta}
    write_json_atomic(out / "meta.json", meta, indent=1)
    print(json.dumps({"counts": res, "skipped": skips, "wall_min": round((time.time() - t_start) / 60, 1)},
                     ensure_ascii=False), flush=True)
    st, bad = verify(out)
    write_json_atomic(out / "verify.json", {"stats": st, "bad": bad[:500], "n_bad": len(bad)}, indent=1)
    print("verify:", json.dumps(st, ensure_ascii=False), "| bad:", len(bad), bad[:20], flush=True)


def frozen_items(out: Path, build):
    f = out / "items.json"
    if f.exists():
        return json.loads(f.read_text())
    items = build()
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(f, items)
    return items


def stage_enc(a):
    out = ROOT / a.out

    def build():
        items = fleurs_items() + tts_items()
        if a.limit:      # smoke test: the first N of each source (+ FLEURS from each split)
            by = {}
            for it in items:
                k = it["source"] + (it.get("fleurs_split") or "")
                if len(by.setdefault(k, [])) < (a.limit if it["source"] != "fleurs" else max(1, a.limit // 3) + 1):
                    by[k].append(it)
            items = [x for v in by.values() for x in v]
        return items

    items = frozen_items(out, build)
    run_encode(a, out, items, "kairos-lite/v6-greek-enc",
               {"sources": {"fleurs": "google/fleurs el_gr train+validation+test, raw_transcription",
                            "tts_voxcpm": "gen_v2/tts_cache/voxcpm (child voice kairos)",
                            "tts_zonos": "gen_v2/tts_cache/zonos (adult voices tts_eval/refs)"},
                "notes": "FLEURS has no speaker ids (speaker null; gender m/f). TTS clips unfiltered; 'cer' = "
                         "render.py Whisper CER (null = unscored)."})


# --------------------------------------------------------------------------- decoder: lines, synth, check


def collect_lines():
    """distinct lines of both roles -> [(text, role)], role child|adult (first role seen wins; child before adult)"""
    role = {}
    for f in TEXT_SOURCES:
        if not f.exists():
            continue
        for l in open(f):
            try:
                e = json.loads(l)
            except json.JSONDecodeError:
                continue               # a line being appended right now
            cands = [(t["text"], "child" if t["who"] == "child" else "adult") for t in e.get("turns", [])]
            for ev in e.get("events", []):
                if ev.get("kind") in ("say", "backchannel"):
                    cands.append((ev["text"], "child" if ev["ch"] == "model" else "adult"))
                elif ev.get("kind") == "barge":
                    cands.append((ev["text"], "child" if ev["by"] == "model" else "adult"))
                    cands.append((ev["reply"], "adult" if ev["by"] == "model" else "child"))
            cands += [(e[k], "child") for k in ("opener", "restart") if e.get(k)]
            for t, r in cands:
                t = " ".join(str(t).split())
                if any(ch.isalpha() for ch in t):
                    if role.get(t) != "child":
                        role[t] = r
    return sorted(role.items(), key=lambda x: (x[1] != "child", sha(x[0])))


def stage_synth(a):
    sys.path.insert(0, str(ROOT / "gen_v2"))
    from render import TTS, Cache
    out = ROOT / a.out
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    idx_f, sc_f = clips / "index.jsonl", clips / "scores.json"
    ref = str(CHILD_REF)
    old = Cache(CACHE, "voxcpm")                       # same key scheme as gen_v2/tts_cache/voxcpm
    have = {json.loads(l)["file"]: json.loads(l) for l in open(idx_f)} if idx_f.exists() else {}

    def scores():
        try:
            return json.loads(sc_f.read_text()) if sc_f.exists() else {}
        except json.JSONDecodeError:
            return {}

    def append(rec):
        have[rec["file"]] = rec
        with open(idx_f, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # reuse already-made child-voice clips that passed render.py's check (identical engine/ref/settings)
    reused = 0
    if a.reuse_cache:
        sc = scores()
        for text, r in collect_lines():
            k = old.key(text, ref, "")
            if any(x.startswith(k) for x in have):
                continue
            b = old.best(k)
            if b is not None and old.scores.get(b.name, 1.0) <= a.max_cer:
                y = np.load(b)
                fn = f"{k}_a9.npy"                         # a9 = reused from gen_v2/tts_cache
                np.save(clips / fn, y)
                sc[fn] = old.scores[b.name]
                append({"file": fn, "key": k, "text": text, "role": r, "seed": None, "dur_s": round(len(y) / 24000, 3),
                        "synth_s": None, "origin": "gen_v2/tts_cache/voxcpm/" + b.name})
                reused += 1
        write_json_atomic(sc_f, sc)
    print(f"reused {reused} cached clips", flush=True)

    tts = TTS("voxcpm")
    t_start = time.time()
    deadline = a.deadline or (t_start + a.wall_hours * 3600)
    made, synth_s, audio_s = 0, 0.0, 0.0
    stop = None
    attempt = a.attempt
    sc = scores()                                       # attempt > 0 needs `check` to have run on attempt-1
    lines = collect_lines()                             # re-read: v2_daily.jsonl may still be growing
    print(f"attempt {attempt}: {len(lines)} distinct lines, deadline in {(deadline - t_start) / 3600:.2f} h", flush=True)
    for text, r in lines:
        k = old.key(text, ref, "")
        att = [f for f in have if f.startswith(k + "_a")]
        if attempt == 0 and att:
            continue
        if attempt > 0:
            if len(att) != attempt or any(f not in sc for f in att) or min(sc[f] for f in att) <= a.max_cer:
                continue
        if time.time() > deadline:
            stop = "wall budget"
            break
        if made % 25 == 0:
            good_h = sum(x["dur_s"] for f, x in have.items() if sc.get(f, 0.0) <= a.max_cer) / 3600
            if good_h >= a.target_hours:
                stop = "target hours"
                break
        t0 = time.time()
        y = tts(text, ref, "", seed=attempt)
        dt = time.time() - t0
        fn = f"{k}_a{attempt}.npy"
        np.save(clips / fn, y)
        dur = len(y) / 24000
        append({"file": fn, "key": k, "text": text, "role": r, "seed": attempt, "dur_s": round(dur, 3),
                "synth_s": round(dt, 3), "origin": "synth"})
        made += 1
        synth_s += dt
        audio_s += dur
        if made % 20 == 0 or made in (1, 5):
            tot_h = sum(x["dur_s"] for x in have.values()) / 3600
            el = time.time() - t_start
            print(f"made {made} | RTF {synth_s / audio_s:.2f} (synth s / audio s) | new audio {audio_s / 3600:.2f} h "
                  f"in {el / 3600:.2f} h wall | all clips {tot_h:.2f} h | RSS {rss_gb():.1f} GB", flush=True)
    print(f"synth attempt {attempt} finished ({stop or 'lines exhausted'}): made {made}, "
          f"RTF {synth_s / max(audio_s, 1e-9):.2f}, new audio {audio_s / 3600:.2f} h, "
          f"wall {(time.time() - t_start) / 3600:.2f} h, peak RSS {peak_rss_gb():.1f} GB", flush=True)
    write_json_atomic(clips / f"synth_a{attempt}.done", {"reason": stop or "lines exhausted", "made": made,
                                                         "reused": reused, "rtf": synth_s / max(audio_s, 1e-9),
                                                         "audio_h": audio_s / 3600})


def stage_check(a):
    """Whisper CER as render.py --stage check (same model, normalisation and CER)"""
    import re
    import unicodedata
    import torch
    from transformers import pipeline
    clips = ROOT / a.out / "clips"
    sc_f, idx_f = clips / "scores.json", clips / "index.jsonl"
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

    hyp_f = clips / "whisper.jsonl"
    while True:
        done = True
        sc = json.loads(sc_f.read_text()) if sc_f.exists() else {}
        items = [json.loads(l) for l in open(idx_f)] if idx_f.exists() else []
        new = [it for it in items if it["file"] not in sc]
        for i, it in enumerate(new):
            y = np.load(clips / it["file"])
            y16 = resample_poly(y, 2, 3).astype(np.float32)
            h = asr(y16, generate_kwargs={"language": "greek", "task": "transcribe"})["text"]
            sc[it["file"]] = round(min(1.0, cer(norm(it["text"]), norm(h))), 3)
            with open(hyp_f, "a") as f:
                f.write(json.dumps({"file": it["file"], "hyp": h, "cer": sc[it["file"]]}, ensure_ascii=False) + "\n")
            if i % 20 == 19:
                write_json_atomic(sc_f, sc)
        if new:
            write_json_atomic(sc_f, sc)
            v = list(sc.values())
            print(f"scored {len(new)} new; all {len(v)}: mean CER {np.mean(v):.3f}, > {a.max_cer}: "
                  f"{sum(x > a.max_cer for x in v)} | peak RSS {peak_rss_gb():.1f} GB", flush=True)
        break


def stage_dec(a):
    out = ROOT / a.out
    assert (out / "clips/synth_a0.done").exists() or a.limit or a.force, "synth not finished (use --force)"
    items = frozen_items(out, lambda: dec_items(out, a.max_cer)[: a.limit or None])
    run_encode(a, out, items, "kairos-lite/v6-greek-dec",
               {"sources": {"tts_voxcpm_dec": "VoxCPM2 (render.TTS, cfg 2.0, 10 steps) with reference "
                                              "gen_v2/voices/kairos.wav; lines of both roles from "
                                              + ", ".join(str(p.relative_to(ROOT)) for p in TEXT_SOURCES)},
                "max_cer": a.max_cer,
                "notes": "one clip per distinct line (the lowest-CER passing attempt); 'role' = who says the line "
                         "in the scripts; origin a9 = reused from gen_v2/tts_cache/voxcpm"})


def main():
    global collect_lines
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["enc", "synth", "check", "dec", "verify", "lines", "refix"])
    p.add_argument("--out", default=None)
    p.add_argument("--chunk", type=int, default=200)
    p.add_argument("--limit", type=int, default=0, help="enc: N per source (smoke test); dec: first N clips")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--max_cer", type=float, default=0.15)
    p.add_argument("--attempt", type=int, default=0, help="synth: 0 = new lines; n > 0 = re-synthesize (seed n) "
                   "lines whose n earlier attempts all failed the CER check (run `check` first)")
    p.add_argument("--deadline", type=float, default=0, help="synth: unix time to stop at (overrides --wall_hours)")
    p.add_argument("--target_hours", type=float, default=5.0, help="synth: stop at this many passing hours")
    p.add_argument("--wall_hours", type=float, default=3.0, help="synth: stop after this much wall time")
    p.add_argument("--max_lines", type=int, default=0, help="synth: only the first N lines (RTF test)")
    p.add_argument("--no_reuse_cache", dest="reuse_cache", action="store_false")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.out = a.out or ("data_v6_greek_enc" if a.stage == "enc" else "data_v6_greek_dec")
    if a.stage == "lines":
        ls = collect_lines()
        print(len(ls), Counter(r for _, r in ls), "chars", sum(len(t) for t, _ in ls))
        return
    if a.stage == "synth" and a.max_lines:
        full = collect_lines
        collect_lines = lambda: full()[: a.max_lines]  # noqa: E731
    if a.stage == "verify":
        st, bad = verify(ROOT / a.out)
        print(json.dumps(st, ensure_ascii=False), "\nbad:", len(bad), bad[:20])
        return
    {"enc": stage_enc, "refix": stage_refix, "synth": stage_synth, "check": stage_check, "dec": stage_dec}[a.stage](a)


if __name__ == "__main__":
    main()
