"""
canvas6 data: LibriSpeech train-clean-100 as polyphase Mimi codes (rate 2, one frame per 40 ms) + time-aligned
Υ6Φ phone events from the MFA alignments (Lugosch 2019, Zenodo 2619474).

    .venv/bin/python canvas/prep_v6.py --limit 50 --out data_v6_libri_test   # smoke test + verify
    nohup .venv/bin/python -u canvas/prep_v6.py > data_v6_libri/prep.log 2>&1 &   # full run

Codes: mono 16 kHz flac -> 24 kHz (resample_poly 3/2) -> zero-padded to a multiple of 1920 samples ->
prep_v3.polyphase_codes(k=2): frame i = Mimi token of the 80 ms window ending at (i+1)*40 ms (phase ordering exactly
as prep_v3). One channel -> 12 codebooks per frame. T = 2 * ceil(n_24k / 1920).

Output (--out, default data_v6_libri/):
  codes_{train,val}.bin   int16, concatenated (T_i, 12) per utterance (Mimi codes < 2048, fit int16)
  manifest_{train,val}.jsonl  {id, speaker, off, T, text, words, events}
      off/T in frames; text = LibriSpeech transcript; words = the MFA word-tier words (word_index refers to these);
      events = [[unit_id, t0_s, t1_s, word_index], ...] (Υ6Φ ids; silences are not events)
  meta.json
Val = ~2% of speakers, the first by sha1(speaker id) order (unseen speakers).

Resumable: work is done in chunks of --chunk utterances written atomically to <out>/parts/; a restart skips finished
chunks; the final merge streams the parts into the .bin/.jsonl files.
"""
import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "canvas"))
sys.path.insert(0, str(Path.home() / "projects/kairos/kairos"))
import upsilon6phi_data as U  # noqa: E402

RATE = 2
FRAME_S = 0.08 / RATE
LIBRI = Path.home() / ".cache/kairos/datasets/librispeech/LibriSpeech/train-clean-100"
SUBSET = "train-clean-100"


def utterance_list():
    """All LibriSpeech utterances: (uid, speaker, flac path, transcript), sorted by uid."""
    out = []
    for tr in sorted(LIBRI.glob("*/*/*.trans.txt")):
        for line in tr.read_text().splitlines():
            uid, text = line.split(" ", 1)
            out.append((uid, uid.split("-")[0], tr.parent / f"{uid}.flac", text))
    return sorted(out)


def val_speakers(speakers, frac):
    order = sorted(set(speakers), key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    return set(order[: max(1, round(frac * len(order)))])


def events_of(u):
    """parse_utterance result -> (aligned words, events [[unit, t0_s, t1_s, word_index]])."""
    words, ev = [], []
    for wi, (t, a, b, units) in enumerate(u["words"]):
        words.append(t)
        s = a
        for x, d in units:
            ev.append([int(x), round(s / 1000, 3), round((s + d) / 1000, 3), wi])
            s += d
        assert s == b, (t, a, b, units)
    return words, ev


def load_audio(path):
    y, sr = sf.read(path, dtype="float32")
    assert sr == 16000 and y.ndim == 1, (path, sr, y.shape)
    n16 = len(y)
    y = resample_poly(y, 3, 2).astype(np.float32)
    from prepare_data import FRAME
    pad = -len(y) % FRAME
    y = np.concatenate([y, np.zeros(pad, np.float32)])
    return y[None], n16


def prefetch(items, fn, depth=32, workers=4):
    """Ordered parallel map with bounded look-ahead (RAM stays small)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        q = []
        it = iter(items)
        for x in it:
            q.append((x, ex.submit(fn, x)))
            if len(q) >= depth:
                break
        while q:
            x, f = q.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(fn, nxt)))
            yield x, f.result()


def process_chunk(mimi, polyphase_codes, items, parts, ci, val_spk, stats):
    """Encode one chunk; write parts/c{ci}.{split}.npy + .jsonl atomically (a .done marker last)."""
    rows = {"train": [], "val": []}
    codes = {"train": [], "val": []}
    off = {"train": 0, "val": 0}

    def prep(item):
        uid, spk, flac, text = item
        tg = U.ZENODO / SUBSET / spk / uid.split("-")[1] / f"{uid}.TextGrid"
        if not tg.exists():
            return "no_alignment", None
        st = Counter()
        u = U.parse_utterance(tg, st)
        if u is None:
            return "unparsed:" + ",".join(st), None
        if not flac.exists():
            return "no_audio", None
        y, n16 = load_audio(flac)
        return "ok", (u, y, n16)

    for (uid, spk, flac, text), (status, res) in prefetch(items, prep):
        if status != "ok":
            stats["skip_" + status] += 1
            continue
        u, y, n16 = res
        c = polyphase_codes(mimi, y, RATE)                          # (T, 12) uint16
        assert c.shape[1] == 12 and c.max() < 32768
        words, ev = events_of(u)
        split = "val" if spk in val_spk else "train"
        rows[split].append({"id": uid, "speaker": spk, "off": off[split], "T": int(len(c)), "text": text,
                            "words": words, "events": ev, "dur_s": round(n16 / 16000, 4),
                            "xmax_s": u["xmax"] / 1000})
        codes[split].append(c.astype(np.int16))
        off[split] += len(c)
        stats["ok"] += 1
        stats["frames"] += len(c)
        stats["audio_s"] += n16 / 16000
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
    """Stream parts -> codes_{split}.bin + manifest_{split}.jsonl with global frame offsets."""
    res = {}
    for s in ("train", "val"):
        n, frames, sec, spk = 0, 0, 0.0, set()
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
                    sec += r["dur_s"]
                    spk.add(r["speaker"])
                frames += len(arr)
        res[s] = {"utterances": n, "frames": frames, "hours": round(sec / 3600, 3), "speakers": len(spk)}
    return res


def verify(out, max_check=None):
    """Checks on the merged output against the TextGrids: events in [0, T*0.04], event times = non-silence phone
    intervals of the TextGrid (words with silence inside / spn reported apart), T vs duration/0.04."""
    bad, st = [], Counter()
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
            ev = np.array([e[1:3] for e in r["events"]])
            if ev.min() < 0 or ev.max() > r["T"] * FRAME_S + 1e-9 or (ev[:, 1] <= ev[:, 0]).any():
                bad.append((r["id"], "event range"))
            if (np.diff(ev[:, 0]) <= 0).any():
                bad.append((r["id"], "event order"))
            exp_T = 2 * math.ceil(round(r["dur_s"] * 24000) / 1920)
            if r["T"] != exp_T or abs(r["T"] - r["dur_s"] / FRAME_S) > 2:
                bad.append((r["id"], f"T {r['T']} vs dur/0.04 {r['dur_s'] / FRAME_S:.1f}"))
            st["T_minus_dur_frames_max"] = max(st["T_minus_dur_frames_max"], r["T"] - r["dur_s"] / FRAME_S)
            if abs(r["xmax_s"] - r["dur_s"]) > 0.011:
                bad.append((r["id"], f"xmax {r['xmax_s']} vs audio {r['dur_s']}"))
            # independent TextGrid check
            spk, ch, _ = r["id"].split("-")
            words, phones, xmax = U.read_textgrid(U.ZENODO / SUBSET / spk / ch / f"{r['id']}.TextGrid")
            wt = [(a / 1000, b / 1000, t) for a, b, t in words if t]
            if [t for _, _, t in wt] != r["words"]:
                bad.append((r["id"], "words"))
                continue
            for wi, (a, b, t) in enumerate(wt):
                we = [e for e in r["events"] if e[3] == wi]
                if abs(we[0][1] - a) > 1e-6 or abs(we[-1][2] - b) > 1e-6:
                    bad.append((r["id"], f"word span {t}"))
                ph = [(p0 / 1000, p1 / 1000, p) for p0, p1, p in phones if p0 >= a * 1000 - 0.5 and p1 <= b * 1000 + 0.5]
                if any(p == "spn" for *_, p in ph):
                    st["spn_words"] += 1
                    if len(we) != 1 or we[0][0] != U.SPN:
                        bad.append((r["id"], f"spn {t}"))
                    continue
                if any(p in U.SILENCE for *_, p in ph):
                    st["words_with_inner_silence"] += 1      # merged into a neighbour phone by parse_utterance
                    continue
                st["words_exact_checked"] += 1
                for e, (p0, p1, p) in zip(we, ph):
                    if abs(e[1] - p0) > 1e-6 or abs(e[2] - p1) > 1e-6 or U.base_phone(e[0]) != p:
                        bad.append((r["id"], f"phone {t} {p} {e}"))
                    st["phones_exact_checked"] += 1
                if len(we) != len(ph):
                    bad.append((r["id"], f"phone count {t}"))
                if U.IS_INITIAL[we[0][0]] != True or any(U.IS_INITIAL[e[0]] for e in we[1:]):  # noqa: E712
                    bad.append((r["id"], f"initial flags {t}"))
    return dict(st), bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_v6_libri")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--limit", type=int, default=0, help="first N utterances (smoke test)")
    p.add_argument("--val_frac", type=float, default=0.02)
    p.add_argument("--verify_only", action="store_true")
    a = p.parse_args()
    out = ROOT / a.out
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if a.verify_only:
        st, bad = verify(out)
        print(json.dumps(st), "\nbad:", len(bad), bad[:20])
        return
    utts = utterance_list()
    val_spk = val_speakers([u[1] for u in utts], a.val_frac)
    if a.limit:
        # smoke test: a few from val speakers too, so both splits are exercised
        v = [u for u in utts if u[1] in val_spk][:5]
        utts = sorted(set(utts[: a.limit - len(v)] + v))
    chunks = [utts[i: i + a.chunk] for i in range(0, len(utts), a.chunk)]
    print(f"{len(utts)} utterances, {len(set(u[1] for u in utts))} speakers, {len(chunks)} chunks; "
          f"val speakers {sorted(val_spk)}", flush=True)

    import prepare_data
    from prep_v3 import polyphase_codes
    mimi = prepare_data.MimiCodec("cuda")
    total, t_start, done_audio = Counter(), time.time(), 0.0
    for ci, items in enumerate(chunks):
        if (parts / f"c{ci:04d}.done").exists():
            total.update(json.loads((parts / f"c{ci:04d}.done").read_text()))
            continue
        t0 = time.time()
        st = Counter()
        process_chunk(mimi, polyphase_codes, items, parts, ci, val_spk, st)
        total.update(st)
        done_audio += st["audio_s"]
        dt = time.time() - t0
        rate = done_audio / (time.time() - t_start)
        left = sum(1 for cj in range(ci + 1, len(chunks)) if not (parts / f"c{cj:04d}.done").exists())
        print(f"chunk {ci + 1}/{len(chunks)}: ok {st['ok']} skip {sum(v for k, v in st.items() if k.startswith('skip'))} "
              f"| {st['audio_s'] / 3600:.2f} h audio in {dt:.0f} s ({st['audio_s'] / dt:.0f}x realtime) "
              f"| total ok {total['ok']} {total['audio_s'] / 3600:.2f} h | ETA {left * a.chunk / max(st['ok'], 1) * dt / 60:.0f} min",
              flush=True)
    res = merge(out, parts, len(chunks))
    skips = {k: v for k, v in total.items() if k.startswith("skip")}
    meta = {"format": "kairos-lite/v6-libri", "source": f"LibriSpeech {SUBSET}", "rate": RATE, "frame_ms": 40,
            "frame_rate": 25.0, "codebooks": 12, "dtype": "int16", "sample_rate_mimi": 24000,
            "frame_convention": "prep_v3.polyphase_codes k=2: frame i = Mimi token of the 80 ms window ending at "
                                "(i+1)*40 ms; audio zero-padded at the end to a multiple of 1920 samples (24 kHz)",
            "n": {s: r["utterances"] for s, r in res.items()}, "hours": {s: r["hours"] for s, r in res.items()},
            "splits": res, "val_speakers": sorted(val_spk), "val_rule": f"first {a.val_frac:.0%} of speakers by sha1(id)",
            "skipped": skips, "vocab_size": U.V, "vocab": list(U.VOCAB),
            "vocab_rule": "Υ6Φ (upsilon6phi_data): 0-4 specials (<pad>,<bos_syn>,<bos_real>,<eos>,<spn>); phone p "
                          "(ARPAbet with stress) -> 5 + 2*idx(p) word-initial ('^' prefix), +1 word-internal; "
                          "<spn> = whole spoken-noise/OOV word, always word-initial",
            "events": "[unit_id, t0_s, t1_s, word_index]; word_index into 'words' (MFA word tier); silences are gaps",
            "alignments": U.ZENODO_SOURCE, "limit": a.limit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({"splits": res, "skipped": skips, "wall_min": round((time.time() - t_start) / 60, 1)}), flush=True)
    st, bad = verify(out, max_check=None if a.limit else 2000)
    print("verify:", json.dumps(st), "| bad:", len(bad), bad[:20], flush=True)


if __name__ == "__main__":
    main()
