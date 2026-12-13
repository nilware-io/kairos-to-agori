"""
canvas4 data: timed phonetic events for every utterance of the rendered dialogues.

For each episode (gen_v2/mix_s*/<id>.wav, stereo: ch0 = user/adult, ch1 = model/child) and each line of its
timeline, the line's audio is cut from its own channel and force-aligned to its text with the MMS-1b-all
Greek character CTC (Viterbi). That gives letter timings; phones get theirs from the letters they came from
(phonetics.g2p letter spans; a letter making two phones, ξ ψ, is split in half); punctuation and spaces
are instant events at word boundaries.

Output: <out>/<mix>/<id>.json = {"id", "seconds", "events": [[ch, tok, t0, t1, word_idx], ...]} sorted by t0,
ch 0 = other (adult), 1 = self (child), tok in phonetics.TOKENS, times in seconds from the episode start.

    .venv/bin/python canvas/align_v4.py --mix gen_v2/mix_s0,gen_v2/mix_s1,gen_v2/mix_s2 --out data_v4_align
MIT license.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonetics as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SR_IN, SR = 24000, 16000
PAD_S = 0.25                       # context around each line


def resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    t = torch.from_numpy(x).float()[None, None]
    n = int(round(len(x) * b / a))
    return torch.nn.functional.interpolate(t, size=n, mode="linear", align_corners=False)[0, 0].numpy()


def viterbi(lp: torch.Tensor, tgt: list[int], blank: int) -> list[tuple[int, int]]:
    """CTC forced alignment. lp (T, V) log-probs, tgt label ids -> per label (first frame, last frame)."""
    T, S = lp.shape[0], 2 * len(tgt) + 1
    ext = torch.full((S,), blank, dtype=torch.long)
    ext[1::2] = torch.tensor(tgt)
    e = lp[:, ext]                                        # (T, S)
    NEG = -1e30
    dp = torch.full((S,), NEG)
    dp[0], dp[1] = e[0, 0], e[0, 1] if S > 1 else NEG
    can2 = torch.zeros(S, dtype=torch.bool)
    can2[3::2] = ext[3::2] != ext[1:-2:2]                 # skip a blank only between different labels
    back = torch.zeros(T, S, dtype=torch.int8)
    for t in range(1, T):
        s1 = torch.cat([torch.tensor([NEG]), dp[:-1]])
        s2 = torch.cat([torch.tensor([NEG, NEG]), dp[:-2]])
        s2 = torch.where(can2, s2, torch.tensor(NEG))
        stk = torch.stack([dp, s1, s2])
        best, arg = stk.max(0)
        dp = best + e[t]
        back[t] = arg.to(torch.int8)
    s = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: list[list[int]] = [[-1, -1] for _ in tgt]
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = s // 2
            if spans[k][0] < 0:
                spans[k][0] = t
            spans[k][1] = t
    return [tuple(x) for x in spans]


class Aligner:
    def __init__(self, dev="cuda"):
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="ell")
        self.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="ell",
                                                    ignore_mismatched_sizes=True).to(dev).half().eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.vocab["<pad>"]
        self.wsep = self.vocab["|"]
        self.dev = dev

    @torch.no_grad()
    def logprobs(self, wav16: np.ndarray) -> tuple[torch.Tensor, float]:
        x = self.proc(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(self.dev).half()
        lg = self.model(x).logits[0].float().log_softmax(-1).cpu()
        return lg, len(wav16) / SR / lg.shape[0]          # seconds per CTC frame (~20 ms)

    def align_line(self, wav16: np.ndarray, text: str):
        """-> list of (char_index_in_text, t0, t1) for the letters the CTC knows, times relative to wav start."""
        text = unicodedata.normalize("NFC", text)
        labels, where = [], []
        prev_space = True
        for i, ch in enumerate(text):
            c = ch.lower()
            if c.isalpha() or c.isdigit():
                if c not in self.vocab:
                    c = unicodedata.normalize("NFD", c)[0]           # drop an accent the vocab lacks
                if c in self.vocab:
                    labels.append(self.vocab[c]); where.append(i); prev_space = False
            elif ch.isspace() and not prev_space:
                labels.append(self.wsep); where.append(-1); prev_space = True
        while labels and labels[-1] == self.wsep:
            labels.pop(); where.pop()
        if not labels:
            return []
        lp, dt = self.logprobs(wav16)
        if lp.shape[0] < len(labels):
            return None
        spans = viterbi(lp, labels, self.blank)
        out = []
        for (a, b), i in zip(spans, where):
            if i >= 0:
                out.append((i, a * dt, (b + 1) * dt))
        return out


def line_events(text: str, letters: list[tuple[int, float, float]], t_off: float, ch: int):
    """letters (char idx, t0, t1) of one line -> events [ch, tok, t0, t1, word]"""
    text = unicodedata.normalize("NFC", text)
    lt = {i: (a + t_off, b + t_off) for i, a, b in letters}
    ev = []
    pos = 0
    last_end = None
    words = P.g2p(text)
    for wi, w in enumerate(words):
        s = w["text"]
        start = text.find(s, pos) if w["kind"] != "space" else pos
        if start < 0:
            start = pos
        pos = start + len(s)
        if w["kind"] in ("word", "num"):
            idx = [i for i in range(start, start + len(s)) if i in lt]
            if not idx:
                continue
            # CTC is peaky (a letter ~ 1 frame): a letter lasts until the next letter of its word starts
            for i, j in zip(idx, idx[1:]):
                lt[i] = (lt[i][0], max(lt[i][1], lt[j][0]))
            # letters without a CTC time (shouldn't happen) inherit their neighbour's
            for i in range(start, start + len(s)):
                if i in lt:
                    t0, t1 = lt[i]
                    ev.append([ch, P.char_id(text[i]), round(t0, 3), round(t1, 3), wi])
            if w["kind"] == "word":
                for pid, a, b in w["phones"]:
                    ks = [start + k for k in range(a, b) if start + k in lt]
                    if not ks:
                        continue
                    t0, t1 = lt[ks[0]][0], lt[ks[-1]][1]
                    ev.append([ch, pid, round(t0, 3), round(t1, 3), wi])
                # ξ ψ: two phones on one letter -> split the span in half
                ph = [e for e in ev if e[4] == wi and P.tier_of(e[1]) == "ph"]
                for x, y in zip(ph, ph[1:]):
                    if x[2] == y[2] and x[3] == y[3]:
                        m = round((x[2] + x[3]) / 2, 3)
                        x[3], y[2] = m, m
            last_end = max(lt[i][1] for i in idx)
        else:                                           # punctuation / space: an instant event
            if last_end is None:
                nxt = [lt[i][0] for i in range(pos, len(text)) if i in lt]
                if not nxt:
                    continue
                t = nxt[0]
            else:
                nxt = [lt[i][0] for i in range(pos, len(text)) if i in lt]
                t = (last_end + nxt[0]) / 2 if (w["kind"] == "space" and nxt) else last_end
            ev.append([ch, P.char_id(s if w["kind"] != "space" else " "), round(t, 3), round(t, 3), wi])
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mix", default="gen_v2/mix_s0,gen_v2/mix_s1,gen_v2/mix_s2")
    p.add_argument("--out", default="data_v4_align")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    al = Aligner()
    t_start = time.time()
    stats = {"lines": 0, "failed": 0, "events": 0, "letters": 0}
    for mix in a.mix.split(","):
        mdir = ROOT / mix
        out = ROOT / a.out / Path(mix).name
        out.mkdir(parents=True, exist_ok=True)
        metas = [json.loads(l) for l in open(mdir / "meta.jsonl")]
        if a.limit:
            metas = metas[:a.limit]
        for m in metas:
            dst = out / f"{m['id']}.json"
            if dst.exists():
                continue
            wav, sr = sf.read(mdir / f"{m['id']}.wav", dtype="float32")
            assert sr == SR_IN and wav.ndim == 2
            ev = []
            for ln in m["timeline"]:
                ch = 1 if ln["ch"] == "model" else 0
                a0 = max(0.0, ln["start"] - PAD_S)
                b0 = min(len(wav) / SR_IN, ln["end"] + PAD_S)
                x = wav[int(a0 * SR_IN):int(b0 * SR_IN), ch]
                stats["lines"] += 1
                lets = al.align_line(resample(x, SR_IN, SR), ln["text"])
                if not lets:
                    stats["failed"] += 1
                    continue
                stats["letters"] += len(lets)
                ev += line_events(ln["text"], lets, a0, ch)
            ev.sort(key=lambda e: (e[2], e[0], P.tier_of(e[1]) != "ph"))
            stats["events"] += len(ev)
            dst.write_text(json.dumps({"id": m["id"], "seconds": m["seconds"], "events": ev}, ensure_ascii=False))
            print(f"{mix} {m['id']}: {len(ev)} events  ({time.time() - t_start:.0f}s)", flush=True)
    print("stats", stats)


if __name__ == "__main__":
    main()
