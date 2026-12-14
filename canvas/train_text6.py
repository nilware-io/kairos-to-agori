"""
Text stage for canvas6 (to-agori r6): pretrain the mind on Greek TEXT before stage B (train_canvas4.py --arch canvas6).

Why: stage B teaches the mind its language from ~1 h of unique synthetic dialogues and overfits after ~500 steps.
The test here is whether a text prior helps: trunk + readout + thought heads learn Greek from text first.

How text drives the mind (the same path as stage B, so the weights transfer by name and by function):
  stage B's mind never reads audio directly. Its input is the timed event stream built by
  train_canvas4.EventWindows.batch: heard other (ch 0) and heard self (ch 1), available at t1 + lat, plus the boy's
  emitted thoughts (ch 2) at t0 - lead, each embedded as trunk.tok(proxy[tok]) + new_tok(tok) + new_ch(ch)
  (+ adapter(ear) for heard events). The tokens are the aligned transcript: letters, phones (g2p), punctuation and
  space, and the άνω τελεία (U+0387) every 0.5 s of silence (silence.py). Readout (r_*) queries it once per frame,
  the thought canvases (t_*, m_tok) predict the next K tokens of each side with onset / duration / gate.
  Here the same stream comes from text: each line of a dialogue gets synthetic letter times (log-normal letter
  onsets and pauses fitted on the MMS alignments in data_v4_align_r3), align_v4.line_events turns them into the
  letter / phone / punctuation events exactly as for audio, the render timeline (gen_v2/render.place: gaps,
  silences, backchannels, barge-ins) places the lines, silence.cdots adds the dots, and EventWindows.batch builds
  ev / cv unchanged. Only the adapter term is absent (no audio) and the cortex is not run (Canvas4Model.text_forward).
  Trained here: trunk., new_, m_ (m_tok: the canvas input embedding), r_, t_. Not touched: perception, adapter,
  to_cortex, the cortex. The checkpoint holds just the trained tensors (same names as stage B).

Data (Greek text, all local):
  v2       gen_v2/v2_daily.jsonl, minus the ids in gen_v2/v2_daily_kept.jsonl (those are stage-B audio)
  poc1     episodes.jsonl: 30k TinyStories-gr dialogues (adult reads a story, Q&A), poc1 data, read only
  stories  episodes.stories.jsonl: TinyStories-gr (493k), the first --stories_max; read by the adult (ch 0)
           or, with probability --story_self, by the boy (ch 1)
  val      the stage-B dialogues as text (held out): v2_daily_kept + gen_v2/child_episodes + gen_v2/story_episodes
           (their TinyStories source rows are also removed from poc1 / stories)

    .venv/bin/python canvas/train_text6.py --out_dir runs/canvas6_T1
    (stage B from it: train_canvas4.py ... --mind_init_text runs/canvas6_T1/ckpt_best.pt)
MIT license.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import phonetics as P  # noqa: E402
import silence  # noqa: E402
from align_v4 import line_events  # noqa: E402
from canvas4_model import MindConfig  # noqa: E402
from canvas_model import FRAME_S, CanvasConfig  # noqa: E402
from train_canvas import lr_at, summarize  # noqa: E402
from train_canvas4 import EventWindows, Prefetch  # noqa: E402

TRAINED = ("trunk.", "new_", "m_", "r_", "t_")          # what text can teach; = stage-B --mind_init_text_keys
CH = {"user": 0, "model": 1}

# Synthetic timing, fitted on the MMS letter alignments of the rendered dialogues (data_v4_align_r3, 58 episodes,
# per channel: 0 adult, 1 child): log-normal (mu, sigma) of seconds. Letter = onset to the next letter's onset
# inside a word (the word's last letter lasts one 20 ms CTC frame); gap = last letter's end to the next word's
# first letter, by the punctuation between them. Per line, a tempo factor exp(N(0, TEMPO_SD)) scales all of it.
LETTER = {0: (-2.90, 0.51), 1: (-2.83, 0.51)}
GAP = {(0, "space"): (-2.49, 0.63), (0, "comma"): (-1.07, 0.74), (0, "end"): (-0.70, 0.81),
       (1, "space"): (-2.63, 0.44), (1, "comma"): (-1.07, 0.83), (1, "end"): (-0.58, 0.42)}
TEMPO_SD = 0.25
DT = 0.02                                                # MMS CTC frame: the alignments' time grid
LATIN = re.compile(r"[A-Za-z]")
INTERRUPT = "[INTERRUPT]"                               # poc1 barge-in marker (prepare_data.py)


def _q(x: float) -> float:
    return max(DT, round(x / DT) * DT)


def synth_line(text: str, ch: int, t: float, rng) -> tuple[list, float]:
    """one line of text spoken from time t -> events [[ch, tok, t0, t1, word], ...] as align_v4 makes them, end time"""
    text = unicodedata.normalize("NFC", text)
    tempo = math.exp(rng.normal(0, TEMPO_SD))
    lmu, lsd = LETTER[ch]
    letters, end, pend = [], None, "space"
    for m in P.WORD_RE.finditer(text):
        s = m.group(0)
        if s[0].isalnum():
            if end is not None:
                gmu, gsd = GAP[(ch, pend)]
                t = end + _q(tempo * math.exp(rng.normal(gmu, gsd)))
            for k in range(len(s)):
                letters.append((m.start() + k, round(t, 3), round(t + DT, 3)))
                t += _q(tempo * math.exp(rng.normal(lmu, lsd))) if k < len(s) - 1 else DT
            end, pend = t, "space"
        elif not s.isspace():
            pend = "end" if s in ".!;…?" else "comma" if (s in ",:··—–-" and pend != "end") else pend
    if not letters:
        return [], 0.0
    ev = line_events(text, letters, 0.0, ch)
    return ev, max(e[3] for e in ev)


def lognorm(rng, median, sigma, lo, hi):
    return min(hi, max(lo, median * math.exp(rng.normal(0, sigma))))


def place(events: list, rng) -> tuple[np.ndarray, float]:
    """a render timeline (gen_v2/render.place: say / silence / backchannel / barge) with synthetic line durations
    -> rows [ch, tok, t0, t1] (s from the episode start), total length"""
    segs, cursor, last, last_ch = [], 0.0, {"user": [], "model": []}, None

    def add(ch, text, start):
        ev, dur = synth_line(text, CH[ch], 0.0, rng)
        start = max(0.0, start)
        segs.append({"ch": ch, "start": start, "end": start + dur,
                     "ev": [[e[0], e[1], e[2] + start, e[3] + start] for e in ev]})
        return len(segs) - 1

    for e in events:
        k = e["kind"]
        if k == "silence":
            cursor += e["sec"]; last_ch = None
        elif k == "say":
            ch = e["ch"]
            prev = segs[-1]["start"] if segs else 0.0
            i = add(ch, e["text"], max(cursor + e.get("gap", 0.4), prev + 0.3))
            if e.get("tag") == "after_hesitation" and last_ch == ch:
                last[ch].append(i)
            else:
                last[ch] = [i]
            last_ch = ch
            cursor = max(cursor, segs[i]["end"])
        elif k == "backchannel":
            other = "model" if e["ch"] == "user" else "user"
            if not last[other]:
                continue
            s = segs[last[other][-1]]
            if s["end"] - s["start"] < 1.2:
                continue
            add(e["ch"], e["text"], s["start"] + rng.uniform(0.4, 0.7) * (s["end"] - s["start"]))
        elif k == "barge":
            by = e["by"]; other = "user" if by == "model" else "model"
            if not last[other]:
                continue
            idx = last[other]
            t0, t1 = segs[idx[0]]["start"], segs[idx[-1]]["end"]
            if t1 - t0 < 1.5:
                continue
            tb = t0 + e["frac"] * (t1 - t0)
            cut = tb + e["stop"]
            for j in idx:                                    # the interrupted turn stops at the cut
                segs[j]["ev"] = [[a, b, c, min(d, cut)] for a, b, c, d in segs[j]["ev"] if c < cut]
                segs[j]["end"] = min(segs[j]["end"], cut)
            i = add(by, e["text"], tb)
            cursor = segs[i]["end"]
            j = add(other, e["reply"], cursor + lognorm(rng, 0.35, 0.4, 0.1, 0.9))
            cursor = segs[j]["end"]
            last[other], last[by], last_ch = [j], [i], other
    rows = [r for s in segs for r in s["ev"]]
    a = np.array(rows, np.float64).reshape(-1, 4)
    return a, (max(s["end"] for s in segs) + 0.5 if segs else 0.0)


# ------------------------------------------------------------------ sources -> render timelines

def _say(ch, text, gap, tag="turn"):
    return {"kind": "say", "ch": ch, "text": text, "gap": gap, "tag": tag}


def load_sources(a, rng) -> tuple[dict, list, dict]:
    """-> train {name: [timeline]}, val [timeline], stats {name: chars}"""
    R = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p          # noqa: E731
    kept = {json.loads(l)["id"] for l in open(R(a.v2_kept))}
    val, held_rows = [], set()
    for line in open(R(a.v2)):
        d = json.loads(line)
        if d["id"] in kept:
            val.append(d["events"])
    for f in a.val_extra.split(","):
        if f:
            for line in open(R(f)):
                d = json.loads(line)
                val.append(d["events"]); held_rows.add(d.get("source_row"))
    train = {"v2": [], "poc1": [], "stories": []}
    for line in open(R(a.v2)):
        d = json.loads(line)
        if d["id"] not in kept:
            train["v2"].append(d["events"])
    if a.poc1 and R(a.poc1).exists():
        for line in open(R(a.poc1)):
            d = json.loads(line)
            if d.get("source_row") in held_rows:
                continue
            ev, cut = [{"kind": "silence", "sec": float(rng.uniform(0.3, 3.0))}], False
            for t in d["turns"]:                  # poc1 [INTERRUPT] in a model turn: the next user turn barges in there
                text = t["text"]
                pre = text.split(INTERRUPT, 1)[0] if t["role"] == "model" and INTERRUPT in text else None
                text = " ".join((pre if pre and pre.strip() else text.replace(INTERRUPT, " ")).split())
                ev.append(_say(t["role"], text, -0.15 if cut else lognorm(rng, 0.45, 0.4, 0.1, 1.5)))
                cut = bool(pre and pre.strip())
            if any(LATIN.search(e["text"]) for e in ev[1:]):
                continue
            train["poc1"].append(ev)
    if a.stories and R(a.stories).exists() and a.stories_max > 0:
        with open(R(a.stories)) as fh:
            fh.readline()                                                 # header {"stories": ..., ...}
            for line in fh:
                row, text = json.loads(line)
                if row in held_rows or LATIN.search(text):
                    continue
                train["stories"].append(text)                             # timeline made per sample (reader varies)
                if len(train["stories"]) >= a.stories_max:
                    break
    chars = lambda tl: sum(len(e.get("text", "")) + len(e.get("reply", "")) for e in tl)  # noqa: E731
    stats = {k: sum(chars(tl) if isinstance(tl, list) else len(tl) for tl in v) for k, v in train.items()}
    stats["val"] = sum(chars(tl) for tl in val)
    stats.update({f"n_{k}": len(v) for k, v in train.items()}, n_val=len(val))
    return train, val, stats


class TextWindows(EventWindows):
    """windows of synthetic-timed text episodes, in the stage-B format (EventWindows.batch builds ev / cv)."""

    def __init__(self, mc: MindConfig, rate: int, W: int, train: dict | None = None, mix: dict | None = None,
                 val: list | None = None, story_self: float = 0.5, seed: int = 0):
        self.mc, self.f, self.W = mc, FRAME_S / rate, W
        self.train, self.val, self.story_self = train, val, story_self
        n = len(val) if val is not None else 1 << 20
        self.arr = np.zeros((n, 1, 1), np.uint16)            # EventWindows.batch indexes it (dummy codes)
        self.man, self.missing, self.cache = [None] * n, set(), {}
        if mix:
            names = [k for k in mix if self.train.get(k)]
            p = np.array([mix[k] for k in names], np.float64)
            self.names, self.p = names, p / p.sum()
        self.rng = np.random.default_rng(seed)

    def timeline(self, rng):
        k = self.names[rng.choice(len(self.names), p=self.p)]
        x = self.train[k][rng.integers(len(self.train[k]))]
        if k == "stories":
            ch = "model" if rng.random() < self.story_self else "user"
            return [{"kind": "silence", "sec": float(rng.uniform(0.3, 3.0))}, _say(ch, x, 0.0, "reading")]
        return x

    def events(self, w: int) -> np.ndarray:
        if self.val is not None:                             # deterministic: window from t = 0 of val episode w
            rng = np.random.default_rng(1_000_003 + w)
            a, total = place(self.val[w], rng)
            lo = 0.0
        else:
            rng = self.rng
            a, total = place(self.timeline(rng), rng)
            span = self.W * self.f
            lo = 0.0 if total <= span or rng.random() < 0.25 else float(rng.uniform(0, total - span))
        hi = lo + self.W * self.f
        a = a[(a[:, 2] >= lo) & (a[:, 3] <= hi)].copy()
        a[:, 2:] -= lo
        sil = [np.array([[c, *d] for d in silence.cdots(a[a[:, 0] == c][:, 2:4].tolist(), 0.0, self.W * self.f)],
                        np.float64).reshape(-1, 4) for c in (0, 1)]
        a = np.concatenate([a, *sil])
        return a[np.argsort(a[:, 2], kind="stable")]


@torch.no_grad()
def evaluate(model, va: TextWindows, a, dev):
    model.eval()
    acc, n = {}, 0
    torch.manual_seed(1234)
    N = min(len(va.arr), a.batch_size * a.eval_batches)
    for s in range(0, N, a.batch_size):
        _, ev, cv, _ = va.batch(np.arange(s, min(s + a.batch_size, N)), dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = summarize(model.text_forward(ev, cv, va.W))
        for k, v in o.items():
            acc[k] = acc.get(k, 0) + v
        n += 1
    model.train()
    return {k: v / n for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default=str(ROOT / "runs/canvas3_r2/ckpt_best.pt"), help="canvas3 cortex: config only")
    p.add_argument("--trunk", default="", help="Υ6Φ checkpoint (default p2_akroatis_real_b0_s0), under --mind_init")
    p.add_argument("--mind_init", default=str(ROOT / "runs/canvas6_E2/ckpt_best.pt"),
                   help="start the trunk / new_* from this canvas6 checkpoint (the ear stage stage B uses); '' = Υ6Φ")
    p.add_argument("--mind_init_keys", default="trunk.,new_")
    p.add_argument("--v2", default="gen_v2/v2_daily.jsonl")
    p.add_argument("--v2_kept", default="gen_v2/v2_daily_kept.jsonl", help="these ids are stage-B audio: val, not train")
    p.add_argument("--val_extra", default="gen_v2/child_episodes.jsonl,gen_v2/story_episodes.jsonl",
                   help="more stage-B dialogues, held out as val")
    p.add_argument("--poc1", default="episodes.jsonl", help="poc1 TinyStories-gr dialogues ('' = off)")
    p.add_argument("--stories", default="episodes.stories.jsonl", help="TinyStories-gr ('' = off)")
    p.add_argument("--stories_max", type=int, default=100000)
    p.add_argument("--story_self", type=float, default=0.5, help="a story is read by the boy (ch 1) with this probability")
    p.add_argument("--mix", default="v2:0.3,poc1:0.3,stories:0.4", help="source sampling weights")
    silence.add_args(p)
    p.add_argument("--window", type=int, default=1024, help="frames per window (stage B: 1024 = 40.96 s)")
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas6_T1"))
    p.add_argument("--batch_size", type=int, default=8, help="~1 GiB of activations per 41 s window (CPU fp32 measure: +1.1 GB per window)")
    p.add_argument("--max_steps", type=int, default=8000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4, help="new heads: readout, thoughts, new_*, m_tok")
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--trunk_lr_mult", type=float, default=0.33, help="pretrained trunk lr = lr x this")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bench", type=int, default=0, help="time N steps, print speed and peak memory, exit")
    p.add_argument("--threads", type=int, default=0, help="CPU: torch threads (0 = default)")
    for k, v in MindConfig().to_dict().items():
        p.add_argument(f"--m_{k}" if not k.startswith("m_") else f"--{k}", type=type(v), default=None)
    a = p.parse_args()
    silence.configure(a)
    if a.threads:
        torch.set_num_threads(a.threads)

    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    mc = MindConfig()
    for k in mc.to_dict():
        v = getattr(a, k if k.startswith("m_") else f"m_{k}")
        if v is not None:
            setattr(mc, k, v)

    init = torch.load(a.init, map_location="cpu", weights_only=False, mmap=True)
    cfg = CanvasConfig(**init["config"])
    keys = init["model"]["silence_keys"].numpy()
    sf = init["model"]["silence_frame"].tolist()
    del init
    from canvas5_model import UP6PHI_CKPT
    from canvas6_model import Canvas6Model
    from vocab_upgrade import upgrade
    model = Canvas6Model(cfg, mc, silence_frame=[0] * cfg.n_q + sf, silence_keys=keys)
    tck, res = model.load_trunk(a.trunk or UP6PHI_CKPT)
    print(f"trunk: Υ6Φ {tck['family']} phase {tck['phase']}: {res}")
    del tck
    if a.mind_init:
        mi = torch.load(a.mind_init, map_location="cpu", weights_only=False, mmap=True)["model"]
        pre = tuple(a.mind_init_keys.split(","))
        take = {k: v for k, v in upgrade({k: v for k, v in mi.items() if k.startswith(pre)}, model).items()}
        r = model.load_state_dict(take, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        print(f"mind init {a.mind_init}: {len(take)} tensors ({a.mind_init_keys})")
        del mi
    model = model.to(dev)
    for n, q in model.named_parameters():
        q.requires_grad_(n.startswith(TRAINED))
    ntr = {pfx: sum(q.numel() for n, q in model.named_parameters() if n.startswith(pfx)) for pfx in TRAINED}
    print("trained (M):", {k: round(v / 1e6, 2) for k, v in ntr.items()})

    rng = np.random.default_rng(a.seed)
    train, val, stats = load_sources(a, rng)
    print("text (chars):", stats)
    mix = {k: float(v) for k, v in (x.split(":") for x in a.mix.split(","))}
    tr = TextWindows(mc, cfg.rate, a.window, train=train, mix=mix, story_self=a.story_self, seed=a.seed)
    va = TextWindows(mc, cfg.rate, a.window, val=val)
    nev = [len(tr.events(0)) for _ in range(50)]
    print(f"window {a.window} frames ({a.window * tr.f:.2f} s), train events/window mean {np.mean(nev):.0f} "
          f"max {np.max(nev)}; val windows {len(val)}; sources {dict(zip(tr.names, tr.p.round(3)))}")

    groups = {}
    for n, q in model.named_parameters():
        if not q.requires_grad:
            continue
        nd = q.dim() < 2 or "emb" in n or "query" in n or n.startswith(("m_tok", "t_ch", "t_slot", "new_", "trunk.tok"))
        groups.setdefault(("trunk" if n.startswith("trunk.") else "mind", nd), []).append(q)
    opt = torch.optim.AdamW([{"params": v, "weight_decay": 0.0 if k[1] else a.weight_decay,
                              "lr_mult": a.trunk_lr_mult if k[0] == "trunk" else 1.0} for k, v in groups.items()],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "mind": mc.to_dict(), "args": vars(a),
                                                 "text_chars": stats}, indent=2))
    pf = Prefetch(tr, a.batch_size, dev, seed=a.seed)
    log = open(out / "log.jsonl", "a")
    best, t0, nev = float("inf"), time.time(), 0
    for step in range(a.max_steps + 1):
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        _, ev, cv, _ = pf.next()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = model.text_forward(ev, cv, a.window)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], a.clip)
        opt.step()
        nev += int(ev["valid"].sum())
        if a.bench and step == 2:
            if dev.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0, nev = time.time(), 0
        if a.bench and step == a.bench + 2:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
            print(f"bench: {(time.time() - t0) / a.bench:.3f} s/step, {nev / (time.time() - t0):,.0f} events/s, "
                  f"{mem:.1f} GiB, loss {float(o['loss']):.3f}")
            return
        if step % a.log_every == 0:
            r = summarize(o)
            r.update(step=step, lr=lr, grad_norm=float(gn), events_per_s=nev / max(1e-9, time.time() - t0))
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"step {step} loss {r['loss']:.3f} tok {r['tok']:.3f} [o {r['tok_other']:.3f} s {r['tok_self']:.3f}] "
                  f"acc o {r['tok_acc_other']:.3f} s {r['tok_acc_self']:.3f} slot0 o {r['tok0_acc_other']:.3f} "
                  f"s {r['tok0_acc_self']:.3f} time {r['time']:.3f} tgate {r['tgate']:.3f} ({r['tgate_acc']:.3f}) "
                  f"| {r['events_per_s']:,.0f} ev/s", flush=True)
            t0, nev = time.time(), 0
        if step > 0 and (step % a.eval_every == 0 or step == a.max_steps):
            evr = evaluate(model, va, a, dev)
            evr["step"] = step
            log.write(json.dumps({"eval": evr}) + "\n"); log.flush()
            print(f"EVAL {step}: loss {evr['loss']:.4f} tok {evr['tok']:.4f} [o {evr['tok_other']:.4f} "
                  f"s {evr['tok_self']:.4f}] slot0 o {evr['tok0_acc_other']:.3f} s {evr['tok0_acc_self']:.3f} "
                  f"time {evr['time']:.4f} tgate_acc {evr['tgate_acc']:.4f}", flush=True)
            sd = {k: v for k, v in model.state_dict().items() if k.startswith(TRAINED)}
            ck = {"model": sd, "config": cfg.to_dict(), "mind": mc.to_dict(), "arch": "canvas6", "stage": "text6",
                  "keys": ",".join(TRAINED), "step": step, "eval": evr, "args": vars(a)}
            torch.save(ck, out / "ckpt_last.pt")
            if evr["tok"] < best:
                best = evr["tok"]
                torch.save(ck, out / "ckpt_best.pt")
    print(f"done. best val tok {best:.4f}")


if __name__ == "__main__":
    main()
