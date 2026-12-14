"""
canvas6 stage A: English pretraining of the perception (Υ6Φ-unit CTC) and of the adapter into the Υ6Φ trunk
("ear only": the trunk sees adapter(cortex symbols) instead of token ids and predicts the next unit).
Data: data_v6_libri (canvas/prep_v6.py). The cortex encoders (enc_user, enc_self) stay frozen; the same
utterance trains both channels' perception (heard other through enc_user, heard self through enc_self).

    .venv/bin/python canvas/train_perc6.py --init runs/canvas5_r2/ckpt_best.pt --out_dir runs/canvas6_A

Stage E0 (music pretraining of the ear, as KAIROS Υ7Α pretrains its cortex on the family archives): --music adds
crops of A/B decoded on demand (canvas/music7.py), Mimi-encoded on the fly. On music the phone and ARPAbet tiers
and the letter tier must stay blank; a new music tier (Mus, blank + ♩ ♪ ♫ ♬) emits a note at every --music_sym event
(default: on the beats of the estimated tempo), its class ♩ ♪ ♫ then ♬ repeated (or by time, music7.NOTE_EDGES).
On speech batches the music tier must stay blank.
--pred adds self-supervised prediction heads (as Υ7Α's 4/12/28 ms heads, here +1/+3/+7 frames = 40/120/280 ms):
from the perception state at t, predict the Mimi codebook-0 token of frame t+k. They train on every batch.
MIT license.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from canvas4_model import MindConfig  # noqa: E402
from canvas6_model import Canvas6Model  # noqa: E402
from canvas_model import CanvasConfig  # noqa: E402
import phonetics as P  # noqa: E402
import silence  # noqa: E402


class Libri:
    def __init__(self, d: Path, split: str, tmax: int):
        self.codes = np.memmap(d / f"codes_{split}.bin", dtype=np.int16, mode="r").reshape(-1, 12)
        self.man = [json.loads(l) for l in open(d / f"manifest_{split}.jsonl")]
        self.tmax, self.f = tmax, 0.04

    def batch(self, idx, rng, dev, crop=True):
        rows, evs, sil = [], [], []
        for i in idx:
            u = self.man[i]
            T = u["T"]
            s = int(rng.integers(0, T - self.tmax + 1)) if crop and T > self.tmax else 0
            L = min(T, self.tmax)
            rows.append(np.asarray(self.codes[u["off"] + s: u["off"] + s + L]).astype(np.int64))
            lo, hi = s * self.f, (s + L) * self.f
            e = np.array([[x[0], x[1] - lo, x[2] - lo] for x in u["events"] if x[1] >= lo and x[2] <= hi], np.float64).reshape(-1, 3)
            evs.append(e)
            sil.append(len(silence.cdots(e[:, 1:3].tolist(), 0.0, L * self.f)))     # English: ARPAbet ids, so dots go only to the gr tier
        B, T = len(rows), max(len(r) for r in rows)
        x = np.zeros((B, T, 24), np.int64)
        tl = np.zeros(B, np.int64)
        for b, r in enumerate(rows):
            x[b, : len(r), :12] = r; x[b, : len(r), 12:] = r
            x[b, len(r):, :12] = r[-1]; x[b, len(r):, 12:] = r[-1]
            tl[b] = len(r)
        N = 1 + max(len(e) for e in evs)
        tgt = np.zeros((B, N - 1), np.int64)
        ln = np.zeros(B, np.int64)
        ev = {k: np.zeros((B, N), np.float32) for k in ("t0", "t1")}
        valid = np.zeros((B, N), bool)
        ids = np.zeros((B, N), np.int64)
        for b, e in enumerate(evs):
            n = len(e)
            tgt[b, :n] = e[:, 0]; ln[b] = n
            ev["t0"][b, 1: n + 1], ev["t1"][b, 1: n + 1] = e[:, 1], e[:, 2]
            valid[b, : n + 1] = True
            ids[b, 1: n + 1] = e[:, 0]
        t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        dg = np.full((B, max(1, max(sil))), P.ANO - P.GR0 + 1, np.int64)       # gr tier: blank on English speech, '·' in silence
        return t(x), t(tl), t(tgt), t(ln), {"t0": t(ev["t0"]), "t1": t(ev["t1"]), "valid": t(valid), "sil": t(dg), "sil_len": t(np.array(sil))}, t(ids)


N_NOTE = 4                                              # ♩ ♪ ♫ ♬ (music tier; index 0 = CTC blank)
N_CODE = 2048


class Mus:
    """the music tier of the ear (Canvas6Model.perc_mu: blank + ♩ ♪ ♫ ♬, ids P.MU0.. in the vocabulary)"""

    @staticmethod
    def logits(model, c):
        return model._mu[c]

    @staticmethod
    def blank_loss(model, tl):
        """speech: the music tier stays blank (per frame)"""
        tot = 0
        for c in (0, 1):
            lp = Mus.logits(model, c).float().log_softmax(-1)[..., 0]
            m = torch.arange(lp.shape[1], device=lp.device)[None] < tl[:, None]
            tot = tot - (lp * m).sum() / m.sum().clamp_min(1)
        return tot


class Pred(torch.nn.Module):
    """per channel: perception hidden (t) -> Mimi c0 logits of frame t+k for each k"""

    def __init__(self, pd, ks):
        super().__init__()
        self.ks = ks
        self.h = torch.nn.ModuleList(torch.nn.Linear(pd, N_CODE * len(ks)) for _ in range(2))

    def loss(self, model, x, tl):
        out, tot = {}, 0
        for c in (0, 1):
            hid = model._perc[c][2]
            B, T, _ = hid.shape
            lg = self.h[c](hid).view(B, T, len(self.ks), N_CODE)
            for j, k in enumerate(self.ks):
                if T <= k:
                    continue
                tgt = x[:, k:, c * 12]
                m = (torch.arange(T - k, device=x.device)[None] + k) < tl[:, None]
                ce = F.cross_entropy(lg[:, : T - k, j].float().flatten(0, 1), tgt.flatten(), reduction="none").view(B, -1)
                l = (ce * m).sum() / m.sum().clamp_min(1)
                acc = ((lg[:, : T - k, j].argmax(-1) == tgt).float() * m).sum() / m.sum().clamp_min(1)
                out[f"pred{c}_{k}"], out[f"pacc{c}_{k}"] = l.detach(), acc.detach()
                tot = tot + l / len(self.ks)
        return tot, out


class MusicBatches:
    """decoded crops (background workers) -> Mimi polyphase codes + "·" CTC targets"""

    def __init__(self, a, dev, split="train", n_fixed=0):
        import music7
        import prepare_data
        from prep_v3 import polyphase_codes
        self.pc, self.dev, self.tmax = polyphase_codes, dev, a.tmax
        self.mimi = prepare_data.MimiCodec(dev)
        self.dur = (a.tmax // 2 + 1) * 0.08
        self.edges = tuple(float(v) for v in a.music_note_edges.split(","))
        self.by = a.music_note_by
        self.nc = music7.note_class
        mix = music7.mix_arg(a.music)
        if n_fixed:                                       # val: fixed crops, decoded once
            m = music7.Music(split, self.dur, mix=mix, sym=a.music_sym, period=a.music_period)
            rng = np.random.default_rng(1234)
            crops = [m.crop(rng) for _ in range(n_fixed)]
            self.fixed = [self.encode(crops[i: i + a.batch_size]) for i in range(0, n_fixed, a.batch_size)]
            self.stats = m.stats
        else:
            ds = music7.MusicStream(split, self.dur, a.batch_size, a.music_sym, a.seed, mix, a.music_period)
            self.it = iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=a.music_workers,
                                                       prefetch_factor=2, persistent_workers=True))

    def encode(self, crops):
        y = np.stack([c[0] for c in crops])
        codes = self.pc(self.mimi, y, 2)[: self.tmax]                       # (T, B*12)
        T, B = codes.shape[0], len(crops)
        codes = codes.reshape(T, B, 12).transpose(1, 0, 2).astype(np.int64)
        x = np.concatenate([codes, codes], -1)
        tl = np.full(B, T, np.int64)
        n = max(1, max(int((c[1] < T * 0.04).sum()) for c in crops))
        tg, ln = np.zeros((B, n), np.int64), np.zeros(B, np.int64)
        fr = np.zeros((B, T), np.int64)                   # per frame: the note on its beat frame, 0 (blank) elsewhere
        for b, c in enumerate(crops):
            ts = np.asarray(c[1], np.float64); ts = ts[ts < T * 0.04]
            cl = np.asarray(self.nc(ts, self.edges, self.by)) + 1
            tg[b, : len(ts)] = cl; ln[b] = len(ts)
            fr[b, np.minimum((ts / 0.04).astype(np.int64), T - 1)] = cl
        t = lambda z: torch.from_numpy(z).to(self.dev)  # noqa: E731
        return t(x), t(tl), t(tg), t(ln), t(fr)

    def next(self):
        return self.encode(next(self.it))


NOTE_LOSS = {"kind": "frame", "w_pos": 5.0}       # set from --music_note_loss / --music_note_wpos


def losses_music(model, mus, x, tl, tg, ln, fr=None):
    """music: phone, letter and ARPAbet tiers blank (empty targets); music tier = ♩ ♪ ♫ ♬ events.
    Notes: "frame" (default) = cross-entropy per frame against the beat frames (the beat times are known, so the
    ear must find where the beat falls; CTC only asks how many notes there are, and the ear learned to emit
    ♩ ♪ ♫ at once and smear ♬ evenly), or "ctc"."""
    model.perceive(x)
    out, tot = {}, 0
    B = x.shape[0]
    z = torch.zeros(B, 1, dtype=torch.long, device=x.device)
    zl = torch.zeros(B, dtype=torch.long, device=x.device)
    for c in (0, 1):
        lph, lgr, _ = model._perc[c]
        if fr is not None and NOTE_LOSS["kind"] == "frame":
            lg = mus.logits(model, c).float()
            m = torch.arange(lg.shape[1], device=x.device)[None] < tl[:, None]
            w = torch.where(fr > 0, NOTE_LOSS["w_pos"], 1.0) * m
            ce = F.cross_entropy(lg.transpose(1, 2), fr, reduction="none")
            l = (ce * w).sum() / w.sum().clamp_min(1)
            out[f"mnote{c}"] = l.detach()
            tot = tot + l
        tiers = (("ph", lph, z, zl), ("gr", lgr, z, zl), ("ar", model._ar[c], z, zl))
        if fr is None or NOTE_LOSS["kind"] != "frame":
            tiers += (("note", mus.logits(model, c), tg, ln),)
        for nm, lg, t, l_ in tiers:
            l = F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1), t, tl, l_, blank=0, reduction="none",
                           zero_infinity=True)
            # empty targets (blank tiers): per frame; "·" tier: per target symbol (as reduction="mean")
            l = (l / (tl.float() if nm != "note" else l_.clamp_min(1).float())).mean()
            out[f"m{nm}{c}"] = l.detach()
            tot = tot + l
    out["loss"] = tot
    return out


@torch.no_grad()
def evaluate_music(model, mus, mv, pred, dev):
    model.eval()
    agg, nb = {}, len(mv.fixed)
    cnt = {k: 0.0 for k in ("note_ed", "note_ref", "note_hyp", "fa_ph", "fa_gr", "fa_ar", "sec")}
    for x, tl, tg, ln, fr in mv.fixed:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = losses_music(model, mus, x, tl, tg, ln, fr)
            if pred is not None:
                o.update(pred.loss(model, x, tl)[1])
        for k, v in o.items():
            agg["mus_" + k] = agg.get("mus_" + k, 0) + float(v) / nb
        for c in (0, 1):
            lph, lgr, _ = model._perc[c]
            for b in range(len(tl)):
                T = int(tl[b])
                h, r = greedy(mus.logits(model, c)[b].float(), T), tg[b, : ln[b]].tolist()
                cnt["note_ed"] += edit_distance(h, r); cnt["note_ref"] += len(r); cnt["note_hyp"] += len(h)
                cnt["fa_ph"] += len(greedy(lph[b].float(), T)); cnt["fa_gr"] += len(greedy(lgr[b].float(), T))
                cnt["fa_ar"] += len(greedy(model._ar[c][b].float(), T))
                cnt["sec"] += T * 0.04
    model.train()
    agg["mus_note_cer"] = cnt["note_ed"] / max(1, cnt["note_ref"])
    agg["mus_note_ratio"] = cnt["note_hyp"] / max(1, cnt["note_ref"])
    agg["mus_fa_ph_per_s"] = cnt["fa_ph"] / cnt["sec"]
    agg["mus_fa_gr_per_s"] = cnt["fa_gr"] / cnt["sec"]
    agg["mus_fa_ar_per_s"] = cnt["fa_ar"] / cnt["sec"]
    return agg


class Greek(Libri):
    """data_v6_greek_enc: events in our vocabulary -> CTC targets per tier (phones; letters+digits+punct)"""

    def batch(self, idx, rng, dev, crop=True):
        rows, tg = [], []
        for i in idx:
            u = self.man[i]
            T = u["T"]
            s = int(rng.integers(0, T - self.tmax + 1)) if crop and T > self.tmax else 0
            L = min(T, self.tmax)
            rows.append(np.asarray(self.codes[u["off"] + s: u["off"] + s + L]).astype(np.int64))
            lo, hi = s * self.f, (s + L) * self.f
            ev = [e for e in u["events"] if e[1] >= lo and e[2] <= hi]
            ev = sorted(ev + [list(d) for d in silence.cdots([(e[1], e[2]) for e in ev], lo, hi)], key=lambda e: e[1])
            ph = [e[0] - P.PH0 + 1 for e in ev if P.PH0 <= e[0] < P.PH1]
            gr = [e[0] - P.GR0 + 1 for e in ev if P.GR0 <= e[0] < P.PU1]
            tg.append((ph, gr))
        B, T = len(rows), max(len(r) for r in rows)
        x = np.zeros((B, T, 24), np.int64)
        tl = np.zeros(B, np.int64)
        for b, r in enumerate(rows):
            x[b, : len(r), :12] = r; x[b, : len(r), 12:] = r
            x[b, len(r):, :12] = r[-1]; x[b, len(r):, 12:] = r[-1]
            tl[b] = len(r)
        out = []
        for k in (0, 1):
            n = max(1, max(len(t[k]) for t in tg))
            a, ln = np.zeros((B, n), np.int64), np.zeros(B, np.int64)
            for b, t in enumerate(tg):
                a[b, : len(t[k])] = t[k]; ln[b] = len(t[k])
            out += [torch.from_numpy(a).to(dev), torch.from_numpy(ln).to(dev)]
        t_ = lambda z: torch.from_numpy(z).to(dev)  # noqa: E731
        return t_(x), t_(tl), out


def losses_greek(model, x, tl, tg):
    model.perceive(x)
    out, tot = {}, 0
    for c in (0, 1):
        lph, lgr, _ = model._perc[c]
        for nm, lg, (t, ln) in (("ph", lph, (tg[0], tg[1])), ("gr", lgr, (tg[2], tg[3]))):
            ok = ln > 0
            l = F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1)[:, ok], t[ok], tl[ok], ln[ok], blank=0,
                           reduction="mean", zero_infinity=True)
            out[f"{nm}{c}"] = l.detach()
            tot = tot + l
    out["loss"] = tot
    return out


@torch.no_grad()
def evaluate_greek(model, va, a, dev, n=300):
    model.eval()
    rng = np.random.default_rng(0)
    idx = np.arange(min(n, len(va.man)))
    agg, per = {}, {}
    nb = math.ceil(len(idx) / a.batch_size)
    for k in range(0, len(idx), a.batch_size):
        x, tl, tg = va.batch(idx[k: k + a.batch_size], rng, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = losses_greek(model, x, tl, tg)
        for key, v in o.items():
            agg[key] = agg.get(key, 0) + float(v) / nb
        for c in (0, 1):
            lph, lgr, _ = model._perc[c]
            for nm, lg, t, ln in (("ph", lph, tg[0], tg[1]), ("gr", lgr, tg[2], tg[3])):
                e = per.setdefault(f"per_{nm}{c}", [0, 0])
                for b in range(len(tl)):
                    ref = t[b, : ln[b]].tolist()
                    e[0] += edit_distance(greedy(lg[b].float(), int(tl[b])), ref); e[1] += len(ref)
    model.train()
    agg.update({k: v[0] / max(1, v[1]) for k, v in per.items()})
    return agg


def add_note_args(p):
    p.add_argument("--music_note_loss", default="frame", choices=("frame", "ctc"), help="notes: per-frame CE on the beat frames, or CTC")
    p.add_argument("--music_note_wpos", type=float, default=5.0, help="frame: weight of the beat frames against blank frames")


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def greedy(lp, T):
    am = lp[:T].argmax(-1).tolist()
    return [a for i, a in enumerate(am) if a and (i == 0 or am[i - 1] != a)]


def losses(model, x, tl, tgt, ln, ev, ids, w_lm):
    model.perceive(x)
    out = {}
    tot = 0
    for c in (0, 1):
        lp = model._ar[c].float().log_softmax(-1)
        ctc = F.ctc_loss(lp.transpose(0, 1), tgt, tl, ln, blank=0, reduction="mean", zero_infinity=True)
        lg = model.listen_ear(x, ev, c).float()
        m = ev["valid"][:, 1:]
        ce = F.cross_entropy(lg[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="none").view_as(m.float())
        lm = (ce * m).sum() / m.sum().clamp_min(1)
        acc = ((lg[:, :-1].argmax(-1) == ids[:, 1:]).float() * m).sum() / m.sum().clamp_min(1)
        out[f"ctc{c}"], out[f"lm{c}"], out[f"acc{c}"] = ctc.detach(), lm.detach(), acc.detach()
        tot = tot + ctc + w_lm * lm
        if silence.CFG["period"] > 0:                    # gr tier: only the silence dots (per-frame normalised, as music)
            lgr = model._perc[c][1].float().log_softmax(-1)
            sl = F.ctc_loss(lgr.transpose(0, 1), ev["sil"], tl, ev["sil_len"], blank=0, reduction="none", zero_infinity=True)
            sl = (sl / tl.clamp_min(1)).mean()
            out[f"sil{c}"] = sl.detach()
            tot = tot + sl
    out["loss"] = tot
    return out


@torch.no_grad()
def evaluate(model, va, a, dev, n=200):
    model.eval()
    rng = np.random.default_rng(0)
    idx = np.arange(min(n, len(va.man)))
    agg, per = {}, [[0, 0], [0, 0]]
    for k in range(0, len(idx), a.batch_size):
        x, tl, tgt, ln, ev, ids = va.batch(idx[k: k + a.batch_size], rng, dev, crop=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = losses(model, x, tl, tgt, ln, ev, ids, a.w_lm)
        for key, v in o.items():
            agg[key] = agg.get(key, 0) + float(v) / math.ceil(len(idx) / a.batch_size)
        for c in (0, 1):
            lp = model._ar[c].float()
            for b in range(len(tl)):
                hyp, ref = greedy(lp[b], int(tl[b])), tgt[b, : ln[b]].tolist()
                per[c][0] += edit_distance(hyp, ref); per[c][1] += len(ref)
    model.train()
    agg["per0"], agg["per1"] = per[0][0] / max(1, per[0][1]), per[1][0] / max(1, per[1][1])
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(ROOT / "data_v6_libri"))
    p.add_argument("--init", default=str(ROOT / "runs/canvas5_r2/ckpt_best.pt"))
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas6_A"))
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--tmax", type=int, default=375, help="frames per crop (15 s)")
    p.add_argument("--max_steps", type=int, default=8000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=5e-5)
    p.add_argument("--trunk_lr_mult", type=float, default=0.05)
    p.add_argument("--w_lm", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--greek", default="", help="E2: data_v6_greek_enc dir -> Greek phone/letter CTC (English replay below)")
    p.add_argument("--replay", type=float, default=0.25, help="E2: fraction of steps on the English stage-A task")
    p.add_argument("--music", default="", help="E0: music sources and weights, e.g. A:0.85,B:0.15 (KAIROS Υ7Α archives)")
    p.add_argument("--music_frac", type=float, default=0.7, help="fraction of steps on music when --music")
    p.add_argument("--music_sym", default="beat", choices=("beat", "period", "onset", "segment"), help="where note events sit")
    p.add_argument("--music_period", type=float, default=0.5, help="s between note events (--music_sym period)")
    p.add_argument("--music_note_by", default="count", choices=("count", "time"), help="♩ ♪ ♫ then ♬ repeated (count) or by --music_note_edges (time)")
    p.add_argument("--music_note_edges", default="1,3,8", help="time mode: s of music heard so far: ♩ | ♪ | ♫ | ♬")
    p.add_argument("--music_workers", type=int, default=4)
    p.add_argument("--music_val", type=int, default=96, help="fixed val music crops")
    p.add_argument("--pred", default="1,3,7", help="future frames predicted from perception (\"\" = off)")
    p.add_argument("--w_pred", type=float, default=0.3)
    p.add_argument("--cortex", default=str(ROOT / "runs/canvas3_r2/ckpt_best.pt"),
                   help="take the auditory cortex (all non-mind tensors, encoders included) from this checkpoint, so the ear "
                        "learns on the cortex that stage B keeps frozen (canvas5-based inits carry a slightly fine-tuned cortex); \"\" = keep")
    p.add_argument("--resume", default="", help="continue from a checkpoint of this script (model + step; fresh optimizer moments)")
    silence.add_args(p)
    add_note_args(p)
    a = p.parse_args()
    silence.configure(a)
    NOTE_LOSS.update(kind=a.music_note_loss, w_pos=a.music_note_wpos)
    dev = "cuda"
    torch.manual_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg, mc = CanvasConfig(**ck["config"]), MindConfig(**ck["mind"])
    model = Canvas6Model(cfg, mc, silence_frame=ck["silence_frame"], silence_keys=ck["model"]["silence_keys"].numpy())
    from vocab_upgrade import upgrade
    sd = upgrade(dict(ck["model"]), model)        # canvas5 / canvas6-A -> vocabulary 179, adapter + ARPAbet + music
    if a.cortex:
        cx = torch.load(a.cortex, map_location="cpu", weights_only=False)
        mind = ("perc", "m_", "r_", "to_cortex", "t_", "trunk.", "new_", "adapter.")
        n = 0
        for k, v in cx["model"].items():
            if not k.startswith(mind) and k in sd and sd[k].shape == v.shape:
                sd[k] = v; n += 1
        print(f"cortex from {a.cortex}: {n} tensors")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("init", a.init, "new:", sorted({k.split(".")[0] for k in missing}), "unexpected:", unexpected[:5])
    start = 0
    if a.resume:
        rk = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(upgrade(dict(rk["model"]), model))
        start = rk["step"] + 1
        print(f"resumed {a.resume} at step {rk['step']}")
    model = model.to(dev).train()
    pred = None
    if a.pred:
        pred = Pred(mc.perc_d, [int(k) for k in a.pred.split(",")])
        src = rk if a.resume else ck
        if "pred" in src and src["pred"] is not None:
            pred.load_state_dict(src["pred"]); print("pred heads loaded")
        pred = pred.to(dev).train()
    train_p = [q for n, q in model.named_parameters() if n.startswith(("perc", "adapter", "new_ch"))]
    train_p += list(pred.parameters()) if pred is not None else []
    mus = Mus() if a.music else None
    trunk_p = [q for n, q in model.named_parameters() if n.startswith("trunk.")]
    for n, q in model.named_parameters():
        q.requires_grad_(n.startswith(("perc", "adapter", "new_ch", "trunk.")))
    opt = torch.optim.AdamW([{"params": train_p, "m": 1.0}, {"params": trunk_p, "m": a.trunk_lr_mult}],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    tr, va = Libri(Path(a.data_dir), "train", a.tmax), Libri(Path(a.data_dir), "val", a.tmax)
    if a.greek:
        gtr, gva = Greek(Path(a.greek), "train", a.tmax), Greek(Path(a.greek), "val", a.tmax)
        print(f"Greek: train {len(gtr.man)} utts, val {len(gva.man)}; English replay {a.replay}")
    mtr = mva = None
    if a.music:
        mva = MusicBatches(a, dev, "val", n_fixed=a.music_val)
        mtr = MusicBatches(a, dev, "train")
        print(f"music: {json.dumps(mva.stats)} (val crops {a.music_val}); frac {a.music_frac}, symbols {a.music_sym}")
    stage = "E2" if a.greek else "E0" if a.music else "A"
    print(f"train {len(tr.man)} utts, val {len(va.man)}; params trained {sum(q.numel() for q in train_p)/1e6:.2f}M + trunk {sum(q.numel() for q in trunk_p)/1e6:.2f}M")
    (out / "config.json").write_text(json.dumps({"args": vars(a), "model": cfg.to_dict(), "mind": mc.to_dict()}, indent=1))
    rng = np.random.default_rng(a.seed + start)
    best, t0, log = 1e9, time.time(), open(out / "log.jsonl", "a")
    if start:
        best = 1e9   # recomputed at the next eval (score depends on the stage flags)
    for step in range(start, a.max_steps + 1):
        if step % a.eval_every == 0 and (step != start or not a.resume):
            ev_ = evaluate_greek(model, gva, a, dev) if a.greek else evaluate(model, va, a, dev)
            if mva is not None:
                ev_.update(evaluate_music(model, mus, mva, pred, dev))
            print(f"EVAL {step}: " + " ".join(f"{k} {v:.4f}" for k, v in sorted(ev_.items())), flush=True)
            log.write(json.dumps({"step": step, "eval": ev_}) + "\n"); log.flush()
            sd = {"model": model.state_dict(), "config": cfg.to_dict(), "mind": mc.to_dict(), "arch": "canvas6",
                  "stage": stage, "step": step, "eval": ev_, "silence_frame": ck["silence_frame"],
                  "pred": pred.state_dict() if pred is not None else None, "pred_ks": pred.ks if pred is not None else None,
                  "mus_notes": "♩♪♫♬",
                  "mus_note_edges": a.music_note_edges if mus is not None else None}
            torch.save(sd, out / "ckpt_last.pt")
            score = sum(ev_[k] for k in ("per_ph0", "per_ph1", "per_gr0", "per_gr1")) if a.greek else ev_["per0"] + ev_["per1"]
            if mva is not None:
                score += ev_["mus_note_cer"]
            if score < best:
                best = score
                torch.save(sd, out / "ckpt_best.pt")
            if step == a.max_steps:
                break
        if step < a.warmup:
            lr = a.lr * (step + 1) / a.warmup
        else:
            tt = (step - a.warmup) / max(1, a.max_steps - a.warmup)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * tt))
        for g in opt.param_groups:
            g["lr"] = lr * g["m"]
        r = rng.random()
        is_music = False
        if mtr is not None and r < a.music_frac:
            x, tl, tg, ln, fr = mtr.next()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = losses_music(model, mus, x, tl, tg, ln, fr)
            is_music = True
        elif a.greek and (rng.random() >= a.replay):
            x, tl, tg = gtr.batch(rng.integers(0, len(gtr.man), a.batch_size), rng, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = losses_greek(model, x, tl, tg)
        else:
            x, tl, tgt, ln, ev, ids = tr.batch(rng.integers(0, len(tr.man), a.batch_size), rng, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = losses(model, x, tl, tgt, ln, ev, ids, a.w_lm)
        if mus is not None and not is_music:                      # speech: the music tier stays blank
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lb = mus.blank_loss(model, tl)
            o["loss"] = o["loss"] + lb
            o["mus_blank"] = lb.detach()
        if pred is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_, po = pred.loss(model, x, tl)
            o["loss"] = o["loss"] + a.w_pred * lp_
            o.update({k: v for k, v in po.items() if k.endswith("_1") or k.endswith("_7")})
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(train_p + trunk_p, 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} lr {lr:.2e} " + " ".join(f"{k} {float(v):.3f}" for k, v in o.items()) +
                  f" | {time.time() - t0:.0f}s", flush=True)
    print(f"done. best score {best:.4f}")


if __name__ == "__main__":
    main()
