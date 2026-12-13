"""
canvas6 stage A: English pretraining of the perception (Υ6Φ-unit CTC) and of the adapter into the Υ6Φ trunk
("ear only": the trunk sees adapter(cortex symbols) instead of token ids and predicts the next unit).
Data: data_v6_libri (canvas/prep_v6.py). The cortex encoders (enc_user, enc_self) stay frozen; the same
utterance trains both channels' perception (heard other through enc_user, heard self through enc_self).

    .venv/bin/python canvas/train_perc6.py --init runs/canvas5_r2/ckpt_best.pt --out_dir runs/canvas6_A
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


class Libri:
    def __init__(self, d: Path, split: str, tmax: int):
        self.codes = np.memmap(d / f"codes_{split}.bin", dtype=np.int16, mode="r").reshape(-1, 12)
        self.man = [json.loads(l) for l in open(d / f"manifest_{split}.jsonl")]
        self.tmax, self.f = tmax, 0.04

    def batch(self, idx, rng, dev, crop=True):
        rows, evs = [], []
        for i in idx:
            u = self.man[i]
            T = u["T"]
            s = int(rng.integers(0, T - self.tmax + 1)) if crop and T > self.tmax else 0
            L = min(T, self.tmax)
            rows.append(np.asarray(self.codes[u["off"] + s: u["off"] + s + L]).astype(np.int64))
            lo, hi = s * self.f, (s + L) * self.f
            e = np.array([[x[0], x[1] - lo, x[2] - lo] for x in u["events"] if x[1] >= lo and x[2] <= hi], np.float64).reshape(-1, 3)
            evs.append(e)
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
        return t(x), t(tl), t(tgt), t(ln), {"t0": t(ev["t0"]), "t1": t(ev["t1"]), "valid": t(valid)}, t(ids)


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
            ev = sorted((e for e in u["events"] if e[1] >= lo and e[2] <= hi), key=lambda e: e[1])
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
    p.add_argument("--resume", default="", help="continue from a checkpoint of this script (model + step; fresh optimizer moments)")
    a = p.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg, mc = CanvasConfig(**ck["config"]), MindConfig(**ck["mind"])
    model = Canvas6Model(cfg, mc, silence_frame=ck["silence_frame"], silence_keys=ck["model"]["silence_keys"].numpy())
    sd = dict(ck["model"])
    w = sd.get("adapter.0.weight")
    if w is not None and w.shape[1] != model.adapter[0].in_features:     # canvas5 adapter: insert ARPAbet columns (0)
        from canvas4_model import N_GR, N_PH
        from canvas6_model import N_AR
        k = N_PH + 1 + N_GR + 1
        sd["adapter.0.weight"] = torch.cat([w[:, :k], w.new_zeros(w.shape[0], N_AR), w[:, k:]], 1)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("init", a.init, "new:", sorted({k.split(".")[0] for k in missing}), "unexpected:", unexpected[:5])
    start = 0
    if a.resume:
        rk = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rk["model"])
        start = rk["step"] + 1
        print(f"resumed {a.resume} at step {rk['step']}")
    model = model.to(dev).train()
    train_p = [q for n, q in model.named_parameters() if n.startswith(("perc", "adapter", "new_ch"))]
    trunk_p = [q for n, q in model.named_parameters() if n.startswith("trunk.")]
    for n, q in model.named_parameters():
        q.requires_grad_(n.startswith(("perc", "adapter", "new_ch", "trunk.")))
    opt = torch.optim.AdamW([{"params": train_p, "m": 1.0}, {"params": trunk_p, "m": a.trunk_lr_mult}],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    tr, va = Libri(Path(a.data_dir), "train", a.tmax), Libri(Path(a.data_dir), "val", a.tmax)
    if a.greek:
        gtr, gva = Greek(Path(a.greek), "train", a.tmax), Greek(Path(a.greek), "val", a.tmax)
        print(f"Greek: train {len(gtr.man)} utts, val {len(gva.man)}; English replay {a.replay}")
    print(f"train {len(tr.man)} utts, val {len(va.man)}; params trained {sum(q.numel() for q in train_p)/1e6:.2f}M + trunk {sum(q.numel() for q in trunk_p)/1e6:.2f}M")
    (out / "config.json").write_text(json.dumps({"args": vars(a), "model": cfg.to_dict(), "mind": mc.to_dict()}, indent=1))
    rng = np.random.default_rng(a.seed + start)
    best, t0, log = 1e9, time.time(), open(out / "log.jsonl", "a")
    if start:
        best = min(json.loads(l)["eval"]["per0"] + json.loads(l)["eval"]["per1"] for l in open(out / "log.jsonl"))
    for step in range(start, a.max_steps + 1):
        if step % a.eval_every == 0 and (step != start or not a.resume):
            ev_ = evaluate_greek(model, gva, a, dev) if a.greek else evaluate(model, va, a, dev)
            print(f"EVAL {step}: " + " ".join(f"{k} {v:.4f}" for k, v in sorted(ev_.items())), flush=True)
            log.write(json.dumps({"step": step, "eval": ev_}) + "\n"); log.flush()
            sd = {"model": model.state_dict(), "config": cfg.to_dict(), "mind": mc.to_dict(), "arch": "canvas6",
                  "stage": "E2" if a.greek else "A", "step": step, "eval": ev_, "silence_frame": ck["silence_frame"]}
            torch.save(sd, out / "ckpt_last.pt")
            score = sum(ev_[k] for k in ("per_ph0", "per_ph1", "per_gr0", "per_gr1")) if a.greek else ev_["per0"] + ev_["per1"]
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
        if a.greek and rng.random() >= a.replay:
            x, tl, tg = gtr.batch(rng.integers(0, len(gtr.man), a.batch_size), rng, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = losses_greek(model, x, tl, tg)
        else:
            x, tl, tgt, ln, ev, ids = tr.batch(rng.integers(0, len(tr.man), a.batch_size), rng, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = losses(model, x, tl, tgt, ln, ev, ids, a.w_lm)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(train_p + trunk_p, 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} lr {lr:.2e} " + " ".join(f"{k} {float(v):.3f}" for k, v in o.items()) +
                  f" | {time.time() - t0:.0f}s", flush=True)
    print(f"done. best per0+per1 {best:.4f}")


if __name__ == "__main__":
    main()
