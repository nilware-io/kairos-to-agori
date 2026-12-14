"""
Train canvas4 (phonetic mind + canvas3 auditory cortex). Design: canvas/DESIGN_canvas4.md.

    .venv/bin/python canvas/train_canvas4.py --data_dir data_v3_r2 --align_dir data_v4_align \
        --init runs/canvas3_r2/ckpt_best.pt --out_dir runs/canvas4_r2

The cortex starts from the canvas3 checkpoint; everything of the mind is new (to_cortex zero-init, so the
cortex is exactly canvas3 at step 0). --mind_lr_mult scales the mind's learning rate.
MIT license.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import phonetics as P
import silence  # noqa: E402
from canvas4_model import Canvas4Model, MindConfig, mind_param_report  # noqa: E402
from canvas_model import FRAME_S, CanvasConfig  # noqa: E402
from train import open_split  # noqa: E402  (poc1 helper, unchanged)
from train_canvas import lr_at, summarize  # noqa: E402


class EventWindows:
    """Windows of a data_v3 split with the aligned events of their episodes (window time, seconds)."""

    def __init__(self, data_dir: Path, split: str, align_dir: Path, mc: MindConfig, rate: int):
        self.arr = open_split(data_dir, split)
        self.man = [json.loads(l) for l in open(data_dir / f"manifest_{split}.jsonl")]
        assert len(self.man) == len(self.arr)
        self.align_dir, self.mc = align_dir, mc
        self.f = FRAME_S / rate
        self.W = self.arr.shape[1]
        self.cache: dict[str, np.ndarray] = {}
        self.missing = set()

    def episode(self, eid: str) -> np.ndarray:
        if eid not in self.cache:
            p = self.align_dir / f"{eid}.json"
            if not p.exists():
                self.missing.add(eid)
                self.cache[eid] = np.zeros((0, 4), np.float64)
            else:
                ev = json.loads(p.read_text())["events"]
                a = np.array([[e[0], e[1], e[2], e[3]] for e in ev], np.float64).reshape(-1, 4)
                if self.mc.tiers == "phones":
                    a = a[(a[:, 1] >= P.PH0) & (a[:, 1] < P.PH1)]
                self.cache[eid] = a
        return self.cache[eid]

    def events(self, w: int) -> np.ndarray:
        out = []
        for s in self.man[w]["segments"]:
            a = self.episode(s["id"])
            lo, hi = s["start"] * self.f, (s["start"] + s["frames"]) * self.f
            a = a[(a[:, 2] >= lo) & (a[:, 3] <= hi)].copy()
            a[:, 2:] += (s["offset"] - s["start"]) * self.f
            out.append(a)
        a = np.concatenate(out) if out else np.zeros((0, 4))
        # silence: άνω τελεία per channel (heard, thoughts, expected / intended state, ear CTC: silence.py)
        sil = [np.array([[c, *d] for d in silence.cdots(a[a[:, 0] == c][:, 2:4].tolist(), 0.0, self.W * self.f)],
                        np.float64).reshape(-1, 4) for c in (0, 1)]
        a = np.concatenate([a, *sil])
        return a[np.argsort(a[:, 2], kind="stable")]

    def batch(self, ws, dev):
        mc = self.mc
        x = torch.from_numpy(np.asarray(self.arr[np.sort(ws)]).astype(np.int32))
        evs = [self.events(w) for w in np.sort(ws)]
        B = len(evs)
        # mind stream: <bos>, heard other / self at t1 + lat, emitted thoughts at t0 - lead; sorted by availability
        streams = []
        for a in evs:
            ch, tok, t0, t1 = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3]
            th = ch == 1
            s_ch = np.concatenate([[0], ch, np.full(th.sum(), 2)])
            s_tok = np.concatenate([[P.ID["<bos>"]], tok, tok[th]])
            s_t0 = np.concatenate([[0.0], t0, t0[th]])
            s_t1 = np.concatenate([[0.0], t1, t1[th]])
            s_av = np.concatenate([[-1.0], t1 + mc.lat, t0[th] - mc.lead])
            o = np.argsort(s_av, kind="stable")[: mc.max_events]
            streams.append((s_tok[o], s_ch[o], s_t0[o], s_t1[o], s_av[o]))
        N = max(len(s[0]) for s in streams)
        ev = {k: np.zeros((B, N), dt) for k, dt in (("tok", np.int64), ("ch", np.int64), ("t0", np.float32),
                                                     ("t1", np.float32), ("av", np.float32), ("valid", bool))}
        for b, (tok, ch, t0, t1, av) in enumerate(streams):
            n = len(tok)
            ev["tok"][b, :n], ev["ch"][b, :n], ev["t0"][b, :n], ev["t1"][b, :n], ev["av"][b, :n] = tok, ch, t0, t1, av
            ev["av"][b, n:] = 1e9
            ev["valid"][b, :n] = True
        # thought canvases: per channel, sorted by realisation (other: heard at t1 + lat; self: emitted at t0 - lead)
        chans = []
        for a in evs:
            per = []
            for c in (0, 1):
                e = a[a[:, 0] == c]
                real = e[:, 3] + mc.lat if c == 0 else e[:, 2] - mc.lead
                o = np.lexsort((e[:, 2], real))
                per.append((e[o, 1].astype(int), e[o, 2], e[o, 3], real[o]))
            chans.append(per)
        Mx = max(1, max(len(p[0]) for per in chans for p in per))
        cv = {"tok": np.zeros((B, 2, Mx), np.int64), "t0": np.zeros((B, 2, Mx), np.float32),
              "t1": np.zeros((B, 2, Mx), np.float32), "real": np.full((B, 2, Mx), 1e9, np.float32),
              "n": np.zeros((B, 2), np.int64)}
        for b, per in enumerate(chans):
            for c, (tok, t0, t1, real) in enumerate(per):
                n = len(tok)
                cv["tok"][b, c, :n], cv["t0"][b, c, :n], cv["t1"][b, c, :n], cv["real"][b, c, :n] = tok, t0, t1, real
                cv["n"][b, c] = n
        # perception CTC targets (events fully inside the window), per channel, by onset
        T_end = self.W * self.f
        lab = {"ph": [], "gr": []}
        for a in evs:
            for key in lab:
                row = []
                for c in (0, 1):
                    e = a[(a[:, 0] == c) & (a[:, 3] <= T_end)]
                    e = e[np.argsort(e[:, 2], kind="stable")]
                    t = e[:, 1].astype(int)
                    if key == "ph":
                        row.append(t[(t >= P.PH0) & (t < P.PH1)] - P.PH0 + 1)
                    else:
                        row.append(t[(t >= P.GR0) & (t < P.PU1)] - P.GR0 + 1)
                lab[key].append(row)
        ctc = {}
        for key, rows in lab.items():
            Lm = max(1, max(len(r) for row in rows for r in row))
            arr = np.zeros((B, 2, Lm), np.int64); ln = np.zeros((B, 2), np.int64)
            for b, row in enumerate(rows):
                for c, r in enumerate(row):
                    arr[b, c, :len(r)] = r; ln[b, c] = len(r)
            ctc[key], ctc[key + "_len"] = arr, ln
        t = lambda d: {k: torch.from_numpy(v).to(dev, non_blocking=True) for k, v in d.items()}  # noqa: E731
        return x.to(dev), t(ev), t(cv), t(ctc)


class SelfVoice(EventWindows):
    """windows of the boy's own voice (data_v6_greek_dec utterances packed into the model channel by
    train_dec6.Packed, random pauses; the user channel silent): more of "self speaks" than the dialogues hold.
    Events: ch 1 = the aligned utterances (+ άνω τελεία in the pauses), ch 0 = silence throughout (άνω τελεία)."""

    def __init__(self, d: Path, split: str, mc: MindConfig, rate: int, W: int, sil, n: int, seed=0):
        from train_dec6 import Packed
        pk = Packed(d, split, W, np.asarray(sil))
        rng = np.random.default_rng(seed + (0 if split == "train" else 1))
        xs, evs = zip(*(pk.window(rng) for _ in range(n)))
        self.arr = np.stack(xs).astype(np.uint16)
        self.ev = [np.array([[1, e[0], e[1], e[2]] for e in ev], np.float64).reshape(-1, 4) for ev in evs]
        self.mc, self.f, self.W, self.man, self.missing, self.cache = mc, FRAME_S / rate, W, [None] * n, set(), {}

    def events(self, w: int) -> np.ndarray:
        a = self.ev[w]
        d = np.array([[0, *x] for x in silence.cdots([], 0.0, self.W * self.f)], np.float64).reshape(-1, 4)
        a = np.concatenate([a, d])
        return a[np.argsort(a[:, 2], kind="stable")]


class Prefetch:
    """batches of `data`; with probability `frac` a batch of `extra` instead (pre2: the boy's own voice)"""

    def __init__(self, data: EventWindows, B: int, dev, seed=0, n=4, extra=None, frac=0.0):
        self.data, self.B, self.dev, self.extra, self.frac = data, B, dev, extra, frac
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=n)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            d = self.extra if self.extra is not None and self.rng.random() < self.frac else self.data
            ws = self.rng.integers(0, len(d.arr), self.B)
            self.q.put(d.batch(ws, "cpu"))

    def next(self):
        x, ev, cv, ctc = self.q.get()
        mv = lambda d: {k: v.to(self.dev, non_blocking=True) for k, v in d.items()}  # noqa: E731
        return x.to(self.dev), mv(ev), mv(cv), mv(ctc)


@torch.no_grad()
def evaluate(model, data: EventWindows, a, dev):
    model.eval()
    acc, n = {}, 0
    torch.manual_seed(1234)
    N = min(len(data.arr), a.batch_size * a.eval_batches)
    for s in range(0, N, a.batch_size):
        ws = np.arange(s, min(s + a.batch_size, N))
        x, ev, cv, ctc = data.batch(ws, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = summarize({k: v for k, v in model(x, ev, cv, ctc, depth_frac=1.0).items()
                           if not torch.is_tensor(v) or v.numel() <= 4096})      # canvas6 also returns per-frame tensors
        for k, v in o.items():
            acc[k] = np.add(acc.get(k, 0), v)
        n += 1
    model.train()
    return {k: (np.asarray(v) / n).tolist() for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(ROOT / "data_v3_r2"))
    p.add_argument("--align_dir", default=str(ROOT / "data_v4_align"))
    silence.add_args(p)
    p.add_argument("--self_voice", default="", help="pre2: data_v6_greek_dec dir -> windows of the boy's own voice mixed into stage B")
    p.add_argument("--self_voice_frac", type=float, default=0.3)
    p.add_argument("--self_voice_n", type=int, default=600, help="windows packed once at start")
    p.add_argument("--music", default="", help="pre2: music replay for the ear, e.g. A:0.85,B:0.15 (train_perc6 E0 losses)")
    p.add_argument("--music_frac", type=float, default=0.25, help="steps that add a music batch")
    p.add_argument("--music_sym", default="beat"); p.add_argument("--music_period", type=float, default=0.5)
    p.add_argument("--music_note_by", default="count"); p.add_argument("--music_note_edges", default="1,3,8")
    p.add_argument("--music_workers", type=int, default=2); p.add_argument("--tmax", type=int, default=375)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--music_note_loss", default="frame", choices=("frame", "ctc"))
    p.add_argument("--music_note_wpos", type=float, default=5.0)
    p.add_argument("--init", default=str(ROOT / "runs/canvas3_r2/ckpt_best.pt"))
    p.add_argument("--out_dir", default=str(ROOT / "runs/canvas4_r2"))
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--max_steps", type=int, default=1500)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-5, help="cortex (pretrained)")
    p.add_argument("--min_lr", type=float, default=5e-6)
    p.add_argument("--mind_lr_mult", type=float, default=10.0, help="mind lr = lr x this (new weights)")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--depth_frac", type=float, default=1.0)
    p.add_argument("--den_frac", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_batches", type=int, default=6)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--bench", type=int, default=0)
    p.add_argument("--arch", default="canvas4", choices=["canvas4", "canvas5", "canvas6"], help="canvas5: mind trunk = kairos Υ6Φ")
    p.add_argument("--trunk", default="", help="canvas5: Υ6Φ checkpoint (default p2_akroatis_real_b0_s0)")
    p.add_argument("--trunk_lr_mult", type=float, default=2.0, help="canvas5: pretrained trunk lr = lr x this")
    p.add_argument("--freeze_trunk", type=int, default=0, help="canvas5: keep the trunk frozen for the first N steps")
    p.add_argument("--mind_init", default="", help="canvas6: stage-A checkpoint (perception, adapter, trunk, new_*)")
    p.add_argument("--mind_init_keys", default="perc,adapter.,trunk.,new_", help="canvas6: key prefixes taken from --mind_init")
    p.add_argument("--mind_init_text", default="", help="canvas6: text-stage checkpoint (train_text6.py), loaded after --mind_init")
    p.add_argument("--mind_init_text_keys", default="trunk.,new_,m_,r_,t_", help="canvas6: key prefixes taken from --mind_init_text")
    p.add_argument("--freeze_ear", type=int, default=0, help="1: the ear (perc*: Greek, English, music tiers) stays as initialised")
    p.add_argument("--freeze_cortex", type=int, default=0, help="1: the canvas3 cortex stays fixed (only the mind and to_cortex train)")
    for k, v in MindConfig().to_dict().items():
        p.add_argument(f"--m_{k}" if not k.startswith("m_") else f"--{k}", type=type(v), default=None)
    a = p.parse_args()
    silence.configure(a)

    dev = torch.device("cuda")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data_dir)
    meta = json.loads((data / "meta.json").read_text())
    init = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg = CanvasConfig(**init["config"])
    assert meta.get("rate", 1) == cfg.rate, f"data rate {meta.get('rate', 1)} != model rate {cfg.rate}"
    mc = MindConfig()
    for k in mc.to_dict():
        v = getattr(a, k if k.startswith("m_") else f"m_{k}")
        if v is not None:
            setattr(mc, k, v)
    keys = init["model"]["silence_keys"].numpy()
    if a.arch in ("canvas5", "canvas6"):
        from canvas5_model import UP6PHI_CKPT, Canvas5Model
        from canvas6_model import Canvas6Model
        model = (Canvas5Model if a.arch == "canvas5" else Canvas6Model)(cfg, mc, silence_frame=meta["silence_frame"], silence_keys=keys)
        tck, res = model.load_trunk(a.trunk or UP6PHI_CKPT)
        print(f"trunk: Υ6Φ {tck['family']} phase {tck['phase']} arm {tck['arm']} seed {tck['seed']}: {res}")
        model = model.to(dev)
    else:
        model = Canvas4Model(cfg, mc, silence_frame=meta["silence_frame"], silence_keys=keys).to(dev)
    trunk_sd = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("trunk.")}
    from vocab_upgrade import upgrade
    missing, unexpected = model.load_state_dict(upgrade(dict(init["model"]), model), strict=False)
    model.load_state_dict(trunk_sd, strict=False)              # the cortex checkpoint has no trunk
    if a.mind_init:
        mi = torch.load(a.mind_init, map_location="cpu", weights_only=False)["model"]
        pre = tuple(a.mind_init_keys.split(","))
        take = {k: v for k, v in upgrade(dict(mi), model).items() if k.startswith(pre)}
        r = model.load_state_dict(take, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        print(f"mind init {a.mind_init}: {len(take)} tensors ({a.mind_init_keys})")
    if a.mind_init_text:              # text prior: trunk, readout, thought heads from train_text6.py (same names)
        mt = torch.load(a.mind_init_text, map_location="cpu", weights_only=False)["model"]
        pre = tuple(a.mind_init_text_keys.split(","))
        take = {k: v for k, v in upgrade(dict(mt), model).items() if k.startswith(pre)}
        r = model.load_state_dict(take, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        print(f"mind init (text) {a.mind_init_text}: {len(take)} tensors ({a.mind_init_text_keys})")
    mind_names = {n for n, _ in model.named_parameters() if n.startswith(("perc", "m_", "r_", "to_cortex", "t_", "trunk.", "new_", "adapter."))}
    missing = [k for k in missing if not k.startswith("trunk.")]
    assert not unexpected and set(missing) <= mind_names | {"m_sched"}, (missing, unexpected)
    print(f"init {a.init} (step {init['step']}): {len(missing)} new mind tensors")
    print("params:", {k: f"{v / 1e6:.2f}M" for k, v in mind_param_report(model).items()})

    tr = EventWindows(data, "train", Path(a.align_dir), mc, cfg.rate)
    va = EventWindows(data, "val", Path(a.align_dir), mc, cfg.rate)
    for d_ in (tr, va):
        for w in range(len(d_.man)):
            d_.events(w)
    if tr.missing or va.missing:
        print(f"WARNING: no alignment for {len(tr.missing | va.missing)} episodes, e.g. {sorted(tr.missing | va.missing)[:3]}")
    nev = [len(tr.events(w)) for w in range(len(tr.man))]
    print(f"train windows {len(tr.man)}, events/window mean {np.mean(nev):.0f} max {np.max(nev)}; val windows {len(va.man)}")

    if a.freeze_cortex:
        for n, q in model.named_parameters():
            if n not in mind_names:
                q.requires_grad_(False)
        print(f"cortex frozen: {sum(q.numel() for q in model.parameters() if not q.requires_grad) / 1e6:.2f}M fixed")
    if a.freeze_ear:
        for n, q in model.named_parameters():
            if n.startswith("perc"):
                q.requires_grad_(False)
        print(f"ear frozen; trainable {sum(q.numel() for q in model.parameters() if q.requires_grad) / 1e6:.2f}M")
    mind_ids = {id(q) for q in model.mind_params()}
    groups = {}
    for n, q in model.named_parameters():
        if not q.requires_grad:
            continue
        nd = q.dim() < 2 or "emb" in n or n.endswith("_pos") or "query" in n or n.startswith(("m_tok", "m_ch", "t_ch", "t_slot"))
        key = ("trunk" if n.startswith("trunk.") else "mind" if id(q) in mind_ids else "cortex", nd)
        groups.setdefault(key, []).append(q)
    opt = torch.optim.AdamW([{"params": v, "weight_decay": 0.0 if k[1] else a.weight_decay,
                              "lr_mult": {"mind": a.mind_lr_mult, "trunk": a.trunk_lr_mult}.get(k[0], 1.0), "tag": k[0]}
                             for k, v in groups.items()],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "mind": mc.to_dict(), "args": vars(a)}, indent=2))

    sv = None
    if a.self_voice:
        sv = SelfVoice(Path(a.self_voice), "train", mc, cfg.rate, tr.W, meta["silence_frame"], a.self_voice_n, a.seed)
        print(f"self voice: {a.self_voice_n} windows from {a.self_voice}, fraction {a.self_voice_frac}")
    pf = Prefetch(tr, a.batch_size, dev, extra=sv, frac=a.self_voice_frac)
    mtr, mus = None, None
    if a.music:                       # music replay for the ear (train_perc6 E0 losses), so stage B keeps the notes
        import train_perc6 as TP
        mus = TP.Mus()
        TP.NOTE_LOSS.update(kind=a.music_note_loss, w_pos=a.music_note_wpos)
        mtr = TP.MusicBatches(a, dev, "train")
        print(f"music replay: {a.music}, fraction {a.music_frac}")
    mrng = np.random.default_rng(a.seed + 7)
    log = open(out / "log.jsonl", "a")
    best = float("inf")
    t0, frames = time.time(), 0
    for step in range(a.max_steps + 1):
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"] * (0.0 if g["tag"] == "trunk" and step < a.freeze_trunk else 1.0)
        x, ev, cv, ctc = pf.next()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x, ev, cv, ctc, depth_frac=a.depth_frac, den_frac=a.den_frac)
            if mus is not None:
                tl = torch.full((x.shape[0],), x.shape[1], device=dev)
                lb = TP.Mus.blank_loss(model, tl)                     # speech: the music tier stays blank
                o["loss"] = o["loss"] + lb; o["mus_blank"] = lb.detach()
        if mtr is not None and mrng.random() < a.music_frac:
            xm, tlm, tgm, lnm, frm = mtr.next()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                om = TP.losses_music(model, mus, xm, tlm, tgm, lnm, frm)
            o["loss"] = o["loss"] + om["loss"]
            o["mus_note"] = (om["mnote0"] + om["mnote1"]).detach() / 2
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        model.ema_update()
        frames += x.shape[0] * x.shape[1]
        if a.bench and step == 2:
            torch.cuda.synchronize(); t0, frames = time.time(), 0
        if a.bench and step == a.bench + 2:
            torch.cuda.synchronize()
            print(f"bench: {frames / (time.time() - t0):,.0f} frames/s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                  f"loss {float(o['loss']):.3f}")
            return
        if step % a.log_every == 0:
            r = summarize({k: v for k, v in o.items() if not torch.is_tensor(v) or v.numel() <= 4096})
            r.update(step=step, lr=lr, grad_norm=float(gn), frames_per_s=frames / max(1e-9, time.time() - t0))
            r.pop("slot_err", None)
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"step {step} loss {r['loss']:.3f} c0 {r['c0']:.3f} gate {r['gate_acc']:.3f} | mind {r['mind']:.3f} "
                  f"ctc {r['ctc']:.3f} tok {r['tok']:.3f} [acc o {r['tok_acc_other']:.3f} s {r['tok_acc_self']:.3f} "
                  f"slot0 o {r['tok0_acc_other']:.3f} s {r['tok0_acc_self']:.3f}] time {r['time']:.3f} "
                  f"tgate {r['tgate']:.3f} ({r['tgate_acc']:.3f}) | {r['frames_per_s']:,.0f} fr/s", flush=True)
            t0, frames = time.time(), 0
        if step > 0 and (step % a.eval_every == 0 or step == a.max_steps):
            evr = evaluate(model, va, a, dev)
            evr["step"] = step
            log.write(json.dumps({"eval": evr}) + "\n"); log.flush()
            print(f"EVAL {step}: loss {evr['loss']:.4f} c0 {evr['c0']:.4f} gate_acc {evr['gate_acc']:.4f} | mind {evr['mind']:.4f} "
                  f"ctc {evr['ctc']:.4f} tok {evr['tok']:.4f} slot0 o {evr['tok0_acc_other']:.3f} s {evr['tok0_acc_self']:.3f} "
                  f"time {evr['time']:.4f} tgate_acc {evr['tgate_acc']:.4f}", flush=True)
            ck = {"model": model.state_dict(), "config": cfg.to_dict(), "mind": mc.to_dict(), "arch": a.arch, "step": step, "eval": evr,
                  "silence_frame": meta["silence_frame"]}
            torch.save(ck, out / "ckpt_last.pt")
            if evr["loss"] < best:
                best = evr["loss"]
                torch.save(ck, out / "ckpt_best.pt")
    print(f"done. best val loss {best:.4f}")


if __name__ == "__main__":
    main()
