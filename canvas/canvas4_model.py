"""
canvas4: a phonetic mind on top of the auditory cortex (canvas3). Design: canvas/DESIGN_canvas4.md.

  perception   cortex frame encodings (user, self) -> causal Transformer -> CTC phones / letters+punct
  mind         event Transformer (as kairos Υ6Φ): per head 24 index + 8 time rotary pairs, φ(z) inputs;
               events = heard other (ch 0), heard self (ch 1), emitted self thoughts (ch 2), each available
               at its own time (heard: t1 + lat, thought: t0 - lead)
  readout      one query per cortex frame at time now_i = i·f attends to the events available by then
  thoughts     two canvases of K future tokens (OTHER, SELF) per frame, masked discrete diffusion with the
               canvas carry (pass A blank -> pass B from the previous frame's estimate, re-masked by slot),
               x0 token logits + onset/duration time heads (P(0) + log-normal mixture, 10 ms grid) +
               gate on output (SELF: emit this frame)
  -> cortex    the readout enters every cortex frame's temporal input (zero-init projection)

MIT license.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import phonetics as P
from canvas_model import FRAME_S, Block, CanvasConfig, CanvasModel, RMSNorm, SwiGLU, phi, zfun

N_PHI = 25
IDX_PAIRS, TIME_PAIRS = 24, 8
GRID = 0.01                                     # time heads: 10 ms bins
# perception label spaces (0 = CTC blank)
N_PH = P.PH1 - P.PH0
N_GR = P.PU1 - P.GR0


@dataclass
class MindConfig:
    d: int = 256
    heads: int = 4               # head dim 64 = 24 index + 8 time rotary pairs
    layers: int = 6
    ffn: int = 768
    read_layers: int = 2
    perc_d: int = 256
    perc_layers: int = 2
    K: int = 16                  # future tokens per thought canvas
    den_layers: int = 3
    mix: int = 4                 # log-normal components of the time heads
    m_min: float = 0.15          # mask probability of slot 0 ... slot K-1 (power rho)
    m_max: float = 1.0
    m_rho: float = 1.0
    m_jitter: float = 0.25
    lat: float = 0.12            # heard event available at t1 + lat (s)
    lead: float = 0.16           # self thought emitted at t0 - lead (s)
    tiers: str = "all"           # all | phones
    w_ctc: float = 0.5
    w_tok: float = 1.0
    w_time: float = 0.2
    w_gate: float = 0.5
    den_frac: float = 0.25       # frames per step running pass B with grad
    max_events: int = 4096

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ rotary: index + time pairs

def rot(x, c, s):
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


class MindRope(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("idx_freq", 10000.0 ** (-torch.arange(IDX_PAIRS, dtype=torch.float64) / IDX_PAIRS),
                             persistent=False)
        per = torch.logspace(math.log10(0.05), math.log10(50.0), TIME_PAIRS, dtype=torch.float64)
        self.register_buffer("time_freq", 2 * math.pi / per, persistent=False)

    def forward(self, pos, tsec):
        """pos, tsec (B, N) -> cos, sin (B, 1, N, 32); angles in float64 (mod 2π) as Υ6Φ"""
        a = torch.cat([pos.double()[..., None] * self.idx_freq,
                       torch.remainder(tsec.double()[..., None] * self.time_freq, 2 * math.pi)], -1)
        return a.cos().float()[:, None], a.sin().float()[:, None]


class MAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, mem, qcs, kcs, mask):
        B, Tq, D = x.shape
        Tk = mem.shape[1]
        q = self.q(x).view(B, Tq, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(mem).view(B, Tk, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rot(q, *qcs), rot(k, *kcs)
        y = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask[:, None])
        return self.proj(y.transpose(1, 2).reshape(B, Tq, D))


class MBlock(nn.Module):
    """pre-norm block; self-attention (mem=None) or cross-attention to normed memory"""

    def __init__(self, d, h, ffn, eps=1e-5):
        super().__init__()
        self.n1, self.attn = RMSNorm(d, eps=eps), MAttn(d, h)
        self.n2, self.mlp = RMSNorm(d, eps=eps), SwiGLU(d, ffn)

    def forward(self, x, qcs, kcs, mask, mem=None):
        xn = self.n1(x)
        x = x + self.attn(xn, xn if mem is None else mem, qcs, kcs, mask)
        return x + self.mlp(self.n2(x))


# ------------------------------------------------------------------ time likelihood

def time_logp(raw, x, M):
    """raw (..., 1+3M), x (...) seconds >= 0 -> log P(x's 10 ms bin): bin 0 = P(0), else the log-normal
    mixture mass on ((n-0.5) g, (n+0.5) g]."""
    raw = raw.float()
    lp0, lq0 = F.logsigmoid(raw[..., 0]), F.logsigmoid(-raw[..., 0])
    lw = F.log_softmax(raw[..., 1:1 + M], -1)
    mu, ls = raw[..., 1 + M:1 + 2 * M], raw[..., 1 + 2 * M:1 + 3 * M].clamp(-3, 3)
    n = torch.round(x.float() / GRID)
    def cdf(t):
        lt = torch.log(t.clamp_min(1e-6))[..., None]
        return 0.5 * (1 + torch.erf((lt - mu) / (ls.exp() * math.sqrt(2))))
    p = (cdf((n + 0.5) * GRID) - cdf((n - 0.5).clamp_min(0) * GRID)).clamp_min(1e-9)
    lmix = torch.logsumexp(lw + p.log(), -1)
    return torch.where(n == 0, lp0, lq0 + lmix)


def time_median(raw, M):
    """a point estimate (s) for display / inference: 0 if P(0) > .5, else the heaviest component's median"""
    raw = raw.float()
    w = raw[..., 1:1 + M].argmax(-1, keepdim=True)
    med = raw[..., 1 + M:1 + 2 * M].gather(-1, w).squeeze(-1).exp()
    return torch.where(torch.sigmoid(raw[..., 0]) > 0.5, torch.zeros_like(med), med)


# ------------------------------------------------------------------ model

class Canvas4Model(CanvasModel):
    def __init__(self, cfg: CanvasConfig, mcfg: MindConfig, **kw):
        self.mcfg = mcfg
        super().__init__(cfg, **kw)

    def _init(self):
        mc, cfg = self.mcfg, self.cfg
        d, V, L, M = mc.d, P.V, cfg.d_lat, mc.mix
        # perception (per channel)
        self.perc_in = nn.ModuleList(nn.Linear(L, mc.perc_d, bias=False) for _ in range(2))
        self.perc = nn.ModuleList(nn.ModuleList(Block(mc.perc_d, mc.perc_d // 64, 3 * mc.perc_d, cfg.norm_eps)
                                                for _ in range(mc.perc_layers)) for _ in range(2))
        self.perc_norm = nn.ModuleList(RMSNorm(mc.perc_d, eps=cfg.norm_eps) for _ in range(2))
        self.perc_ph = nn.ModuleList(nn.Linear(mc.perc_d, N_PH + 1) for _ in range(2))
        self.perc_gr = nn.ModuleList(nn.Linear(mc.perc_d, N_GR + 1) for _ in range(2))
        # mind
        self.mrope = MindRope()
        self.m_tok = nn.Embedding(V, d)
        self.m_ch = nn.Embedding(3, d)
        self.m_dur = nn.Linear(N_PHI, d, bias=False)                 # φ(z(duration)), zero-init
        self.m_layers = nn.ModuleList(MBlock(d, mc.heads, mc.ffn) for _ in range(mc.layers))
        self.m_norm = RMSNorm(d, eps=cfg.norm_eps)
        self.r_query = nn.Parameter(torch.zeros(d))
        self.r_elapsed = nn.Linear(N_PHI, d, bias=False)             # φ(z(time since the last event))
        self.r_layers = nn.ModuleList(MBlock(d, mc.heads, mc.ffn) for _ in range(mc.read_layers))
        self.r_norm = RMSNorm(d, eps=cfg.norm_eps)
        self.to_cortex = nn.Linear(d, cfg.d_model, bias=False)       # zero-init: canvas3 at init
        # thought canvas
        self.t_ch = nn.Embedding(2, d)
        self.t_slot = nn.Embedding(mc.K, d)
        self.t_cond = nn.Linear(d, d, bias=False)
        self.t_layers = nn.ModuleList(Block(d, mc.heads, mc.ffn, cfg.norm_eps) for _ in range(mc.den_layers))
        self.t_norm = RMSNorm(d, eps=cfg.norm_eps)
        self.t_tok = nn.Linear(d, V)
        self.t_time = nn.Linear(d, 2 * (1 + 3 * M))                  # onset (from now), duration
        self.t_gate = nn.Linear(d, 1)
        mk = mc.m_min + (mc.m_max - mc.m_min) * (torch.arange(mc.K) / max(1, mc.K - 1)) ** mc.m_rho
        self.register_buffer("m_sched", mk.float(), persistent=False)
        super()._init()
        for w in (self.m_dur.weight, self.r_elapsed.weight, self.to_cortex.weight):
            nn.init.zeros_(w)
        for stack, n in ((self.m_layers, mc.layers), (self.r_layers, mc.read_layers), (self.t_layers, mc.den_layers)):
            for b in stack:
                nn.init.normal_(b.attn.proj.weight, std=0.02 / math.sqrt(2 * n))
                nn.init.normal_(b.mlp.w_out.weight, std=0.02 / math.sqrt(2 * n))

    def mind_params(self):
        return [p for n, p in self.named_parameters() if n.startswith(("perc", "m_", "r_", "to_cortex", "t_"))]

    # ---------------------------------------------------------------- pieces

    def perceive(self, codes):
        """codes (B, T, 24) -> per channel (phone logits (B,T,N_PH+1), grapheme logits (B,T,N_GR+1), hidden (B,T,perc_d))"""
        nq = self.cfg.n_q
        T = codes.shape[1]
        rope = self.rope(self.frame_pos(torch.arange(T, device=codes.device)))
        out = []
        for c, enc in enumerate((self.enc_user, self.enc_self)):
            x = self.perc_in[c](enc(codes[..., c * nq:(c + 1) * nq].long()))
            for b in self.perc[c]:
                x = b(x, rope=rope, causal=True)
            x = self.perc_norm[c](x)
            out.append((self.perc_ph[c](x), self.perc_gr[c](x), x))
        return out

    def mind(self, ev):
        """event stream -> (B, N, d). ev: tok, ch, t0, t1, av (s), valid; index 0 = <bos> at t = 0."""
        B, N = ev["tok"].shape
        dev = ev["tok"].device
        dur = (ev["t1"] - ev["t0"]).clamp_min(0)
        h = self.m_tok(ev["tok"]) + self.m_ch(ev["ch"]) + self.m_dur(phi(zfun(dur)).to(self.m_dur.weight.dtype))
        pos = torch.arange(N, device=dev).float()[None].expand(B, -1)
        cs = self.mrope(pos, ev["av"])
        mask = torch.ones(N, N, dtype=torch.bool, device=dev).tril()[None] & ev["valid"][:, None, :]
        for b in self.m_layers:
            h = b(h, cs, cs, mask)
        return self.m_norm(h)

    def readout(self, hev, ev, now):
        """hev (B, N, d), now (T,) s -> (B, T, d): one query per frame over the events available by now"""
        B, N, _ = hev.shape
        av = torch.where(ev["valid"], ev["av"], torch.full_like(ev["av"], float("inf")))
        cnt = torch.searchsorted(av.contiguous(), now[None].expand(B, -1).contiguous(), right=True).clamp_min(1)
        last = av.gather(1, cnt - 1)
        el = (now[None] - last).clamp_min(0)
        r = self.r_query + self.r_elapsed(phi(zfun(el)).to(self.r_elapsed.weight.dtype))
        qcs = self.mrope((cnt - 1).float(), now[None].expand(B, -1))
        kcs = self.mrope(torch.arange(N, device=hev.device).float()[None].expand(B, -1), ev["av"])
        mask = av[:, None, :] <= now[None, :, None]
        for b in self.r_layers:
            r = b(r, qcs, kcs, mask, mem=hev)
        return self.r_norm(r)

    def think(self, x_in, cond):
        """x_in (F, 2, K) token ids (<mask> where unknown), cond (F, d) -> logits (F,2,K,V), time raw
        (F,2,K,2,1+3M), gate logit (F,K) for SELF"""
        Fn, _, K = x_in.shape
        dev = x_in.device
        x = self.m_tok(x_in) + self.t_ch(torch.arange(2, device=dev))[None, :, None] \
            + self.t_slot(torch.arange(K, device=dev))[None, None] + self.t_cond(cond)[:, None, None]
        x = x.flatten(1, 2)
        for b in self.t_layers:
            x = b(x)
        x = self.t_norm(x).view(Fn, 2, K, -1)
        tr = self.t_time(x).unflatten(-1, (2, 1 + 3 * self.mcfg.mix))
        return self.t_tok(x), tr, self.t_gate(x[:, 1]).squeeze(-1), x

    # ---------------------------------------------------------------- training

    def forward(self, codes, ev, cv, ctc, depth_frac: float = 0.5, den_frac: float = 0.5):
        """codes (B,T,24); ev: mind event stream; cv: thought-canvas channels {tok, t0, t1, real, n}
        (B, 2, Mx) sorted by realisation time; ctc: {ph, ph_len, gr, gr_len} (B, 2, ...)."""
        mc, cfg = self.mcfg, self.cfg
        B, T, _ = codes.shape
        dev = codes.device
        now = torch.arange(T, device=dev).float() * (FRAME_S / cfg.rate)  # frame i reads input up to i·f

        # ---- perception (CTC)
        ctc_l = []
        self._perc = self.perceive(codes)              # the auditory cortex's symbol outputs (canvas5 adapter reads them)
        for c, (lph, lgr, _) in enumerate(self._perc):
            for lg, tg, ln in ((lph, ctc["ph"], ctc["ph_len"]), (lgr, ctc["gr"], ctc["gr_len"])):
                lp = lg.float().log_softmax(-1).transpose(0, 1)               # (T, B, C)
                ok = ln[:, c] > 0
                if ok.any():
                    ctc_l.append(F.ctc_loss(lp[:, ok], tg[ok, c], torch.full((int(ok.sum()),), T, device=dev),
                                            ln[ok, c], blank=0, reduction="mean", zero_infinity=True))
        loss_ctc = torch.stack(ctc_l).mean() if ctc_l else codes.new_zeros(()).float()

        # ---- mind + readout -> cortex
        hev = self.mind(ev)
        r = self.readout(hev, ev, now)                                       # (B, T, d)
        out = super().forward(codes, depth_frac=depth_frac, den_frac=den_frac, extra=self.to_cortex(r))

        th = self.thought_loss(r, cv, now)
        loss_tok, loss_time, loss_gate = th["tok"], th["time"], th["tgate"]
        loss_mind = mc.w_tok * loss_tok + mc.w_time * loss_time + mc.w_gate * loss_gate + mc.w_ctc * loss_ctc
        out["loss"] = out["loss"] + loss_mind
        out.update({"mind": loss_mind.detach(), "ctc": loss_ctc.detach(), **{k: v.detach() for k, v in th.items()}})
        return out

    def thought_loss(self, r, cv, now):
        """the thought canvases' losses (stage B and the text stage, train_text6.py): r (B, T, d) readout at the
        frame times now (T,) s; cv: thought-canvas channels {tok, t0, t1, real, n} (B, 2, Mx) sorted by realisation
        time. -> {tok, time, tgate (scalar losses with grad), per-canvas CE / accuracy (no grad)}"""
        mc = self.mcfg
        B, T = r.shape[:2]
        dev = r.device
        K, M = mc.K, mc.mix
        f = FRAME_S / self.cfg.rate
        # thought canvas targets: slot k of channel c at frame i = event n_i^c + k
        real = cv["real"]                                                    # (B, 2, Mx), +inf pad
        Mx = real.shape[-1]
        n = torch.searchsorted(real.contiguous(), now[None, None].expand(B, 2, -1).contiguous(), right=True)  # (B,2,T)
        idx = n[..., None] + torch.arange(K, device=dev)                     # (B, 2, T, K)
        valid = idx < cv["n"][:, :, None, None]
        gi = idx.clamp(max=Mx - 1).flatten(2)
        g = lambda a: a.gather(2, gi).view(B, 2, T, K)                     # noqa: E731
        tgt_tok = torch.where(valid, g(cv["tok"]), torch.full_like(idx, P.ID["<pad>"]))
        t0, t1, rl = g(cv["t0"]), g(cv["t1"]), g(real)
        on = (t0 - now[None, None, :, None]).clamp_min(0)
        du = (t1 - t0).clamp_min(0)
        emit = (rl <= now[None, None, :, None] + f) & valid                 # SELF: realised within this frame
        cond = r.flatten(0, 1)

        # pass A (no grad): blank canvas at every frame -> estimates carried to the next frame
        MASK = P.ID["<mask>"]
        with torch.no_grad():
            blank = torch.full((B * T, 2, K), MASK, device=dev, dtype=torch.long)
            lgA = self.think(blank, cond.detach())[0]
            predA = lgA.argmax(-1).view(B, T, 2, K).permute(0, 2, 1, 3)        # (B, 2, T, K)
            shift = n[..., 1:] - n[..., :-1]                                 # events realised during frame i-1 -> i
            src = torch.arange(K, device=dev)[None, None, None] + shift[..., None]   # (B, 2, T-1, K)
            carried = predA[:, :, :-1].gather(3, src.clamp(max=K - 1))
            carried = torch.where(src < K, carried, torch.full_like(carried, MASK))
            x_prev = torch.cat([torch.full_like(predA[:, :, :1], MASK), carried], 2)   # (B, 2, T, K)

        # pass B on a subset of frames: carried estimate re-masked by slot (diffusion forcing)
        sel = torch.arange(B * T, device=dev)
        if self.training and mc.den_frac < 1.0:
            sel = torch.randperm(B * T, device=dev)[: int(B * T * mc.den_frac)]
        fl = lambda a: a.permute(0, 2, 1, 3).flatten(0, 1)[sel]            # noqa: E731  (B,2,T,K) -> (F,2,K)
        m = self.m_sched
        if self.training and mc.m_jitter > 0:
            m = (m * (1 + mc.m_jitter * (2 * torch.rand(len(sel), 1, 1, device=dev) - 1))).clamp(0, 1)
        x_in = fl(x_prev)
        x_in = torch.where(torch.rand(x_in.shape, device=dev) < m, torch.full_like(x_in, MASK), x_in)
        logits, traw, glog, _ = self.think(x_in, cond[sel])
        vs, tt = fl(valid), fl(tgt_tok)
        ce = F.cross_entropy(logits.float().flatten(0, 2), tt.flatten(), reduction="none").view_as(tt)
        wv = vs.float()
        loss_tok = (ce * wv).sum() / wv.sum().clamp_min(1)
        nll_on = -time_logp(traw[..., 0, :], fl(on), M)
        nll_du = -time_logp(traw[..., 1, :], fl(du), M)
        loss_time = ((nll_on + nll_du) * wv).sum() / wv.sum().clamp_min(1)
        ge, gv = fl(emit)[:, 1].float(), vs[:, 1].float()
        loss_gate = (F.binary_cross_entropy_with_logits(glog.float(), ge, reduction="none") * gv).sum() / gv.sum().clamp_min(1)

        with torch.no_grad():
            hit = (logits.argmax(-1) == tt).float() * wv
            acc = hit.sum((0, 2)) / wv.sum((0, 2)).clamp_min(1)               # per canvas (other, self)
            acc0 = hit[:, :, 0].sum(0) / wv[:, :, 0].sum(0).clamp_min(1)       # slot 0
            gacc = (((glog > 0).float() == ge).float() * gv).sum() / gv.sum().clamp_min(1)
            ce_c = (ce * wv).sum((0, 2)) / wv.sum((0, 2)).clamp_min(1)          # per canvas CE
        return {"tok": loss_tok, "time": loss_time, "tgate": loss_gate, "tok_other": ce_c[0], "tok_self": ce_c[1],
                "tok_acc_other": acc[0], "tok_acc_self": acc[1], "tok0_acc_other": acc0[0], "tok0_acc_self": acc0[1],
                "tgate_acc": gacc}

    def text_forward(self, ev, cv, T: int):
        """text stage (train_text6.py): the mind without the auditory cortex. ev: event stream as in forward (heard
        other / self + emitted thoughts, tokens from text with synthetic times), cv: thought canvases, T: frames
        of the window. Same mind, readout and thought heads as stage B; no perception, adapter or to_cortex."""
        mc = self.mcfg
        now = torch.arange(T, device=ev["tok"].device).float() * (FRAME_S / self.cfg.rate)
        r = self.readout(self.mind(ev), ev, now)
        th = self.thought_loss(r, cv, now)
        loss = mc.w_tok * th["tok"] + mc.w_time * th["time"] + mc.w_gate * th["tgate"]
        return {"loss": loss, **{k: v.detach() for k, v in th.items()}}


def mind_param_report(m: Canvas4Model) -> dict:
    groups = {"perception": ("perc",), "mind": ("m_", "r_"), "thoughts": ("t_",), "to_cortex": ("to_cortex",)}
    rep = {k: sum(p.numel() for n, p in m.named_parameters() if n.startswith(v)) for k, v in groups.items()}
    rep["total"] = sum(p.numel() for p in m.parameters())
    return rep
