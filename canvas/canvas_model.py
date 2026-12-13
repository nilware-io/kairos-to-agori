"""
canvas_model.py — "Canvas of the future": kairos-lite with a latent, diffused forecast of the
future that becomes voice only when the model decides to speak.  MIT license (see LICENSE).

Per 80 ms frame t:

    x_t  = Emb(u[t-1], m[t-1]) + W_o O_user(u[t-1]) + W_s O_self(m[t-1]) + CanvasEnc(z_t)
    h_t  = Temporal(x_<=t)                                  (poc1's causal Transformer, RoPE)
    x0_t = Denoiser(z_t | h_t)                              one denoising step per frame
    gate = sigmoid(Gate(hidden of the "now" slot))          speak at frame t?
    m[t] = Depth(h_t, now-slot)  if gate else  silence      12 Mimi codebooks, c0..c11

Canvas z_t: slots with absolute time spans [a, a+size) covering the future [t, t+256+),
aligned dyadic blocks with size <= distance-from-now (geometry.py): 0, 80, 160, 320 ms ... 10 s.
Each slot has two latent channels, "other" (user) and "self" (model), d_lat each. Noise grows
with distance: z = alpha(d) x0 + sigma(d) eps. As time advances a slot keeps its span; when it
gets close it splits (children inherit the parent's estimate), at "now" it is consumed, and at
the far horizon new slots are born from pure noise. Between frames the estimate is carried over
and re-noised to its (now lower) level, so every slot is refined a little at every frame
(Diffusion Forcing style).

Targets (JEPA style): a target encoder T = EMA(O) embeds the real future audio frames (Mimi
codes) per stream; a slot's target is the layer-normed mean over its span. "other" is always
trained; "self" only where the model actually spoke inside the span. O is also the temporal
input encoder for the past frames, so it is trained by the token losses and cannot collapse;
a small VICReg variance term guards it anyway.

Surprise: distance between the "now" slot's prediction of the user frame and what was heard.

Only simple ops (linear, embedding sums, softmax attention, RMSNorm, SiLU, gather), static
shapes, one CUDA graph per frame — portable to Rust/candle like poc1.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import KVCache, RotaryEmbedding, SwiGLU, apply_rope, sample_logits  # noqa: E402  (poc1, unchanged)
import geometry  # noqa: E402

IGNORE = -100


# --------------------------------------------------------------------------- time (after ~/projects/kairos Υ6Φ)

FRAME_S = 0.08                      # one Mimi frame
TIME_PERIODS = torch.logspace(math.log10(0.3), math.log10(30.0), 12)
_TIME_W: dict = {}


def zfun(x_s: torch.Tensor) -> torch.Tensor:
    """log-compressed time: z(x) = sign(x) ln(1 + |x| / 10 ms)"""
    return torch.sign(x_s) * torch.log1p(x_s.abs() / 0.01)


def phi(z: torch.Tensor) -> torch.Tensor:
    """[z/4, sin(w_k z), cos(w_k z) - 1], 12 log-spaced periods (0.3..30 in z units); phi(0) = 0. (..., 25)"""
    w = _TIME_W.get(z.device)
    if w is None:                       # cached per device (no host->device copies inside CUDA graphs)
        w = _TIME_W[z.device] = (2 * math.pi / TIME_PERIODS).to(z.device)
    a = z[..., None] * w
    return torch.cat([z[..., None] / 4, a.sin(), a.cos() - 1], -1)


@dataclass
class CanvasConfig:
    n_q: int = 12
    card: int = 2048
    context: int = 1024
    # temporal (poc1 design, trimmed to ~24M total)
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    ffn_dim: int = 768
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    # canvas
    horizon: int = 256          # frames (soft; far slot may reach ~384)
    max_block: int = 128
    d_lat: int = 128            # per channel
    d_enc: int = 128            # online/target frame encoder width (also the temporal input path)
    d_can: int = 192            # canvas tokens (loop encoder + denoiser)
    den_layers: int = 3
    den_heads: int = 4
    den_ffn: int = 512
    sigma_min: float = 0.15
    sigma_max: float = 0.995
    sigma_jitter: float = 0.25  # train-time multiplicative jitter of the per-slot noise level
    ema: float = 0.999
    # voice
    depth_d_model: int = 192
    depth_n_layers: int = 3
    depth_n_heads: int = 4
    depth_ffn_dim: int = 512
    depth_factor: int = 64      # factorised code embeddings / output heads
    # losses
    w_c0: float = 1.0
    w_ac: float = 0.25
    w_gate: float = 0.5
    gate_trans_w: float = 1.0      # extra BCE weight on speak on/off transition frames (training only)
    w_canvas: float = 1.0
    w_vic: float = 0.1
    table_frames: int = 32768   # geometry lookup table length (inference stops beyond ~44 min)
    # canvas3: time
    rate: int = 1               # frames per 80 ms (polyphase Mimi, data_v3_r{rate}); frame = 80/rate ms
    w_onset: float = 0.0        # weight of the "when will I speak" head (interval-censored, nats)
    onset_mix: int = 4          # log-normal components of that head

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- blocks


class RMSNorm(nn.RMSNorm):
    pass


class Attn(nn.Module):
    """Self-attention with optional RoPE / KV cache / key mask. Simple ops only."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, rope=None, cache=None, causal=False, key_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if cache is not None:
            k, v, valid = cache.update(k, v)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[None])
        elif key_mask is not None:           # (B, T) bool: attend only to valid keys
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, h, ffn, eps):
        super().__init__()
        self.n1, self.attn = RMSNorm(d, eps=eps), Attn(d, h)
        self.n2, self.mlp = RMSNorm(d, eps=eps), SwiGLU(d, ffn)

    def forward(self, x, **kw):
        x = x + self.attn(self.n1(x), **kw)
        return x + self.mlp(self.n2(x))


class FrameEncoder(nn.Module):
    """Online encoder O (and, as an EMA copy, the target encoder T): 12 codebooks -> d_lat."""

    def __init__(self, cfg: CanvasConfig):
        super().__init__()
        self.emb = nn.EmbeddingBag(cfg.n_q * cfg.card, cfg.d_enc, mode="sum")
        self.register_buffer("offsets", torch.arange(cfg.n_q) * cfg.card, persistent=False)
        self.norm = RMSNorm(cfg.d_enc, eps=cfg.norm_eps)
        self.out = nn.Linear(cfg.d_enc, cfg.d_lat, bias=False)

    def forward(self, codes):                       # (..., 12) -> (..., d_lat)
        sh = codes.shape[:-1]
        x = self.emb((codes.long() + self.offsets).reshape(-1, codes.shape[-1]))
        return self.out(self.norm(x)).view(*sh, -1)


# --------------------------------------------------------------------------- model


class CanvasModel(nn.Module):
    def __init__(self, cfg: CanvasConfig, silence_frame: list[int] | None = None,
                 silence_keys: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg
        V, d, L = cfg.card + 1, cfg.d_model, cfg.d_lat
        # ---- temporal (its only view of past frames is through the online encoders below)
        self.start = nn.Parameter(torch.zeros(d))                    # input at t = 0
        self.rope = RotaryEmbedding(d // cfg.n_heads, cfg.rope_theta)
        self.layers = nn.ModuleList(Block(d, cfg.n_heads, cfg.ffn_dim, cfg.norm_eps) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(d, eps=cfg.norm_eps)
        # ---- online encoders (inputs) + EMA targets
        self.enc_user, self.enc_self = FrameEncoder(cfg), FrameEncoder(cfg)
        self.in_user, self.in_self = nn.Linear(L, d, bias=False), nn.Linear(L, d, bias=False)
        self.tgt_user, self.tgt_self = copy.deepcopy(self.enc_user), copy.deepcopy(self.enc_self)
        for p in list(self.tgt_user.parameters()) + list(self.tgt_self.parameters()):
            p.requires_grad_(False)
        # ---- canvas: slot tokens, loop encoder (attention pooling), denoiser
        C = cfg.d_can
        self.slot_in = nn.Linear(2 * L, C, bias=False)
        self.time_mlp = nn.Sequential(nn.Linear(4, C), nn.SiLU(), nn.Linear(C, C))
        self.time_phi = nn.Linear(3 * 25, C, bias=False)             # slot span in seconds (zero init)
        self.loop_query = nn.Parameter(torch.zeros(1, cfg.den_heads, 1, C // cfg.den_heads))
        self.loop_norm = RMSNorm(C, eps=cfg.norm_eps)
        self.loop_kv = nn.Linear(C, 2 * C, bias=False)
        self.loop_out = nn.Linear(C, d, bias=False)
        self.den_cond = nn.Linear(d, C, bias=False)
        self.den_layers = nn.ModuleList(Block(C, cfg.den_heads, cfg.den_ffn, cfg.norm_eps) for _ in range(cfg.den_layers))
        self.den_norm = RMSNorm(C, eps=cfg.norm_eps)
        self.den_out = nn.Linear(C, 2 * L, bias=False)
        # ---- gate + voice (depth over 12 codebooks)
        self.gate = nn.Sequential(nn.Linear(C + L, C), nn.SiLU(), nn.Linear(C, 1))
        # when will I speak: P(now) + mixture of log-normals over the gap in seconds (zero init)
        self.onset_head = nn.Linear(C + L, 1 + 3 * cfg.onset_mix)
        Dd = cfg.depth_d_model
        self.dep_h = nn.Linear(d, Dd, bias=False)
        self.dep_slot = nn.Linear(C + L, Dd, bias=False)
        Fd = cfg.depth_factor
        self.dep_emb = nn.Embedding(cfg.n_q * V, Fd)        # input at position j = code j-1 (j=0: BOS)
        self.dep_emb_proj = nn.Linear(Fd, Dd, bias=False)
        self.register_buffer("dep_offsets", torch.arange(cfg.n_q) * V, persistent=False)
        self.dep_pos = nn.Parameter(torch.zeros(cfg.n_q, Dd))
        self.dep_layers = nn.ModuleList(Block(Dd, cfg.depth_n_heads, cfg.depth_ffn_dim, cfg.norm_eps)
                                        for _ in range(cfg.depth_n_layers))
        self.dep_norm = RMSNorm(Dd, eps=cfg.norm_eps)
        self.dep_out = nn.Linear(Dd, Fd, bias=False)
        self.dep_heads = nn.Parameter(torch.empty(cfg.n_q, cfg.card, Fd))
        # ---- geometry tables + silence
        self._register_geometry()
        sf = torch.tensor(silence_frame if silence_frame is not None else [0] * (2 * cfg.n_q))
        self.register_buffer("silence_frame", sf[cfg.n_q:].clone(), persistent=True)  # model stream
        sk = torch.from_numpy(silence_keys.astype(np.int64)) if silence_keys is not None else torch.zeros(1, dtype=torch.long)
        self.register_buffer("silence_keys", sk, persistent=True)
        self._init()

    # ------------------------------------------------------------------ setup

    def _init(self):
        for n, p in self.named_parameters():
            if p.dim() >= 2 and not n.startswith("tgt_"):
                nn.init.normal_(p, std=0.02)
        for stack, n in ((self.layers, self.cfg.n_layers), (self.den_layers, self.cfg.den_layers),
                         (self.dep_layers, self.cfg.depth_n_layers)):
            for b in stack:
                nn.init.normal_(b.attn.proj.weight, std=0.02 / math.sqrt(2 * n))
                nn.init.normal_(b.mlp.w_out.weight, std=0.02 / math.sqrt(2 * n))
        self.tgt_user.load_state_dict(self.enc_user.state_dict())
        self.tgt_self.load_state_dict(self.enc_self.state_dict())
        nn.init.zeros_(self.time_phi.weight)                           # canvas2 behaviour at init
        nn.init.zeros_(self.onset_head.weight); nn.init.zeros_(self.onset_head.bias)

    def _register_geometry(self):
        cfg = self.cfg
        r = cfg.rate
        tab = geometry.build_tables(cfg.table_frames, cfg.horizon * r, cfg.max_block * r)
        t = np.arange(cfg.table_frames)[:, None]
        rel_a = np.where(tab["valid"], tab["start"] - t, 0).astype(np.float32) / r     # in 80 ms units
        size = tab["size"].astype(np.float32) / r
        rel_b = rel_a + size
        center = rel_a + size / 2.0
        lam = np.clip(np.log2(1 + center) / np.log2(1 + cfg.horizon), 0, 1)
        sigma = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * lam
        sigma = np.where(tab["valid"], sigma, 1.0).astype(np.float32)
        feats = np.stack([np.log2(1 + rel_a) / 9, np.log2(1 + rel_b) / 9, sigma,
                          np.log2(size) / 8], -1).astype(np.float32)
        tsec = np.stack([rel_a, rel_b, size], -1) * FRAME_S
        tsec = np.where(tab["valid"][..., None], tsec, 0.0).astype(np.float32)
        feats = np.where(tab["valid"][..., None], feats, 0.0).astype(np.float32)
        parent = np.where(tab["parent"] < 0, tab["S"], tab["parent"])     # -1 -> zero row
        self.S = tab["S"]
        self.register_buffer("g_start", torch.from_numpy(tab["start"]), persistent=False)
        self.register_buffer("g_size", torch.from_numpy(tab["size"]), persistent=False)
        self.register_buffer("g_valid", torch.from_numpy(tab["valid"]), persistent=False)
        self.register_buffer("g_parent", torch.from_numpy(parent), persistent=False)
        self.register_buffer("g_sigma", torch.from_numpy(sigma), persistent=False)
        self.register_buffer("g_feats", torch.from_numpy(feats), persistent=False)
        self.register_buffer("g_tsec", torch.from_numpy(tsec), persistent=False)

    @torch.no_grad()
    def ema_update(self):
        m = self.cfg.ema
        for src, dst in ((self.enc_user, self.tgt_user), (self.enc_self, self.tgt_self)):
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.lerp_(ps.detach(), 1 - m)

    def is_silence(self, model_codes):
        """(…, 12) model-stream codes -> bool: frame is one of Mimi's digital-silence patterns."""
        c = model_codes.long()
        key = ((c[..., 0] * 2048 + c[..., 1]) * 2048 + c[..., 2]) * 2048 + c[..., 3]
        return torch.isin(key, self.silence_keys)

    # ------------------------------------------------------------------ shared pieces

    def slot_tokens(self, z, feats, tsec):
        """z (..., S, 2, L), feats (..., S, 4), tsec (..., S, 3) seconds -> (..., S, C)"""
        tf = phi(zfun(tsec.float())).flatten(-2).to(z.dtype)
        return self.slot_in(z.flatten(-2)) + self.time_mlp(feats) + self.time_phi(tf)

    def frame_pos(self, pos):
        """rotary position = real time in 80 ms units (frame index / rate)"""
        return pos.float() / self.cfg.rate

    def onset_logp(self, raw, n, censored):
        """raw (K, 1+3M) head output; n (K,) frames until my next speech frame (0 = speaking now);
        censored: no speech before the window ends, n = frames left. Interval-censored log-likelihood on
        the frame grid (gap in ((n-1) f, n f] seconds)."""
        M, f = self.cfg.onset_mix, FRAME_S / self.cfg.rate
        raw = raw.float()
        lp0 = F.logsigmoid(raw[:, 0]); lq0 = F.logsigmoid(-raw[:, 0])
        lw = F.log_softmax(raw[:, 1:1 + M], -1)
        mu, ls = raw[:, 1 + M:1 + 2 * M], raw[:, 1 + 2 * M:].clamp(-3, 3)
        def cdf(x):                                    # (K,) seconds -> (K, M)
            lx = torch.log(x.clamp_min(1e-6))[:, None]
            return 0.5 * (1 + torch.erf((lx - mu) / (ls.exp() * math.sqrt(2))))
        nf = n.float()
        hi, lo = cdf(nf * f), cdf((nf - 1).clamp_min(0) * f) * (nf > 1).float()[:, None]
        p_int = torch.where(censored[:, None], 1 - hi, hi - lo).clamp_min(1e-9)
        lmix = torch.logsumexp(lw + p_int.log(), -1)
        return torch.where((n == 0) & ~censored, lp0, lq0 + lmix)

    def onset_soon(self, raw, horizon_s: float = 1.0):
        """P(I speak within horizon_s)"""
        M = self.cfg.onset_mix
        raw = raw.float()
        p0 = torch.sigmoid(raw[:, 0]); w = torch.softmax(raw[:, 1:1 + M], -1)
        mu, ls = raw[:, 1 + M:1 + 2 * M], raw[:, 1 + 2 * M:].clamp(-3, 3)
        c = 0.5 * (1 + torch.erf((math.log(horizon_s) - mu) / (ls.exp() * math.sqrt(2))))
        return p0 + (1 - p0) * (w * c).sum(-1)

    def loop_encode(self, tok, valid):
        """canvas tokens (N, S, C) -> (N, d_model): a learned query per head attends over the
        valid slots (the canvas re-enters the temporal Transformer as one summary per frame)."""
        N, S, C = tok.shape
        hh = self.cfg.den_heads
        k, v = self.loop_kv(self.loop_norm(tok)).view(N, S, 2, hh, C // hh).permute(2, 0, 3, 1, 4)
        q = self.loop_query.expand(N, -1, -1, -1).to(k.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])   # (N, hh, 1, C/hh)
        return self.loop_out(y.reshape(N, C))

    def denoise(self, tok, h, valid):
        """tok (N, S, C), h (N, d) -> x0 (N, S, 2, L), hidden (N, S, C)"""
        x = tok + self.den_cond(h)[:, None]
        for b in self.den_layers:
            x = b(x, key_mask=valid)
        hid = self.den_norm(x)
        return self.den_out(hid).unflatten(-1, (2, self.cfg.d_lat)), hid

    def depth_logits(self, h, slot_feat, prev_codes):
        """h (N, d), slot_feat (N, C+L), prev_codes (N, J) = [BOS, c0..c_{J-2}] -> (N, J, card)"""
        J = prev_codes.shape[1]
        x = (self.dep_h(h) + self.dep_slot(slot_feat))[:, None] \
            + self.dep_emb_proj(self.dep_emb(prev_codes + self.dep_offsets[:J])) + self.dep_pos[:J]
        for b in self.dep_layers:
            x = b(x, causal=True)
        return torch.einsum("njd,jcd->njc", self.dep_out(self.dep_norm(x)), self.dep_heads[:J])

    def temporal(self, x, pos, caches=None):
        rope = self.rope(pos)
        for i, b in enumerate(self.layers):
            x = b(x, rope=rope, cache=None if caches is None else caches[i], causal=caches is None)
        return self.norm(x)

    # ------------------------------------------------------------------ training

    def forward(self, codes, depth_frac: float = 0.5, den_frac: float = 0.5, extra=None, slot_add=None):
        """codes (B, T, 24) raw [user | model]; extra (B, T, d_model): added to the temporal input of every
        frame (canvas4: the mind). slot_add(tok (B,T,S,C)) -> (B,T,S,C): added to the slot tokens before the
        loop encoder and the denoiser (canvas6: symbols written into the diffusion space). Returns loss dict
        (+ "x0", "tgt", "w_tgt", "sel": the denoised canvas of the selected frames and its targets)."""
        cfg = self.cfg
        B, T, _ = codes.shape
        nq, V, L, S = cfg.n_q, cfg.card + 1, cfg.d_lat, self.S
        dev = codes.device
        codes = codes.long()
        user, model = codes[..., :nq], codes[..., nq:]
        sil = self.is_silence(model)                                     # (B, T)
        model = torch.where(sil[..., None], self.silence_frame, model)   # canonical silence
        speak = ~sil

        # inputs: previous frame through the online encoders (learned start vector at t=0)
        e_user, e_self = self.enc_user(user), self.enc_self(model)       # online, (B, T, L)
        e_prev = self.in_user(e_user[:, :-1]) + self.in_self(e_self[:, :-1])
        e_prev = torch.cat([self.start.to(e_prev.dtype).expand(B, 1, -1), e_prev], 1)
        if extra is not None:
            e_prev = e_prev + extra.to(e_prev.dtype)

        # targets: EMA encoders, mean over each slot's span, layer-normed
        with torch.no_grad():
            tu, ts = self.tgt_user(user).float(), self.tgt_self(model).float()
            cu = F.pad(tu.cumsum(1), (0, 0, 1, 0))                       # (B, T+1, L)
            cs = F.pad(ts.cumsum(1), (0, 0, 1, 0))
            ck = F.pad(speak.float().cumsum(1), (1, 0))                  # (B, T+1)
            a = self.g_start[:T]                                         # (T, S) absolute
            sz = self.g_size[:T]
            b_ = a + sz
            inside = self.g_valid[:T] & (b_ <= T)
            a_c, b_c = a.clamp(max=T), b_.clamp(max=T)

            def span_mean(c):
                lo = c[:, a_c.flatten()].view(B, T, S, -1)
                hi = c[:, b_c.flatten()].view(B, T, S, -1)
                return (hi - lo) / sz[None, :, :, None].float()

            tgt = torch.stack([span_mean(cu), span_mean(cs)], 3)           # (B, T, S, 2, L)
            tgt = F.layer_norm(tgt, (L,))
            spoke = (ck[:, b_c.flatten()] - ck[:, a_c.flatten()]).view(B, T, S) > 0
            w_tgt = torch.stack([inside[None].expand(B, -1, -1), inside[None] & spoke], -1).float()  # (B,T,S,2)

        sigma = self.g_sigma[:T][None].expand(B, -1, -1)                 # (B, T, S)
        if self.training and cfg.sigma_jitter > 0:
            sigma = (sigma * (1 + cfg.sigma_jitter * (2 * torch.rand_like(sigma) - 1))).clamp(0.02, 0.999)
        alpha = (1 - sigma ** 2).sqrt()
        feats = self.g_feats[:T][None].expand(B, -1, -1, -1).clone()
        feats[..., 2] = sigma
        tsec = self.g_tsec[:T][None].expand(B, -1, -1, -1)
        valid = self.g_valid[:T][None].expand(B, -1, -1)
        pos = self.frame_pos(torch.arange(T, device=dev))

        # pass A (no grad): blank canvas -> first estimates, used as "previous frame's canvas"
        with torch.no_grad():
            zA = sigma[..., None, None] * torch.randn(B, T, S, 2, L, device=dev)
            tokA = self.slot_tokens(zA, feats, tsec)
            if slot_add is not None:
                tokA = tokA + slot_add(tokA).to(tokA.dtype)
            hA = self.temporal(e_prev.detach() + self.loop_encode(tokA.flatten(0, 1), valid.flatten(0, 1)).view(B, T, -1), pos)
            x0A, _ = self.denoise(tokA.flatten(0, 1), hA.flatten(0, 1), valid.flatten(0, 1))
            x0A = x0A.view(B, T, S, 2, L).float()
            # carry t-1 -> t through the parent map (new slots start from 0 = pure noise)
            carry = torch.cat([x0A, x0A.new_zeros(B, T, 1, 2, L)], 2)       # zero row at index S
            carry = torch.cat([carry.new_zeros(B, 1, S + 1, 2, L), carry[:, :-1]], 1)
            par = self.g_parent[:T][None, :, :, None, None].expand(B, -1, -1, 2, L)
            x0_prev = carry.gather(2, par)                                # (B, T, S, 2, L)

        # pass B: canvas from the previous frame's estimate, re-noised to this frame's levels
        z = alpha[..., None, None] * x0_prev + sigma[..., None, None] * torch.randn_like(x0_prev)
        tok = self.slot_tokens(z.to(e_prev.dtype), feats, tsec)
        if slot_add is not None:
            tok = tok + slot_add(tok).to(tok.dtype)
        loop = self.loop_encode(tok.flatten(0, 1), valid.flatten(0, 1)).view(B, T, -1)
        h = self.temporal(e_prev + loop, pos)
        # denoiser (+ gate/voice/canvas losses) on a random subset of frames: memory
        sel = torch.arange(B * T, device=dev)
        if self.training and den_frac < 1.0:
            sel = torch.randperm(B * T, device=dev)[: int(B * T * den_frac)]
        x0, hid = self.denoise(tok.flatten(0, 1)[sel], h.flatten(0, 1)[sel], valid.flatten(0, 1)[sel])
        x0 = x0.float()                                                  # (K, S, 2, L)
        tgt = tgt.flatten(0, 1)[sel]
        w_tgt = w_tgt.flatten(0, 1)[sel]
        speak_s = speak.flatten()[sel]
        prev_speak = F.pad(speak[:, :-1], (1, 0), value=False)
        trans_s = (speak ^ prev_speak).flatten()[sel]                   # onset / offset frames

        # canvas loss (x0 prediction), per-slot masks
        err = ((x0 - tgt) ** 2).mean(-1)                                 # (K, S, 2)
        loss_canvas = (err * w_tgt).sum() / w_tgt.sum().clamp_min(1)
        loss_other = (err[..., 0] * w_tgt[..., 0]).sum() / w_tgt[..., 0].sum().clamp_min(1)
        loss_self = (err[..., 1] * w_tgt[..., 1]).sum() / w_tgt[..., 1].sum().clamp_min(1)
        surprise = err[:, 0, 0].mean()                                   # now-slot, user channel
        # by horizon (for the report): mean error per slot index at t where slot fully inside
        # gate (reads the "now" slot: denoiser hidden + self estimate)
        now_feat = torch.cat([hid[:, 0], x0[:, 0, 1].to(hid.dtype)], -1)  # (K, C+L)
        gate_logit = self.gate(now_feat).squeeze(-1).float()
        gw = 1.0 + (cfg.gate_trans_w - 1.0) * trans_s.float()
        loss_gate = (F.binary_cross_entropy_with_logits(gate_logit, speak_s.float(), reduction="none") * gw).sum() / gw.sum()
        gate_acc = ((gate_logit > 0) == speak_s).float().mean()
        # when will I speak (frames until my next speech frame; right-censored at the window end)
        with torch.no_grad():
            tt = torch.arange(T, device=dev)
            nxt = torch.where(speak, tt, torch.full_like(tt, T)).flip(1).cummin(1).values.flip(1)   # (B, T)
            cens = (nxt >= T).flatten()[sel]
            n_on = torch.where(nxt >= T, T - tt, nxt - tt).flatten()[sel]
        loss_onset = -self.onset_logp(self.onset_head(now_feat), n_on, cens).mean()

        # voice: depth on (a fraction of) the frames where the model spoke
        hf, sf, mf = h.flatten(0, 1)[sel], now_feat, model.flatten(0, 1)[sel]
        idx = speak_s.nonzero().squeeze(1)
        if self.training and depth_frac < 1.0 and idx.numel() > 0:
            idx = idx[torch.randperm(idx.numel(), device=dev)[: max(1, int(idx.numel() * depth_frac))]]
        if idx.numel() == 0:
            idx = torch.zeros(1, dtype=torch.long, device=dev)
        tgt_codes = mf[idx]                                              # (N, 12)
        prev_codes = torch.cat([tgt_codes.new_full((len(idx), 1), cfg.card), tgt_codes[:, :-1]], 1)
        logits = self.depth_logits(hf[idx], sf[idx], prev_codes).float()
        ce = F.cross_entropy(logits.transpose(1, 2), tgt_codes, reduction="none").mean(0)  # (12,)
        loss_voice = cfg.w_c0 * ce[0] + cfg.w_ac * ce[1:].sum()

        # VICReg variance guard on the online encoders (against representation collapse)
        def var_term(e):
            std = e.float().flatten(0, -2).std(0)
            return F.relu(1 - std).mean(), std.mean()
        vu, su = var_term(e_user)
        vs, ss = var_term(e_self)
        loss_vic = vu + vs

        loss = loss_voice + cfg.w_gate * loss_gate + cfg.w_canvas * loss_canvas + cfg.w_vic * loss_vic \
            + cfg.w_onset * loss_onset
        with torch.no_grad():
            tstd = tgt[:, 0, 0].std(0).mean()                            # target spread across batch/time
            per_slot = (err[..., 0] * w_tgt[..., 0]).sum(0) / w_tgt[..., 0].sum(0).clamp_min(1)
        return {"x0": x0, "tgt": tgt, "w_tgt": w_tgt, "sel": sel, "loss_self": loss_self,
                "loss": loss, "voice": loss_voice.detach(), "c0": ce[0].detach(), "acoustic": ce[1:].detach(),
                "gate": loss_gate.detach(), "gate_acc": gate_acc, "onset": loss_onset.detach(), "canvas": loss_canvas.detach(),
                "canvas_other": loss_other.detach(), "canvas_self": loss_self.detach(),
                "surprise": surprise.detach(), "vic": loss_vic.detach(), "enc_std": (su + ss).detach() / 2,
                "tgt_std": tstd, "slot_err": per_slot.detach(), "speak_frac": speak.float().mean()}

    # ------------------------------------------------------------------ streaming inference

    @torch.no_grad()
    def init_state(self, sampling=None, cuda_graph: bool = False, gate_threshold: float = 0.5):
        from model import Sampling
        cfg = self.cfg
        p = next(self.parameters())
        dev, dt = p.device, p.dtype
        pos_t = torch.zeros(1, device=dev, dtype=torch.long)
        caches = [KVCache(1, cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.context, pos_t, dev, dt)
                  for _ in range(cfg.n_layers)]
        st = {"caches": caches, "pos_t": pos_t, "sampling": sampling or Sampling(),
              "x0": torch.zeros(1, self.S, 2, cfg.d_lat, device=dev, dtype=torch.float32),
              "prev": torch.full((1, 1, 2 * cfg.n_q), cfg.card, device=dev, dtype=torch.long),
              "thr": gate_threshold, "graph": None, "pos": 0}
        if cuda_graph:
            st["graph"] = _Graphed(self, st)
        return st

    def _decode(self, st, user_prev):
        """One frame. user_prev (1, 12) = u[t-1] (ignored at t=0). Static shapes, no host syncs.
        Returns (frame m[t] (1, 12), gate prob (1,), surprise (1,), x0 canvas)."""
        cfg = self.cfg
        L, S = cfg.d_lat, self.S
        t = st["pos_t"]
        tc = t.clamp(max=cfg.table_frames - 1)
        dt = self.start.dtype
        started = (t > 0).float()                                         # (1,)
        prev = st["prev"].clone()
        prev[0, 0, : cfg.n_q] = torch.where(t > 0, user_prev[0].long(), prev[0, 0, : cfg.n_q])
        # surprise for the previous frame: now-slot user prediction vs what was just heard
        tu = F.layer_norm(self.tgt_user(user_prev.long()).float(), (L,))
        surprise = ((st["x0"][:, 0, 0] - tu) ** 2).mean(-1) * started
        # online encodings of the previous frame
        pc = prev.clamp(max=cfg.card - 1)                                  # BOS is not in the encoders' vocab
        e_prev = (self.in_user(self.enc_user(pc[..., : cfg.n_q])) + self.in_self(self.enc_self(pc[..., cfg.n_q:])))
        e_prev = torch.where(t > 0, e_prev, self.start.expand_as(e_prev))
        if st.get("extra") is not None:                                   # canvas4/5: the mind's readout
            e_prev = e_prev + st["extra"].to(e_prev.dtype)
        # canvas carried from t-1 through the parent map, re-noised to this frame's levels
        par = self.g_parent.index_select(0, tc)[0]                        # (S,)
        x0_prev = torch.cat([st["x0"], st["x0"].new_zeros(1, 1, 2, L)], 1).index_select(1, par) * started
        sigma = self.g_sigma.index_select(0, tc)[0]                       # (S,)
        alpha = (1 - sigma ** 2).sqrt()
        z = alpha[None, :, None, None] * x0_prev + sigma[None, :, None, None] * torch.randn_like(x0_prev)
        valid = self.g_valid.index_select(0, tc)                          # (1, S)
        feats = self.g_feats.index_select(0, tc)                          # (1, S, 4)
        tsec = self.g_tsec.index_select(0, tc)                            # (1, S, 3)
        tok = self.slot_tokens(z.to(dt), feats.to(dt), tsec)
        if st.get("slot_add") is not None:                                # canvas6: symbols into the slots
            tok = tok + st["slot_add"](tok[:, None])[:, 0].to(tok.dtype)
        x_in = e_prev + self.loop_encode(tok, valid)[:, None]
        h = self.temporal(x_in, self.frame_pos(t), st["caches"])[:, 0]    # (1, d)
        x0, hid = self.denoise(tok, h, valid)
        x0 = x0.float()
        now_feat = torch.cat([hid[:, 0], x0[:, 0, 1].to(dt)], -1)
        p_speak = torch.sigmoid(self.gate(now_feat).float()).squeeze(-1)  # (1,)
        st["soon"] = self.onset_soon(self.onset_head(now_feat))           # P(I speak within 1 s)
        # voice: 12 codebooks
        s = st["sampling"]
        seq = torch.full((1, 1), cfg.card, device=h.device, dtype=torch.long)
        for j in range(cfg.n_q):
            lg = self.depth_logits(h, now_feat, seq)[:, -1]
            temp, k = (s.temp, s.top_k) if j == 0 else (s.temp_ac, s.top_k_ac)
            seq = torch.cat([seq, sample_logits(lg, temp, k)[:, None]], 1)
        voice = seq[:, 1:]
        frame = torch.where((p_speak > st["thr"])[:, None], voice, self.silence_frame[None])
        st["x0"].copy_(x0)
        st["prev"][0, 0, cfg.n_q:] = frame[0]
        st["prev"][0, 0, : cfg.n_q] = prev[0, 0, : cfg.n_q]
        return frame, p_speak, surprise

    @torch.no_grad()
    def step(self, st, user_prev):
        """user_prev (1, 12) = u[t-1] or None at t=0 -> (frame m[t] (1,12), p_speak, surprise)."""
        if user_prev is None:
            user_prev = torch.zeros(1, self.cfg.n_q, device=st["pos_t"].device, dtype=torch.long)
        out = st["graph"](user_prev) if st["graph"] is not None else self._decode(st, user_prev.long())
        st["pos"] += 1
        st["pos_t"].add_(1)
        return out


class _Graphed:
    """Whole per-frame decode as one CUDA graph (same approach as poc1)."""

    def __init__(self, model: CanvasModel, st):
        dev = st["pos_t"].device
        self.user = torch.zeros(1, model.cfg.n_q, device=dev, dtype=torch.long)
        x0, prev = st["x0"].clone(), st["prev"].clone()
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(3):
                model._decode(st, self.user)
        torch.cuda.current_stream(dev).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = model._decode(st, self.user)
        for c in st["caches"]:
            c.reset()
        st["x0"].copy_(x0)
        st["prev"].copy_(prev)

    def __call__(self, user):
        self.user.copy_(user)
        self.graph.replay()
        return tuple(o.clone() for o in self.out)


def param_report(m: CanvasModel) -> dict:
    groups = {"temporal": [m.layers, m.norm], "encoders(online)": [m.enc_user, m.enc_self, m.in_user, m.in_self],
              "canvas(loop+denoiser)": [m.slot_in, m.time_mlp, m.time_phi, m.loop_norm, m.loop_kv, m.loop_out, m.den_cond, m.den_layers, m.den_norm, m.den_out],
              "gate": [m.gate, m.onset_head], "voice(depth)": [m.dep_h, m.dep_slot, m.dep_emb, m.dep_emb_proj, m.dep_layers, m.dep_norm, m.dep_out]}
    rep = {k: sum(p.numel() for mod in v for p in mod.parameters()) for k, v in groups.items()}
    rep["voice(depth)"] += m.dep_pos.numel() + m.dep_heads.numel()
    rep["temporal"] += m.start.numel()
    rep["canvas(loop+denoiser)"] += m.loop_query.numel()
    rep["total_trainable"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return rep
