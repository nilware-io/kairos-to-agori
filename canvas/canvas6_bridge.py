"""
canvas6 symbol bridge: symbols go INTO the auditory diffusion space and come OUT of it.

Positions are Υ6Φ-style everywhere: every attention head's rotary splits into INDEX pairs (rank in the
symbol sequence, base 10000) and TIME pairs (seconds, periods 0.05..50 log-spaced), and every symbol token
gets the Υ6Φ injections zc = phi(z(duration)) and zg = phi(z(gap to its neighbour)).

  SymbolWriter (inflow, the symbol decoder): every canvas slot [now+a, now+b) attends over the intent
    history: symbol events in time order, INCREMENTAL (index 0 = oldest; an event joins when it becomes
    available, at av = word start - lead), time = absolute event time. A slot query sits at
    index = number of visible events that start before the slot centre, time = slot centre, so it sees
    every event as "k symbols / dt seconds before or after me". The result is added to the slot token
    before the cortex's loop encoder and denoiser (zero-initialised: at init the cortex is exactly canvas3).

  SymbolReader (outflow, the symbol encoder): reads the denoised canvas x0 of one half (other or self) and
    predicts the NEXT symbol on that channel and when it starts. Its history is the stack of what it already
    put out, REVERSED: the last output on top (index 0, then 1, 2 ... going back), time measured from the
    last output (tau_i = t_last - t_i, so the top is at 0). The query and the canvas slots sit just above
    the top (index -1) at tau = t_last - t (now and the slot centres: negative = after the last output).

MIT license.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from canvas_model import RMSNorm, SwiGLU, phi, zfun

# time buckets for "next symbol starts in (lo, hi] seconds from now"; bucket 0 = within this frame
BUCKETS = (0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12)


def tfeat(x):
    """seconds (...) -> (..., 25) phi(zfun(x)) (signed: zfun is odd)"""
    return phi(zfun(x.float()))


class Y6Rope(nn.Module):
    """Υ6Φ rotary: dh/2 pairs = idx pairs (index, base 10000) + time pairs (seconds, 0.05..50 s)"""

    def __init__(self, dh, time_pairs=8):
        super().__init__()
        ip = dh // 2 - time_pairs
        self.register_buffer("fi", 10000.0 ** (-torch.arange(ip, dtype=torch.float32) / ip), persistent=False)
        per = torch.logspace(math.log10(0.05), math.log10(50.0), time_pairs)
        self.register_buffer("ft", 2 * math.pi / per, persistent=False)

    def angles(self, pos, t):
        """pos, t (...) -> cos, sin (..., dh/2)"""
        a = torch.cat([pos.float()[..., None] * self.fi, torch.remainder(t.float()[..., None] * self.ft, 2 * math.pi)], -1)
        return a.cos(), a.sin()


def rot(x, cs):
    """x (..., dh) interleaved pairs; cs = (cos, sin) (..., dh/2) broadcastable"""
    c, s = cs[0].to(x.dtype), cs[1].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class SymbolWriter(nn.Module):
    def __init__(self, n_tok, C, heads=4):
        super().__init__()
        self.h, self.dh = heads, C // heads
        self.emb = nn.Embedding(n_tok, C)
        self.zc, self.zg = nn.Linear(25, C, bias=False), nn.Linear(25, C, bias=False)   # Υ6Φ injections
        self.kn, self.qn = RMSNorm(C, eps=1e-6), RMSNorm(C, eps=1e-6)
        self.q, self.kv = nn.Linear(C, C, bias=False), nn.Linear(C, 2 * C, bias=False)
        self.null_kv = nn.Parameter(torch.zeros(2, heads, self.dh))    # "no intent": always visible
        self.rope = Y6Rope(self.dh)
        self.out = nn.Linear(C, C, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.zeros_(self.out.weight)

    def keys(self, ev):
        """ev (B,N), sorted by t0 within valid: tok, t0, t1 seconds -> k, v (B,H,N,dh)"""
        B, N = ev["tok"].shape
        dur = (ev["t1"] - ev["t0"]).clamp_min(0)
        prev_end = torch.cat([ev["t0"][:, :1], ev["t1"][:, :-1]], 1)
        gap = (ev["t0"] - prev_end).clamp_min(0)
        dt = self.emb.weight.dtype
        x = self.kn(self.emb(ev["tok"]) + self.zc(tfeat(dur)).to(dt) + self.zg(tfeat(gap)).to(dt))
        k, v = self.kv(x).view(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        idx = torch.arange(N, device=k.device).float()[None].expand(B, -1)         # incremental index
        return rot(k, [z[:, None] for z in self.rope.angles(idx, ev["t0"])]), v

    def forward(self, tok, ev, now, tsec, kv=None):
        """tok (B,T,S,C) slot tokens; ev dict (B,N): tok, t0, t1, av, valid (sorted by t0); now (T,) s;
        tsec (T,S,3) = slot [rel_a, rel_b, size] s. -> (B,T,S,C)"""
        B, T, S, C = tok.shape
        k, v = self.keys(ev) if kv is None else kv
        ctr = now[:, None] + 0.5 * (tsec[..., 0] + tsec[..., 1])                     # (T,S) absolute
        vis = ev["valid"][:, None, :] & (ev["av"][:, None, :] <= now[None, :, None])  # (B,T,N)
        # query index = visible events starting before the slot centre (where the slot sits in the sequence)
        qpos = (vis[:, :, None, :] & (ev["t0"][:, None, None, :] < ctr[None, :, :, None])).sum(-1)   # (B,T,S)
        q = self.q(self.qn(tok)).view(B, T, S, self.h, self.dh)
        q = rot(q, [z[..., None, :] for z in self.rope.angles(qpos, ctr[None].expand(B, -1, -1))])
        sc = torch.einsum("btshd,bhnd->bthsn", q, k.to(q.dtype)).float() / math.sqrt(self.dh)
        sc = sc.masked_fill(~vis[:, :, None, None, :], float("-inf"))
        s0 = torch.einsum("btshd,hd->bths", q, self.null_kv[0].to(q.dtype)).float()[..., None] / math.sqrt(self.dh)
        p = torch.cat([s0, sc], -1).softmax(-1).to(q.dtype)
        y = torch.einsum("bthsn,bhnd->btshd", p[..., 1:], v.to(q.dtype)) \
            + p[..., 0].transpose(2, 3)[..., None] * self.null_kv[1].to(q.dtype)
        return self.out(y.reshape(B, T, S, C))


class RBlock(nn.Module):
    """pre-norm self-attention block with per-token Υ6Φ rotary and a key mask"""

    def __init__(self, C, heads):
        super().__init__()
        self.h, self.dh = heads, C // heads
        self.n1, self.n2 = RMSNorm(C, eps=1e-6), RMSNorm(C, eps=1e-6)
        self.qkv, self.proj = nn.Linear(C, 3 * C, bias=False), nn.Linear(C, C, bias=False)
        self.mlp = SwiGLU(C, 4 * C)

    def forward(self, x, cs, km):
        K, N, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(K, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rot(q, cs), rot(k, cs)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=km[:, None, None, :])
        x = x + self.proj(y.transpose(1, 2).reshape(K, N, C))
        return x + self.mlp(self.n2(x))


class SymbolReader(nn.Module):
    """generic symbol outflow. Sources = whatever the symbols are read from, each with its own time:
    canvas slots (src = one half of x0, time = slot centre, feats = slot span rel. to now: 3) or the ear's
    recent frames (src = perception features, time = frame centre, feats = frame age: 1). All on the reverse
    clock of the output stack."""

    def __init__(self, n_tok, L, C, layers=2, heads=4, M=16, n_feat=3):
        super().__init__()
        self.M, self.n_tok, self.dh = M, n_tok, C // heads
        self.slot_in = nn.Linear(L, C, bias=False)
        self.slot_t = nn.Linear(n_feat * 25, C, bias=False)
        self.ch = nn.Embedding(2, C)
        self.emb = nn.Embedding(n_tok, C)
        self.zc, self.zg = nn.Linear(25, C, bias=False), nn.Linear(25, C, bias=False)   # Υ6Φ injections
        self.qry = nn.Parameter(torch.zeros(C))
        self.empty = nn.Parameter(torch.zeros(C))                      # nothing put out yet
        self.rope = Y6Rope(self.dh)
        self.blocks = nn.ModuleList(RBlock(C, heads) for _ in range(layers))
        self.norm = RMSNorm(C, eps=1e-6)
        self.sym = nn.Linear(C, n_tok + 1)                              # + "nothing within the horizon"
        self.when = nn.Linear(C, len(BUCKETS))
        for p_ in (self.emb.weight, self.qry, self.empty):
            nn.init.normal_(p_, std=0.02)

    def forward(self, x0, tsec, valid, ch, stack_tok, stack_t0, stack_t1, n_stack, now, src_t=None):
        """x0 (K,S,L) sources (canvas: one half of the denoised canvas); tsec (K,S,F) source features in s
        (canvas: slot span rel. to now); src_t (K,S) source times (default: now + slot centre); valid (K,S);
        ch (K,) 0 other / 1 self; stack_* (K,M): outputs so far, NEWEST FIRST (tok, start, end s);
        n_stack (K,); now (K,) s -> sym logits (K, n_tok+1), when logits (K, NB)"""
        K, S, _ = x0.shape
        M, dev = self.M, x0.device
        has = n_stack > 0
        last = torch.where(has, stack_t0[:, 0], now)                    # the clock's zero: last output
        sm = torch.arange(M, device=dev)[None] < n_stack[:, None]
        # stack (reverse): index i = i-th most recent output, tau = t_last - t
        dur = (stack_t1 - stack_t0).clamp_min(0)
        newer = torch.cat([stack_t0[:, :1], stack_t0[:, :-1]], 1)       # the next-newer output's start
        gap = (newer - stack_t1).clamp_min(0) * (torch.arange(M, device=dev)[None] > 0)
        st = self.emb(stack_tok) + self.zc(tfeat(dur)).to(x0.dtype) + self.zg(tfeat(gap)).to(x0.dtype)
        # canvas slots and the query: just above the top (index -1), tau = t_last - their time (<= 0)
        sl = self.slot_in(x0) + self.slot_t(tfeat(tsec).flatten(-2)).to(x0.dtype)
        q = (self.qry + self.empty * (~has).float()[:, None]).to(x0.dtype)[:, None]
        x = torch.cat([q, sl, st], 1) + self.ch(ch)[:, None]
        ctr = now[:, None] + 0.5 * (tsec[..., 0] + tsec[..., 1]) if src_t is None else src_t
        pos = torch.cat([torch.full((K, 1 + S), -1.0, device=dev), torch.arange(M, device=dev).float()[None].expand(K, -1)], 1)
        tau = torch.cat([(last - now)[:, None], last[:, None] - ctr, last[:, None] - stack_t0], 1)
        cs = [z[:, None] for z in self.rope.angles(pos, tau)]
        km = torch.cat([torch.ones(K, 1, dtype=torch.bool, device=dev), valid, sm], 1)
        for b in self.blocks:
            x = b(x, cs, km)
        h = self.norm(x[:, 0])
        return self.sym(h), self.when(h)


def bucket_of(dt):
    """seconds (>0) -> bucket index; len(BUCKETS) = beyond the horizon"""
    return torch.bucketize(dt, torch.tensor(BUCKETS, device=dt.device), right=False)


def reader_targets(t0, t1, tok, now, M):
    """one channel's events (numpy, sorted by t0); now (K,) seconds -> stack (newest first) + next symbol
    and its delay. Teacher forcing: every event counts as put out at its onset."""
    K = len(now)
    st_tok = np.zeros((K, M), np.int64); st0 = np.zeros((K, M), np.float32); st1 = np.zeros((K, M), np.float32)
    n_st = np.zeros(K, np.int64); nxt = np.full(K, -1, np.int64); dlt = np.full(K, 1e9, np.float32)
    j = np.searchsorted(t0, now, side="right")                         # events with t0 <= now are out
    for k in range(K):
        n = min(M, j[k])
        if n:
            sl = slice(j[k] - n, j[k])
            st_tok[k, :n], st0[k, :n], st1[k, :n] = tok[sl][::-1], t0[sl][::-1], t1[sl][::-1]
        n_st[k] = n
        if j[k] < len(t0):
            nxt[k], dlt[k] = tok[j[k]], t0[j[k]] - now[k]
    return st_tok, st0, st1, n_st, nxt, dlt
