"""
model.py — Dual-stream, full-duplex RQ-Transformer over frozen Mimi tokens (audio only).

Frame layout (one 80 ms frame = 24 token ids, stored raw/undelayed as uint16 on disk):

    [ u_0 .. u_11 | m_0 .. m_11 ]      user stream | model stream, codebook 0 = semantic

Acoustic delay (model stream only, 1 frame):

    D[t, 0] = m[t, 0]                  semantic codebook, no delay
    D[t, k] = m[t-1, k]   (k >= 1)     acoustic codebooks, one frame late (D[0, k] = BOS)

The user stream is not delayed: when predicting step t the model has heard every
codebook of u[t-1], which is the most recent complete microphone frame in real time.

Temporal Transformer, step t (causal over time, RoPE):
    S[t]  = [ u[t] | D[t] ]              24 ids
    x_t   = sum_s Emb_s( S[t-1, s] )     S[-1] = BOS everywhere
    h_t   = Temporal(x_<=t)              -> logits for D[t, 0] = m[t, 0]

Depth Transformer, inside step t (causal over codebooks, learned positions):
    position j = 0..10 predicts D[t, j+1] from  z_j = W h_t + E_j(D[t, j]) + P_j

At inference, step t yields m[t, 0] and m[t-1, 1..11], so the full frame m[t-1]
is complete after step t and can go to the Mimi decoder (80 ms algorithmic delay).

Loss:  L = 1.0 * CE(c0) + 0.25 * sum_{k=1..11} CE(c_k)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100


# --------------------------------------------------------------------------- config


@dataclass
class ModelConfig:
    n_q: int = 12                # codebooks per stream
    card: int = 2048             # Mimi codebook size
    context: int = 1024          # frames (1024 * 80 ms = 81.92 s): short story + Q&A must fit

    # Temporal Transformer (~28M core params with these defaults)
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_dim: int = 1152
    rope_theta: float = 10_000.0

    # Depth Transformer (~2.7M core params with these defaults)
    depth_d_model: int = 256
    depth_n_layers: int = 3
    depth_n_heads: int = 4
    depth_ffn_dim: int = 768

    dropout: float = 0.0
    norm_eps: float = 1e-5
    semantic_weight: float = 1.0
    acoustic_weight: float = 0.25

    @property
    def bos(self) -> int:
        """Extra id used for 'no token yet' (sequence start, delayed acoustic slots)."""
        return self.card

    @property
    def vocab(self) -> int:
        return self.card + 1

    @property
    def n_streams(self) -> int:
        return 2 * self.n_q

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- delay pattern


def build_streams(codes: torch.Tensor, bos: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the delay pattern and the one-step input shift.

    codes:   (B, T, 2*n_q) raw aligned frames [user | model].
    returns: inputs  (B, T, 2*n_q)  S[t-1]   (what the Temporal Transformer sees at step t)
             delayed (B, T, n_q)    D[t]     (what the model must produce at step t)
    """
    B, T, S = codes.shape
    nq = S // 2
    user, model = codes[..., :nq], codes[..., nq:]
    first = codes.new_full((B, 1, nq - 1), bos)
    acoustic = torch.cat([first, model[:, :-1, 1:]], dim=1)          # m[t-1, 1..]
    delayed = torch.cat([model[..., :1], acoustic], dim=-1)           # D[t]
    streams = torch.cat([user, delayed], dim=-1)                      # S[t]
    inputs = torch.cat([codes.new_full((B, 1, S), bos), streams[:, :-1]], dim=1)
    return inputs, delayed


# --------------------------------------------------------------------------- building blocks


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos.float()[:, None] * self.inv_freq[None, :]        # (T, hd/2)
        return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, hd); cos/sin: (T, hd/2). Half-split rotation, computed in fp32."""
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


class KVCache:
    """Per-layer ring buffer for streaming decode, with static shapes (CUDA-graph capturable).

    Keys are stored after RoPE (absolute positions), so the window can slide forever
    while query-key distances stay <= size-1, exactly the range seen in training.
    Slot order stops being chronological after wrap-around; that is fine because
    every cached entry is in the past and attention is order-invariant over keys.
    The write slot comes from a shared device tensor `pos_t`, and unfilled slots are
    masked out, so no shape or Python value changes from step to step.
    """

    def __init__(self, batch: int, n_heads: int, head_dim: int, size: int, pos_t: torch.Tensor,
                 device: torch.device, dtype: torch.dtype):
        self.k = torch.zeros(batch, n_heads, size, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.valid = torch.zeros(size, device=device, dtype=torch.bool)
        self.size = size
        self.pos_t = pos_t

    def update(self, k: torch.Tensor, v: torch.Tensor):
        if k.shape[2] != 1:
            raise ValueError("KVCache only supports one new step at a time")
        slot = self.pos_t % self.size
        self.k.index_copy_(2, slot, k)
        self.v.index_copy_(2, slot, v)
        self.valid.index_fill_(0, slot, True)
        return self.k, self.v, self.valid

    def reset(self):
        self.k.zero_()
        self.v.zero_()
        self.valid.zero_()


class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        if d % n_heads:
            raise ValueError("d must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.dropout = dropout

    def forward(self, x, rope=None, cache: KVCache | None = None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q = apply_rope(q, *rope)
            k = apply_rope(k, *rope)
        if cache is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        else:
            k, v, valid = cache.update(k, v)
            # all valid keys are in the past; 2-D mask (the CPU kernel rejects a 1-D one)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[None])
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w_in = nn.Linear(d, 2 * hidden, bias=False)
        self.w_out = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, b = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn: int, eps: float, dropout: float):
        super().__init__()
        self.norm1 = nn.RMSNorm(d, eps=eps)
        self.attn = Attention(d, n_heads, dropout)
        self.norm2 = nn.RMSNorm(d, eps=eps)
        self.mlp = SwiGLU(d, ffn)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, rope=None, cache=None):
        x = x + self.drop(self.attn(self.norm1(x), rope, cache))
        return x + self.drop(self.mlp(self.norm2(x)))


# --------------------------------------------------------------------------- transformers


class TemporalTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        S, V, d = cfg.n_streams, cfg.vocab, cfg.d_model
        # One table per stream/codebook, stored as a single EmbeddingBag: the 24 lookups are
        # summed in one kernel without materialising a (B, T, 24, d) tensor.
        self.emb = nn.EmbeddingBag(S * V, d, mode="sum")
        self.register_buffer("offsets", torch.arange(S) * V, persistent=False)
        self.rope = RotaryEmbedding(d // cfg.n_heads, cfg.rope_theta)
        self.layers = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.ffn_dim, cfg.norm_eps, cfg.dropout) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(d, eps=cfg.norm_eps)

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor, caches: list[KVCache] | None = None):
        """tokens (B, T, 24) long, pos (T,) absolute positions -> h (B, T, d), final-normed."""
        B, T, S = tokens.shape
        x = self.emb((tokens + self.offsets).reshape(B * T, S)).view(B, T, -1)
        rope = self.rope(pos)
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, None if caches is None else caches[i])
        return self.norm(x)


class DepthTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        n, d = cfg.n_q - 1, cfg.depth_d_model
        self.n = n
        self.in_proj = nn.Linear(cfg.d_model, d, bias=False)
        self.emb = nn.Embedding(n * cfg.vocab, d)              # E_j for inputs D[t, 0..10]
        self.register_buffer("offsets", torch.arange(n) * cfg.vocab, persistent=False)
        self.pos = nn.Parameter(torch.zeros(n, d))              # learned codebook positions
        self.layers = nn.ModuleList(
            Block(d, cfg.depth_n_heads, cfg.depth_ffn_dim, cfg.norm_eps, cfg.dropout) for _ in range(cfg.depth_n_layers))
        self.norm = nn.RMSNorm(d, eps=cfg.norm_eps)
        self.heads = nn.Parameter(torch.empty(n, cfg.card, d))  # one output head per codebook 1..11

    def forward(self, h: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """h (N, d_temporal); tokens (N, J) = D[t, 0..J-1], J <= 11
        -> logits (N, J, card) for D[t, 1..J]."""
        J = tokens.shape[1]
        x = self.in_proj(h)[:, None] + self.emb(tokens + self.offsets[:J]) + self.pos[:J]
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return torch.einsum("njd,jcd->njc", x, self.heads[:J])


# --------------------------------------------------------------------------- full model


@dataclass
class Sampling:
    temp: float = 0.8           # semantic c0
    top_k: int = 250
    temp_ac: float = 0.7        # acoustic c1..c11
    top_k_ac: int = 250


@dataclass
class StreamState:
    caches: list[KVCache]
    batch: int
    pos_t: torch.Tensor                         # (1,) long, current frame index on device
    sampling: Sampling
    pos: int = 0
    prev_delayed: torch.Tensor | None = None    # D[t-1], (B, n_q)
    graph: "_GraphedDecode | None" = None


def sample_logits(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """logits (B, V) -> ids (B,). temperature <= 0 means greedy.
    Gumbel-max sampling: same distribution as softmax+multinomial, but only elementwise
    ops + argmax, so it has no host sync and can be captured in a CUDA graph."""
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if 0 < top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    u = torch.rand_like(logits).clamp_(1e-10, 1.0)
    return (logits - torch.log(-torch.log(u))).argmax(-1)


class _GraphedDecode:
    """The whole per-frame decode (Temporal step + 11 Depth steps + sampling) recorded as
    one CUDA graph. Removes ~1.7k kernel launches per frame, which dominate at batch 1."""

    def __init__(self, model: "RQTransformer", state: StreamState):
        cfg = model.cfg
        dev = state.pos_t.device
        self.tokens = torch.full((state.batch, 1, cfg.n_streams), cfg.bos, device=dev, dtype=torch.long)
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(3):                                  # warm up kernels/allocator
                model._decode(state, self.tokens)
        torch.cuda.current_stream(dev).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = model._decode(state, self.tokens)
        for c in state.caches:                                  # undo warm-up/capture writes
            c.reset()

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        self.tokens.copy_(tokens)
        self.graph.replay()
        return self.out.clone()


class RQTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal = TemporalTransformer(cfg)
        self.head0 = nn.Linear(cfg.d_model, cfg.card, bias=False)   # semantic c0 head
        self.depth = DepthTransformer(cfg)
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)
        # GPT-2 style: shrink residual-branch output projections by depth.
        for stack, n in ((self.temporal.layers, self.cfg.n_layers), (self.depth.layers, self.cfg.depth_n_layers)):
            for blk in stack:
                nn.init.normal_(blk.attn.proj.weight, std=std / math.sqrt(2 * n))
                nn.init.normal_(blk.mlp.w_out.weight, std=std / math.sqrt(2 * n))

    # ------------------------------------------------------------------ training

    def forward(self, codes: torch.Tensor, depth_frac: float = 1.0) -> dict[str, torch.Tensor]:
        """codes: (B, T, 24) raw frames (any int dtype), T <= context.

        depth_frac < 1 trains the Depth Transformer on a random subset of frames, which
        cuts the (B*T, 11, 2048) acoustic logits memory proportionally.
        """
        cfg = self.cfg
        codes = codes.long()
        B, T, _ = codes.shape
        if T > cfg.context:
            raise ValueError(f"sequence length {T} > context {cfg.context}")

        inputs, delayed = build_streams(codes, cfg.bos)
        targets = delayed.masked_fill(delayed == cfg.bos, IGNORE_INDEX)

        pos = torch.arange(T, device=codes.device)
        h = self.temporal(inputs, pos)                                  # (B, T, d)

        logits0 = self.head0(h)
        loss_c0 = F.cross_entropy(logits0.float().flatten(0, 1), targets[..., 0].flatten(),
                                  ignore_index=IGNORE_INDEX)

        h_f, d_f, t_f = h.flatten(0, 1), delayed.flatten(0, 1), targets.flatten(0, 1)
        if self.training and depth_frac < 1.0:
            k = max(1, int(h_f.shape[0] * depth_frac))
            idx = torch.randperm(h_f.shape[0], device=h.device)[:k]
            h_f, d_f, t_f = h_f[idx], d_f[idx], t_f[idx]

        logits_ac = self.depth(h_f, d_f[:, :-1])                       # (N, 11, card)
        t_ac = t_f[:, 1:]
        ce = F.cross_entropy(logits_ac.float().transpose(1, 2), t_ac,
                             ignore_index=IGNORE_INDEX, reduction="none")  # (N, 11)
        valid = (t_ac != IGNORE_INDEX).float()
        loss_cb = (ce * valid).sum(0) / valid.sum(0).clamp_min(1.0)    # per-codebook mean

        loss = cfg.semantic_weight * loss_c0 + cfg.acoustic_weight * loss_cb.sum()
        return {"loss": loss, "loss_c0": loss_c0.detach(), "loss_acoustic": loss_cb.detach()}

    # ------------------------------------------------------------------ streaming inference

    @torch.no_grad()
    def init_state(self, batch: int = 1, sampling: Sampling | None = None,
                   cuda_graph: bool = False) -> StreamState:
        """New conversation. cuda_graph=True records the per-frame decode once (CUDA only)
        and replays it every step; sampling settings are fixed for the state's lifetime."""
        cfg = self.cfg
        p = next(self.parameters())
        hd = cfg.d_model // cfg.n_heads
        pos_t = torch.zeros(1, device=p.device, dtype=torch.long)
        caches = [KVCache(batch, cfg.n_heads, hd, cfg.context, pos_t, p.device, p.dtype)
                  for _ in range(cfg.n_layers)]
        state = StreamState(caches=caches, batch=batch, pos_t=pos_t, sampling=sampling or Sampling())
        if cuda_graph:
            if p.device.type != "cuda":
                raise ValueError("cuda_graph requires a CUDA model")
            state.graph = _GraphedDecode(self, state)
        return state

    def _decode(self, state: StreamState, tokens: torch.Tensor) -> torch.Tensor:
        """One frame: tokens S[t-1] (B, 1, 24) -> D[t] (B, n_q). Static shapes, no host syncs."""
        s = state.sampling
        h = self.temporal(tokens, state.pos_t, state.caches)[:, 0]     # (B, d)
        seq = sample_logits(self.head0(h), s.temp, s.top_k)[:, None]
        for _ in range(self.cfg.n_q - 1):
            logits = self.depth(h, seq)[:, -1]
            seq = torch.cat([seq, sample_logits(logits, s.temp_ac, s.top_k_ac)[:, None]], dim=1)
        return seq

    @torch.no_grad()
    def step(self, state: StreamState, user_prev: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Advance one 80 ms frame.

        user_prev: (B, n_q) codes of the user frame that just finished (u[t-1]); None at t=0.
        Returns (D[t] (B, n_q), completed model frame m[t-1] (B, n_q) or None at t=0).
        """
        cfg = self.cfg
        dev = state.pos_t.device
        B = state.batch
        if state.pos == 0:
            tokens = torch.full((B, 1, cfg.n_streams), cfg.bos, device=dev, dtype=torch.long)
        else:
            if user_prev is None:
                raise ValueError("user_prev is required after the first step")
            tokens = torch.cat([user_prev.long().to(dev), state.prev_delayed], dim=-1)[:, None]

        delayed = state.graph(tokens) if state.graph is not None else self._decode(state, tokens)

        if state.pos == 0:
            # Acoustic slots of D[0] are BOS by construction (whatever was sampled is discarded).
            delayed = torch.cat([delayed[:, :1], delayed.new_full((B, cfg.n_q - 1), cfg.bos)], dim=1)
            frame = None
        else:
            frame = torch.cat([state.prev_delayed[:, :1], delayed[:, 1:]], dim=1)   # m[t-1]

        state.prev_delayed = delayed
        state.pos += 1
        state.pos_t.add_(1)
        return delayed, frame

    # ------------------------------------------------------------------ utils

    def param_report(self) -> dict[str, int]:
        def n(*mods):
            return sum(p.numel() for m in mods for p in (m.parameters() if isinstance(m, nn.Module) else [m]))
        t, d = self.temporal, self.depth
        rep = {
            "temporal_core": n(t.layers, t.norm),
            "temporal_embeddings": n(t.emb),
            "semantic_head": n(self.head0),
            "depth_core": n(d.layers, d.norm, d.in_proj, d.pos),
            "depth_embeddings": n(d.emb),
            "depth_heads": n(d.heads),
        }
        rep["total"] = sum(rep.values())
        assert rep["total"] == sum(p.numel() for p in self.parameters())
        return rep


# --------------------------------------------------------------------------- self-test


def _self_test():
    import time

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig()
    model = RQTransformer(cfg).to(dev)
    print("params:", {k: f"{v / 1e6:.2f}M" for k, v in model.param_report().items()})

    # 1) training forward/backward; at init loss should be ~ ln(2048) * (1 + 0.25*11) = 28.6
    codes = torch.randint(0, cfg.card, (2, 64, cfg.n_streams), device=dev)
    out = model(codes, depth_frac=0.5)
    out["loss"].backward()
    print(f"init loss {out['loss'].item():.2f} (expect ~{math.log(cfg.card) * (1 + 0.25 * 11):.1f})")

    # 2) streaming parity: cached temporal step == full causal forward, teacher-forced
    model.eval()
    T = 48
    codes = torch.randint(0, cfg.card, (1, T, cfg.n_streams), device=dev)
    inputs, delayed = build_streams(codes, cfg.bos)
    with torch.no_grad():
        h_full = model.temporal(inputs, torch.arange(T, device=dev))
        st = model.init_state(1)
        h_step = []
        for t in range(T):
            st.pos_t.fill_(t)
            h_step.append(model.temporal(inputs[:, t:t + 1], st.pos_t, st.caches))
        h_step = torch.cat(h_step, dim=1)
        err_t = (h_full - h_step).abs().max().item()
        # depth: full teacher-forced pass vs incremental prefixes
        hf, df = h_full[0, 5:6], delayed[0, 5:6]
        lg_full = model.depth(hf, df[:, :-1])
        lg_inc = torch.stack([model.depth(hf, df[:, :j + 1])[:, -1] for j in range(cfg.n_q - 1)], dim=1)
        err_d = (lg_full - lg_inc).abs().max().item()
    print(f"temporal stream/full max|diff| {err_t:.2e}   depth incremental/full {err_d:.2e}")
    assert err_t < 1e-3 and err_d < 1e-3

    # 3) free-running step loop past the context (exercises ring-buffer wrap)
    small = RQTransformer(ModelConfig(context=16)).to(dev).eval()
    st = small.init_state(1)
    user = torch.randint(0, cfg.card, (1, cfg.n_q), device=dev)
    frames = 0
    t0 = time.perf_counter()
    for i in range(40):
        _, fr = small.step(st, None if i == 0 else user)
        frames += fr is not None
    dt = (time.perf_counter() - t0) / 40
    print(f"step loop ok: {frames} frames, {dt * 1e3:.1f} ms/step on {dev} (fp32, eager)")

    # 4) CUDA graph: same greedy outputs as eager, and per-frame latency in bf16
    if dev == "cuda":
        bf = RQTransformer(cfg).to(dev, torch.bfloat16).eval()
        greedy = Sampling(temp=0.0, temp_ac=0.0)
        se, sg = bf.init_state(1, greedy), bf.init_state(1, greedy, cuda_graph=True)
        users = torch.randint(0, cfg.card, (60, 1, cfg.n_q), device=dev)
        same = 0
        for i in range(60):
            de, _ = bf.step(se, None if i == 0 else users[i])
            dg, _ = bf.step(sg, None if i == 0 else users[i])
            same += int(torch.equal(de, dg))
        print(f"cuda graph vs eager (greedy, bf16): {same}/60 frames identical")
        assert same >= 55, "graphed decode diverges from eager"

        def bench(state, n=100):
            for i in range(10):
                bf.step(state, users[i % 60])
            torch.cuda.synchronize()
            t = time.perf_counter()
            for i in range(n):
                bf.step(state, users[i % 60])
            torch.cuda.synchronize()
            return (time.perf_counter() - t) / n * 1e3

        print(f"bf16 per-frame step: eager {bench(se):.1f} ms | cuda graph {bench(sg):.1f} ms (budget 80 ms)")


if __name__ == "__main__":
    _self_test()
