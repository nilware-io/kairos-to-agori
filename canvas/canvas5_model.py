"""
canvas5: canvas4 whose mind trunk is the kairos Υ6Φ phone-timing network (pretrained on 435 h of LibriSpeech
phones with real durations and silences), without a cochlea: its input events come from our auditory cortex
(perception CTC on Mimi frames) and from our own thoughts, as in canvas4.

  event -> E_Υ6Φ[proxy ARPAbet unit] + E_new[our token] + E_ch[channel]      (E_new, E_ch zero-init)
  clock -> Υ6Φ builds its clock from durations and silences; we hand it d_i = min(dur_i, Δav_i) and
           γ_i = Δav_i - d_i, so that its clock is the events' availability time (av) and its time-RoPE
           agrees with our readout's.
  trunk -> Υ6Φ Model("akroatis") from ~/.cache/kairos/upsilon6phi/ckpt (10 x 384, 24 index + 8 time pairs)

Greek phones map to the nearest ARPAbet unit (word-initial form kept); letters, digits and punctuation use
<spn> as proxy and are told apart by E_new. MIT license (kairos code imported, not copied).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

import phonetics as P
from canvas4_model import Canvas4Model, MindConfig

KAIROS = Path.home() / "projects/kairos/kairos"
UP6PHI_CKPT = Path.home() / ".cache/kairos/upsilon6phi/ckpt/p2_akroatis_real_b0_s0.pt"

VOWEL = {"a": "AA", "e": "EH", "i": "IY", "o": "AO", "u": "UW"}
CONS = {"p": "P", "t": "T", "k": "K", "b": "B", "d": "D", "g": "G", "f": "F", "v": "V", "th": "TH", "dh": "DH",
        "x": "HH", "gh": "G", "s": "S", "z": "Z", "m": "M", "n": "N", "l": "L", "r": "R", "c": "K", "j": "G",
        "xj": "HH", "ghj": "Y", "nj": "N", "lj": "L", "ts": "CH", "dz": "JH", "ng": "NG"}


def _u6():
    if str(KAIROS) not in sys.path:
        sys.path.insert(0, str(KAIROS))
    import stage_upsilon6phi as U
    return U


def proxy_table() -> torch.Tensor:
    """our token id -> Υ6Φ unit id"""
    U = _u6()
    D = U.data
    lut = torch.full((P.V,), U.SPN, dtype=torch.long)
    lut[P.ID["<pad>"]] = U.PAD
    lut[P.ID["<bos>"]] = U.BOS_REAL
    lut[P.ID["<eos>"]] = U.EOS
    for i in range(P.PH0, P.PH1):
        t = P.TOKENS[i]
        ini, p = t.startswith("^"), t.lstrip("^")
        arpa = VOWEL[p[0]] + p[1] if p[0] in VOWEL and p[-1] in "01" and len(p) == 2 else CONS[p]
        lut[i] = D.phone_id(arpa, ini)
    return lut


class Canvas5Model(Canvas4Model):
    def __init__(self, cfg, mcfg: MindConfig, **kw):
        mcfg.d, mcfg.heads, mcfg.layers = 384, 6, 0          # trunk width; canvas4's own mind layers unused
        super().__init__(cfg, mcfg, **kw)

    def _init(self):
        U = _u6()
        super()._init()
        self.trunk = U.Model("akroatis", cfg=dict(U.CFG))
        # adapter: what the auditory cortex outputs for a heard event (its CTC symbol posteriors and perception
        # state at the frame where the event was complete) -> the trunk's input space (zero-init output)
        from canvas4_model import N_GR, N_PH
        pd = self.mcfg.perc_d
        self.adapter = nn.Sequential(nn.Linear(N_PH + 1 + N_GR + 1 + pd, self.mcfg.d), nn.SiLU(), nn.Linear(self.mcfg.d, self.mcfg.d))
        nn.init.zeros_(self.adapter[2].weight); nn.init.zeros_(self.adapter[2].bias)
        self.new_tok = nn.Embedding(P.V, self.mcfg.d)
        self.new_ch = nn.Embedding(3, self.mcfg.d)
        nn.init.zeros_(self.new_tok.weight); nn.init.zeros_(self.new_ch.weight)
        self.register_buffer("proxy", proxy_table(), persistent=False)

    def load_trunk(self, path=UP6PHI_CKPT):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["family"] == "akroatis", ck["family"]
        res = self.trunk.load_state_dict(ck["state_dict"])
        return ck, res

    def mind_params(self):
        return super().mind_params() + [p for n, p in self.named_parameters() if n.startswith(("trunk.", "new_", "adapter."))]

    def adapt(self, ev):
        """heard events (ch 0 other, 1 self): adapter(cortex symbols at the frame where the event ended)"""
        perc = getattr(self, "_perc", None)
        if perc is None:
            return 0
        from canvas_model import FRAME_S
        f = FRAME_S / self.cfg.rate
        T = perc[0][0].shape[1]
        j = (torch.ceil(ev["t1"] / f).long() - 1).clamp(0, T - 1)              # frame i covers audio up to (i+1)·f
        feats = []
        for c in (0, 1):
            lph, lgr, hid = perc[c]
            x = torch.cat([lph.float().softmax(-1), lgr.float().softmax(-1), hid.float()], -1)   # (B, T, F)
            feats.append(x.gather(1, j[..., None].expand(-1, -1, x.shape[-1])))
        heard = (ev["ch"] < 2) & ev["valid"]
        x = torch.where((ev["ch"] == 0)[..., None], feats[0], feats[1])
        return self.adapter(x.to(self.adapter[0].weight.dtype)) * heard[..., None]

    def mind(self, ev):
        U = _u6()
        tok, valid = ev["tok"], ev["valid"]
        B, N = tok.shape
        av = torch.where(valid, ev["av"].clamp_min(0), torch.zeros_like(ev["av"]))
        av = av.cummax(1).values * valid                                  # non-decreasing clock, 0 on pads
        inc = torch.cat([torch.zeros_like(av[:, :1]), (av[:, 1:] - av[:, :-1]).clamp_min(0)], 1) * valid
        dur = (ev["t1"] - ev["t0"]).clamp_min(0)
        d = torch.minimum(dur, inc)
        ids = torch.where(valid, self.proxy[tok], torch.full_like(tok, U.PAD))
        b = {"ids": ids, "dur": d, "gap": inc - d, "seg": valid.long(),
             "pos": torch.arange(N, device=tok.device)[None].expand(B, -1), "src": torch.ones_like(tok)}
        emb = self.trunk.tok(ids) + self.new_tok(tok) + self.new_ch(ev["ch"]) + self.adapt(ev)
        out = self.trunk(b, emb=emb)
        return self.trunk.ln_f(out["h"])
