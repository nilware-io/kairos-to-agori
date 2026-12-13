"""
canvas6 = canvas5 + an English (ARPAbet, Υ6Φ units) CTC head on the auditory cortex's perception, whose
posteriors also feed the adapter into the Υ6Φ trunk. Training in two stages:

  A (English, LibriSpeech-100, canvas/train_perc6.py): perception CTC on Υ6Φ units for both channels'
    encoders, and "ear only" listening: the trunk gets NO token ids, only adapter(cortex symbols) per MFA
    event, and must predict the next unit (its own pretrained LM head) -> the adapter learns to say in the
    trunk's language what the auditory cortex heard.
  B (Greek dialogs, train_canvas4.py --arch canvas6 --freeze_cortex): canvas5 training from stage A, the
    canvas3 cortex frozen except for to_cortex.

MIT license.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from canvas4_model import N_GR, N_PH
from canvas5_model import Canvas5Model, _u6

N_AR = 143          # Υ6Φ vocabulary; class 0 = <pad> never occurs as a unit -> CTC blank
N_MU = 5            # music tier: blank + ♩ ♪ ♫ ♬ (phonetics.MUSIC; stage E0, canvas/train_perc6.py --music)


class Canvas6Model(Canvas5Model):
    def _init(self):
        super()._init()
        pd, d = self.mcfg.perc_d, self.mcfg.d
        self.perc_ar = nn.ModuleList(nn.Linear(pd, N_AR) for _ in range(2))
        self.perc_mu = nn.ModuleList(nn.Linear(pd, N_MU) for _ in range(2))
        for h in self.perc_mu:                        # starts blank: notes appear only after E0
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias); h.bias.data[0] = 5.0
        self.adapter = nn.Sequential(nn.Linear(N_PH + 1 + N_GR + 1 + N_AR + N_MU + pd, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.adapter[2].weight); nn.init.zeros_(self.adapter[2].bias)

    def mind_params(self):
        return super().mind_params() + [p for n, p in self.named_parameters() if n.startswith(("perc_ar", "perc_mu"))]

    def perceive(self, codes):
        out = super().perceive(codes)
        self._ar = [self.perc_ar[c](x) for c, (_, _, x) in enumerate(out)]
        self._mu = [self.perc_mu[c](x) for c, (_, _, x) in enumerate(out)]
        self._perc = out
        return out

    def perc_feats(self, c: int, perc=None, ar=None, mu=None):
        """(B, T, F) adapter input of channel c: symbol posteriors (Greek phones, letters, ARPAbet, music) + hidden"""
        lph, lgr, hid = (perc or self._perc)[c]
        a, m = (ar or self._ar)[c], (mu or self._mu)[c]
        return torch.cat([lph.float().softmax(-1), lgr.float().softmax(-1), a.float().softmax(-1), m.float().softmax(-1),
                          hid.float()], -1)

    def adapt(self, ev):
        perc = getattr(self, "_perc", None)
        if perc is None:
            return 0
        from canvas_model import FRAME_S
        f = FRAME_S / self.cfg.rate
        T = perc[0][0].shape[1]
        j = (torch.ceil(ev["t1"] / f).long() - 1).clamp(0, T - 1)
        feats = []
        for c in (0, 1):
            x = self.perc_feats(c)
            feats.append(x.gather(1, j[..., None].expand(-1, -1, x.shape[-1])))
        heard = (ev["ch"] < 2) & ev["valid"]
        x = torch.where((ev["ch"] == 0)[..., None], feats[0], feats[1])
        return self.adapter(x.to(self.adapter[0].weight.dtype)) * heard[..., None]

    def listen_ear(self, codes, ev, c: int):
        """stage A: trunk over MFA events of channel c with ids hidden (all <spn>, input = adapter only).
        ev: t0, t1 (B, N) s, valid; index 0 = <bos>. Returns trunk logits (B, N, 143)."""
        U = _u6()
        f = 0.08 / self.cfg.rate
        valid = ev["valid"]
        B, N = valid.shape
        T = self._perc[c][0].shape[1]
        j = (torch.ceil(ev["t1"] / f).long() - 1).clamp(0, T - 1)
        x = self.perc_feats(c)
        x = x.gather(1, j[..., None].expand(-1, -1, x.shape[-1]))
        bos = torch.zeros_like(valid); bos[:, 0] = True
        ids = torch.where(bos, torch.full_like(ev["t1"], U.BOS_REAL, dtype=torch.long),
                          torch.full_like(ev["t1"], U.SPN, dtype=torch.long))
        ids = torch.where(valid, ids, torch.full_like(ids, U.PAD))
        av = (ev["t1"] + self.mcfg.lat) * valid
        av = av.cummax(1).values
        inc = torch.cat([torch.zeros_like(av[:, :1]), (av[:, 1:] - av[:, :-1]).clamp_min(0)], 1) * valid
        d = torch.minimum((ev["t1"] - ev["t0"]).clamp_min(0), inc)
        b = {"ids": ids, "dur": d, "gap": inc - d, "seg": valid.long(),
             "pos": torch.arange(N, device=valid.device)[None].expand(B, -1), "src": torch.ones_like(ids)}
        emb = self.trunk.tok(ids) * bos[..., None] + (self.adapter(x.to(self.adapter[0].weight.dtype))
                                                      + self.new_ch.weight[c]) * (~bos & valid)[..., None]
        return self.trunk(b, emb=emb)["logits"]
