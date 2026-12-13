"""
Load checkpoints made before a vocabulary or adapter extension into the current model.

- Vocabulary 175 -> 179 (music notes ♩ ♪ ♫ ♬ appended at ids 175-178, phonetics.MUSIC): every tensor whose first
  dimension is V_old (+ k extra rows, e.g. the bridge reader's trailing "nothing" class) gets the new rows inserted
  at index V_old: embeddings take the mean of the existing rows (or zeros where the table is zero-initialised by
  design, like canvas5's new_tok), output layers zero weights and the minimum existing bias (new symbols start
  unlikely and learn from data).
- canvas6 adapter input: columns inserted with zeros where the model's input grew (ARPAbet posteriors after the
  canvas5 adapter, music-tier posteriors after canvas6 stage A), so the adapter's output is unchanged at load.
MIT license.
"""
from __future__ import annotations

import torch

import phonetics as P


def upgrade(sd: dict, model: torch.nn.Module, verbose=True) -> dict:
    cur = model.state_dict()
    out, done = dict(sd), []
    dv = P.V - P.V_OLD
    for k, w in sd.items():
        if k not in cur or not torch.is_tensor(w) or cur[k].shape == w.shape:
            continue
        want = cur[k].shape
        if k == "adapter.0.weight" and w.shape[0] == want[0] and w.shape[1] < want[1]:
            out[k] = _adapter_cols(w, want[1]); done.append(f"{k} cols {w.shape[1]}->{want[1]}")
            continue
        if w.dim() >= 1 and w.shape[1:] == want[1:] and want[0] - w.shape[0] == dv and w.shape[0] >= P.V_OLD:
            new = torch.zeros((dv,) + tuple(w.shape[1:]), dtype=w.dtype)
            if k.endswith("bias"):
                new += w[: P.V_OLD].min()
            elif _is_embedding(model, k) and w[: P.V_OLD].abs().sum() > 0:
                new += w[: P.V_OLD].mean(0, keepdim=True)
            out[k] = torch.cat([w[: P.V_OLD], new, w[P.V_OLD:]], 0); done.append(f"{k} rows {w.shape[0]}->{want[0]}")
    if verbose and done:
        print("vocab_upgrade:", "; ".join(done))
    return out


def _is_embedding(model, key):
    mod = model
    for part in key.split(".")[:-1]:
        mod = getattr(mod, part, None) if not part.isdigit() else mod[int(part)]
        if mod is None:
            return False
    return isinstance(mod, torch.nn.Embedding)


def _adapter_cols(w, n_in):
    """canvas5 (ph, gr, hid) or canvas6-A (ph, gr, ar, hid) -> canvas6 (ph, gr, ar, mu, hid): zero columns"""
    from canvas4_model import N_GR, N_PH
    from canvas6_model import N_AR, N_MU
    k = N_PH + 1 + N_GR + 1
    pd = n_in - k - N_AR - N_MU
    ph_gr, rest = w[:, :k], w[:, k:]
    z = lambda n: w.new_zeros(w.shape[0], n)  # noqa: E731
    if rest.shape[1] == pd:                       # canvas5
        return torch.cat([ph_gr, z(N_AR), z(N_MU), rest], 1)
    if rest.shape[1] == N_AR + pd:                # canvas6 stage A
        return torch.cat([ph_gr, rest[:, :N_AR], z(N_MU), rest[:, N_AR:]], 1)
    raise ValueError(f"adapter input {w.shape[1]} -> {n_in}: unknown layout")
