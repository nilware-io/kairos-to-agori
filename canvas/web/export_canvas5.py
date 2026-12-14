"""canvas5 ckpt -> app/public/assets/canvas5/{model.safetensors (f16), model.json} for the WebGPU port.

model.json = the cortex config (as export_weights.py) + "mind": the mind config, the token list, the token ->
Υ6Φ unit table, the label ranges and the Υ6Φ trunk constants (so the browser needs no python constants).
    .venv/bin/python canvas/web/export_canvas5.py --ckpt runs/canvas5_r2/ckpt_best.pt

canvas6 (to-agori-r6 previews): the ear (perception + ARPAbet + music tiers), adapter and trunk of a canvas6
checkpoint, on the cortex of --cortex (default canvas3_r2: the voice), with --to_cortex 0 = the mind does not
drive the voice yet (stage B trains that). model.json gets arch "canvas6", N_AR, N_MU, MU0.
    .venv/bin/python canvas/web/export_canvas5.py --ckpt runs/canvas6_E0/ckpt_last.pt --cortex runs/canvas3_r2/ckpt_best.pt \
        --out canvas/web/app/public/assets/r6pre0
"""
import argparse, json, math, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "canvas"))
import phonetics as P  # noqa: E402
from canvas4_model import N_GR, N_PH  # noqa: E402
from canvas5_model import _u6, proxy_table  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=str(ROOT / "runs/canvas5_r2/ckpt_best.pt"))
p.add_argument("--out", default=str(Path(__file__).parent / "app/public/assets/canvas5"))
p.add_argument("--cortex", default="", help="canvas6: take the cortex (all non-mind tensors) from this checkpoint")
p.add_argument("--to_cortex", type=float, default=0.0, help="canvas6 + --cortex: scale of the mind -> cortex readout (0 = voice of the cortex alone)")
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
ARCH = ck.get("arch", "canvas5")
# train_perc6.py --probe: a training-side capacity probe (Greek reader only; "codes" reads its own code embedding,
# probe_enc, which the WebGPU engine does not have). The ear's size itself (perc_d, perc_layers) comes from ck["mind"].
assert not ck.get("probe"), f"{a.ckpt} is a train_perc6.py --probe {ck['probe']} checkpoint: not exportable"
if a.cortex:
    cx = torch.load(a.cortex, map_location="cpu", weights_only=False)
    mind = ("perc", "m_", "r_", "to_cortex", "t_", "trunk.", "new_", "adapter.")
    sd = dict(ck["model"])
    n = 0
    for k, v in cx["model"].items():
        if not k.startswith(mind) and k in sd:
            assert sd[k].shape == v.shape, (k, sd[k].shape, v.shape)
            sd[k] = v; n += 1
    sd["to_cortex.weight"] = sd["to_cortex.weight"] * a.to_cortex
    ck = {**ck, "model": sd, "silence_frame": cx["silence_frame"]}
    print(f"cortex from {a.cortex}: {n} tensors; to_cortex x {a.to_cortex}")
V_CK = ck["model"]["m_tok.weight"].shape[0]     # the checkpoint's vocabulary (175 before the music notes, 179 after)
U = _u6()
skip = ("tgt_self.", "trunk.gamma_head.", "trunk.delta_head.", "m_ch.", "m_dur.", "m_layers.", "m_norm.") + (() if ARCH == "canvas6" else ("perc_ar.",))
out = {}
for k, v in ck["model"].items():
    k = k.replace("_orig_mod.", "")
    if k.startswith(skip) or k == "silence_keys" or not torch.is_floating_point(v) and k != "silence_frame":
        continue
    if k.startswith("trunk.") and k.split(".")[1] in ("idx_freq", "time_freq", "omega", "mu_ln", "mu_z_all", "mu_zg", "initial", "class_of"):
        continue
    out[k] = (v.float() if k in ("silence_frame", "trunk.mu_z") else v.half()).contiguous()
o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
save_file(out, o / "model.safetensors")
cfg = dict(ck["config"]); cfg["step"] = ck["step"]
mc = dict(ck["mind"])
from canvas6_model import N_AR, N_MU  # noqa: E402
cfg["mind"] = {
    **mc, "arch": ARCH, "N_AR": N_AR if ARCH == "canvas6" else 0, "N_MU": N_MU if ARCH == "canvas6" else 0, "MU0": P.MU0,
    "tokens": P.TOKENS[:V_CK], "V": V_CK, "PH0": P.PH0, "GR0": P.GR0, "N_PH": N_PH, "N_GR": N_GR,
    "specials": {k: P.ID[k] for k in ("<pad>", "<bos>", "<eos>", "<unk>", "<mask>")},
    "proxy": proxy_table()[:V_CK].tolist(),
    "trunk": {"d": U.CFG["d"], "L": U.CFG["L"], "H": U.CFG["H"], "head_dim": U.HEAD_DIM, "n_idx": U.N_IDX,
              "time_periods": list(U.TIME_PERIODS), "phi_periods": list(U.PHI_PERIODS), "tau_scale": U.TAU_SCALE,
              "z_unit": U.Z_UNIT, "SPN": U.SPN, "PAD": U.PAD, "BOS_REAL": U.BOS_REAL, "ctx": U.CTX},
    "mrope_time_periods": torch.logspace(math.log10(0.05), math.log10(50.0), 8, dtype=torch.float64).tolist(),
    "m_sched": [mc["m_min"] + (mc["m_max"] - mc["m_min"]) * (k / max(1, mc["K"] - 1)) ** mc["m_rho"] for k in range(mc["K"])],
}
(o / "model.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
print(f"exported step {ck['step']}: {sum(v.numel() for v in out.values())/1e6:.2f}M values -> {o}")
