"""canvas5 ckpt -> app/public/assets/canvas5/{model.safetensors (f16), model.json} for the WebGPU port.

model.json = the cortex config (as export_weights.py) + "mind": the mind config, the token list, the token ->
Υ6Φ unit table, the label ranges and the Υ6Φ trunk constants (so the browser needs no python constants).
    .venv/bin/python canvas/web/export_canvas5.py --ckpt runs/canvas5_r2/ckpt_best.pt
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
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
V_CK = ck["model"]["m_tok.weight"].shape[0]     # the checkpoint's vocabulary (175 before the music notes, 179 after)
U = _u6()
skip = ("tgt_self.", "trunk.gamma_head.", "trunk.delta_head.", "m_ch.", "m_dur.", "m_layers.", "m_norm.", "perc_ar.")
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
cfg["mind"] = {
    **mc, "arch": ck.get("arch", "canvas5"),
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
