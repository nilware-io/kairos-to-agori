"""Core ML (Neural Engine) export of Mimi's SEANet halves for the native kairos app (CoreMLMimi in the kairos package).

The streaming conv stacks are the bulk of Mimi's work and map well onto the ANE; the transformers, the
replicate-padded downsample / depthwise upsample and the RVQ stay on MLX. One prediction per 80 ms window;
the conv histories / transposed-conv overlaps are explicit inputs and outputs (s<i> -> n<i>), fp16 like the
ANE itself. Semantics follow canvas/web/gpu/mimi.ts (StreamConv / StreamConvTr):

  encoder: pcm (1, 1, 1920)            -> pre (1, 512, 2)   [conv0, 4 x (resblock, downsample conv), elu, conv]
  decoder: x (1, 512, 2) [after the decoder transformer] -> pcm (1, 1, 1920)

CPU only (no GPU here):  python export_coreml_mimi.py <mimi.safetensors> <out dir> [fp16|fp32]
fp16 (default): mimi_enc / mimi_dec, for the Neural Engine. fp32: mimi_enc32 / mimi_dec32, fp32 compute and
I/O, for Core ML on the CPU (the ANE runs fp16 only).
MIT license.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.set_grad_enabled(False)
RATIOS = [8, 6, 5, 4]


class SConv(torch.nn.Module):
    """streaming causal conv1d: y = conv([hist | x]); new hist = last hl samples of [hist | x]"""

    def __init__(self, sd, name, stride=1):
        super().__init__()
        self.w = torch.nn.Parameter(sd[name + ".weight"].float(), requires_grad=False)
        b = sd.get(name + ".bias")
        self.b = torch.nn.Parameter(b.float(), requires_grad=False) if b is not None else None
        self.cin, self.k, self.stride = self.w.shape[1], self.w.shape[2], stride
        self.hl = self.k - stride

    def forward(self, x, hist):
        full = torch.cat([hist, x], dim=2) if self.hl > 0 else x
        y = F.conv1d(full, self.w, self.b, stride=self.stride)
        return y, (full[:, :, -self.hl:] if self.hl > 0 else None)


class SConvTr(torch.nn.Module):
    """streaming conv-transpose1d: first l*s outputs (+ previous overlap, + bias); new overlap = the tail (no bias)"""

    def __init__(self, sd, name, stride):
        super().__init__()
        self.w = torch.nn.Parameter(sd[name + ".weight"].float(), requires_grad=False)
        self.b = torch.nn.Parameter(sd[name + ".bias"].float(), requires_grad=False)
        self.cout, self.k, self.s = self.w.shape[1], self.w.shape[2], stride
        self.ol = self.k - stride

    def forward(self, x, ov):
        full = F.conv_transpose1d(x, self.w, None, stride=self.s)     # length l*s + ol
        y = full[:, :, :-self.ol]
        y = torch.cat([y[:, :, :self.ol] + ov, y[:, :, self.ol:]], dim=2) + self.b[None, :, None]
        return y, full[:, :, -self.ol:]


class Res(torch.nn.Module):
    def __init__(self, sd, name):
        super().__init__()
        self.c1, self.c2 = SConv(sd, name + ".block.1.conv"), SConv(sd, name + ".block.3.conv")

    def forward(self, x, h):
        y, h1 = self.c1(F.elu(x), h)
        y, _ = self.c2(F.elu(y), None)
        return x + y, h1


class Encoder(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.conv0 = SConv(sd, "encoder.layers.0.conv")
        self.res, self.down = torch.nn.ModuleList(), torch.nn.ModuleList()
        li = 1
        for r in reversed(RATIOS):
            self.res.append(Res(sd, f"encoder.layers.{li}"))
            self.down.append(SConv(sd, f"encoder.layers.{li + 2}.conv", stride=r))
            li += 3
        self.out = SConv(sd, f"encoder.layers.{li + 1}.conv")

    def states(self):     # (name, shape) of every history, in order
        s = [("conv0", (1, 1, self.conv0.hl))]
        for i, (r, d) in enumerate(zip(self.res, self.down)):
            s += [(f"res{i}", (1, r.c1.cin, r.c1.hl)), (f"down{i}", (1, d.cin, d.hl))]
        return s + [("out", (1, self.out.cin, self.out.hl))]

    def forward(self, pcm, *st):
        st, new = list(st), []
        x, h = self.conv0(pcm, st.pop(0)); new.append(h)
        for r, d in zip(self.res, self.down):
            x, h = r(x, st.pop(0)); new.append(h)
            x, h = d(F.elu(x), st.pop(0)); new.append(h)
        x, h = self.out(F.elu(x), st.pop(0)); new.append(h)
        return (x, *new)


class Decoder(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.conv0 = SConv(sd, "decoder.layers.0.conv")
        self.up, self.res = torch.nn.ModuleList(), torch.nn.ModuleList()
        li = 1
        for r in RATIOS:
            self.up.append(SConvTr(sd, f"decoder.layers.{li + 1}.conv", r))
            self.res.append(Res(sd, f"decoder.layers.{li + 2}"))
            li += 3
        self.out = SConv(sd, f"decoder.layers.{li + 1}.conv")

    def states(self):
        s = [("conv0", (1, self.conv0.cin, self.conv0.hl))]
        for i, (u, r) in enumerate(zip(self.up, self.res)):
            s += [(f"up{i}", (1, u.cout, u.ol)), (f"res{i}", (1, r.c1.cin, r.c1.hl))]
        return s + [("out", (1, self.out.cin, self.out.hl))]

    def forward(self, x, *st):
        st, new = list(st), []
        x, h = self.conv0(x, st.pop(0)); new.append(h)
        for u, r in zip(self.up, self.res):
            x, h = u(F.elu(x), st.pop(0)); new.append(h)
            x, h = r(x, st.pop(0)); new.append(h)
        x, h = self.out(F.elu(x), st.pop(0)); new.append(h)
        return (x, *new)


def export(mod, inp_name, inp_shape, out_name, path, fp32=False):
    import coremltools as ct
    sts = mod.states()
    ex = [torch.zeros(inp_shape)] + [torch.zeros(s) for _, s in sts]
    tr = torch.jit.trace(mod.eval(), tuple(ex))
    dt = np.float32 if fp32 else np.float16
    inputs = [ct.TensorType(name=inp_name, shape=inp_shape, dtype=dt)] + \
             [ct.TensorType(name=f"s{i}", shape=s, dtype=dt) for i, (_, s) in enumerate(sts)]
    outputs = [ct.TensorType(name=out_name, dtype=dt)] + [ct.TensorType(name=f"n{i}", dtype=dt) for i in range(len(sts))]
    m = ct.convert(tr, inputs=inputs, outputs=outputs, convert_to="mlprogram",
                   compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.iOS18)
    m.short_description = "Mimi SEANet (streaming, explicit state) for kairos; Mimi weights: kyutai, CC-BY 4.0"
    m.save(str(path))
    return [{"name": f"s{i}", "out": f"n{i}", "shape": list(s), "what": n} for i, (n, s) in enumerate(sts)]


if __name__ == "__main__":
    sd = load_file(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    enc, dec = Encoder(sd), Decoder(sd)
    # self-check of the streaming semantics in fp32 against a full (non-streaming) causal run of 3 windows
    x = torch.randn(1, 1, 1920 * 3) * 0.1
    st = [torch.zeros(s) for _, s in enc.states()]
    ys = []
    for i in range(3):
        y, *st = enc(x[:, :, i * 1920:(i + 1) * 1920], *st)
        ys.append(y)
    y3, *_ = enc(x, *[torch.zeros(s) for _, s in enc.states()])
    print("encoder streaming vs whole:", float((torch.cat(ys, 2) - y3).abs().max()))
    fp32 = len(sys.argv) > 3 and sys.argv[3] == "fp32"
    sfx = "32" if fp32 else ""
    meta = {"encoder": export(enc, "pcm", (1, 1, 1920), "pre", out / f"mimi_enc{sfx}.mlpackage", fp32),
            "decoder": export(dec, "x", (1, 512, 2), "pcm", out / f"mimi_dec{sfx}.mlpackage", fp32)}
    (out / f"mimi_coreml{sfx}.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out)
