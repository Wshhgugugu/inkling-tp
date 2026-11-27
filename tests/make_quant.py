"""Quantize the tiny checkpoint's experts into the original formats (NVFP4 for layers < 20, MXFP8 after),
write the quantized checkpoint, and reference logits from transformers on the dequantized weights.
Usage: python tests/make_quant.py TINY_DIR OUT_DIR"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import Inkling2LoopForCausalLM
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

src, out = sys.argv[1], sys.argv[2]
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def q_nvfp4(w):  # w [E, rows, cols]
    E, R, C = w.shape
    amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-8)
    den = torch.tensor([6.0 * 448.0])
    factor = amax / den
    blocks = w.view(E, R, C // 16, 16)
    s = (blocks.abs().amax(-1) / 6.0 / factor[:, None, None]).clamp(min=2 ** -9)
    s8 = s.to(torch.float8_e4m3fn)
    scaled = blocks / (s8.float()[..., None] * factor[:, None, None, None])
    mag = (scaled.abs()[..., None] - E2M1).abs().argmin(-1)
    code = (mag | ((scaled < 0).long() << 3)).view(E, R, C)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, s8, amax.float(), den


def q_mxfp8(w):
    E, R, C = w.shape
    blocks = w.view(E, R, C // 32, 32)
    e = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp(min=1e-30) / 448.0)).clamp(-127, 127)
    vals = (blocks / torch.exp2(e)[..., None]).to(torch.float8_e4m3fn).view(E, R, C)
    return vals, (e + 127).to(torch.uint8)


class FakeModel:
    def get_parameter(self, name):
        return torch.zeros(1, dtype=torch.float32)


sd = load_file(os.path.join(src, "model.safetensors"))
quant, dense = dict(sd), dict(sd)
deq = Inkling2LoopDequantizeExperts()
for k in list(sd):
    if not k.endswith(("experts.w13_weight", "experts.w2_weight")):
        continue
    L = int(k.split(".layers.")[1].split(".")[0])
    w = sd[k].float()
    if L < 20:
        packed, s8, amax, den = q_nvfp4(w)
        quant[k], quant[k + "_scale"], quant[k + "_amax"], quant[k + "_outer_scale_denominator"] = packed, s8, amax, den
        srcs = [k, k + "_scale", k + "_amax", k + "_outer_scale_denominator"]
        inp = {k: packed, k + "_scale": s8, k + "_amax": amax, k + "_outer_scale_denominator": den}
    else:
        vals, e = q_mxfp8(w)
        quant[k], quant[k + "_scale"] = vals, e
        srcs = [k, k + "_scale", k + "_amax", k + "_outer_scale_denominator"]
        inp = {k: vals, k + "_scale": e}
    res = deq.convert(inp, srcs, ["t"], model=FakeModel(), full_layer_name="x")
    dense[k] = res["t"].float()
    print(f"layer {L} {k.split('.')[-1]}: max|w - deq| {(dense[k] - w).abs().max():.3f} (max|w| {w.abs().max():.3f})")
for d, tensors in ((out, quant), (out + "_dense", dense)):
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith(".json"):
            shutil.copy(os.path.join(src, f), d)
    save_file(tensors, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
ref = torch.load(os.path.join(src, "ref.pt"))
model = Inkling2LoopForCausalLM.from_pretrained(out + "_dense", dtype=torch.float32).eval()
model.config._attn_implementation = "eager"
with torch.no_grad():
    logits = model(input_ids=ref["ids"][None]).logits[0]
torch.save({"ids": ref["ids"], "logits": logits}, os.path.join(out, "ref.pt"))
print("quantized checkpoint + reference written; logits shift from dense model:",
      (logits - ref["logits"]).abs().max().item())
