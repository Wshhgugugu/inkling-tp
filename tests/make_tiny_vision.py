"""Tiny random Inkling2Loop model WITH the vision encoder, saved in the original checkpoint layout, two test images and
the transformers reference (image features, logits, greedy continuation). Usage: python tests/make_tiny_vision.py OUT"""
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, Inkling2LoopTextConfig
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp.vision import preprocess  # noqa: E402

out = sys.argv[1]
torch.manual_seed(0)
IMG = 297
text = Inkling2LoopTextConfig(
    vocab_size=320, unpadded_vocab_size=300, hidden_size=64, num_hidden_layers=24,
    num_attention_heads=6, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=6, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=8, log_scaling_n_floor=4, log_scaling_alpha=0.3,
    n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, route_scale=2.5,
    qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0, mlp_gate_softcap=1.5, mlp_up_softcap=2.0,
    final_logit_softcapping=5.0, loop_gate_rank=8, eos_token_id=299,
)
vision = Inkling2VisionConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, native_patch_size=20,
                              adapter_merge_size=2, posemb_grid_size=8, projection_hidden_dim=48, text_hidden_size=64,
                              mlp_ratio=4.0, layer_norm_eps=1e-5)
cfg = Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=IMG, eos_token_id=299)
cfg._attn_implementation = "eager"
cfg.text_config._attn_implementation = "eager"
cfg.vision_config._attn_implementation = "eager"
model = Inkling2LoopForConditionalGeneration(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.copy_((1 if name.endswith("weight") else 0) + 0.3 * torch.randn_like(p))
        elif name.endswith(".scale"):
            p.copy_(1 + 0.3 * torch.randn_like(p))
        elif "lambda" in name:
            p.copy_(0.5 + 0.3 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * (0.5 / max(1, p.shape[-1]) ** 0.5) * 2)
    for name, b in model.named_buffers():
        if "e_score_correction_bias" in name:
            b.copy_(0.1 * torch.randn_like(b))

rng = np.random.default_rng(0)
a = rng.integers(0, 256, (70, 90, 4), dtype=np.uint8)  # transparent, 2x3 tiles, padded
a[..., 3] = np.linspace(0, 255, 90, dtype=np.uint8)[None, :]
b = rng.integers(0, 256, (50, 45, 3), dtype=np.uint8)  # RGB, 2x2 tiles
pngs = []
for arr in (a, b):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    pngs.append(buf.getvalue())
procs = [preprocess(p) for p in pngs]
px = torch.cat([p[0] for p in procs])
grid = torch.tensor([[1, r, c] for _, r, c in procs])
ids = [10, 11, 12] + [IMG] * (procs[0][1] * procs[0][2]) + [13, 14] + [IMG] * (procs[1][1] * procs[1][2]) + [15, 16, 17]
with torch.no_grad():
    feats = torch.cat(model.model.get_image_features(px, grid, return_dict=True).pooler_output)
    logits = model(input_ids=torch.tensor([ids]), pixel_values=px, image_grid_thw=grid).logits[0]
    x, gen = torch.tensor([ids]), []
    for _ in range(6):  # greedy, recomputing the whole prefix
        nxt = model(input_ids=x, pixel_values=px, image_grid_thw=grid).logits[0, -1].argmax().item()
        gen.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]])], 1)
os.makedirs(out, exist_ok=True)
model.save_pretrained(out)
torch.save({"ids": ids, "pngs": pngs, "px": px, "grid": grid, "feats": feats, "logits": logits, "greedy": gen},
           os.path.join(out, "ref_vision.pt"))
from safetensors import safe_open  # noqa: E402
f = [n for n in os.listdir(out) if n.endswith(".safetensors")][0]
with safe_open(os.path.join(out, f), "pt") as h:
    keys = sorted(h.keys())
print(len(keys), "keys;", sum(k.startswith("model.visual.") for k in keys), "vision;",
      [k for k in keys if k.startswith("model.visual.") and ".layers." not in k])
print("tiles", [(r, c) for _, r, c in procs], "ids", len(ids), "greedy", gen)
