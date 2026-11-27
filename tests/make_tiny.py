"""Build a tiny random Inkling2Loop text model with transformers, save it in the original checkpoint layout,
and record reference logits. Usage: python tests/make_tiny.py OUT_DIR"""
import json
import os
import sys

import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

out = sys.argv[1]
torch.manual_seed(0)
cfg = Inkling2LoopTextConfig(
    vocab_size=320, unpadded_vocab_size=300, hidden_size=64, num_hidden_layers=24,
    num_attention_heads=6, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=6, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=8, log_scaling_n_floor=4, log_scaling_alpha=0.3,
    n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=int(os.environ.get("TINY_I", "32")), route_scale=2.5,
    qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=2.0, mlp_gate_softcap=1.5, mlp_up_softcap=2.0,
    final_logit_softcapping=5.0, loop_gate_rank=8, eos_token_id=299,
)
cfg._attn_implementation = "eager"
model = Inkling2LoopForCausalLM(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.copy_(1 + 0.3 * torch.randn_like(p))
        elif name.endswith(".scale"):
            p.copy_(1 + 0.3 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * (0.5 / max(1, p.shape[-1]) ** 0.5) * 2)
    for name, b in model.named_buffers():
        if "e_score_correction_bias" in name:
            b.copy_(0.1 * torch.randn_like(b))
ids = torch.randint(0, 300, (1, 21))
with torch.no_grad():
    full = model(input_ids=ids).logits[0]
    # incremental with transformers' own cache: prefill 13, then one token at a time
    o = model(input_ids=ids[:, :13], use_cache=True)
    cache, steps = o.cache, [o.logits[0]]
    for t in range(13, 21):
        o = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
        cache = o.cache
        steps.append(o.logits[0])
    inc = torch.cat(steps)
print("transformers full vs incremental max diff:", (full - inc).abs().max().item())
os.makedirs(out, exist_ok=True)
model.save_pretrained(out)
torch.save({"ids": ids[0], "logits": full}, os.path.join(out, "ref.pt"))
from safetensors import safe_open
files = [f for f in os.listdir(out) if f.endswith(".safetensors")]
with safe_open(os.path.join(out, files[0]), "pt") as f:
    keys = sorted(f.keys())
print(len(keys), "keys; sample:")
for k in keys:
    if ".layers.6." in k or ".layers.5." in k or "layers" not in k:
        with safe_open(os.path.join(out, files[0]), "pt") as f:
            print("  ", k, tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype())
