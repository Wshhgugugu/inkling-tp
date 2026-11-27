"""Add a random draft model (mtp.safetensors + mtp_config) to a tiny checkpoint made by make_tiny.py, with the
official tensor names and layout. Usage: python tests/make_tiny_mtp.py TINY_DIR"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

d = sys.argv[1]
cfg_path = os.path.join(d, "config.json")
c = json.load(open(cfg_path))
t = c.get("text_config", c)
H, V = t["hidden_size"], t["vocab_size"]
mtp = {"hidden_size": H, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
       "intermediate_size": 96, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "local_layer_ids": [0, 2],
       "sliding_window_size": 6, "block_size": 8, "markov_rank": 16, "markov_head_type": "rnn_hidden",
       "target_layer_ids": [5, 23, 41, 48]}
c["mtp_config"] = mtp
json.dump(c, open(cfg_path, "w"), indent=1)
g = torch.Generator().manual_seed(1)
r = lambda *s, sc=None: (torch.randn(*s, generator=g) * (sc if sc is not None else s[-1] ** -0.5)).to(torch.bfloat16)  # noqa: E731
one = lambda n: (1 + 0.2 * torch.randn(n, generator=g)).to(torch.bfloat16)  # noqa: E731
nh, nkv, hd, I, R = 4, 2, 16, 96, 16
w = {"fuse_weight": r(4, 4, sc=1.0), "mask_embed": r(H, sc=1.0), "norm.weight": one(H)}
for i in range(3):
    p, a = f"layers.{i}.", f"layers.{i}.self_attn."
    w.update({p + "dflare_norm.weight": one(H), p + "input_layernorm.weight": one(H),
              p + "post_attention_layernorm.weight": one(H), p + "mlp.gate_proj.weight": r(I, H),
              p + "mlp.up_proj.weight": r(I, H), p + "mlp.down_proj.weight": r(H, I),
              a + "q_proj.weight": r(nh * hd, H), a + "k_proj.weight": r(nkv * hd, H),
              a + "v_proj.weight": r(nkv * hd, H), a + "o_proj.weight": r(H, nh * hd),
              a + "k_proj_ctx.weight": r(nkv * hd, H), a + "v_proj_ctx.weight": r(nkv * hd, H),
              a + "q_norm.weight": one(hd), a + "k_norm.weight": one(hd), a + "k_norm_ctx.weight": one(hd)})
m = "markov_head."
w.update({m + "dflare_norm.weight": one(H), m + "markov_w1.weight": r(V, R, sc=1.0),
          m + "rnn_proj.weight": r(3 * R, 2 * R + 2 * H), m + "rnn_proj.bias": r(3 * R, sc=0.1),
          m + "hidden_out.weight": r(H, R), m + "hidden_out.bias": r(H, sc=0.1)})
save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(d, "mtp.safetensors"))
print("wrote", len(w), "draft tensors to", d)
