"""Reference (plain PyTorch, one device) implementation of Inkling 2's draft model ("DSpark", mtp.safetensors), as
in llama.cpp's graph_inkling2 (unslothai/llama.cpp PR 390, ggml-org/llama.cpp PR 32218).

The draft reads target features of every committed token: the inputs of layer visits target_layer_ids[:-1] (visits
count the looped layers, 48 in all) and the final normed hidden state (the last id equals the visit count).

* context (per committed position q): for draft layer l, ctx = rms(sum_t softmax(fuse[l])_t F_q[t]) * dflare_norm_l;
  K_ctx = rope(rms_head(Wk_ctx ctx) * k_norm_ctx), V_ctx = Wv_ctx ctx go to layer l's draft KV cache at q.
  f_rnn_q = rms(sum_t softmax(fuse[3])_t F_q[t]) * markov_head.dflare_norm conditions the recurrent head.
* draft (anchor token a at position p = the last sampled token, not yet run through the target): a block of 8 rows
  [rms(embed[a]) * embed_norm, mask_embed x 7] at positions p..p+7 runs through 3 layers (GQA attention with q/k
  head norms and NeoX RoPE over the context cache plus the whole block, non-causal; the sliding layers see the 1024
  context positions before p; SwiGLU MLP), then the final norm: hidden rows c_0..c_7.
* recurrent head, for i = 1..7: joint = [state, W1[prev], c_i, f_rnn_{p-1}] -> rnn_proj (gate, candidate, latent),
  state = cand + gate * (state - cand), logits_i = softcap(unembed (c_i + hidden_out tanh(latent)), 30), prev =
  first argmax. The 7 tokens are the draft for positions p+1..p+7.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F


def rms(x, w=None, eps=1e-6):
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope_neox(x, pos, theta):
    """x [..., T, heads, hd], pos [T] -> rotate (x[:hd/2], x[hd/2:]) pairs (NeoX / HF rotate_half)."""
    hd = x.shape[-1]
    inv = theta ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float64) / hd)
    ang = pos.to(torch.float64)[:, None] * inv[None]  # [T, hd/2]
    cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    a, b = x[..., : hd // 2], x[..., hd // 2:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class DSparkRef:
    def __init__(self, model_dir, device="cuda", dtype=torch.float32, unembed_dtype=torch.float16):
        from safetensors import safe_open
        from .engine import Cfg
        top = json.load(open(os.path.join(model_dir, "config.json")))
        text, c = top.get("text_config", top), top["mtp_config"]
        n_visits = Cfg.load(model_dir).n_apps  # layer visits of the looped target
        self.targets = list(c["target_layer_ids"])
        assert self.targets[-1] == n_visits and c["block_size"] == 8 and c["markov_head_type"] == "rnn_hidden"
        self.tap_visits = tuple(self.targets[:-1])
        self.dev, self.dt = torch.device(device), dtype
        self.H, self.nh, self.nkv, self.hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], \
            c["head_dim"]
        self.nl, self.block, self.rank = c["num_hidden_layers"], c["block_size"], c["markov_rank"]
        self.window, self.local = c["sliding_window_size"], set(c["local_layer_ids"])
        self.theta, self.eps = float(c.get("rope_theta", 1e6)), float(c.get("rms_norm_eps", 1e-6))
        self.cap = float(text["final_logit_softcapping"])
        self.V = text.get("unpadded_vocab_size", text["vocab_size"])
        self.teps = float(text.get("rms_norm_eps", 1e-6))
        f = safe_open(os.path.join(model_dir, "mtp.safetensors"), framework="pt", device="cpu")
        g = lambda n, dt=None: f.get_tensor(n).to(device=self.dev, dtype=dt or self.dt)  # noqa: E731
        self.fuse = torch.softmax(f.get_tensor("fuse_weight").float(), dim=-1).to(self.dev)  # [rows, taps]
        assert self.fuse.shape == (self.nl + 1, len(self.targets))
        self.mask = g("mask_embed")
        self.out_norm = g("norm.weight")
        self.L = []
        for i in range(self.nl):
            p = f"layers.{i}."
            a = p + "self_attn."
            self.L.append({k: g(n) for k, n in (
                ("dflare", p + "dflare_norm.weight"), ("attn_norm", p + "input_layernorm.weight"),
                ("ffn_norm", p + "post_attention_layernorm.weight"), ("wq", a + "q_proj.weight"),
                ("wk", a + "k_proj.weight"), ("wv", a + "v_proj.weight"), ("wo", a + "o_proj.weight"),
                ("wk_ctx", a + "k_proj_ctx.weight"), ("wv_ctx", a + "v_proj_ctx.weight"),
                ("q_norm", a + "q_norm.weight"), ("k_norm", a + "k_norm.weight"),
                ("k_norm_ctx", a + "k_norm_ctx.weight"), ("gate", p + "mlp.gate_proj.weight"),
                ("up", p + "mlp.up_proj.weight"), ("down", p + "mlp.down_proj.weight"))})
        mh = "markov_head."
        self.rnn_norm = g(mh + "dflare_norm.weight")
        self.w1 = g(mh + "markov_w1.weight", torch.float32)  # [vocab padded, rank]
        self.rnn_w, self.rnn_b = g(mh + "rnn_proj.weight"), g(mh + "rnn_proj.bias")
        self.ho_w, self.ho_b = g(mh + "hidden_out.weight"), g(mh + "hidden_out.bias")
        assert self.rnn_w.shape == (3 * self.rank, 2 * self.rank + 2 * self.H)
        # target pieces: token embedding + its norm, unembedding (lm head)
        from .engine import Checkpoint
        ck = Checkpoint(model_dir)
        P = "model.llm."
        self.embed = ck.get(P + "embed.weight")[: self.V].to(self.dev, torch.float16)
        self.embed_norm = ck.get(P + "embed_norm.weight").to(self.dev, torch.float32)
        self.unembed = ck.get(P + "unembed.weight")[: self.V].to(self.dev, unembed_dtype)
        self.M = None  # low-rank form of the head's correction: unembed @ hidden_out [V, rank], unembed @ b [V]

    # ------------------------------------------------------------------------------------------------- context
    @torch.no_grad()
    def context(self, feats, pos):
        """feats [N, ntaps, H] target features of positions pos [N] -> per layer (K [N, nkv, hd], V), f_rnn [N, H]."""
        feats = feats.to(self.dev, torch.float32)
        pos = torch.as_tensor(pos, device=self.dev)
        N = feats.shape[0]
        kv = []
        for i, l in enumerate(self.L):
            ctx = rms(torch.einsum("nth,t->nh", feats, self.fuse[i]), l["dflare"].float(), self.eps).to(self.dt)
            k = (ctx @ l["wk_ctx"].T).view(N, self.nkv, self.hd)
            k = rope_neox(rms(k, l["k_norm_ctx"].float(), self.eps), pos, self.theta)
            v = (ctx @ l["wv_ctx"].T).view(N, self.nkv, self.hd).float()
            kv.append((k, v))
        f_rnn = rms(torch.einsum("nth,t->nh", feats, self.fuse[self.nl]), self.rnn_norm.float(), self.eps)
        return kv, f_rnn

    # ------------------------------------------------------------------------------------------------- draft
    @torch.no_grad()
    def backbone(self, anchor, p, kv):
        """Hidden rows [8, H] (after the final norm) of the block at positions p..p+7; kv: context caches indexed by
        position (rows >= p are ignored)."""
        B, H = self.block, self.H
        e = rms(self.embed[anchor].float()[None], self.embed_norm, self.teps)
        x = torch.cat([e, self.mask.float()[None].expand(B - 1, H)]).float()
        pos = torch.arange(p, p + B, device=self.dev)
        G = self.nh // self.nkv
        for i, l in enumerate(self.L):
            h = rms(x, l["attn_norm"].float(), self.eps).to(self.dt)
            q = rope_neox(rms((h @ l["wq"].T).view(B, self.nh, self.hd), l["q_norm"].float(), self.eps), pos,
                          self.theta)
            k = rope_neox(rms((h @ l["wk"].T).view(B, self.nkv, self.hd), l["k_norm"].float(), self.eps), pos,
                          self.theta)
            v = (h @ l["wv"].T).view(B, self.nkv, self.hd).float()
            lo = max(0, p - self.window) if i in self.local else 0
            K = torch.cat([kv[i][0][lo:p].float(), k])
            Vv = torch.cat([kv[i][1][lo:p].float(), v])
            Kg, Vg = K.repeat_interleave(G, dim=1), Vv.repeat_interleave(G, dim=1)  # [Lk, nh, hd]
            s = torch.einsum("bhd,khd->hbk", q, Kg) / math.sqrt(self.hd)
            o = torch.einsum("hbk,khd->bhd", torch.softmax(s, dim=-1), Vg).reshape(B, self.nh * self.hd)
            x = x + (o.to(self.dt) @ l["wo"].T).float()
            h2 = rms(x, l["ffn_norm"].float(), self.eps).to(self.dt)
            x = x + ((F.silu(h2 @ l["gate"].T) * (h2 @ l["up"].T)) @ l["down"].T).float()
        return rms(x, self.out_norm.float(), self.eps)

    def _lm(self, h):
        return (h.to(self.unembed.dtype) @ self.unembed.T).float()

    @torch.no_grad()
    def head(self, anchor, cur, f_rnn_prev, n=7, lowrank=False):
        """Recurrent head over block rows 1..n of cur [8, H]; returns (tokens [n], logits [n, V])."""
        R = self.rank
        if lowrank and self.M is None:
            self.M = (self.unembed.float() @ self.ho_w.float()).to(torch.float16)
            self.Mb = (self.unembed.float() @ self.ho_b.float())
        base = self._lm(cur[1:n + 1])  # [n, V]
        state = torch.zeros(R, device=self.dev)
        prev = int(anchor)
        toks, logits = [], []
        wh = self.rnn_w.float()
        for i in range(1, n + 1):
            joint = torch.cat([state, self.w1[prev], cur[i].float(), f_rnn_prev.float()])
            j = wh @ joint + self.rnn_b.float()
            gate, cand, lat = torch.sigmoid(j[:R]), torch.tanh(j[R:2 * R]), torch.tanh(j[2 * R:])
            state = cand + gate * (state - cand)
            if lowrank:
                bias = (self.M.float() @ lat) + self.Mb
            else:
                bias = self._lm(self.ho_w.float() @ lat + self.ho_b.float())
            lg = torch.tanh((base[i - 1] + bias) / self.cap) * self.cap
            prev = int(torch.argmax(lg))  # torch.argmax returns the first maximal index
            toks.append(prev)
            logits.append(lg)
        return toks, torch.stack(logits)

    def draft(self, anchor, p, kv, f_rnn, n=7, lowrank=False):
        """Draft tokens for positions p+1..p+n given the anchor token at p and committed context below p."""
        cur = self.backbone(anchor, p, kv)
        return self.head(anchor, cur, f_rnn[p - 1], n=n, lowrank=lowrank)
