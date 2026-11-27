"""Tensor-parallel inference for Inkling-2-Mini (text), written against the original checkpoint layout.

Each rank holds a slice of every layer: attention heads (q 24 -> 24/W, kv 8 -> 8/W), the expert intermediate
dimension (1152 -> 1152/W) and the vocabulary. Everything that acts on a whole hidden vector (block attention
residuals, message gates, norms, short convolutions, the router) is computed redundantly on every rank, so a layer
needs two all-reduces: after the attention output projection and after the experts.

The same code runs a prompt chunk (T tokens, positions as Python ints) and a single decode step (T = 1, position as
a device tensor, no host syncs) so the decode step can be captured in a CUDA graph.
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import kernels


# ----------------------------------------------------------------------------------------------- config

@dataclass
class Cfg:
    vocab: int
    vocab_unpadded: int
    H: int
    n_layers: int
    nh: int
    nkv: int
    hd: int
    window: int
    d_rel: int
    rel_extent: int
    log_floor: float
    log_alpha: float
    eps: float
    K: int
    I: int
    E: int
    topk: int
    route_scale: float
    qk_clip: float
    rel_clip: float
    block: int
    gate_cap: float
    up_cap: float
    logit_cap: float
    loop_start: int
    loop_end: int
    passes: int
    eos: int
    full: tuple

    @property
    def n_loop(self):
        return self.loop_end - self.loop_start

    @property
    def n_apps(self):
        return self.n_layers + (self.passes - 1) * self.n_loop

    @staticmethod
    def load(model_dir: str) -> "Cfg":
        c = json.load(open(os.path.join(model_dir, "config.json")))
        t = c.get("text_config", c)
        g = lambda *names, default=None: next((t[n] for n in names if n in t), default)
        n_layers = t["num_hidden_layers"]
        loop = t.get("loop_config") or {}
        if t.get("layer_types"):
            full = tuple(lt != "hybrid_sliding" for lt in t["layer_types"])
        elif t.get("local_layer_ids") is not None:
            full = tuple(i not in t["local_layer_ids"] for i in range(n_layers))
        else:
            full = tuple((i + 1) % 6 == 0 for i in range(n_layers))
        assert g("swa_num_attention_heads", default=t["num_attention_heads"]) == t["num_attention_heads"]
        assert g("swa_num_key_value_heads", default=t["num_key_value_heads"]) == t["num_key_value_heads"]
        assert g("swa_head_dim", default=t["head_dim"]) == t["head_dim"]
        return Cfg(
            vocab=t["vocab_size"], vocab_unpadded=g("unpadded_vocab_size", default=t["vocab_size"]),
            H=t["hidden_size"], n_layers=n_layers, nh=t["num_attention_heads"], nkv=t["num_key_value_heads"],
            hd=t["head_dim"], window=g("sliding_window_size", "sliding_window"), d_rel=t["d_rel"],
            rel_extent=t["rel_extent"], log_floor=float(t["log_scaling_n_floor"]),
            log_alpha=float(t["log_scaling_alpha"]), eps=float(t["rms_norm_eps"]),
            K=g("conv_kernel_size", "sconv_kernel_size", default=4),
            I=g("moe_intermediate_size", "intermediate_size"), E=g("n_routed_experts", "num_local_experts"),
            topk=t["num_experts_per_tok"], route_scale=float(g("route_scale", "routed_scaling_factor")),
            qk_clip=float(t["qk_l2_clip_threshold"]), rel_clip=float(t["rel_l2_clip_threshold"]),
            block=t["n_layers_per_attn_res_block"], gate_cap=float(t["mlp_gate_softcap"]),
            up_cap=float(t["mlp_up_softcap"]), logit_cap=float(t["final_logit_softcapping"]),
            loop_start=loop.get("core_start", t.get("loop_layer_index_start", 6)),
            loop_end=loop.get("core_end", t.get("loop_layer_index_end", 18)),
            passes=loop.get("num_passes", t.get("loop_num_passes", 3)),
            eos=c.get("eos_token_id", t.get("eos_token_id")), full=full,
        )


# ----------------------------------------------------------------------------------------------- parallelism

class TP:
    def __init__(self, rank: int = 0, world: int = 1):
        self.rank, self.world = rank, world
        self.ar = None  # optional cuda_ops.HostAR for small decode-time collectives
        self.p2p = None  # cuda_ops.P2PInbox / HostInbox: the verify step's all-reduce inbox (cuda_ops.attach_p2p)
        # prompt chunks: fp32 partial sums cross the (slow, ~4 GB/s) link in fp16, half the bytes. The attention
        # out-projection partials come out of fp16 matmuls, so only their sum is rounded; INKLING_AR16=0 keeps fp32
        self.ar16 = os.environ.get("INKLING_AR16", "1") == "1"

    def all_reduce(self, t):
        if self.world == 1:
            return t
        if self.ar is not None and t.is_cuda and t.numel() <= self.ar.cap:
            return self.ar.all_reduce(t)
        if self.ar16 and t.is_cuda and t.dtype == torch.float32:
            h = t.to(torch.float16)
            torch.distributed.all_reduce(h)
            return t.copy_(h)
        torch.distributed.all_reduce(t)
        return t

    def all_reduce_async(self, t):
        """Start the all-reduce of a prompt-sized partial sum on NCCL's stream and return a function that makes the
        current stream wait for it (the host does not block) and gives the result, as all_reduce would. Small tensors
        (the host-memory path) are reduced at once."""
        if self.world == 1 or not t.is_cuda or (self.ar is not None and t.numel() <= self.ar.cap):
            r = self.all_reduce(t)
            return lambda: r
        if self.ar16 and t.dtype == torch.float32:
            h = t.to(torch.float16)
            work = torch.distributed.all_reduce(h, async_op=True)

            def done():
                work.wait()
                return t.copy_(h)
            return done
        work = torch.distributed.all_reduce(t, async_op=True)

        def done():
            work.wait()
            return t
        return done

    def gather_last(self, t):
        """Concatenate the ranks' slices along the last dimension."""
        if self.world == 1:
            return t
        if self.ar is not None and t.is_cuda and t.shape[0] == 1 and t.numel() <= self.ar.gcap:
            return self.ar.all_gather(t)
        parts = [torch.empty_like(t) for _ in range(self.world)]
        torch.distributed.all_gather(parts, t.contiguous())
        return torch.cat(parts, dim=-1)

    def part(self, n: int):
        assert n % self.world == 0, (n, self.world)
        s = n // self.world
        return slice(self.rank * s, (self.rank + 1) * s)


# ----------------------------------------------------------------------------------------------- checkpoint

class Checkpoint:
    """Name -> tensor slices across the safetensors files of a model directory (memory mapped)."""

    def __init__(self, model_dir: str):
        from safetensors import safe_open
        self.handles, self.where = [], {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            if os.path.basename(path).startswith("mtp"):
                continue
            h = safe_open(path, framework="pt", device="cpu")
            self.handles.append(h)
            for k in h.keys():
                self.where[k] = h

    def __contains__(self, name):
        return name in self.where

    def dtype(self, name):
        return self.where[name].get_slice(name).get_dtype()

    def get(self, name, *index):
        s = self.where[name].get_slice(name)
        t = s[tuple(index)] if index else s[:]
        if t.dtype == torch.float8_e4m3fn:
            t = t.view(torch.uint8)
        return t


# ----------------------------------------------------------------------------------------------- small ops

def rms(x, w=None, eps=1e-6):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


def l2clip(x, threshold):
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (n + 1e-6)).clamp(max=1.0)


def softcap(x, cap):
    return torch.tanh(x / cap) * cap


def attn_res(stack_n, queries, H):
    """Block attention residual. stack_n: [T, n, H] already normalized; queries: [q, H] -> [T, q, H]."""
    w = torch.softmax(torch.einsum("tnh,qh->tqn", stack_n, queries) * H ** -0.5, dim=-1)
    return torch.einsum("tqn,tnh->tqh", w, stack_n)


def stack_norm(states):
    return rms(torch.stack(states, dim=1))


# ----------------------------------------------------------------------------------------------- fused segments
# Pure functions over tensors (weights passed in), so torch.compile can fuse each into a few kernels and reuse the
# compiled code across layers with the same shapes. Used compiled for decode steps, eagerly for prompts.

COMPILE = os.environ.get("INKLING_COMPILE", "1") == "1"
COMPILE_PROMPT = os.environ.get("INKLING_COMPILE_PROMPT", "0") == "1"  # prompt chunks too (dynamic token count)
_COMPILED, _BAD = {}, set()
_COMPILED_P, _BAD_P = {}, set()


def _dynamo_limits():
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 1024)


def call(fn, decode, *args):
    if not decode and COMPILE_PROMPT and fn not in _BAD_P:
        c = _COMPILED_P.get(fn)
        if c is None:
            _dynamo_limits()
            c = _COMPILED_P[fn] = torch.compile(fn, dynamic=True)
        try:
            return c(*args)
        except Exception as e:  # noqa: BLE001
            print(f"[inkling_tp] torch.compile (prompt) failed for {fn.__name__}, eager: {e!r}"[:400], flush=True)
            _BAD_P.add(fn)
    if decode and COMPILE and fn not in _BAD:
        c = _COMPILED.get(fn)
        if c is None:
            _dynamo_limits()
            c = _COMPILED[fn] = torch.compile(fn, dynamic=False)
        try:
            return c(*args)
        except Exception as e:  # noqa: BLE001
            print(f"[inkling_tp] torch.compile failed for {fn.__name__}, running it eagerly: {e!r}"[:400], flush=True)
            _BAD.add(fn)
    return fn(*args)


def f_msg_gate(down, forget, gain, h, m, eps):
    g = torch.cat([rms(h, eps=eps), rms(m, eps=eps)], dim=-1)
    g = F.linear(g.to(down.dtype), down).float()
    return (1 - torch.tanh(g @ forget.T)) * h + torch.tanh(g @ gain.T) * m


def f_conv(x, w, state, K: int):
    """Static causal depthwise conv (tap K-1 = current token) + residual, scaled; updates the K-1 token state."""
    T = x.shape[0]
    ext = torch.cat([state, x], dim=0)
    out = ext[0:T] * w[:, 0]
    for j in range(1, K):
        out = out + ext[j:j + T] * w[:, j]
    state.copy_(ext[T:])
    return (out + x) / math.sqrt(K + 1)


def f_dyn_conv(x, static, dyn, state, K: int):
    """Conv of the full-attention keys/values: tap `lag` = static[lag] + per-token per-head weight."""
    T = x.shape[0]
    ext = torch.cat([state, x], dim=0)
    heads = dyn.shape[-1] // K
    dyn = dyn.view(T, heads, 1, K)
    Ch = x.shape[1] // heads
    out = None
    for lag in range(K):
        win = ext[K - 1 - lag:K - 1 - lag + T].view(T, heads, Ch)
        term = win * (static[lag].view(heads, Ch) + dyn[..., lag])
        out = term if out is None else out + term
    state.copy_(ext[T:])
    return (out.reshape(T, -1) + x) / math.sqrt(2 * K + 1)


def f_inputs_sliding(states, x, attn_q, in_norm, eps, H, first, gq, gk, gv, mq, mk, mv):
    a = x if first else attn_res(stack_norm(states + [x]), attn_q, H)[:, 0]
    if gq is None:
        n = rms(a, in_norm, eps)
        return n, n, n
    return (rms(f_msg_gate(*gq, a, mq, eps), in_norm, eps), rms(f_msg_gate(*gk, a, mk, eps), in_norm, eps),
            rms(f_msg_gate(*gv, a, mv, eps), in_norm, eps))


def f_inputs_full(states, x, attn_q, qn_w, kn_w, vn_w, eps, H, gq, gk, gv, mq, mk, mv):
    qh, kh, vh = attn_res(stack_norm(states + [x]), attn_q, H).unbind(1)
    if gq is not None:
        qh, kh, vh = f_msg_gate(*gq, qh, mq, eps), f_msg_gate(*gk, kh, mk, eps), f_msg_gate(*gv, vh, mv, eps)
    return rms(qh, qn_w, eps), rms(kh, kn_w, eps), rms(vh, vn_w, eps)


# the same as f_inputs_sliding / f_inputs_full / f_post_attn with the block attention residual (a, qh/kh/vh, m) computed
# outside, by the attn_res kernel (prompt chunks)
def f_inputs_sliding_a(a, in_norm, eps, gq, gk, gv, mq, mk, mv):
    if gq is None:
        n = rms(a, in_norm, eps)
        return n, n, n
    return (rms(f_msg_gate(*gq, a, mq, eps), in_norm, eps), rms(f_msg_gate(*gk, a, mk, eps), in_norm, eps),
            rms(f_msg_gate(*gv, a, mv, eps), in_norm, eps))


def f_inputs_full_a(qh, kh, vh, qn_w, kn_w, vn_w, eps, gq, gk, gv, mq, mk, mv):
    if gq is not None:
        qh, kh, vh = f_msg_gate(*gq, qh, mq, eps), f_msg_gate(*gk, kh, mk, eps), f_msg_gate(*gv, vh, mv, eps)
    return rms(qh, qn_w, eps), rms(kh, kn_w, eps), rms(vh, vn_w, eps)


def f_post_attn_1(h, conv_w, conv_state, x, boundary, K: int):
    h = f_conv(h, conv_w, conv_state, K)
    return h if boundary else x + h


def f_post_attn_2(m, gm, mm, mlp_norm, router, router_bias, eps, topk: int, route_scale, wdtype):
    if gm is not None:
        m = f_msg_gate(*gm, m, mm, eps)
    x16 = rms(m, mlp_norm, eps).to(wdtype)
    scores = torch.sigmoid(x16.float() @ router.T)
    idx = torch.topk(scores + router_bias, topk, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * route_scale
    return x16, idx, w


def f_qkv_post(qa, ka, va, q_split, q_scale, rel_scale, rel_proj, tau, kc_w, vc_w, k_state, v_state, ks, vs,
               nhl: int, nkvl: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float, K: int):
    T = qa.shape[0]
    q, g, r, s = qa.split(q_split, dim=-1)
    q = l2clip(q.reshape(T, nhl, hd) * q_scale, qk_clip)
    r = l2clip(r.reshape(T, nhl, d_rel) * rel_scale, rel_clip)
    if tau is not None:
        t = tau.view(T, 1, 1)
        q, r = q * t, r * t
    rel = r @ rel_proj if rel_proj is not None else r  # None: the bias queries r [T, nhl, d_rel] (pattn_cuda)
    if ks is not None:
        C = nkvl * hd
        k = f_dyn_conv(ka[:, :C], ks, ka[:, C:], k_state, K)
        v = f_dyn_conv(va[:, :C], vs, va[:, C:], v_state, K)
    else:
        k = f_conv(ka, kc_w, k_state, K)
        v = f_conv(va, vc_w, v_state, K)
    k = l2clip(k.view(T, nkvl, hd), qk_clip)
    v = rms(v.view(T, nkvl, hd), eps=eps)
    return q, g, rel, s, k, v


def f_gate(o, g):
    return o.reshape(o.shape[0], -1) * torch.sigmoid(g)


def f_post_attn(h, conv_w, conv_state, x, states, boundary, mlp_q, gm, mm, mlp_norm, router, router_bias,
                eps, H, K, topk, route_scale, wdtype):
    h = f_conv(h, conv_w, conv_state, K)
    if boundary:
        st, resid = states + [x], h
    else:
        st, resid = states, x + h
    m = attn_res(stack_norm(st + [resid]), mlp_q, H)[:, 0]
    if gm is not None:
        m = f_msg_gate(*gm, m, mm, eps)
    x16 = rms(m, mlp_norm, eps).to(wdtype)
    scores = torch.sigmoid(x16.float() @ router.T)
    idx = torch.topk(scores + router_bias, topk, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * route_scale
    return resid, x16, idx, w


def f_post_moe(m, conv_w, conv_state, resid, K):
    return resid + f_conv(m, conv_w, conv_state, K)


def f_embed(e, w, eps):
    return rms(e, w, eps)


def f_messages(states, msg_q, H):
    return attn_res(stack_norm(states), msg_q, H)


def f_final(states, final_q, norm_w, eps, H):
    return rms(attn_res(stack_norm(states), final_q, H)[:, 0], norm_w, eps)


def f_softcap(x, cap):
    return torch.tanh(x / cap) * cap


# ----------------------------------------------------------------------------------------------- weights

class Layer:
    pass


def _chunk_bytes(efmt):
    """Bytes per chunk of 32 values for (weights, scales): NVFP4 16 + 2 e4m3 scales, MXFP8 32 + 1 exponent."""
    return (16, 2) if efmt == "nvfp4" else (32, 1)


def relayout_experts(lw):
    """Chunk-major expert weights for the CUDA kernels: [E, rows, bytes] -> [E, bytes / CB, rows, CB], so the
    decode kernels read one chunk of consecutive rows as one contiguous span (see cuda_ops)."""
    def perm(t, cb):
        E, R, B = t.shape
        return t.view(E, R, B // cb, cb).permute(0, 2, 1, 3).contiguous()
    cb, sb = _chunk_bytes(lw.efmt)
    lw.W13 = perm(lw.W13, cb)
    lw.S13 = perm(lw.S13, sb)
    lw.W2 = perm(lw.W2, cb)
    lw.S2 = perm(lw.S2, sb)
    lw.chunked = True


def unchunk(t, cb):
    """Inverse of relayout_experts for selected experts: [n, C, rows, cb] -> [n, rows, C * cb]."""
    n, C, R, b = t.shape
    assert b == cb
    return t.permute(0, 2, 1, 3).reshape(n, R, C * cb)


W8_GROUP = 64  # int8 decode weights: one fp16 scale per 64 consecutive inputs of a row


@torch.no_grad()
def quant8(w, group=None):
    """fp16 [rows, K] -> (uint8 [rows, K] holding q + 128, fp16 scales [rows, K / group]): symmetric per group,
    q = round(w / s) in [-127, 127] with s = max|w| / 127 (stored in fp16, q computed with the stored scale)."""
    group = group or W8_GROUP
    rows, K = w.shape
    assert K % group == 0
    q = torch.empty(rows, K, dtype=torch.uint8, device=w.device)
    sc = torch.empty(rows, K // group, dtype=torch.float16, device=w.device)
    for s in range(0, rows, 8192):
        x = w[s:s + 8192].float().view(-1, K // group, group)
        scale = (x.abs().amax(-1) / 127).clamp(min=1e-10).half()
        qq = torch.round(x / scale.float().unsqueeze(-1)).clamp(-127, 127)
        q[s:s + 8192] = (qq + 128).to(torch.uint8).view(-1, K)
        sc[s:s + 8192] = scale
    return q, sc


@torch.no_grad()
def tile8(q, sc):
    """quant8 output (uint8 [R, K], fp16 scales [R, K / 64]) -> the tiled layout of the tensor-core GEMVs
    (spec_cuda TcPipe): per 16-row tile and 64-input group 1 KB, lane l = 4 g + t holding 16 bytes of row g at offset
    16 t in the first 512 bytes and of row g + 8 in the second; scales [tile][group][16 rows]. Rows padded to 16."""
    R, K = q.shape
    T, NG = (R + 15) // 16, K // 64
    if T * 16 != R:
        q = torch.cat([q, torch.full((T * 16 - R, K), 128, dtype=q.dtype, device=q.device)])
        sc = torch.cat([sc, torch.zeros(T * 16 - R, NG, dtype=sc.dtype, device=sc.device)])
    qt = q.view(T, 2, 8, NG, 4, 16).permute(0, 3, 1, 2, 4, 5).contiguous()
    st = sc.view(T, 16, NG).permute(0, 2, 1).contiguous()
    return qt, st


OVERLAP_MIN = 512  # prefill: halves of at least this many tokens run in lockstep (Model.hidden_pair)
RING_PAD = 64  # sliding-window KV rings hold window + RING_PAD positions, so a multi-token step never overwrites keys
#                that its own earlier tokens (or a later step after a rejected draft) still need
FAR_SEG = 16384  # int8 caches: prompt attention dequantizes far keys in segments of this many positions


def quant_kv(x):
    """Rows of an int8 KV cache: x [..., hd] -> (uint8 codes round(x / s) + 128, fp16 scales s [...]) with
    s = fp16(max |x| / 127) per row (one position and kv head). The decode kernels (fused_cuda kv8_put) do the same."""
    xf = x.float()
    s = (xf.abs().amax(-1) * (1.0 / 127.0)).to(torch.float16)
    sf = s.float().unsqueeze(-1)
    c = torch.where(sf > 0, torch.round(xf / torch.where(sf > 0, sf, torch.ones_like(sf))), torch.zeros_like(xf))
    return (c.clamp_(-127, 127) + 128).to(torch.uint8), s


def dequant_kv(c, s, dtype=torch.float16):
    """(codes - 128) * s, rounded once to dtype (as the attention kernels dequantize, in fp16)."""
    return ((c.float() - 128.0) * s.float().unsqueeze(-1)).to(dtype)


class Model:
    def __init__(self, model_dir: str, tp: TP, device="cpu", wdtype=None, max_ctx=32768, use_kernels=None):
        self.cfg = cfg = Cfg.load(model_dir)
        self.tp, self.device = tp, torch.device(device)
        self.wdtype = wdtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.max_ctx = max_ctx
        self.trace = None  # dict: (app, stage) -> tensor, recorded by layer() when set (fused.py debugging)
        # draft-model features: with tap_log a list, hidden() appends [T, len(tap_visits) + 1, H] (the inputs of these
        # layer visits, then the final normed hidden state)
        self.tap_log, self.tap_visits = None, ()
        # int8 copies of the dense decode weights (attention projections, unembedding), keyed by (data_ptr, rows) of
        # the fp16 weight (views of one matrix share its copy); used by the fused decode/verify GEMVs when w8_on
        self.w8, self.w8t, self.w8_on, self._dropped = {}, {}, False, set()
        self.kv8 = False  # int8 KV caches for the full-attention layers (set_kv8)
        if use_kernels is None:
            use_kernels = self.device.type == "cuda"
        self.kern = kernels.load() if use_kernels else None
        # prompt chunks: experts as grouped tensor-core matmuls on the quantized weights (pmoe_cuda), no host sync
        self.use_pmoe = self.kern is not None and os.environ.get("INKLING_PMOE", "1") == "1"
        # prompt chunks: the attention mask and the block attention residual as single kernels (same extension)
        self.use_pk = self.kern is not None and os.environ.get("INKLING_PROMPT_KERNELS", "1") == "1"
        # prompt chunks: attention as one kernel with the relative bias computed inside (pattn_cuda)
        self.use_pa = self.kern is not None and os.environ.get("INKLING_PATTN", "1") == "1"
        # prompt chunks: dense projections on int8 tensor cores (int8 activations x the int8 decode weights)
        self.use_i8 = self.kern is not None and os.environ.get("INKLING_I8", "1") == "1"
        # prompt chunks of >= 2 OVERLAP_MIN tokens: two halves in lockstep, each one's all-reduces behind the other's work
        # (same results; off by default: measured slower in the server, NCCL's kernel does not overlap well here)
        self.overlap = os.environ.get("INKLING_OVERLAP", "0") == "1"
        assert cfg.nh % tp.world == 0 and cfg.nkv % tp.world == 0 and cfg.I % tp.world == 0
        self.nhl, self.nkvl, self.Il = cfg.nh // tp.world, cfg.nkv // tp.world, cfg.I // tp.world
        self.e4m3 = kernels.e4m3_table().to(self.device)
        self.e2m1 = kernels.E2M1.to(self.device)
        ck = Checkpoint(model_dir)
        self._load(ck)
        # vision encoder (replicated on every rank; image features replace the image placeholder embeddings)
        from .vision import IMAGE_TOKEN, VCfg, VisionTower
        top = json.load(open(os.path.join(model_dir, "config.json")))
        self.image_token = top.get("image_token_id", IMAGE_TOKEN)
        self.vcfg, self.vision = VCfg.load(model_dir), None
        if (self.vcfg is not None and os.environ.get("INKLING_VISION", "1") == "1"
                and "model.visual.proj_out.weight" in ck):
            self.vision = VisionTower(ck, self.vcfg, self.device, self.wdtype,
                                      offload=self.device.type == "cuda" and os.environ.get("INKLING_VISION_OFFLOAD", "1") == "1")
        del ck
        self._alloc_cache()

    # -- loading
    def _t(self, x, dtype=None):
        return x.to(device=self.device, dtype=dtype or x.dtype).contiguous()

    def _w(self, x):
        return self._t(x, self.wdtype)

    def _f(self, x):
        return self._t(x, torch.float32)

    def _load(self, ck: Checkpoint):
        cfg, tp = self.cfg, self.tp
        P = "model.llm."
        emb = ck.get(P + "embed.weight")
        self.embed_host, self._embed_mm = None, None
        if self.device.type == "cuda" and self.kern is not None and os.environ.get("INKLING_EMBED_HOST", "1") == "1":
            # the token embedding (0.9 GB) stays in pinned host memory; kernels read the few rows they need through
            # a mapped pointer (zero copy), which leaves the GPU memory to the KV caches
            from .cuda_ops import host_mapped
            self._embed_mm, raw, self.embed_ptr = host_mapped(self.kern.ext, emb.numel() * 2)
            self.embed_host = raw.view(torch.float16).view(emb.shape)
            for s in range(0, emb.shape[0], 16384):
                self.embed_host[s:s + 16384] = emb[s:s + 16384].to(torch.float16)
            self.embed = None
        else:
            self.embed = self._w(emb)
            self.embed_ptr = self.embed.data_ptr() if self.device.type == "cuda" else None
        del emb
        self.embed_norm = self._f(ck.get(P + "embed_norm.weight"))
        self.final_q = self._f(ck.get(P + "attn_res.output_query")).view(1, cfg.H)
        self.norm = self._f(ck.get(P + "norm.weight"))
        vp = tp.part(cfg.vocab_unpadded)
        self.unembed = self._w(ck.get(P + "unembed.weight", vp))
        q = ck.get(P + "middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
        kv = ck.get(P + "middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
        # per loop layer: query, key, value, mlp
        self.msg_q = self._f(torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)).view(-1, cfg.H)  # [n_loop*4, H]
        self.layers = [self._load_layer(ck, L) for L in range(cfg.n_layers)]

    def _load_layer(self, ck, L):
        cfg, tp = self.cfg, self.tp
        p = f"model.llm.layers.{L}."
        a = p + "attn."
        lw = Layer()
        lw.full = cfg.full[L]
        hp, kp = tp.part(cfg.nh * cfg.hd), tp.part(cfg.nkv * cfg.hd)
        wq = ck.get(a + "wq_du.weight", hp)
        gate = ck.get(a + "gate_attn.weight", hp)
        wr = ck.get(a + "wr_du.weight", tp.part(cfg.nh * cfg.d_rel))
        sink = ck.get(a + "attn_sink_proj.weight", tp.part(cfg.nh))
        lw.Wq = self._w(torch.cat([wq, gate, wr, sink]))
        lw.q_split = [wq.shape[0], gate.shape[0], wr.shape[0], sink.shape[0]]
        lw.q_scale = self._f(ck.get(a + "q_l2_clip.scale", tp.part(cfg.nh)))
        lw.rel_scale = self._f(ck.get(a + "rel_l2_clip.scale", tp.part(cfg.nh)))
        lw.rel_proj = self._f(ck.get(a + "rel_logits_proj.proj"))
        lw.Wo = self._w(ck.get(a + "wo_ud.weight", slice(None), hp))
        for name, short in (("k", "wk_dv"), ("v", "wv_dv")):
            w = ck.get(a + f"{short}.weight", kp)
            if lw.full:
                proj = ck.get(a + f"{name}_sconv.weight_proj", tp.part(cfg.nkv * cfg.K))
                setattr(lw, "W" + name, self._w(torch.cat([w, proj])))
                setattr(lw, name + "_static", self._f(ck.get(a + f"{name}_sconv.static_w", slice(None), kp)))
            else:
                setattr(lw, "W" + name, self._w(w))
                setattr(lw, name + "_conv", self._f(ck.get(a + f"{name}_sconv.weight", kp)[:, 0, :]))
        if not lw.full:  # one matrix [Wq; Wk; Wv] so the shared-input case is a single GEMV; keep views
            nq, nk = lw.Wq.shape[0], lw.Wk.shape[0]
            lw.Wqkv = torch.cat([lw.Wq, lw.Wk, lw.Wv])
            lw.Wq, lw.Wk, lw.Wv = lw.Wqkv[:nq], lw.Wqkv[nq:nq + nk], lw.Wqkv[nq + nk:]
        lw.attn_conv = self._f(ck.get(p + "attn_sconv.weight")[:, 0, :])
        lw.mlp_conv = self._f(ck.get(p + "mlp_sconv.weight")[:, 0, :])
        if lw.full:
            lw.q_norm = self._f(ck.get(p + "q_input_norm.weight"))
            lw.k_norm = self._f(ck.get(p + "k_input_norm.weight"))
            lw.v_norm = self._f(ck.get(p + "v_input_norm.weight"))
        else:
            lw.in_norm = self._f(ck.get(p + "attn_norm.weight"))
        lw.mlp_norm = self._f(ck.get(p + "mlp_norm.weight"))
        lw.attn_q = self._f(ck.get(f"model.llm.attn_res.attn_queries.{L - 1}")).view(-1, cfg.H) if L > 0 else None
        lw.mlp_q = self._f(ck.get(f"model.llm.attn_res.mlp_queries.{L}")).view(1, cfg.H)
        if cfg.loop_start <= L < cfg.loop_end:
            lw.ctrl = {}
            for key, name in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                c = p + f"controllers.{name}."
                lw.ctrl[key] = (self._w(ck.get(c + "down_weight")), self._f(ck.get(c + "forget_weight")),
                                self._f(ck.get(c + "gain_weight")))
        lw.router = self._f(ck.get(p + "mlp.gate.weight"))
        lw.router_bias = self._f(ck.get(p + "mlp.gate.bias"))
        self._load_experts(ck, p + "mlp.experts.", lw)
        return lw

    def _load_experts(self, ck, e, lw):
        cfg, tp = self.cfg, self.tp
        rows = tp.part(2 * cfg.I)  # gate/up rows are interleaved, so a contiguous range keeps whole pairs
        r, W = tp.rank, tp.world
        if e + "w13_weight_amax" in ck:
            lw.efmt = "nvfp4"
            Il = cfg.I // W
            lw.W13 = self._t(ck.get(e + "w13_weight", slice(None), rows))
            lw.S13 = self._t(ck.get(e + "w13_weight_scale", slice(None), rows))
            lw.f13 = self._f(ck.get(e + "w13_weight_amax") / ck.get(e + "w13_weight_outer_scale_denominator"))
            lw.W2 = self._t(ck.get(e + "w2_weight", slice(None), slice(None), slice(r * Il // 2, (r + 1) * Il // 2)))
            lw.S2 = self._t(ck.get(e + "w2_weight_scale", slice(None), slice(None),
                                   slice(r * Il // 16, (r + 1) * Il // 16)))
            lw.f2 = self._f(ck.get(e + "w2_weight_amax") / ck.get(e + "w2_weight_outer_scale_denominator"))
        elif ck.dtype(e + "w13_weight") == "F8_E4M3":
            lw.efmt = "mxfp8"
            Il = cfg.I // W
            lw.W13 = self._t(ck.get(e + "w13_weight", slice(None), rows))
            lw.S13 = self._t(ck.get(e + "w13_weight_scale", slice(None), rows))
            lw.W2 = self._t(ck.get(e + "w2_weight", slice(None), slice(None), slice(r * Il, (r + 1) * Il)))
            lw.S2 = self._t(ck.get(e + "w2_weight_scale", slice(None), slice(None),
                                   slice(r * Il // 32, (r + 1) * Il // 32)))
        else:
            lw.efmt = "dense"
            lw.W13 = self._w(ck.get(e + "w13_weight", slice(None), rows))
            lw.W2 = self._w(ck.get(e + "w2_weight", slice(None), slice(None), tp.part(cfg.I)))
        if self.kern is not None and lw.efmt != "dense":
            relayout_experts(lw)

    def experts_dense_one(self, lw, ids, which):
        """Dense [n, rows, cols] weights (wdtype) of experts `ids` for w13 (which=13) or w2."""
        ids_t = torch.as_tensor(ids, device=self.device)
        if lw.efmt == "dense":
            return (lw.W13 if which == 13 else lw.W2)[ids_t]
        if self.kern is not None:
            return self.kern.deq_experts(lw, ids_t, which)
        W, S = (lw.W13, lw.S13) if which == 13 else (lw.W2, lw.S2)
        if lw.efmt == "nvfp4":
            w = kernels.deq_nvfp4(W[ids_t], S[ids_t], (lw.f13 if which == 13 else lw.f2)[ids_t], self.e2m1, self.e4m3)
        else:
            w = kernels.deq_mxfp8(W[ids_t], S[ids_t], self.e4m3)
        return w.to(self.wdtype)

    def experts_dense(self, lw, ids):
        """Dense [n, 2*Il, H] and [n, H, Il] weights of experts `ids` (any device tensor of indices)."""
        if lw.efmt == "dense":
            return lw.W13[ids], lw.W2[ids]
        if self.kern is not None:
            return self.kern.deq_experts(lw, ids, 13), self.kern.deq_experts(lw, ids, 2)
        if lw.efmt == "nvfp4":
            w13 = kernels.deq_nvfp4(lw.W13[ids], lw.S13[ids], lw.f13[ids], self.e2m1, self.e4m3)
            w2 = kernels.deq_nvfp4(lw.W2[ids], lw.S2[ids], lw.f2[ids], self.e2m1, self.e4m3)
        else:
            w13 = kernels.deq_mxfp8(lw.W13[ids], lw.S13[ids], self.e4m3)
            w2 = kernels.deq_mxfp8(lw.W2[ids], lw.S2[ids], self.e4m3)
        return w13.to(self.wdtype), w2.to(self.wdtype)

    # -- caches
    def embed_rows(self, tokens):
        """Token embedding rows (wdtype) for a 1-D tensor of ids on the model's device."""
        if self.embed_host is None:
            return self.embed[tokens]
        return self.kern.ext.gather_rows(self.embed_ptr, tokens, self.cfg.H)

    def full_apps(self):
        return sum(1 for a in range(self.cfg.n_apps) if self.cfg.full[self.app_layer(a)])

    def kv_bytes_per_position(self):
        """GPU bytes per context position on this rank: K and V of every full-attention layer visit (int8 caches:
        one byte per value plus an fp16 scale per kv head)."""
        per = 2 * (self.cfg.hd + 2) if self.kv8 else 2 * self.cfg.hd * torch.tensor([], dtype=self.wdtype).element_size()
        return self.full_apps() * self.nkvl * per

    def set_kv8(self, on=True):
        """int8 KV caches for the full-attention layers: uint8 codes and an fp16 scale per position and kv head, so
        about half the bytes per position (twice the context in the same memory, half the reads of the decode
        attention). Reallocates the caches."""
        self.kv8 = bool(on)
        self.alloc_cache()

    def alloc_cache(self, max_ctx=None):
        """(Re)allocate the KV caches and conv states for contexts of up to max_ctx positions."""
        if max_ctx is not None:
            self.max_ctx = max_ctx
        self.kc, self.vc, self.ksc, self.vsc, self.conv = [], [], [], [], []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._alloc_cache()

    def _alloc_cache(self):
        cfg, dev = self.cfg, self.device
        kvdt = self.wdtype
        self.kc, self.vc, self.ksc, self.vsc, self.conv = [], [], [], [], []
        Ckl = self.nkvl * cfg.hd
        for app in range(cfg.n_apps):
            L = self.app_layer(app)
            n = self.max_ctx if cfg.full[L] else cfg.window + RING_PAD
            q8 = self.kv8 and cfg.full[L]  # codes 0 with scale 0 are zeros
            self.kc.append(torch.zeros(n, self.nkvl, cfg.hd, device=dev, dtype=torch.uint8 if q8 else kvdt))
            self.vc.append(torch.zeros(n, self.nkvl, cfg.hd, device=dev, dtype=torch.uint8 if q8 else kvdt))
            self.ksc.append(torch.zeros(n, self.nkvl, device=dev, dtype=torch.float16) if q8 else None)
            self.vsc.append(torch.zeros(n, self.nkvl, device=dev, dtype=torch.float16) if q8 else None)
            self.conv.append([torch.zeros(cfg.K - 1, Ckl, device=dev), torch.zeros(cfg.K - 1, Ckl, device=dev),
                              torch.zeros(cfg.K - 1, cfg.H, device=dev), torch.zeros(cfg.K - 1, cfg.H, device=dev)])

    @torch.no_grad()
    def enable_w8(self, drop_fp16=False):
        """Build int8 copies (quant8) of the attention projections and the unembedding for the decode kernels.
        drop_fp16: free the fp16 originals (~1 GB per GPU for the KV caches); the tensors keep their shapes, the
        prompt path dequantizes per layer (lin) and the prompt logits use the int8 GEMV."""
        def reg(w, q=None, sc=None):
            if q is None:
                q, sc = quant8(w)
            self.w8[id(w)] = (w, q, sc)  # keyed by object (data pointers of freed weights get reused)
            return q, sc
        for lw in self.layers:
            if hasattr(lw, "Wqkv"):
                q, sc = reg(lw.Wqkv)
                o = 0
                for w in (lw.Wq, lw.Wk, lw.Wv):  # row views of Wqkv
                    reg(w, q[o:o + w.shape[0]], sc[o:o + w.shape[0]])
                    o += w.shape[0]
            else:
                for w in (lw.Wq, lw.Wk, lw.Wv):
                    reg(w)
            reg(lw.Wo)
        reg(self.unembed)
        # the decode GEMVs read tiled copies (tile8) on tensor cores: q/k/v as three matrices (their row counts are not
        # multiples of 16, so Wqkv cannot be cut into tiles), the out-projection, the unembedding (~0.5 GB per GPU on
        # top of the row-major copies, which the prompt path and the plain single-token path keep using)
        for lw in self.layers:
            for w in (lw.Wq, lw.Wk, lw.Wv, lw.Wo):
                self.reg_tiled(w)
        self.reg_tiled(self.unembed)
        self.w8_on = True
        if drop_fp16:
            for w, _, _ in list(self.w8.values()):
                self._dropped.add(id(w))
                try:
                    w.untyped_storage().resize_(0)  # views of Wqkv share its storage
                except RuntimeError:  # storage not owned by the allocator (e.g. a CPU memory map): keep the bytes
                    pass
            self.w8_dropped = True
        torch.cuda.empty_cache() if self.device.type == "cuda" else None

    w8_dropped = False
    _dropped = set()

    def w8_of(self, w):
        """(uint8 copy, scales) of a dense decode weight when int8 decode weights are on, else None."""
        hit = self.w8.get(id(w)) if self.w8_on else None
        return None if hit is None or hit[0] is not w else hit[1:]

    def reg_tiled(self, w):
        """A tiled copy (tile8) of w's int8 copy for the tensor-core GEMVs."""
        q, sc = self.w8[id(w)][1:]
        self.w8t[id(w)] = (w, *tile8(q, sc))

    def w8t_of(self, w):
        """(tiled int8 copy, tiled scales) of a dense decode weight (reg_tiled), else None."""
        hit = self.w8t.get(id(w)) if self.w8_on else None
        return None if hit is None or hit[0] is not w else hit[1:]

    def dropped(self, w):
        """True if this weight's fp16 original was given up (enable_w8(drop_fp16=True)): use its int8 copy."""
        return id(w) in self._dropped

    def dense16(self, w, rows=None):
        """fp16 values of a dense weight (rows: a slice), dequantized from its int8 copy if the original was freed."""
        if not self.dropped(w):
            return w if rows is None else w[rows]
        q, sc = self.w8_of(w)
        if rows is not None:
            q, sc = q[rows], sc[rows]
        n, K = q.shape
        return ((q.view(n, K // W8_GROUP, W8_GROUP).float() - 128.0) * sc.float().unsqueeze(-1)).view(n, K).to(
            self.wdtype)

    def app_layer(self, app):
        cfg = self.cfg
        if app < cfg.n_layers:
            return app
        return cfg.loop_start + (app - cfg.n_layers) % cfg.n_loop

    def reset(self):
        for states in self.conv:
            for s in states:
                s.zero_()

    def snapshot(self):
        """State needed to resume after a prompt: conv states and the sliding-window rings (full caches are
        position-indexed and never overwritten below the resume point)."""
        conv = [[s.clone() for s in st] for st in self.conv]
        rings = {a: (self.kc[a].clone(), self.vc[a].clone())
                 for a in range(self.cfg.n_apps) if not self.cfg.full[self.app_layer(a)]}
        return conv, rings

    def restore(self, snap):
        conv, rings = snap
        for st, sv in zip(self.conv, conv):
            for a, b in zip(st, sv):
                a.copy_(b)
        for a, (k, v) in rings.items():
            self.kc[a].copy_(k)
            self.vc[a].copy_(v)

    # -- pieces
    def lin(self, x, w):
        if self.use_i8 and x.shape[0] >= 64 and x.dim() == 2 and w.shape[0] >= 1024:  # (narrow ones: cuBLAS)
            hit = self.w8_of(w)
            if hit is not None:  # int8 activations x the int8 weights (i8gemm_cuda)
                return self.kern.i8gemm.linear(x, *hit)
        return F.linear(x.to(self.wdtype), self.dense16(w)).float()

    def tau(self, P):
        c = self.cfg
        return 1.0 + c.log_alpha * torch.log(((P + 1).float() / c.log_floor).clamp(min=1.0))

    def _attend(self, q, K, V, rel, sink, d, allowed):
        """q [T,h,hd]; K,V [Lk,kvh,hd]; rel [T,h,E]; sink [T,h]; d [T,Lk] distances; allowed [T,Lk] bool."""
        cfg = self.cfg
        G = q.shape[1] // K.shape[1]
        Kf = K.float().repeat_interleave(G, dim=1)
        Vf = V.float().repeat_interleave(G, dim=1)
        scores = torch.einsum("thd,khd->htk", q, Kf) * cfg.hd ** -0.5
        E = rel.shape[-1]
        inside = (d >= 0) & (d < E)
        idx = d.clamp(0, E - 1).unsqueeze(0).expand(q.shape[1], -1, -1)
        bias = rel.permute(1, 0, 2).gather(2, idx)
        scores = scores + torch.where(inside, bias, torch.zeros_like(bias))
        scores = scores.masked_fill(~allowed, float("-inf"))
        logits = torch.cat([scores, sink.T.unsqueeze(-1)], dim=-1)
        p = torch.softmax(logits, dim=-1)[..., :-1]
        return torch.einsum("htk,khd->thd", p, Vf)

    def _kv_put(self, app, idx, k, v):
        """Keys and values [T, nkv, hd] into rows idx (a slice) of app's caches, quantized for int8 caches."""
        if self.ksc[app] is not None:
            (self.kc[app][idx], self.ksc[app][idx]), (self.vc[app][idx], self.vsc[app][idx]) = quant_kv(k), quant_kv(v)
        else:
            self.kc[app][idx] = k.to(self.kc[app].dtype)
            self.vc[app][idx] = v.to(self.vc[app].dtype)

    def _kv_rows(self, app, a, b, dtype=None):
        """Rows a..b-1 of app's caches as (K, V) in dtype (default: the model's), dequantized for int8 caches."""
        dtype = dtype or self.wdtype
        if self.ksc[app] is not None:
            return (dequant_kv(self.kc[app][a:b], self.ksc[app][a:b], dtype),
                    dequant_kv(self.vc[app][a:b], self.vsc[app][a:b], dtype))
        return self.kc[app][a:b].to(dtype), self.vc[app][a:b].to(dtype)

    _eff_ok = None  # fused attention with log-sum-exp available (CUDA); decided on first use

    def attn_prefill(self, app, full, q, k, v, rel, sink, pos0):
        if self.device.type == "cuda" and Model._eff_ok is not False:
            try:
                out = self._attn_prefill_eff(app, full, q, k, v, rel, sink, pos0)
                Model._eff_ok = True
                return out
            except Exception as e:  # noqa: BLE001
                if Model._eff_ok:
                    raise
                Model._eff_ok = False
                print(f"[inkling_tp] fused prompt attention unavailable, using the masked path: {e!r}"[:300], flush=True)
        return self._attn_prefill_masked(app, full, q, k, v, rel, sink, pos0)

    def _attn_prefill_eff(self, app, full, q, k, v, rel, sink, pos0):
        """Prompt attention for long contexts (CUDA): fp16 fused attention that also returns the log-sum-exp, used on
        blocks of up to 1024 queries without copying the cached keys. Keys at least rel_extent - 1 positions before the
        block's first query ("far": all visible, no bias) need no mask; the rest ("near") get an additive mask with the
        relative bias and the causal / sliding-window limits; the far and near results and the sink logit (a key with
        a zero value) merge through their log-sum-exps. The G query heads of a kv head are folded into the query
        length, so the kv heads are attention heads as they are."""
        eff = torch.ops.aten._scaled_dot_product_efficient_attention
        cfg, T = self.cfg, q.shape[0]
        E, W, hd = cfg.rel_extent, cfg.window, cfg.hd
        nkv = self.nkvl
        G = q.shape[1] // nkv
        dev = q.device
        kc, vc = self.kc[app], self.vc[app]
        kv8 = self.ksc[app] is not None
        adt = torch.float16 if kv8 else kc.dtype  # attention dtype
        if full:
            self._kv_put(app, slice(pos0, pos0 + T), k, v)
            kp0 = 0  # row j holds position j

            def rows(a, b):
                return self._kv_rows(app, a, b, adt)
        else:
            Wr = kc.shape[0]
            kp0 = max(0, pos0 - W + 1)
            old = torch.arange(kp0, pos0, device=dev) % Wr
            Kall = torch.cat([kc[old], k.to(kc.dtype)])  # row j holds position kp0 + j
            Vall = torch.cat([vc[old], v.to(vc.dtype)])
            keep = min(T, W)
            slots = torch.arange(pos0 + T - keep, pos0 + T, device=dev) % Wr
            kc[slots] = k[T - keep:].to(kc.dtype)
            vc[slots] = v[T - keep:].to(vc.dtype)

            def rows(a, b):
                return Kall[a - kp0:b - kp0], Vall[a - kp0:b - kp0]
        reach = E if full else min(E, W)  # bias (and, sliding, visibility) within reach - 1 positions back
        assert full or W <= E, "sliding windows longer than the relative-bias extent are not supported here"
        out = torch.empty(T, nkv * G, hd, device=dev, dtype=torch.float32)
        scale = hd ** -0.5
        for a in range(0, T, 1024):
            b = min(T, a + 1024)
            tq = b - a
            p_first, p_last = pos0 + a, pos0 + b - 1
            qb = q[a:b].to(adt).view(tq, nkv, G, hd).permute(1, 2, 0, 3).reshape(1, nkv, G * tq, hd)
            lo = max(kp0, p_first - (reach - 1))  # first near key position
            # online log-sum-exp merge of the parts, starting from the sink logit (a key with a zero value)
            M = sink[a:b].float().T.reshape(1, nkv, G * tq)  # [tq, h] -> rows (kv head, g, t)
            den = torch.ones_like(M)
            num = torch.zeros(1, nkv, G * tq, hd, device=dev)

            def add(o, lse):
                nonlocal M, den, num
                lse = lse[..., :G * tq].float()
                M2 = torch.maximum(M, lse)
                w1, w2 = torch.exp(M - M2), torch.exp(lse - M2)
                den = den * w1 + w2
                num = num * w1.unsqueeze(-1) + w2.unsqueeze(-1) * o.float()
                M = M2

            if full and lo > kp0:  # int8 caches: dequantized segment by segment
                seg = FAR_SEG if kv8 else lo - kp0
                for f0 in range(kp0, lo, seg):
                    Kf, Vf = rows(f0, min(lo, f0 + seg))
                    add(*eff(qb, Kf.permute(1, 0, 2).unsqueeze(0), Vf.permute(1, 0, 2).unsqueeze(0), None, True,
                             scale=scale)[:2])
                    del Kf, Vf
            Ln = p_last + 1 - lo
            Kn, Vn = rows(lo, p_last + 1)
            Kn, Vn = Kn.permute(1, 0, 2).unsqueeze(0), Vn.permute(1, 0, 2).unsqueeze(0)
            Lp = (Ln + 15) // 16 * 16  # aligned mask rows for the kernel
            if self.use_pk and adt == torch.float16 and rel.dtype == torch.float32:
                mask = self.kern.pmoe.attn_mask(rel, a, tq, W, full, p_first, lo, Ln, Lp).view(1, nkv, G * tq, Lp)
            else:
                d = (torch.arange(p_first, p_last + 1, device=dev)[:, None]
                     - torch.arange(lo, p_last + 1, device=dev)[None])
                mask = torch.empty(1, nkv, G * tq, Lp, device=dev, dtype=adt)
                gb = torch.gather(rel[a:b].to(adt).permute(1, 0, 2), 2,
                                  d.clamp(0, E - 1).unsqueeze(0).expand(nkv * G, -1, -1))  # [h, t, key] in fp16
                gb.masked_fill_(d >= E, 0.0)
                gb.masked_fill_((d < 0) if full else ((d < 0) | (d >= W)), float("-inf"))
                mask.view(nkv * G, tq, Lp)[:, :, :Ln].copy_(gb)
                del gb
            add(*eff(qb, Kn, Vn, mask[..., :Ln], True, scale=scale)[:2])
            del mask, Kn, Vn
            ob = (num / den.unsqueeze(-1)).view(nkv, G, tq, hd).permute(2, 0, 1, 3).reshape(tq, nkv * G, hd)
            out[a:b] = ob
        return out

    def _attn_prefill_pk(self, app, lw, q, k, v, r, sink, pos0):
        """Prompt attention as one kernel (pattn_cuda) with the relative bias computed inside from r [T, nhl, d_rel];
        every key is read where it is stored: full layers, the cache (int8 or fp16) after this chunk's keys are written;
        sliding windows, the ring's last window - 1 positions followed by this chunk's keys. None if the kernel is
        unavailable (the caller then takes the fused attention with a mask)."""
        try:
            kern = self.kern.pattn
        except Exception as e:  # noqa: BLE001
            print(f"[inkling_tp] prompt attention kernel unavailable, using the masked fused attention: {e!r}"[:300],
                  flush=True)
            self.use_pa = False
            return None
        cfg, T = self.cfg, q.shape[0]
        W = cfg.window
        pt = getattr(lw, "pt16", None)
        if pt is None:
            from .pattn_cuda import pt16
            pt = lw.pt16 = pt16(lw.rel_proj)
        kc, vc = self.kc[app], self.vc[app]
        if lw.full:
            self._kv_put(app, slice(pos0, pos0 + T), k, v)
            return kern(q, r, sink, pt, kc, vc, self.ksc[app], self.vsc[app], pos0, 0, pos0 + T, True, W)
        Wr = kc.shape[0]
        kbase = max(0, pos0 - W + 1)
        old = torch.arange(kbase, pos0, device=q.device) % Wr
        K = torch.cat([kc[old], k.to(kc.dtype)])  # row j holds position kbase + j
        V = torch.cat([vc[old], v.to(vc.dtype)])
        keep = min(T, W)
        slots = torch.arange(pos0 + T - keep, pos0 + T, device=q.device) % Wr
        kc[slots] = k[T - keep:].to(kc.dtype)
        vc[slots] = v[T - keep:].to(vc.dtype)
        return kern(q, r, sink, pt, K, V, None, None, pos0, kbase, pos0 + T - kbase, False, W)

    def _attn_prefill_masked(self, app, full, q, k, v, rel, sink, pos0):
        """Prompt attention: the relative-position bias, the causal/sliding mask and the sink logit (an extra key with
        zero key and value) form one additive mask for scaled_dot_product_attention, over blocks of queries."""
        cfg, T = self.cfg, q.shape[0]
        dev = q.device
        if full:
            self._kv_put(app, slice(pos0, pos0 + T), k, v)
            K, V = self._kv_rows(app, 0, pos0 + T)
            Pk = torch.arange(pos0 + T, device=dev)
        else:
            W, Wr = cfg.window, self.kc[app].shape[0]
            start = max(0, pos0 - W + 1)
            old = torch.arange(start, pos0, device=dev)
            K = torch.cat([self.kc[app][old % Wr].float(), k])
            V = torch.cat([self.vc[app][old % Wr].float(), v])
            Pk = torch.arange(start, pos0 + T, device=dev)
            keep = min(T, W)
            slots = torch.arange(pos0 + T - keep, pos0 + T, device=dev) % Wr
            self.kc[app][slots] = k[T - keep:].to(self.kc[app].dtype)
            self.vc[app][slots] = v[T - keep:].to(self.vc[app].dtype)
        h, G = q.shape[1], q.shape[1] // K.shape[1]
        Lk, E = K.shape[0], rel.shape[-1]
        zero = torch.zeros(1, h, cfg.hd, device=dev)
        Kx = torch.cat([K.float().repeat_interleave(G, dim=1), zero]).permute(1, 0, 2)[None]  # [1, h, Lk + 1, hd]
        Vx = torch.cat([V.float().repeat_interleave(G, dim=1), zero]).permute(1, 0, 2)[None]
        out = torch.empty_like(q)
        step = max(64, min(T, (256 << 20) // (4 * h * (Lk + 1))))  # keep the mask near 256 MB
        for a in range(0, T, step):
            b = min(T, a + step)
            d = torch.arange(pos0 + a, pos0 + b, device=dev)[:, None] - Pk[None, :]  # [t, Lk]
            allowed = (d >= 0) if full else ((d >= 0) & (d < cfg.window))
            bias = rel[a:b].permute(1, 0, 2).gather(2, d.clamp(0, E - 1).unsqueeze(0).expand(h, -1, -1))
            bias = torch.where(d < E, bias, torch.zeros((), device=dev)).masked_fill(~allowed, float("-inf"))
            mask = torch.cat([bias, sink[a:b].T.unsqueeze(-1).float()], dim=-1)  # [h, t, Lk + 1]
            o = F.scaled_dot_product_attention(q[a:b].float().permute(1, 0, 2)[None], Kx, Vx, attn_mask=mask[None])
            out[a:b] = o[0].permute(1, 0, 2)
        return out

    def attn_decode(self, app, full, q, k, v, rel, sink, P):
        cfg = self.cfg
        kc, vc, ksc, vsc = self.kc[app], self.vc[app], self.ksc[app], self.vsc[app]
        n = kc.shape[0]
        slot = P if full else P % n
        if ksc is not None:
            (kq, ks), (vq, vs) = quant_kv(k), quant_kv(v)
            kc.index_copy_(0, slot, kq)
            ksc.index_copy_(0, slot, ks)
            vc.index_copy_(0, slot, vq)
            vsc.index_copy_(0, slot, vs)
        else:
            kc.index_copy_(0, slot, k.to(kc.dtype))
            vc.index_copy_(0, slot, v.to(vc.dtype))
        if self.kern is not None:
            return self.kern.attn_decode(q, kc, vc, rel, sink, P, full, cfg.window, ksc=ksc, vsc=vsc)
        if ksc is not None:
            kc, vc = dequant_kv(kc, ksc, torch.float32), dequant_kv(vc, vsc, torch.float32)
        s = torch.arange(n, device=q.device)
        if full:
            Pk = s
        else:
            Pk = P - torch.remainder(P - s, n)  # the newest position held by each ring slot
        d = (P.view(1, 1) - Pk.view(1, -1))
        allowed = (d >= 0) & (Pk.view(1, -1) >= 0)
        if not full:
            allowed = allowed & (d < cfg.window)
        return self._attend(q, kc, vc, rel, sink, d, allowed)

    # -- experts
    def moe_part(self, lw, x, idx, wts):
        """This rank's partial sum of the experts (to be all-reduced) and whether the sum must become fp32 after it."""
        cfg = self.cfg
        T = x.shape[0]
        if T == 1 and self.kern is not None and lw.efmt != "dense":
            return self.kern.moe_decode(lw, x[0], idx[0], wts[0], cfg.gate_cap, cfg.up_cap).view(1, -1), False
        if T == 1:
            w13, w2 = self.experts_dense(lw, idx[0])
            gu = torch.einsum("krh,h->kr", w13.float(), x[0].float())
            act = self._act(gu)
            y = torch.einsum("khi,ki->kh", w2.float(), act.to(self.wdtype).float())
            return (wts[0, :, None] * y).sum(0, keepdim=True), False
        if self.use_pmoe and lw.efmt != "dense":
            tp = self.tp
            # the fp16 sum goes straight into the fp16 prompt all-reduce (same values as fp32 rounded there)
            out16 = tp.world > 1 and tp.ar16 and (tp.ar is None or T * cfg.H > tp.ar.cap)
            return self.kern.pmoe(lw, x, idx, wts, cfg.gate_cap, cfg.up_cap, out16), out16
        return self.moe_prompt(lw, x, idx, wts), False

    def moe(self, lw, x, idx, wts):
        part, to32 = self.moe_part(lw, x, idx, wts)
        out = self.tp.all_reduce(part)
        return out.float() if to32 else out

    def moe_prompt(self, lw, x, idx, wts):
        """Experts for a prompt chunk: sort the (token, expert) pairs by expert once (one host sync for the counts),
        run each used expert's two matmuls on its contiguous slice, then one activation and one index_add."""
        cfg = self.cfg
        T, k = idx.shape
        flat = idx.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=cfg.E).tolist()
        tok = order // k
        xs = x[tok].to(self.wdtype)
        used = [e for e in range(cfg.E) if counts[e]]
        ends, acc = {}, 0
        for e in range(cfg.E):
            acc += counts[e]
            ends[e] = acc
        groups = [used[g:g + 16] for g in range(0, len(used), 16)]  # dequantize up to 16 experts at a time
        gu = torch.empty(T * k, 2 * self.Il, device=x.device, dtype=self.wdtype)
        for grp in groups:
            w13 = self.experts_dense_one(lw, grp, 13)
            for n, e in enumerate(grp):
                a, b = ends[e] - counts[e], ends[e]
                torch.mm(xs[a:b], w13[n].t(), out=gu[a:b])
            del w13
        act = self._act(gu.float()).to(self.wdtype)
        del gu
        ys = torch.empty(T * k, cfg.H, device=x.device, dtype=self.wdtype)
        for grp in groups:
            w2 = self.experts_dense_one(lw, grp, 2)
            for n, e in enumerate(grp):
                a, b = ends[e] - counts[e], ends[e]
                torch.mm(act[a:b], w2[n].t(), out=ys[a:b])
            del w2
        out = torch.zeros(T, cfg.H, device=x.device)
        return out.index_add_(0, tok, ys.float() * wts.flatten()[order, None])

    def _act(self, gu):
        cfg = self.cfg
        gate, up = gu[..., 0::2], gu[..., 1::2]
        return softcap(gate, cfg.gate_cap) * torch.sigmoid(gate) * softcap(up, cfg.up_cap)

    # -- layers
    def _drive(self, g):
        """Run a step generator (layer_steps, hidden_steps), all-reducing each partial sum it yields at once."""
        try:
            t = next(g)
            while True:
                t = g.send(self.tp.all_reduce(t))
        except StopIteration as e:
            return e.value

    def layer(self, L, app, x, Bs, msgs, P, pos0, tau):
        return self._drive(self.layer_steps(L, app, x, Bs, msgs, P, pos0, tau))

    def layer_steps(self, L, app, x, Bs, msgs, P, pos0, tau):
        """One layer application as a generator: yields the out-projection's and the experts' partial sums and
        receives their all-reduced values; returns the layer output."""
        cfg, lw, dec = self.cfg, self.layers[L], pos0 is None
        conv = self.conv[app]
        tr = self.trace
        if tr is not None:
            tr[(app, "x")] = x[0].float().clone()
        if msgs is not None:
            gq, gk, gv, gm = (lw.ctrl[k] for k in ("q", "k", "v", "mlp"))
            mq, mk, mv, mm = msgs.unbind(1)
        else:
            gq = gk = gv = gm = mq = mk = mv = mm = None
        pk = not dec and self.use_pk and tr is None
        if lw.full:
            if pk:
                qh, kh, vh = self.kern.pmoe.attn_res(Bs + [x], lw.attn_q).unbind(1)
                qn, kn, vn = call(f_inputs_full_a, dec, qh, kh, vh, lw.q_norm, lw.k_norm, lw.v_norm, cfg.eps,
                                  gq, gk, gv, mq, mk, mv)
            else:
                qn, kn, vn = call(f_inputs_full, dec, Bs, x, lw.attn_q, lw.q_norm, lw.k_norm, lw.v_norm, cfg.eps,
                                  cfg.H, gq, gk, gv, mq, mk, mv)
            qa, ka, va = self.lin(qn, lw.Wq), self.lin(kn, lw.Wk), self.lin(vn, lw.Wv)
        else:
            if pk:
                a = x if L == 0 else self.kern.pmoe.attn_res(Bs + [x], lw.attn_q[:1])[:, 0]
                qn, kn, vn = call(f_inputs_sliding_a, dec, a, lw.in_norm, cfg.eps, gq, gk, gv, mq, mk, mv)
            else:
                qn, kn, vn = call(f_inputs_sliding, dec, Bs, x, lw.attn_q, lw.in_norm, cfg.eps, cfg.H, L == 0,
                                  gq, gk, gv, mq, mk, mv)
            if msgs is None:
                qa, ka, va = self.lin(qn, lw.Wqkv).split([lw.Wq.shape[0], lw.Wk.shape[0], lw.Wv.shape[0]], dim=-1)
            else:
                qa, ka, va = self.lin(qn, lw.Wq), self.lin(kn, lw.Wk), self.lin(vn, lw.Wv)
        if tr is not None:
            tr[(app, "qkv")] = torch.cat([qa, ka, va], dim=-1)[0].clone()
        pa = not dec and self.use_pa and tr is None
        q, g, rel, s, k, v = call(
            f_qkv_post, dec, qa, ka, va, lw.q_split, lw.q_scale, lw.rel_scale, None if pa else lw.rel_proj,
            tau if lw.full else None, getattr(lw, "k_conv", None), getattr(lw, "v_conv", None), conv[0], conv[1],
            getattr(lw, "k_static", None), getattr(lw, "v_static", None), self.nhl, self.nkvl, cfg.hd, cfg.d_rel,
            cfg.qk_clip, cfg.rel_clip, cfg.eps, cfg.K)
        if dec:
            o = self.attn_decode(app, lw.full, q, k, v, rel, s, P)
        elif pa:
            o = self._attn_prefill_pk(app, lw, q, k, v, rel, s, pos0)
            if o is None:  # kernel unavailable: rel holds r
                o = self.attn_prefill(app, lw.full, q, k, v, rel @ lw.rel_proj, s, pos0)
        else:
            o = self.attn_prefill(app, lw.full, q, k, v, rel, s, pos0)
        og = call(f_gate, dec, o, g)
        h = yield self.lin(og, lw.Wo)
        if pk:
            boundary = L % cfg.block == 0
            resid = call(f_post_attn_1, dec, h, lw.attn_conv, conv[2], x, boundary, cfg.K)
            m = self.kern.pmoe.attn_res((Bs + [x] if boundary else Bs) + [resid], lw.mlp_q)[:, 0]
            x16, idx, wts = call(f_post_attn_2, dec, m, gm, mm, lw.mlp_norm, lw.router, lw.router_bias, cfg.eps,
                                 cfg.topk, cfg.route_scale, self.wdtype)
        else:
            resid, x16, idx, wts = call(
                f_post_attn, dec, h, lw.attn_conv, conv[2], x, Bs, L % cfg.block == 0, lw.mlp_q, gm, mm,
                lw.mlp_norm, lw.router, lw.router_bias, cfg.eps, cfg.H, cfg.K, cfg.topk, cfg.route_scale, self.wdtype)
        if tr is not None:
            tr[(app, "q")] = q[0].float().clone()
            tr[(app, "og")] = og[0].float().clone()
            tr[(app, "resid")] = resid[0].float().clone()
            tr[(app, "x16")] = x16[0].float().clone()
            tr[(app, "ids")] = idx[0].clone()
        part, to32 = self.moe_part(lw, x16, idx, wts)
        out = yield part
        if to32:
            out = out.float()
        return call(f_post_moe, dec, out, lw.mlp_conv, conv[3], resid, cfg.K)

    def hidden(self, tokens, P, pos0, img=None):
        """Final normalized hidden states [T, H] for `tokens` at positions P (pos0 = P[0] as int, or None).
        img = (mask [T] bool, features [n, H]): those positions take the image features instead of the (normalized)
        token embeddings, as the reference model's masked_scatter."""
        return self._drive(self.hidden_steps(tokens, P, pos0, img))

    def hidden_pair(self, a, b):
        """Two consecutive token groups a, b = (tokens, P, pos0) through the layers in lockstep, each one's
        all-reduces running on NCCL's stream while the other computes: per layer a's attention, b's attention (it reads
        a's keys of that layer), a's experts, b's experts, ... Every cache and short-conv state is still updated by a
        before b, so the results are those of hidden(a) then hidden(b)."""
        gens = [self.hidden_steps(*a), self.hidden_steps(*b)]
        done = [self.tp.all_reduce_async(next(g)) for g in gens]
        res, live = [None, None], [True, True]
        while live[0] or live[1]:
            for i in (0, 1):
                if not live[i]:
                    continue
                r = done[i]()
                try:
                    done[i] = self.tp.all_reduce_async(gens[i].send(r))
                except StopIteration as e:
                    res[i], live[i] = e.value, False
        return res

    def hidden_steps(self, tokens, P, pos0, img=None):
        """hidden() as a generator of the layers' partial sums (see layer_steps)."""
        cfg, dec = self.cfg, pos0 is None
        T = tokens.shape[0]
        x = call(f_embed, dec, self.embed_rows(tokens), self.embed_norm, cfg.eps)
        if img is not None:
            x = x.clone()
            x[img[0]] = img[1].to(x.dtype)
        tau = self.tau(P)
        Bs = []
        taps = [] if self.tap_log is not None else None
        visit = [0]

        def run(L, app, x, Bs, msgs=None):
            if taps is not None and visit[0] in self.tap_visits:
                taps.append(x.float())
            visit[0] += 1
            new = yield from self.layer_steps(L, app, x, Bs, msgs, P, pos0, tau)
            if L % cfg.block == 0:
                Bs = Bs + [x]
            return new, Bs

        for L in range(cfg.loop_start):
            x, Bs = yield from run(L, L, x, Bs)
        pre_x, pre_Bs = x, Bs
        n_pre = len(Bs)
        for L in range(cfg.loop_start, cfg.loop_end):
            x, Bs = yield from run(L, L, x, Bs)
        lazy = not dec and self.use_pk and self.trace is None  # prompt: each loop layer's 4 messages when needed
        for p in range(1, cfg.passes):
            mstates = Bs[n_pre + 1:] + [x]
            if lazy and len(mstates) <= 8:
                msgs = None  # (all of them at once: [T, n_loop, 4, H] fp32, 0.9 GB for a 2048-token chunk)
            else:
                msgs = call(f_messages, dec, mstates, self.msg_q, cfg.H).view(T, cfg.n_loop, 4, cfg.H)
            x, Bs = pre_x, pre_Bs
            for j, L in enumerate(range(cfg.loop_start, cfg.loop_end)):
                app = cfg.n_layers + (p - 1) * cfg.n_loop + j
                mj = msgs[:, j] if msgs is not None else self.kern.pmoe.attn_res(mstates, self.msg_q[4 * j:4 * j + 4])
                x, Bs = yield from run(L, app, x, Bs, mj)
            del mstates, msgs
        for L in range(cfg.loop_end, cfg.n_layers):
            x, Bs = yield from run(L, L, x, Bs)
        h = call(f_final, dec, Bs + [x], self.final_q, self.norm, cfg.eps, cfg.H)
        if self.trace is not None:
            self.trace[("final",)] = h[0].float().clone()
        if taps is not None:
            assert len(taps) == len(self.tap_visits), "tap visits out of range"
            t = torch.stack(taps + [h.float()], dim=1)
            if callable(self.tap_log):  # e.g. the draft model's prompt injection
                self.tap_log(t, P)
            else:
                self.tap_log.append(t)
        return h

    def logits(self, h, decode=False):
        U = self.unembed
        if self.dropped(U) and h.shape[0] == 1 and self.kern is not None:
            # int8 GEMV (rounded to fp16 like F.linear in fp16), no dequantized copy of the 0.5 GB unembedding
            q, sc = self.w8_of(U)
            x = h[0].float().contiguous()
            local = torch.empty(1, U.shape[0], device=h.device)
            self.kern.ext.f_gemv([q.data_ptr(), 0, 0, x.data_ptr(), 0, 0, local.data_ptr(), 0, 0, 0, 0, 0, 0,
                                  sc.data_ptr(), 0, 0], [1, U.shape[0], 0, 0, U.shape[1], 1, 0], [0.0, 0.0])
        elif self.dropped(U):
            local = torch.cat([F.linear(h.to(self.wdtype), self.dense16(U, slice(s, s + 16384))).float()
                               for s in range(0, U.shape[0], 16384)], dim=-1)
        else:
            local = self.lin(h, U)
        return call(f_softcap, decode, self.tp.gather_last(local), self.cfg.logit_cap)

    # -- public
    @torch.no_grad()
    def encode_images(self, images):
        """[(pixels, rows, cols), ...] -> features [sum of rows*cols, H] in order (one per image token)."""
        assert self.vision is not None, "this model has no vision encoder loaded"
        return torch.cat([self.vision.encode(px, r, c) for px, r, c in images])

    @torch.no_grad()
    def prefill(self, tokens, pos0: int, chunk=512, all_logits=False, img_feats=None):
        """Run tokens (list or 1-D tensor) starting at position pos0; returns logits of the last token
        (or of every token with all_logits). img_feats [n, H]: features for the n image placeholder tokens, in order."""
        tokens = torch.as_tensor(tokens, device=self.device, dtype=torch.long)
        is_img = None
        if img_feats is not None:
            is_img = tokens == self.image_token
            n = int(is_img.sum())
            if n != img_feats.shape[0]:
                raise ValueError(f"{n} image placeholder tokens but {img_feats.shape[0]} image features")
            slot = torch.cumsum(is_img.long(), 0) - 1
        outs = []
        for a in range(0, tokens.numel(), chunk):
            t = tokens[a:a + chunk]
            P = torch.arange(pos0 + a, pos0 + a + t.numel(), device=self.device)
            img = None
            if is_img is not None:
                mk = is_img[a:a + chunk]
                if bool(mk.any()):
                    img = (mk, img_feats[slot[a:a + chunk][mk]])
            n = t.numel()
            if (self.overlap and img is None and n >= 2 * OVERLAP_MIN and self.tp.world > 1 and self.device.type == "cuda"
                    and self.trace is None):
                c = n // 2
                ha, hb = self.hidden_pair((t[:c], P[:c], pos0 + a), (t[c:], P[c:], pos0 + a + c))
                h = torch.cat([ha, hb]) if all_logits else hb
            else:
                h = self.hidden(t, P, pos0 + a, img=img)
            outs.append(self.logits(h if all_logits else h[-1:]))
        return torch.cat(outs) if all_logits else outs[-1][0]

    @torch.no_grad()
    def decode(self, tok_t, pos_t):
        """One token: tok_t, pos_t are [1] long device tensors. No host syncs (CUDA-graph safe)."""
        h = self.hidden(tok_t, pos_t, None)
        return self.logits(h, decode=True)[0]
