"""The draft model (Inkling 2 "DSpark", math in draft.py) split over the two ranks, as fixed kernel lists
(draft_cuda.py) on static buffers:

* draft_plan(k): block of 8 rows at the anchor position (VerifyDecoder.pos, anchor token VerifyDecoder.tok[0]) through
  the 3 layers, then k steps of the recurrent head; draft token i goes to out[i] (default VerifyDecoder.tok[i]).
* inject_plan(nt): context K/V and recurrent-head features of the nt tokens the verify step just ran (its features
  VerifyDecoder.taps), at positions pos..pos+nt-1. Rows of drafts that end up rejected are overwritten later and are
  never attended before that (the draft only looks below its anchor).
* inject_prompt(taps, P): the same for a prompt chunk, in PyTorch (Model.tap_log hook).

Per rank: 12 of the 24 draft heads, 4 of 8 kv heads, 4608 of the 9216 MLP rows, the local half of the vocabulary
(base logits with the target's unembedding; the head's correction in low-rank form M = unembed @ hidden_out). Both
vocabulary products read NVFP4 copies (Round 21: nvfp4; the drafts only steer the proposals, the verify step decides).
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from .engine import RING_PAD, Model
from .fused import _ptr

DB, DRING = 8, 16  # draft_cuda
DRAFT_CTX = 32768  # the draft's full-attention layer looks back at most this far (a ring), so long contexts cost the
#                    draft a fixed 64 MB per GPU instead of 2 KB per position (it only steers the proposals)


_E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # midpoints of the E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6


@torch.no_grad()
def nvfp4(w):
    """[rows, K] -> NVFP4 (draft_cuda dbase4, dhead_b): E2M1 codes uint8 [rows, K / 2] (value 2 i in the low nibble
    of byte i, bit 3 the sign), e4m3 block scales uint8 [rows, K / 16] (bits), fp32 row scales [rows]: w ~ v * s * f
    with f = max|row| / (6 * 448), s = e4m3(max|block| / (6 f)), v the E2M1 value nearest to w / (s f)."""
    rows, K = w.shape
    w = w.float()
    f = (w.abs().amax(1) / (6.0 * 448.0)).clamp_min(1e-30)
    b = w.view(rows, K // 16, 16)
    s = (b.abs().amax(2) / (6.0 * f[:, None])).clamp(max=448.0).to(torch.float8_e4m3fn)
    d = s.float() * f[:, None]
    y = torch.where(d[..., None] > 0, b / d.clamp_min(1e-38)[..., None], torch.zeros_like(b))
    mag = torch.bucketize(y.abs(), torch.tensor(_E2M1_EDGES, device=w.device), out_int32=True)
    code = (mag + torch.where((y < 0) & (mag > 0), 8, 0)).to(torch.uint8).view(rows, K)
    return code[:, 0::2] | (code[:, 1::2] << 4), s.view(torch.uint8), f


def nvfp4_dequant(code, s, f):
    """nvfp4's output -> fp32 [rows, K] (tools)."""
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=code.device)
    rows = code.shape[0]
    v = torch.stack([lut[(code & 15).long()], lut[(code >> 4).long()]], -1).view(rows, -1)
    return (v.view(rows, -1, 16) * s.view(torch.float8_e4m3fn).float()[..., None]).view(rows, -1) * f[:, None]


def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def _rope(x, pos, theta):
    hd = x.shape[-1]
    inv = theta ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float64) / hd)
    ang = pos.to(torch.float64)[:, None] * inv[None]
    cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    a, b = x[..., : hd // 2], x[..., hd // 2:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class DraftTP:
    def __init__(self, m: Model, vd, model_dir, out=None):
        from safetensors import safe_open
        top = json.load(open(os.path.join(model_dir, "config.json")))
        c = top["mtp_config"]
        tp, dev = m.tp, m.device
        r, W = tp.rank, tp.world
        self.m, self.vd, self.ext = m, vd, m.kern.ext
        self.H, H = c["hidden_size"], c["hidden_size"]
        self.nl, self.rank = c["num_hidden_layers"], c["markov_rank"]
        nh, nkv, hd, I = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["intermediate_size"]
        assert H == m.cfg.H == 2304 and hd == 128 and c["block_size"] == DB and self.nl == 3 and self.rank == 256
        assert nh % W == 0 and nkv % W == 0 and I % W == 0
        self.nhl, self.nkvl, self.Il = nh // W, nkv // W, I // W
        assert self.Il == 2 * 2304, "the down projection is split into two K = 2304 halves"
        self.window, self.local = c["sliding_window_size"], set(c["local_layer_ids"])
        self.theta, self.eps = float(c.get("rope_theta", 1e6)), float(c.get("rms_norm_eps", 1e-6))
        self.cap = float(m.cfg.logit_cap)
        self.targets = list(c["target_layer_ids"])
        f = safe_open(os.path.join(model_dir, "mtp.safetensors"), framework="pt", device="cpu")
        h16 = lambda t: t.to(device=dev, dtype=torch.float16).contiguous()  # noqa: E731
        f32 = lambda t: t.to(device=dev, dtype=torch.float32).contiguous()  # noqa: E731
        qs, ks = slice(r * self.nhl * hd, (r + 1) * self.nhl * hd), slice(r * self.nkvl * hd, (r + 1) * self.nkvl * hd)
        ms = slice(r * self.Il, (r + 1) * self.Il)
        self.L = []
        worst = 0.0
        for i in range(self.nl):
            p, a = f"layers.{i}.", f"layers.{i}.self_attn."
            g = lambda n: f.get_slice(n)  # noqa: E731
            lw = {}
            lw["qkv"] = h16(torch.cat([g(a + "q_proj.weight")[qs], g(a + "k_proj.weight")[ks],
                                       g(a + "v_proj.weight")[ks]]))
            lw["wo"] = h16(g(a + "o_proj.weight")[:, qs])
            lw["gu"] = h16(torch.cat([g(p + "mlp.gate_proj.weight")[ms], g(p + "mlp.up_proj.weight")[ms]]))
            down = g(p + "mlp.down_proj.weight")[:, ms]
            lw["down0"], lw["down1"] = h16(down[:, :2304]), h16(down[:, 2304:])
            lw["kv_ctx"] = h16(torch.cat([g(a + "k_proj_ctx.weight")[ks], g(a + "v_proj_ctx.weight")[ks]]))
            for k, n in (("attn_norm", p + "input_layernorm.weight"), ("ffn_norm", p + "post_attention_layernorm.weight"),
                         ("dflare", p + "dflare_norm.weight"), ("q_norm", a + "q_norm.weight"),
                         ("k_norm", a + "k_norm.weight"), ("k_norm_ctx", a + "k_norm_ctx.weight")):
                lw[k] = f32(f.get_tensor(n))
            for k in ("qkv", "wo", "gu", "down0", "down1", "kv_ctx"):  # BF16 -> fp16 losses (range)
                worst = max(worst, float(lw[k].float().abs().max()))
            self.L.append(lw)
        assert worst < 6e4, "draft weights exceed the fp16 range"
        # the drafting GEMVs (8 block rows) run on tensor cores from int8 copies in the tiled layout (engine.quant8,
        # tile8; spec_cuda gemv_tc_kernel): half the bytes of fp16; the context K/V projection of inject_plan in int8 too
        from .engine import quant8, tile8
        for lw in self.L:
            for k in ("qkv", "wo", "gu", "down0", "down1"):
                lw[k + "_rk"] = tuple(lw[k].shape)
                lw[k] = tile8(*quant8(lw[k]))
            self._q8(lw["kv_ctx"])
        self.fuse = torch.softmax(f.get_tensor("fuse_weight").float(), dim=-1).to(dev).contiguous()  # [4 rows, taps]
        self.mask = f32(f.get_tensor("mask_embed"))
        self.out_norm = f32(f.get_tensor("norm.weight"))
        mh = "markov_head."
        self.rnn_norm = f32(f.get_tensor(mh + "dflare_norm.weight"))
        self.W1 = h16(f.get_tensor(mh + "markov_w1.weight"))
        rnn = f.get_tensor(mh + "rnn_proj.weight")
        R = self.rank
        self.Wsx, self.Wc, self.Wx = h16(rnn[:, :2 * R]), h16(rnn[:, 2 * R:2 * R + H]), h16(rnn[:, 2 * R + H:])
        self.rnn_b = f32(f.get_tensor(mh + "rnn_proj.bias"))
        ho_w, ho_b = f32(f.get_tensor(mh + "hidden_out.weight")), f32(f.get_tensor(mh + "hidden_out.bias"))
        U = m.unembed  # local vocabulary rows, fp16 [Vl, H]
        self.Vl = U.shape[0]
        # the head's correction M = U @ hidden_out [Vl, R] in int8 (engine.quant8; 27 MB per GPU read per draft step)
        self.M = torch.empty(self.Vl, R, device=dev, dtype=torch.uint8)
        self.Msc = torch.empty(self.Vl, R // 64, device=dev, dtype=torch.float16)
        self.Mb = torch.empty(self.Vl, device=dev, dtype=torch.float32)
        # Round 21: NVFP4 copies of U (chunk-major like the experts, rows padded to Vp: draft_cuda dbase4) and of M
        # (dhead_b): 134 + 15 MB per GPU read per drafting cycle and step instead of 245 + 27. self.f4
        # ($INKLING_DRAFT_F4): 0 the int8 copies; 1 the NVFP4 ones (~5% of the first drafts differ from int8's);
        # 2 the NVFP4 ones for each block's 4 best rows, the best 16 of those rescored from the int8 copies (dhead_c)
        self.f4 = int(os.environ.get("INKLING_DRAFT_F4", "2"))
        # Round 22: in sampling cycles (f4 = 2) draw each draft from the draft's own distribution over its 32
        # candidates (speculative sampling proper: kept with probability min(1, p / q) instead of p); self.sample = 0
        # ($INKLING_DRAFT_SAMPLE=0): argmax drafts in every cycle
        self.sample = int(os.environ.get("INKLING_DRAFT_SAMPLE", "1"))
        self.Vp, C = (self.Vl + 31) // 32 * 32, H // 32
        self.U4 = torch.zeros(C, self.Vp, 16, device=dev, dtype=torch.uint8)
        self.U4s = torch.zeros(C, self.Vp, 2, device=dev, dtype=torch.uint8)
        self.U4f = torch.zeros(self.Vp, device=dev, dtype=torch.float32)
        self.M4 = torch.empty(self.Vl, R // 2, device=dev, dtype=torch.uint8)
        self.M4s = torch.empty(self.Vl, R // 16, device=dev, dtype=torch.uint8)
        self.M4f = torch.empty(self.Vl, device=dev, dtype=torch.float32)
        for s in range(0, self.Vl, 8192):
            u = m.dense16(U, slice(s, s + 8192)).float()  # dequantized if the fp16 original was freed
            n, mm = u.shape[0], u @ ho_w
            self.M[s:s + n], self.Msc[s:s + n] = quant8(mm.half())
            self.M4[s:s + n], self.M4s[s:s + n], self.M4f[s:s + n] = nvfp4(mm)
            self.Mb[s:s + n] = u @ ho_b
            q4, s4, f4 = nvfp4(u)
            self.U4[:, s:s + n] = q4.view(n, C, 16).transpose(0, 1)
            self.U4s[:, s:s + n] = s4.view(n, C, 2).transpose(0, 1)
            self.U4f[s:s + n] = f4
            del u, mm, q4, s4, f4
        self.b4grid = 2 * torch.cuda.get_device_properties(dev).multi_processor_count  # (dbase4: 2 blocks per SM)
        del f
        # caches: layer i full (position-indexed) or a ring of window + RING_PAD positions
        # per layer: attention window (positions looked back) and cache rows; the full layer keeps a position-indexed
        # cache up to DRAFT_CTX positions, beyond that a ring of the last DRAFT_CTX
        self.full = [i not in self.local and m.max_ctx <= DRAFT_CTX for i in range(self.nl)]
        self.win = [self.window if i in self.local else min(m.max_ctx, DRAFT_CTX) for i in range(self.nl)]
        self.n = [m.max_ctx if self.full[i] else self.win[i] + RING_PAD for i in range(self.nl)]
        self.kc = [torch.zeros(n, self.nkvl, hd, device=dev, dtype=torch.float16) for n in self.n]
        self.vc = [torch.zeros(n, self.nkvl, hd, device=dev, dtype=torch.float16) for n in self.n]
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float32)  # noqa: E731
        self.ctx16, self.kvctx, self.frnn = z(3, DB, H), z(3, DB, 2 * self.nkvl * hd), z(DRING, H)
        self.ctxrow, self.state = z(H), z(R)
        self.prev = torch.zeros(1, dtype=torch.int64, device=dev)
        self.x, self.h16 = z(DB, H), z(DB, H)
        self.qkvd = z(DB, (self.nhl + 2 * self.nkvl) * hd)
        self.qd, self.kb, self.vb = z(DB, self.nhl, hd), z(DB, self.nkvl, hd), z(DB, self.nkvl, hd)
        self.S = [(n + 63) // 64 for n in self.n]
        Smax = 64 + 1  # <= 64 context split blocks + the block itself
        self.pm, self.pl = z(DB * self.nhl, Smax), z(DB * self.nhl, Smax)
        self.pacc = z(DB * self.nhl, Smax, hd)
        self.od, self.hp = z(DB, self.nhl * hd), z(DB, H)
        self.gu, self.a16 = z(DB, 2 * self.Il), z(DB, self.Il)
        self.base, self.jc, self.jx = z(DB, self.Vl), z(DB, 3 * R), z(3 * R)
        self.j, self.latent = z(3 * R), z(R)
        nblk = (self.Vl + 127) // 128
        self.bval = z(4 * nblk)  # (dhead_b: block maxima, or 4 candidates per block for dhead_c)
        self.bidx = torch.zeros(4 * nblk, dtype=torch.int32, device=dev)
        self.ncand = 4 * nblk
        self.cnt_a = torch.zeros(1, dtype=torch.int32, device=dev)
        self.cnt_b = torch.zeros(1, dtype=torch.int32, device=dev)
        self.out = vd.tok if out is None else out
        # Round 23: each draft step's confidence (dhead_c: the top candidate's probability), written straight into
        # host-mapped memory, where the host reads it once the draft has run to choose how many drafts to verify
        from .cuda_ops import host_mapped
        self._conf_mm, conf_h, self._conf_dev = host_mapped(self.ext, 4096)
        self.conf_h = conf_h[:4 * DB].view(torch.float32)
        self.ring_skip = 1  # attention skips ring chunks without a live position (draft_cuda d_attn; 0: tools)
        self.ext.d_attn_init()  # (the attention kernel's shared memory limit; before any graph capture)
        ar = tp.ar
        self.ar = [ar.base, ar.base + 4096, _ptr(ar.counter)]
        self.ar_i = [ar.slot, ar.rank]
        self.plans = {}

    # ------------------------------------------------------------------------------------------- plans
    def _q8(self, w):
        """int8 copy of a draft weight (or the target's unembedding) when int8 decode weights are on."""
        if not self.m.w8_on:
            return None
        hit = self.m.w8_of(w)
        if hit is None:
            from .engine import quant8
            q, sc = quant8(w)
            self.m.w8[id(w)] = (w, q, sc)
            self.m.reg_tiled(w)  # (the verify step's GEMV takes the tiled copy: tensor cores)
            hit = (q, sc)
        return hit

    def _tc(self, lw, name, x, xstr, y, ystr, accumulate=0):
        """y[n] (+)= W x[n] for the DB block rows on tensor cores (W: a layer weight's tiled int8 copy, scales)."""
        q, sc = lw[name]
        R, K = lw[name + "_rk"]
        return ("gemv8tc", self.ext.d_gemv8tc, [q.data_ptr(), sc.data_ptr(), x, y], [R, K, xstr, ystr, DB, accumulate],
                None)

    def _gemv8(self, segs, nt, accumulate=0):
        """segs: (W [rows, K] fp16, x pointer, xstr, y pointer, ystr)."""
        K = segs[0][0].shape[1]
        assert all(s[0].shape[1] == K and s[0].dtype == torch.float16 and s[0].is_contiguous() for s in segs)
        pad = lambda xs, v=0: list(xs) + [v] * (3 - len(xs))  # noqa: E731
        # int8 for narrow GEMVs (base logits), and whenever the fp16 original was freed
        q8 = [self._q8(s[0]) for s in segs] if nt <= 3 or any(self.m.dropped(s[0]) for s in segs) else [None]
        if all(q is not None for q in q8):
            P = pad([q[0].data_ptr() for q in q8]) + pad([s[1] for s in segs]) + pad([s[3] for s in segs]) + \
                pad([q[1].data_ptr() for q in q8])
        else:
            P = pad([s[0].data_ptr() for s in segs]) + pad([s[1] for s in segs]) + pad([s[3] for s in segs])
        I = [len(segs)] + pad([s[0].shape[0] for s in segs]) + [K] + pad([s[2] for s in segs]) + \
            pad([s[4] for s in segs]) + [nt, accumulate]
        return ("gemv8", self.ext.d_gemv8, P, I, None)

    def draft_plan(self, k):
        if ("d", k) in self.plans:
            return self.plans[("d", k)]
        assert 1 <= k <= DB - 1 and k <= self.out.numel() - 1
        H, vd, hd = self.H, self.vd, 128
        ptr = lambda t, off=0: t.data_ptr() + off * t.element_size()  # noqa: E731
        dec = vd.decide  # (its candidate counts are cleared here: argmax drafts unless head_c samples them)
        ops = [("sel", self.ext.d_sel, [ptr(self.frnn), ptr(vd.pos), ptr(vd.tok), ptr(self.ctxrow), ptr(self.state),
                                        ptr(self.prev), ptr(dec.cn)], [self.rank], None),
               ("emb", self.ext.d_emb, [self.m.embed_ptr, ptr(vd.tok), ptr(self.m.embed_norm), ptr(self.mask),
                                        ptr(self.L[0]["attn_norm"]), ptr(self.x), ptr(self.h16)], [],
                [self.m.cfg.eps, self.eps])]
        qrow = self.qkvd.shape[1]
        for i, lw in enumerate(self.L):
            full = self.full[i]
            nxt = self.L[i + 1]["attn_norm"] if i + 1 < self.nl else self.out_norm
            ops.append(self._tc(lw, "qkv", ptr(self.h16), H, ptr(self.qkvd), qrow))
            ops.append(("qk", self.ext.d_qk, [ptr(self.qkvd), ptr(lw["q_norm"]), ptr(lw["k_norm"]), ptr(self.qd),
                                              ptr(self.kb), ptr(self.vb), ptr(vd.pos)],
                        [self.nhl, self.nkvl, qrow, DB], [self.eps, self.theta]))
            ops.append(("attn", self.ext.d_attn, [ptr(self.qd), ptr(self.kc[i]), ptr(self.vc[i]), ptr(self.kb),
                                                  ptr(self.vb), ptr(vd.pos), ptr(self.pm), ptr(self.pl),
                                                  ptr(self.pacc), ptr(self.od)],
                        [int(full), self.win[i], self.n[i], self.nkvl, self.nhl // self.nkvl, self.S[i],
                         min(self.S[i], 64), self.ring_skip], None))
            ops.append(self._tc(lw, "wo", ptr(self.od), self.nhl * hd, ptr(self.hp), H))
            ops.append(("post", self.ext.d_post, [ptr(self.hp), ptr(self.x), ptr(lw["ffn_norm"]), ptr(self.h16)]
                        + self.ar, self.ar_i, [self.eps]))
            ops.append(self._tc(lw, "gu", ptr(self.h16), H, ptr(self.gu), 2 * self.Il))
            ops.append(("act", self.ext.d_act, [ptr(self.gu), ptr(self.a16)], [self.Il, DB], None))
            ops.append(self._tc(lw, "down0", ptr(self.a16), self.Il, ptr(self.hp), H))
            ops.append(self._tc(lw, "down1", ptr(self.a16, 2304), self.Il, ptr(self.hp), H, accumulate=1))
            ops.append(("post", self.ext.d_post, [ptr(self.hp), ptr(self.x), ptr(nxt), ptr(self.h16)] + self.ar,
                        self.ar_i, [self.eps]))
        # h16 rows: fp16(final norm(x)); base logits and the head's per-row terms for rows 1..k
        U = self.m.unembed
        if self.f4:  # base logits of rows 1..k from the NVFP4 copy of the target's unembedding (dbase4)
            ops.append(("base4", self.ext.d_base4, [ptr(self.U4), ptr(self.U4s), ptr(self.U4f), ptr(self.h16),
                                                    ptr(self.base)], [self.Vl, self.Vp, k, self.b4grid], None))
        else:  # from its int8 copy: the verify step's (persistent) GEMV
            ops.append(vd._gemv(k, [(U, self.h16[1:], self.base)], round_out=0))
        ops.append(self._gemv8([(self.Wc, ptr(self.h16, H), H, ptr(self.jc), 3 * self.rank)], k))
        ops.append(self._gemv8([(self.Wx, ptr(self.ctxrow), H, ptr(self.jx), 3 * self.rank)], 1))
        for s in range(k):
            ops.append(("head_a", self.ext.d_head_a, [ptr(self.Wsx), ptr(self.W1), ptr(self.prev), ptr(self.state),
                                                      ptr(self.jc, s * 3 * self.rank), ptr(self.jx), ptr(self.rnn_b),
                                                      ptr(self.j), ptr(self.latent), ptr(self.cnt_a)],
                        [3 * self.rank], None))
            mp = [ptr(self.M4), ptr(self.M4s), ptr(self.M4f)] if self.f4 else [ptr(self.M), ptr(self.Msc)]
            ops.append(("head_b", self.ext.d_head_b, mp + [ptr(self.Mb), ptr(self.base, s * self.Vl), ptr(self.latent),
                                                           ptr(self.bval), ptr(self.bidx), ptr(self.cnt_b),
                                                           ptr(self.prev), ptr(self.out, s + 1)] + self.ar,
                        [self.Vl] + self.ar_i + ([1] if self.f4 == 2 else []), [self.cap]))
            if self.f4 == 2:  # the candidates rescored from the int8 copies; the token, both ranks
                q8, s8 = self.m.w8_of(U)
                # (sampling cycles: the token drawn from the candidates' distribution, which goes to the decision)
                smp = [ptr(dec.prm), ptr(vd.pos), ptr(dec.cn, s), ptr(dec.ctok, 32 * s), ptr(dec.cq, 32 * s)] \
                    if self.sample else []
                conf = [self._conf_dev + 4 * s]  # (where this step's confidence goes: host-mapped)
                ops.append(("head_c", self.ext.d_head_c, [ptr(self.bval), ptr(self.bidx), ptr(q8), ptr(s8),
                                                          ptr(self.M), ptr(self.Msc), ptr(self.Mb),
                                                          ptr(self.h16, (1 + s) * H), ptr(self.latent), ptr(self.prev),
                                                          ptr(self.out, s + 1)] + self.ar + smp + conf,
                            [self.ncand, self.Vl] + self.ar_i + ([s] if self.sample else []), [self.cap]))
        self.plans[("d", k)] = ops
        return ops

    def inject_plan(self, nt):
        if ("i", nt) in self.plans:
            return self.plans[("i", nt)]
        vd, H = self.vd, self.H
        ntap = len(self.targets)
        ops = [("ctx", self.ext.d_ctx, [vd.taps.data_ptr(), self.fuse.data_ptr()]
                + [self.L[i]["dflare"].data_ptr() for i in range(3)] + [self.rnn_norm.data_ptr(),
                                                                       self.ctx16.data_ptr(), self.frnn.data_ptr(),
                                                                       vd.pos.data_ptr()], [nt, ntap], [self.eps])]
        assert vd.taps.shape[1] == ntap
        segs = [(self.L[i]["kv_ctx"], self.ctx16[i], self.kvctx[i]) for i in range(3)]
        ops.append(vd._gemv(nt, segs, round_out=0))
        ops.append(("kv_ctx", self.ext.d_kv_ctx, [self.kvctx.data_ptr()] + [lw["k_norm_ctx"].data_ptr() for lw in self.L]
                    + [t.data_ptr() for t in self.kc] + [t.data_ptr() for t in self.vc] + [vd.pos.data_ptr()],
                    [nt, self.nkvl] + [0 if self.full[i] else self.n[i] for i in range(3)],
                    [self.eps, self.theta]))
        self.plans[("i", nt)] = ops
        return ops

    @staticmethod
    def run(ops):
        for name, fn, P, I, D in ops:
            if D is None:
                fn(P, I)
            else:
                fn(P, I, D)

    # ------------------------------------------------------------------------------------------- prompt
    @torch.no_grad()
    def inject_prompt(self, taps, P):
        """taps [T, ntaps, H] target features of positions P [T] (a prompt chunk) -> draft caches and f_rnn ring."""
        taps = taps.float()
        T = taps.shape[0]
        for i, lw in enumerate(self.L):
            mix = torch.einsum("nth,t->nh", taps, self.fuse[i])
            ctx = _rms(mix, lw["dflare"], self.eps).half()
            kv = F.linear(ctx, lw["kv_ctx"]).float()
            k = kv[:, : self.nkvl * 128].view(T, self.nkvl, 128)
            v = kv[:, self.nkvl * 128:].view(T, self.nkvl, 128)
            k = _rope(_rms(k, lw["k_norm_ctx"], self.eps), P, self.theta)
            keep = slice(None) if self.full[i] else slice(max(0, T - self.win[i]), T)
            slots = P[keep] if self.full[i] else P[keep] % self.n[i]
            self.kc[i][slots] = k[keep].half()
            self.vc[i][slots] = v[keep].half()
        last = slice(max(0, T - DRING), T)
        f_rnn = _rms(torch.einsum("nth,t->nh", taps[last], self.fuse[self.nl]), self.rnn_norm, self.eps)
        self.frnn[P[last] % DRING] = f_rnn
