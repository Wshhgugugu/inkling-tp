"""Fused decode step for Model (CUDA, TP=2 with HostAR): the same math as Model.decode, as a fixed list of about
600 hand-written kernel launches on static buffers (Model.decode with torch.compile needs about 7,000). The prompt
(prefill) path, KV caches, conv states and snapshots stay Model's; this class only replaces the T = 1 step.

Kernels: see fused_cuda.py. Layer schedule, block-state bookkeeping and loop messages follow Model.hidden.
"""
from __future__ import annotations

import os

import torch

from .engine import Model

PRE_KEYS = ["fin_part", "fin_conv_w", "fin_conv_state", "fin_resid", "src_x", "embed", "tok", "embed_norm", "x",
            "save0", "save1", "v0", "v1", "v2", "v3", "v4", "Q", "norm0", "norm1", "norm2", "xn0", "xn1", "xn2",
            "m0", "m1", "m2", "gin0", "gin1", "gin2", "h0", "h1", "h2", "ar_flags", "ar_data", "ar_counter"]
POST_KEYS = ["part", "conv_w", "conv_state", "x", "resid", "v0", "v1", "v2", "v3", "v4", "Q", "norm", "x16", "mvec",
             "gin", "hbuf", "ar_flags", "ar_data", "ar_counter"]
TOK, POS = "<tok>", "<pos>"

# Decode attention (T = 1 here, the verify step in verify.py): cuda_ops attn_decode_kernel, grid (kv heads, split
# blocks), each split block takes every NS-th 64-key chunk. kv heads x splits = the SM count (40 on a T4) measured best
# (10 splits for full caches; sliding rings have 17 chunks).
ATTN_SPLITS = {True: 10, False: 10}
MAX_SPLITS = 256  # partial buffers


def attn_splits(S, full):
    """Split blocks per head for a cache of S 64-key chunks (I[7] of f_attn / v_attn)."""
    return max(1, min(S, ATTN_SPLITS[bool(full)], MAX_SPLITS))


def kv_args(m, app):
    """(extra pointers, extra flags) of app's KV cache for the qkv_post / attention kernels: the fp16 scales and 1
    for an int8 cache, else nothing and 0."""
    if m.ksc[app] is None:
        return [], 0
    return [_ptr(m.ksc[app]), _ptr(m.vsc[app])], 1


def _ptr(v):
    if v is None:
        return 0
    if isinstance(v, str):
        return v  # TOK / POS placeholders, filled in at each step
    if isinstance(v, int):
        return v
    assert v.is_cuda and v.is_contiguous(), "fused decode needs contiguous CUDA tensors"
    return v.data_ptr()


def _ptrs(keys, d):
    unknown = set(d) - set(keys)
    assert not unknown, unknown
    return [_ptr(d.get(k)) for k in keys]


def exact16(t, name=""):
    """fp16 copy of a weight that the checkpoint stores as BF16 (exact unless values leave the fp16 range)."""
    h = t.half()
    err = (h.float() - t.float()).abs().max().item()
    rel = err / max(t.abs().max().item(), 1e-30)
    if rel > 1e-4:  # tiny BF16 values become fp16 subnormals (abs err ~3e-8); only report real losses
        print(f"[inkling_tp] fused: {name} loses precision in fp16 (max abs err {err:.2e}, rel {rel:.1e})", flush=True)
    return h.contiguous()


class FusedDecoder:
    def __init__(self, m: Model, taps=()):
        """taps: layer visits whose inputs (then the final normed hidden state) are copied to self.taps each step
        (features for the draft model)."""
        cfg, tp = m.cfg, m.tp
        assert m.kern is not None and m.device.type == "cuda", "fused decode needs the CUDA kernels"
        assert tp.world == 2 and tp.ar is not None, "fused decode needs TP=2 with the host all-reduce"
        assert cfg.H == 2304 and cfg.hd == 128 and cfg.E == 128 and cfg.topk <= 8 and cfg.d_rel == 16
        assert m.Il == 576 and m.wdtype == torch.float16
        self.m, self.cfg, self.ext = m, cfg, m.kern.ext
        H, dev = cfg.H, m.device
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float32)  # noqa: E731
        self.x, self.pre_x, self.resid = z(H), z(H), z(H)
        self.slots = z(4, H)  # block states: the inputs of layers 0, 6, 12, 18 (6 and 12 rewritten in every pass)
        self.xn, self.hb, self.gated = z(3, H), z(3, H), z(3, H)
        self.gin, self.gd = z(3, 2 * H), z(3, 64)
        nhl, nkvl, hd = m.nhl, m.nkvl, cfg.hd
        self.n_q = 2 * nhl * hd + nhl * cfg.d_rel + nhl  # rows of Wq: q, gate, rel, sink
        self.qkv = z(self.n_q + 2 * (nkvl * hd + nkvl * cfg.K))
        self.q, self.rel = z(nhl, hd), z(nhl, cfg.rel_extent)
        # attention partials: one per (head, split block), at most MAX_SPLITS split blocks
        self.pm, self.pl, self.pacc = z(nhl, MAX_SPLITS), z(nhl, MAX_SPLITS), z(nhl, MAX_SPLITS, hd)
        self.og, self.hp = z(nhl * hd), z(H)
        self.x16, self.rlog = z(H), z(cfg.E)
        self.ids = torch.zeros(cfg.topk, dtype=torch.int64, device=dev)
        self.wts, self.act, self.mo = z(cfg.topk), z(cfg.topk, m.Il), z(H)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)  # router blocks done (top-k in the last one)
        self.msgs = z(cfg.n_loop * 4, H)
        self.hf = z(H)
        self.local = z(m.unembed.shape[0])
        ar = tp.ar
        self.ar = {"ar_flags": ar.base, "ar_data": ar.base + 4096, "ar_counter": ar.counter}
        self.ar_i = [ar.slot, ar.rank]
        # fp16 copies of the small fp32 weights (the checkpoint stores them as BF16, so this is exact)
        self.router16 = [exact16(lw.router, f"router {L}") for L, lw in enumerate(m.layers)]
        self.ctrl16 = {}
        for L, lw in enumerate(m.layers):
            if hasattr(lw, "ctrl"):
                self.ctrl16[L] = {k: (lw.ctrl[k][0].contiguous(), exact16(lw.ctrl[k][1], f"forget {L}{k}"),
                                      exact16(lw.ctrl[k][2], f"gain {L}{k}")) for k in lw.ctrl}
        self.trace_points = {}
        self.tap_visits = tuple(taps)
        self.taps = z(len(self.tap_visits) + 1, H)
        self.plan = self._plan()

    # ------------------------------------------------------------------------------------------- plan
    def _plan(self):
        cfg, m = self.cfg, self.m
        plan = []
        Bs = []  # slot index of each block state, as Model.hidden's list
        fin = None  # pending finish of the previous layer: (lw, app)
        pre_Bs = None
        n_pre = None
        apps = []
        for L in range(cfg.loop_start):
            apps.append((L, L, None))
        for L in range(cfg.loop_start, cfg.loop_end):
            apps.append((L, L, None))
        for p in range(1, cfg.passes):
            apps.append(("msgs", None, None))
            for j, L in enumerate(range(cfg.loop_start, cfg.loop_end)):
                apps.append((L, cfg.n_layers + (p - 1) * cfg.n_loop + j, j))
        for L in range(cfg.loop_end, cfg.n_layers):
            apps.append((L, L, None))
        restart = False
        visit = 0
        for L, app, j in apps:
            if L == "msgs":
                # finish layer 17, then the messages from (state of layer 12's input, x); restart from layer 6's input
                plan.append(self._pre(fin=fin, fin_only=True))
                fin = None
                vecs = [self.slots[i] for i in Bs[n_pre + 1:]]
                assert len(vecs) == 1, "messages expect exactly one block state after the loop start"
                plan.append(("msgs", self.ext.f_msgs, [_ptr(vecs[0]), _ptr(self.x), _ptr(m.msg_q), _ptr(self.msgs)],
                             [m.msg_q.shape[0]], None, []))
                Bs = list(pre_Bs)
                restart = True
                continue
            if L == cfg.loop_start and pre_Bs is None:
                pre_Bs, n_pre = list(Bs), len(Bs)
            lops = self._layer(L, app, j, Bs, fin, restart)
            if visit in self.tap_visits:  # the layer input x is final after the layer's first op (pre)
                lops.insert(1, self._copy(self.taps[self.tap_visits.index(visit)], self.x))
            plan += lops
            visit += 1
            restart = False
            fin = (m.layers[L], app)
            if L % cfg.block == 0:
                Bs = Bs + [len(Bs)]
        # final: finish layer 23, block attention residual with the output query, norm, lm_head, gather
        vecs = [self.slots[i] for i in Bs]
        plan.append(self._pre(fin=fin, vecs=vecs, Q=m.final_q, nq=1, norms=[m.norm], outs=[self.hf], tag=("final",)))
        if self.tap_visits:
            assert visit == cfg.n_apps and all(v < visit for v in self.tap_visits)
            plan.append(self._copy(self.taps[-1], self.hf))
        plan.append(self._gemv([(m.unembed, self.hf, self.local)], round_out=1, softcap=cfg.logit_cap, tag=("logits",)))
        return plan

    def _pre(self, fin=None, fin_only=False, src_x=None, embed=False, save=(), vecs=(), Q=None, nq=1, first=False,
             norms=(), outs=(), gates=None, tag=None):
        m, cfg = self.m, self.cfg
        d = dict(self.ar, x=self.x)
        if fin is not None:
            lw, app = fin
            d.update(fin_part=self.mo, fin_conv_w=lw.mlp_conv, fin_conv_state=m.conv[app][3], fin_resid=self.resid)
        elif embed:
            d.update(embed=m.embed_ptr, tok=TOK, embed_norm=m.embed_norm)
        elif src_x is not None:
            d.update(src_x=src_x)
        for k, t in zip(("save0", "save1"), save):
            d[k] = t
        for i, t in enumerate(vecs):
            d[f"v{i}"] = t
        d["Q"] = Q
        mode, ngate = 0, 0
        if gates is None:
            for i, (w, o) in enumerate(zip(norms, outs)):
                d[f"norm{i}"], d[f"xn{i}"] = w, o
        else:
            mode, ngate = 1, len(gates)
            for g, mv in enumerate(gates):
                d[f"m{g}"], d[f"gin{g}"], d[f"h{g}"] = mv, self.gin[g], self.hb[g]
        I = [len(vecs), int(first), int(fin_only), nq, mode, ngate] + self.ar_i
        return ("pre", self.ext.f_pre, _ptrs(PRE_KEYS, d), I, [cfg.eps], self._trace(tag))

    @staticmethod
    def _copy(dst, src):
        return ("copy", lambda P, I, d=dst, s=src: d.copy_(s), [], [], None, [])

    def _gates(self, L, names, hs, ms, outs, norms, xn_outs):
        """gate1 + gate2 + norm16 for the message gates `names` of layer L."""
        ng = len(names)
        c = [self.ctrl16[L][k] for k in names]
        pad = lambda xs: list(xs) + [None] * (3 - len(xs))  # noqa: E731
        ops = [("gate1", self.ext.f_gate1,
                [_ptr(t) for t in pad(self.gin[:ng]) + pad([x[0] for x in c]) + pad(self.gd[:ng])], [ng], None, []),
               ("gate2", self.ext.f_gate2,
                [_ptr(t) for t in pad(self.gd[:ng]) + pad([x[1] for x in c]) + pad([x[2] for x in c]) + pad(hs)
                 + pad(ms) + pad(outs)], [ng], None, []),
               ("norm16", self.ext.f_norm16, [_ptr(t) for t in pad(outs) + pad(norms) + pad(xn_outs)], [ng],
                [self.cfg.eps], [])]
        return ops

    def _gemv(self, segs, round_out=1, softcap=0.0, tag=None, topk=None):
        """GEMV over up to 3 (W, x, y) segments; topk=(bias) makes the last block pick the experts (router)."""
        K = segs[0][0].shape[1]
        assert all(w.shape[1] == K and w.dtype == torch.float16 for w, _, _ in segs)
        pad = lambda xs: list(xs) + [None] * (3 - len(xs))  # noqa: E731
        q8 = [self.m.w8_of(s[0]) for s in segs] if topk is None else [None]
        w8 = all(q is not None for q in q8)
        Ws = [q[0] for q in q8] if w8 else [s[0] for s in segs]
        P = [_ptr(t) for t in pad(Ws) + pad([s[1] for s in segs]) + pad([s[2] for s in segs])]
        if topk is None:
            P += [0, 0, 0, 0]
        else:
            P += [_ptr(topk), _ptr(self.ids), _ptr(self.wts), _ptr(self.counter)]
        if w8:  # int8 weights: scales follow
            P += [_ptr(t) for t in pad([q[1] for q in q8])]
        rows = [s[0].shape[0] for s in segs] + [0] * (3 - len(segs))
        for w, _, y in segs:
            assert y.numel() >= w.shape[0]
        I = [len(segs)] + rows + [K, round_out, self.cfg.topk if topk is not None else 0]
        return ("gemv", self.ext.f_gemv, P, I, [float(softcap), self.cfg.route_scale], self._trace(tag))

    def _layer(self, L, app, j, Bs, fin, restart):
        cfg, m = self.cfg, self.m
        lw = m.layers[L]
        ops = []
        first, boundary = L == 0, L % cfg.block == 0
        ns = len(Bs)
        msgs = None if j is None else [self.msgs[4 * j + i] for i in range(4)]  # q, k, v, mlp
        save = []
        if boundary:
            save.append(self.slots[ns])
        if L == cfg.loop_start and not restart:
            save.append(self.pre_x)
        vecs = [self.slots[i] for i in Bs]
        nq = 3 if lw.full else 1
        norms = [lw.q_norm, lw.k_norm, lw.v_norm] if lw.full else [lw.in_norm] * 3
        common = dict(fin=fin, src_x=self.pre_x if restart else None, embed=first, save=save, vecs=vecs,
                      Q=lw.attn_q, nq=nq, first=first, tag=(app, "x"))
        # ---- attention inputs
        if msgs is None:
            ops.append(self._pre(norms=norms[:nq], outs=[self.xn[i] for i in range(nq)], **common))
        else:
            ops.append(self._pre(gates=msgs[:3], **common))
            hs = [self.hb[i] for i in range(3)] if lw.full else [self.hb[0]] * 3
            ops += self._gates(L, ["q", "k", "v"], hs, msgs[:3], [self.gated[i] for i in range(3)], norms,
                               [self.xn[i] for i in range(3)])
        # ---- q/k/v projections
        nq_rows, nk = self.n_q, lw.Wk.shape[0]
        q_out, k_out = self.qkv[:nq_rows], self.qkv[nq_rows:nq_rows + nk]
        v_out = self.qkv[nq_rows + nk:nq_rows + 2 * nk]
        if not lw.full and msgs is None:
            ops.append(self._gemv([(lw.Wqkv, self.xn[0], self.qkv[:lw.Wqkv.shape[0]])], tag=(app, "qkv")))
        else:
            xq, xk, xv = (self.xn[0], self.xn[1], self.xn[2])
            ops.append(self._gemv([(lw.Wq, xq, q_out), (lw.Wk, xk, k_out), (lw.Wv, xv, v_out)], tag=(app, "qkv")))
        # ---- q/k/v post-processing and the KV cache write
        nhl, nkvl = m.nhl, m.nkvl
        off_r = 2 * nhl * cfg.hd
        off_s = off_r + nhl * cfg.d_rel
        st = m.conv[app]
        kvp, kv8 = kv_args(m, app)
        P = [_ptr(t) for t in (self.qkv, lw.q_scale, lw.rel_scale, lw.rel_proj, getattr(lw, "k_conv", None),
                               getattr(lw, "v_conv", None), getattr(lw, "k_static", None),
                               getattr(lw, "v_static", None), st[0], st[1], m.kc[app], m.vc[app])] + [POS] + \
            [_ptr(self.q), _ptr(self.rel)] + kvp
        I = [off_r, nq_rows, nq_rows + nk, int(lw.full), m.kc[app].shape[0], nhl, nkvl, cfg.rel_extent, kv8]
        D = [cfg.qk_clip, cfg.rel_clip, cfg.eps, cfg.log_alpha, cfg.log_floor]
        ops.append(("qkv_post", self.ext.f_qkv_post, P, I, D, self._trace((app, "q"))))
        # ---- attention (+ sigmoid gate)
        n = m.kc[app].shape[0]
        S = (n + 63) // 64
        P = [_ptr(self.q), _ptr(m.kc[app]), _ptr(m.vc[app]), _ptr(self.rel), POS, _ptr(self.pm), _ptr(self.pl),
             _ptr(self.pacc), _ptr(self.qkv[off_s:off_s + nhl]), _ptr(self.qkv[nhl * cfg.hd:2 * nhl * cfg.hd]),
             _ptr(self.og)] + kvp
        ops.append(("attn", self.ext.f_attn, P, [int(lw.full), cfg.window, n, nkvl, nhl // nkvl, cfg.rel_extent, S,
                                                 attn_splits(S, lw.full), kv8], None, self._trace((app, "og"))))
        ops.append(self._gemv([(lw.Wo, self.og, self.hp)]))
        # ---- residual, block attention residual, mlp input
        ng_post = ns + 1 if boundary else ns
        pvecs = [self.slots[i] for i in range(ng_post)] if boundary else vecs
        d = dict(self.ar, part=self.hp, conv_w=lw.attn_conv, conv_state=st[2], x=self.x, resid=self.resid,
                 Q=lw.mlp_q)
        for i, t in enumerate(pvecs):
            d[f"v{i}"] = t
        if msgs is None:
            d.update(norm=lw.mlp_norm, x16=self.x16)
            mode = 0
        else:
            d.update(mvec=msgs[3], gin=self.gin[0], hbuf=self.hb[0])
            mode = 1
        ops.append(("post", self.ext.f_post, _ptrs(POST_KEYS, d), [int(boundary), len(pvecs), mode] + self.ar_i,
                    [cfg.eps], self._trace((app, "resid"))))
        if msgs is not None:
            ops += self._gates(L, ["mlp"], [self.hb[0]], [msgs[3]], [self.gated[0]], [lw.mlp_norm], [self.x16])
        # ---- router and experts
        ops.append(self._gemv([(self.router16[L], self.x16, self.rlog)], round_out=0, tag=(app, "x16"),
                              topk=lw.router_bias))
        fmt = 0 if lw.efmt == "nvfp4" else 1
        assert lw.efmt in ("nvfp4", "mxfp8") and getattr(lw, "chunked", False)
        P = [_ptr(t) for t in (self.x16, lw.W13, lw.S13, lw.f13 if fmt == 0 else None, lw.W2, lw.S2,
                               lw.f2 if fmt == 0 else None, self.act, self.ids, self.wts, self.mo)]
        ops.append(("moe", self.ext.f_moe, P, [fmt, lw.W13.shape[2], cfg.H, cfg.topk],
                    [cfg.gate_cap, cfg.up_cap], self._trace((app, "ids"))))
        return ops

    # ------------------------------------------------------------------------------------------- trace
    def _trace(self, tag):
        """Buffers to snapshot after an op when tracing (debugging against Model.trace)."""
        if tag is None:
            return []
        name = tag[-1] if len(tag) > 1 else tag[0]
        buf = {"x": self.x, "qkv": self.qkv, "q": self.q, "og": self.og, "resid": self.resid, "x16": self.x16,
               "ids": self.ids, "final": self.hf, "logits": self.local}[name]
        return [(tag, buf)]

    # ------------------------------------------------------------------------------------------- run
    @torch.no_grad()
    def decode(self, tok_t, pos_t, trace=None):
        """One token: tok_t, pos_t are [1] long CUDA tensors (fixed for CUDA graph capture). Returns logits."""
        tp, tq = tok_t.data_ptr(), pos_t.data_ptr()
        for name, fn, P, I, D, tr in self.plan:
            P = [tp if v == TOK else tq if v == POS else v for v in P]
            if D is None:
                fn(P, I)
            else:
                fn(P, I, D)
            if trace is not None:
                for tag, buf in tr:
                    trace[tag] = buf.clone()
        if trace is not None:
            trace[("final", "local")] = self.local.clone()
        return self.m.tp.gather_last(self.local.view(1, -1))[0]

    def n_kernels(self):
        per = {"attn": 2, "moe": 2}
        return sum(per.get(name, 1) for name, *_ in self.plan) + 1


def enabled(model):
    return (os.environ.get("INKLING_FUSED", "1") == "1" and model.kern is not None and model.tp.world == 2
            and model.tp.ar is not None)
