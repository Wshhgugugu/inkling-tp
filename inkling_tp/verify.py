"""Multi-token target step for speculative decoding (CUDA, TP=2 with HostAR): the same math as Model.hidden over nt <=
NTM consecutive tokens (the anchor and the drafts), as fixed kernel lists on static buffers (kernels: spec_cuda.py).
Layer schedule and block-state bookkeeping follow fused.FusedDecoder.

State: the KV caches are Model's (position-indexed; sliding layers are rings of window + RING_PAD slots). The short-conv
states live here as rings of CR inputs indexed by position, so a step whose tail is rejected needs no rollback; call
import_states(P) after a prompt (Model's [3, C] states) and export_states(P) before running Model on top of them.
"""
from __future__ import annotations

import os
import struct

import torch

from .engine import Model
from . import fused
from .fused import MAX_SPLITS, _ptr, _ptrs, exact16

NTM = 4  # spec_cuda.NTM
CR = 8  # spec_cuda.CR
DEC_REC, DEC_RING, DEC_NB, DEC_NCH = 16, 8, 2048, 16  # spec_cuda DEC_REC, DEC_RING, DEC_NB, 2 * DEC_CH
DEC_NC = 32  # spec_cuda DEC_NC: candidates of a sampled draft
PRE_KEYS = ["fin_part", "fin_conv_w", "fin_ring", "fin_resid", "src_x", "embed", "tok", "embed_norm", "x", "save0",
            "save1", "v0", "v1", "v2", "v3", "v4", "Q", "norm0", "norm1", "norm2", "xn0", "xn1", "xn2", "m0", "m1",
            "m2", "gin0", "gin1", "gin2", "h0", "h1", "h2", "pos", "ar_flags", "ar_data", "ar_counter"]
POST_KEYS = ["part", "conv_w", "ring", "x", "resid", "v0", "v1", "v2", "v3", "v4", "Q", "norm", "x16", "mvec", "gin",
             "hbuf", "pos", "ar_flags", "ar_data", "ar_counter"]


class Decider:
    """A cycle's decision on the GPU (spec_cuda dec*_kernel, six launches) from the gathered logits [2, nt, Vq] (fp16
    values before the softcap, cap: spec_cuda lgx_kernel): greedy,
    or speculative sampling with serve.sample's temperature / top-k / top-p and a random stream from a seed; the same
    on both ranks without any exchange. It writes the next anchor to tok[0], advances pos, and records the outcome in
    pinned host memory (outcome(i): the i-th decision since set()). Draft row i's distribution q: cn[i] candidates
    (tokens ctok[i], probabilities cq[i]) when the draft sampled its token from them (Round 22: draft_cuda dhead_c),
    cn[i] = 0 for an argmax draft (q = 1 on it)."""

    def __init__(self, ext, dev, Vl, Vq, cap, tok, pos):
        from .cuda_ops import host_mapped
        self.ext, self.Vl, self.Vq, self.cap, self.tok, self.pos = ext, Vl, Vq, float(cap), tok, pos
        N = NTM
        i64 = lambda n: torch.zeros(n, dtype=torch.int64, device=dev)  # noqa: E731
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        self.prm, self.gidx = i64(8), i64(1)
        self.prm_h, self._prm_ev = torch.zeros(8, dtype=torch.int64).pin_memory(), None
        self._rec_mm, rec, self._rec_dev = host_mapped(ext, 4096)
        self.rec = rec.view(torch.int64)
        # argmax keys, level-1 / level-2 histograms (counts, masses), chunk sums (all, kept), selections, arrival counts
        self.scr = [i64(N), i32(N * DEC_NB), i64(N * DEC_NB), i32(2 * N * DEC_NB), i64(2 * N * DEC_NB),
                    i64(N * DEC_NCH), i64(N * DEC_NCH), i32(N * 8), i64(N * 8), i32(4 * N)]
        # (cn: one count per draft row the draft model has, draft_tp DB = 8: draft_cuda dsel clears them all)
        self.cn, self.ctok = i32(max(N, 8)), i64(N * DEC_NC)
        self.cq = torch.zeros(N * DEC_NC, dtype=torch.float64, device=dev)

    def set(self, temp, top_p, top_k, seed):
        """Parameters of the next decisions (greedy at temp <= 0); the outcome count restarts at 0."""
        dbits = lambda v: struct.unpack("<q", struct.pack("<d", float(v)))[0]  # noqa: E731
        samp = temp > 0
        tk = int(top_k or 0)
        if self._prm_ev is not None:  # (the last copy out of the staging buffer has run)
            self._prm_ev.synchronize()
        h = self.prm_h
        h[0] = int(samp)
        h[1] = tk if samp and 0 < tk < 2 * self.Vl else 0
        h[2] = int(seed) & 0x7FFFFFFFFFFFFFFF
        h[3] = dbits(temp if samp else 1.0)
        h[4] = dbits(top_p if samp else 1.0)
        self.prm.copy_(h, non_blocking=True)
        self._prm_ev = torch.cuda.Event()
        self._prm_ev.record()
        self.gidx.zero_()

    def args(self, g):
        """v_decide's pointers for gathered logits g."""
        return [g.data_ptr(), _ptr(self.tok), _ptr(self.pos), _ptr(self.prm), _ptr(self.gidx), self._rec_dev] + \
            [t.data_ptr() for t in self.scr] + [_ptr(self.cn), _ptr(self.ctok), _ptr(self.cq)]

    def __call__(self, g, nt):
        P = self.args(g)
        for ph in range(6):
            self.ext.v_decide(P, [nt, self.Vl, self.Vq, ph], [self.cap])

    def outcome(self, i):
        """(accepted drafts a, tokens: those a drafts and the next anchor) of decision i (once it has run)."""
        o = (i % DEC_RING) * DEC_REC
        r = self.rec[o:o + DEC_REC].tolist()
        if r[0] != i:
            raise RuntimeError(f"decision record {r[0]} where {i} was expected")
        a = r[1]
        return a, r[8:9 + a]


class VerifyDecoder:
    def __init__(self, m: Model, taps=()):
        cfg, tp = m.cfg, m.tp
        assert m.kern is not None and m.device.type == "cuda", "the verify step needs the CUDA kernels"
        assert tp.world == 2 and tp.ar is not None, "the verify step needs TP=2 with the host all-reduce"
        assert cfg.H == 2304 and cfg.hd == 128 and cfg.E == 128 and cfg.topk <= 8 and cfg.d_rel == 16
        assert m.Il == 576 and m.wdtype == torch.float16
        Vl = m.unembed.shape[0]
        assert tp.ar.slot >= NTM * max((Vl + 3) // 4 * 4, cfg.H), "HostAR slots too small for the logits gather"
        self.m, self.cfg, self.ext = m, cfg, m.kern.ext
        H, dev = cfg.H, m.device
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float32)  # noqa: E731
        N = NTM
        self.x, self.pre_x, self.resid = z(N, H), z(N, H), z(N, H)
        self.slots = z(4, N, H)
        self.xn, self.hb, self.gated = z(3, N, H), z(3, N, H), z(3, N, H)
        self.gin, self.gd = z(3, N, 2 * H), z(3, N, 64)
        nhl, nkvl, hd = m.nhl, m.nkvl, cfg.hd
        self.n_q = 2 * nhl * hd + nhl * cfg.d_rel + nhl  # rows of Wq: q, gate, rel, sink
        self.qrow = self.n_q + 2 * (nkvl * hd + nkvl * cfg.K)
        self.qkv = z(N, self.qrow)
        self.q, self.rel = z(N, nhl, hd), z(N, nhl, cfg.rel_extent)
        self.pm, self.pl, self.pacc = z(N * nhl, MAX_SPLITS), z(N * nhl, MAX_SPLITS), z(N * nhl, MAX_SPLITS, hd)
        self.og, self.hp = z(N, nhl * hd), z(N, H)
        self.x16, self.rlog = z(N, H), z(N, cfg.E)
        self.ids = torch.zeros(N, cfg.topk, dtype=torch.int64, device=dev)
        self.wts, self.act, self.mo = z(N, cfg.topk), z(N * cfg.topk, m.Il), z(N, H)
        self.act_hl = torch.zeros(N * cfg.topk * m.Il, device=dev, dtype=torch.int32)  # (spec_cuda moe_down_t_kernel)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.gpart = z(3 * N * 9)  # fused gates: partial sums of squares, blocks done / past the barrier per gate
        self.gcnt = torch.zeros(9, dtype=torch.int32, device=dev)
        # pre3/post3: arrival count (the last block advances the all-reduce counter), prefetch gate and count, the
        # tokens' ready tags at 4
        self.arr = torch.zeros(8, dtype=torch.int32, device=dev)
        # timing probe (spec_cuda PRB): when self.probe is a tensor, plans give the latency-bound launches slots
        # (probe_meta[nt]: (slot, kind, layer, visit) per launch); set it before the plans are built
        self.probe, self.probe_meta, self._meta = None, {}, None
        # the router GEMV + top-k run in extra blocks of the kernel that writes the router's input (post, or the mlp
        # gate): blocks done, input-ready flag
        self.rcnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self.msgs = z(cfg.n_loop * 4, N, H)
        self.hf = z(N, H)
        # logits: the unembedding's fp16 outputs before the softcap (local half, row stride Vq: 16-byte rows), both
        # ranks' after the exchange (spec_cuda lgx_kernel); the softcap is applied where they are read (dec_cap)
        self.Vl, self.Vq = Vl, (Vl + 7) // 8 * 8
        self.local16 = torch.zeros(N, self.Vq, device=dev, dtype=torch.float16)
        self.g16 = torch.zeros(2 * N * self.Vq, device=dev, dtype=torch.float16)
        self.lgx_arrive = torch.zeros(1, dtype=torch.int32, device=dev)
        self.local = None  # (fp32 pre-softcap logits, only without tiled int8 unembedding weights: _logits)
        self.tok = torch.zeros(N, dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int64, device=dev)
        self.decide = Decider(self.ext, dev, Vl, self.Vq, cfg.logit_cap, self.tok, self.pos)
        Ckl = nkvl * hd
        # per layer visit: k, v, attn, mlp short-conv rings (Model.conv order)
        self.rings = [[z(CR, Ckl), z(CR, Ckl), z(CR, H), z(CR, H)] for _ in range(cfg.n_apps)]
        ar = tp.ar
        self.ar = {"ar_flags": ar.base, "ar_data": ar.base + 4096, "ar_counter": ar.counter}
        self.ar_i = [ar.slot, ar.rank]
        # all-reduces of the out-projection and MoE outputs: tagged words into the other GPU's inbox (cuda_ops.P2PInbox
        # in its memory, or HostInbox in pinned host memory without peer access); attached here if the caller did not
        if getattr(tp, "p2p", None) is None:
            from .cuda_ops import attach_p2p
            attach_p2p(m, m.kern, tp.rank, tp.world, tag=f"vd{os.environ.get('MASTER_PORT', '0')}")
        self.p2p = tp.p2p
        self.tc = True  # tiled int8 GEMVs on tensor cores where they are faster (_gemv); False: CUDA-core kernels only
        self.attn_ns = dict(fused.ATTN_SPLITS)  # attention split blocks per kv head: {full cache: n, ring: n} (A/Bs)
        # the experts' down projection on this many persistent blocks (spec_cuda moe_down_p_kernel, Round 18: 72 on a
        # T4's 40 SMs, 2 per SM, a multiple of 12 so that every block keeps one token at any token count; 0: one block
        # per item, moe_down_n_kernel). $INKLING_MOE_DOWN overrides
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.moe_down = int(os.environ.get("INKLING_MOE_DOWN", str(max(12, round(sms * 1.8 / 12) * 12))))
        # the experts on tensor cores, per token count 1..NTM (spec_cuda v_moe I[7] bits: 8 gate/up over the step's
        # distinct experts, moe_gu_t_kernel; 16 with it the down projection over them, moe_down_t_kernel; 0: the
        # CUDA-core kernels per (token, expert) pair). Round 20: both from 3 tokens on (at 2, with ~22% of the pairs
        # repeated, both were 0.1-0.2 ms slower per cycle); Round 21: at 1-2 tokens neither the down projection alone
        # (fed by the CUDA-core gate/up) nor both gained beyond noise. $INKLING_MOE_DDN ("dd1,dd2,dd3,dd4") overrides
        self.moe_ddn = [int(v) for v in os.environ.get("INKLING_MOE_DDN", "0,0,24,24").split(",")]
        assert len(self.moe_ddn) == NTM
        self.router16 = [exact16(lw.router, f"router {L}") for L, lw in enumerate(m.layers)]
        self.ctrl16 = {}
        for L, lw in enumerate(m.layers):
            if hasattr(lw, "ctrl"):
                self.ctrl16[L] = {k: (lw.ctrl[k][0].contiguous(), exact16(lw.ctrl[k][1], f"forget {L}{k}"),
                                      exact16(lw.ctrl[k][2], f"gain {L}{k}")) for k in lw.ctrl}
        self.tap_visits = tuple(taps)
        self.taps = z(N, len(self.tap_visits) + 1, H)
        self.plans = {}

    # ------------------------------------------------------------------------------------------- states
    @torch.no_grad()
    def import_states(self, P):
        """Model's conv states (inputs of positions P-3..P-1) -> rings."""
        for st, rings in zip(self.m.conv, self.rings):
            for s, r in zip(st, rings):
                for j in range(3):
                    r[(P - 3 + j) % CR].copy_(s[j])

    @torch.no_grad()
    def export_states(self, P):
        """Rings -> Model's conv states, for running Model from position P."""
        for st, rings in zip(self.m.conv, self.rings):
            for s, r in zip(st, rings):
                for j in range(3):
                    s[j].copy_(r[(P - 3 + j) % CR])

    def set_p2p(self, p2p):
        """All-reduce through another inbox (P2PInbox / HostInbox); the plans are rebuilt."""
        assert p2p is not None
        self.p2p = p2p
        self.plans = {}

    def _ll_in(self):
        return [self.p2p.inbox, self.p2p.seq.data_ptr()]

    def _ll_out(self):
        return [self.p2p.peer, self.p2p.seq.data_ptr()]

    @staticmethod
    def _pf(ts):
        """pre3/post3 prefetch tail: (12 pointers, 12 byte counts) of weights the next kernel reads."""
        ts = [t for t in ts if t is not None][:12]
        ptrs = [t.data_ptr() for t in ts] + [0] * (12 - len(ts))
        nb = [t.numel() * t.element_size() for t in ts] + [0] * (12 - len(ts))
        return ptrs, nb

    # ------------------------------------------------------------------------------------------- plan
    def plan(self, nt):
        if nt not in self.plans:
            assert 1 <= nt <= NTM
            self._meta = [] if self.probe is not None else None
            self._nt_plan = nt
            self.plans[nt] = self._plan(nt)
            if self._meta is not None:
                self.probe_meta[nt] = self._meta
            self._meta = None
        return self.plans[nt]

    def _slot(self, kind, L=None, app=None):
        """Probe slot of the next latency-bound launch (-1: probe off)."""
        if self._meta is None:
            return -1
        ts = (self._nt_plan - 1) * 512 + len(self._meta)
        self._meta.append((ts, kind, L, app))
        return ts

    def _plan(self, nt):
        cfg, m = self.cfg, self.m
        plan = []
        Bs, fin, pre_Bs, n_pre = [], None, None, None
        apps = [(L, L, None) for L in range(cfg.loop_end)]
        for p in range(1, cfg.passes):
            apps.append(("msgs", None, None))
            for j, L in enumerate(range(cfg.loop_start, cfg.loop_end)):
                apps.append((L, cfg.n_layers + (p - 1) * cfg.n_loop + j, j))
        apps += [(L, L, None) for L in range(cfg.loop_end, cfg.n_layers)]
        restart, visit = False, 0
        for L, app, j in apps:
            if L == "msgs":
                self._L, self._app = "msgs", None
                plan.append(self._pre(nt, fin=fin, fin_only=True))
                fin = None
                vecs = [self.slots[i] for i in Bs[n_pre + 1:]]
                assert len(vecs) == 1
                plan.append(("msgs", self.ext.v_msgs, [_ptr(vecs[0]), _ptr(self.x), _ptr(m.msg_q), _ptr(self.msgs)],
                             [m.msg_q.shape[0], nt], None))
                Bs, restart = list(pre_Bs), True
                continue
            if L == cfg.loop_start and pre_Bs is None:
                pre_Bs, n_pre = list(Bs), len(Bs)
            lops = self._layer(nt, L, app, j, Bs, fin, restart)
            if visit in self.tap_visits:
                lops.insert(1, self._copy(self.taps[:nt, self.tap_visits.index(visit)], self.x[:nt]))
            plan += lops
            visit += 1
            restart = False
            fin = (m.layers[L], app)
            if L % cfg.block == 0:
                Bs = Bs + [len(Bs)]
        vecs = [self.slots[i] for i in Bs]
        self._L, self._app = "final", None
        plan.append(self._pre(nt, fin=fin, vecs=vecs, Q=m.final_q, nq=1, norms=[m.norm], outs=[self.hf]))
        if self.tap_visits:
            plan.append(self._copy(self.taps[:nt, -1], self.hf[:nt]))
        plan += self._logits(nt)
        return plan

    def _logits(self, nt):
        """The unembedding into local16: fp16 outputs before the softcap, straight from the tiled int8 kernel, else
        fp32 values rounded to fp16 (no softcap) and converted (exact)."""
        m = self.m
        if self.tc and m.w8t_of(m.unembed) is not None:
            return [self._gemv(nt, [(m.unembed, self.hf, self.local16)], round_out=1, ystr=self.Vq, out16=True)]
        if self.local is None:
            self.local = torch.zeros(NTM, self.Vq, device=m.device, dtype=torch.float32)
        return [self._gemv(nt, [(m.unembed, self.hf, self.local)], round_out=1, ystr=self.Vq),
                self._copy(self.local16[:nt], self.local[:nt])]

    @staticmethod
    def _copy(dst, src):
        return ("copy", lambda P, I, d=dst, s=src: d.copy_(s), [], [], None)

    def _pre(self, nt, fin=None, fin_only=False, src_x=None, embed=False, save=(), vecs=(), Q=None, nq=1,
             first=False, norms=(), outs=(), gates=None, prefetch=()):
        m, cfg = self.m, self.cfg
        d = dict(self.ar, x=self.x, pos=self.pos)
        if fin is not None:
            lw, app = fin
            d.update(fin_part=self.mo, fin_conv_w=lw.mlp_conv, fin_ring=self.rings[app][3], fin_resid=self.resid)
        elif embed:
            d.update(embed=m.embed_ptr, tok=self.tok, embed_norm=m.embed_norm)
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
        I = [len(vecs), int(first), int(fin_only), nq, mode, ngate, nt] + self.ar_i
        kind = "pre_fin" if fin_only else ("pre_gate" if mode else ("pre_q3" if nq > 1 else "pre"))
        ts = self._slot(kind, getattr(self, "_L", None), getattr(self, "_app", None))
        pp, pn = self._pf(prefetch)
        npf = 4 if gates is not None and any(pn) else 0  # (the message gates' first weights into L2)
        return ("pre", self.ext.v_pre3, _ptrs(PRE_KEYS, d) + self._ll_in() + [_ptr(self.arr)] + pp,
                I + [ts, npf] + pn, [cfg.eps])

    def _gates(self, nt, L, names, hs, ms, outs, norms, xn_outs, router=None):
        ng = len(names)
        c = [self.ctrl16[L][k] for k in names]
        pad = lambda xs: list(xs) + [None] * (3 - len(xs))  # noqa: E731
        # gate1 -> gate2 -> norm16 in one launch
        P = [_ptr(t) for t in pad(self.gin[:ng]) + pad([x[0] for x in c]) + pad(self.gd[:ng])
             + pad([x[1] for x in c]) + pad([x[2] for x in c]) + pad(hs) + pad(ms) + pad(outs) + pad(norms)
             + pad(xn_outs)] + [_ptr(self.gpart), _ptr(self.gcnt)]
        fn = self.ext.v_gates3
        ts = self._slot("gates_mlp" if router is not None else "gates_qkv", L, getattr(self, "_app", None))
        if router is not None:  # (router P, I, D additions): the router GEMV + top-k in extra blocks
            return [("gates", fn, P + router[0], [ng, nt] + router[1] + [ts], [self.cfg.eps] + router[2])]
        return [("gates", fn, P, [ng, nt, ts], [self.cfg.eps])]

    def _gemv(self, nt, segs, round_out=1, softcap=0.0, topk=None, ystr=None, ll=False, out16=False):
        """segs: (W, x [NTM, K], y) with y[t] at y + t * ystr (default: y's row length); ll: the outputs also go to the
        other GPU's inbox (the out-projection, for post's all-reduce); out16: y holds halves, the outputs rounded to
        fp16 before any softcap (tiled int8 weights, one segment)."""
        K = segs[0][0].shape[1]
        assert all(w.shape[1] == K and w.dtype == torch.float16 and x.shape[-1] == K for w, x, _ in segs)
        pad = lambda xs: list(xs) + [None] * (3 - len(xs))  # noqa: E731
        # int8 weights whenever there is a copy; the tiled copies on tensor cores (spec_cuda gemv_tc_kernel /
        # gemv_tc_o_kernel, flat in nt) from 2 tokens, and at 1 token for the large K = 2304 ones (q/k/v 57 vs 70 us,
        # logits 899 vs 907 us; tc_bench); the CUDA-core kernels for 1-token out-projections (18.6 vs 19.8 us) and the
        # draft's 3 x 1024-row context K/V (41.7 vs 46.4 us). self.tc = False: CUDA-core kernels only (A/B).
        q8 = [self.m.w8_of(s[0]) for s in segs] if topk is None else [None]
        tq = [self.m.w8t_of(s[0]) for s in segs] if topk is None and self.tc else [None]
        big = K == 2304 and sum(s[0].shape[0] for s in segs) >= 4096
        if all(t is not None for t in tq) and (K == 2304 or len(segs) == 1) and (nt >= 2 or big):
            q8 = tq
            tiled = True
        else:
            tiled = False
        w8 = all(q is not None for q in q8)
        Ws = [q[0] for q in q8] if w8 else [s[0] for s in segs]
        P = [_ptr(t) for t in pad(Ws) + pad([s[1] for s in segs])]
        P += [s[2].data_ptr() for s in segs] + [0] * (3 - len(segs))  # outputs may be strided views (ystr)
        P += [0, 0, 0, 0] if topk is None else [_ptr(topk), _ptr(self.ids), _ptr(self.wts), _ptr(self.counter)]
        if w8:  # int8 weights: scales follow
            P += [_ptr(t) for t in pad([q[1] for q in q8])]
        if ll:
            P += self._ll_out()
        rows = [s[0].shape[0] for s in segs] + [0] * (3 - len(segs))
        ys = [ystr if ystr is not None else s[2].shape[-1] for s in segs] + [0] * (3 - len(segs))
        I = [len(segs)] + rows + [K, round_out, self.cfg.topk if topk is not None else 0] + ys + [nt] + \
            ([1] if tiled else [])
        if out16:
            assert tiled and len(segs) == 1, "fp16 outputs need the tiled int8 copy"
            I += [1]
        return ("gemv", self.ext.v_gemv, P, I, [float(softcap), self.cfg.route_scale])

    def _layer(self, nt, L, app, j, Bs, fin, restart):
        cfg, m = self.cfg, self.m
        lw = m.layers[L]
        ops = []
        self._L, self._app = L, app  # (probe labels)
        first, boundary = L == 0, L % cfg.block == 0
        ns = len(Bs)
        msgs = None if j is None else [self.msgs[4 * j + i] for i in range(4)]  # q, k, v, mlp: [NTM, H] each
        save = []
        if boundary:
            save.append(self.slots[ns])
        if L == cfg.loop_start and not restart:
            save.append(self.pre_x)
        vecs = [self.slots[i] for i in Bs]
        nq = 3 if lw.full else 1
        norms = [lw.q_norm, lw.k_norm, lw.v_norm] if lw.full else [lw.in_norm] * 3
        common = dict(fin=fin, src_x=self.pre_x if restart else None, embed=first, save=save, vecs=vecs,
                      Q=lw.attn_q, nq=nq, first=first)
        if msgs is None:
            ops.append(self._pre(nt, norms=norms[:nq], outs=[self.xn[i] for i in range(nq)], **common))
        else:
            # gate1's weights (down) into L2 while pre runs: the gate kernel's first phase waits on them; its second
            # phase's (forget, gain) load during the first
            gw = [self.ctrl16[L][k][0] for k in ("q", "k", "v")]
            ops.append(self._pre(nt, gates=msgs[:3], prefetch=gw, **common))
            hs = [self.hb[i] for i in range(3)] if lw.full else [self.hb[0]] * 3
            ops += self._gates(nt, L, ["q", "k", "v"], hs, msgs[:3], [self.gated[i] for i in range(3)], norms,
                               [self.xn[i] for i in range(3)])
        # ---- q/k/v projections into qkv [NTM, qrow]
        nq_rows, nk = self.n_q, lw.Wk.shape[0]
        q_out, k_out, v_out = self.qkv[:, :nq_rows], self.qkv[:, nq_rows:], self.qkv[:, nq_rows + nk:]
        R = self.qrow
        if not lw.full and msgs is None and (self.m.w8t_of(lw.Wq) is None or not self.tc):
            ops.append(self._gemv(nt, [(lw.Wqkv, self.xn[0], self.qkv)], ystr=R))
        else:  # (tiled copies exist per matrix: one input for all three when the layer has a single norm)
            xs = [self.xn[0]] * 3 if not lw.full and msgs is None else [self.xn[0], self.xn[1], self.xn[2]]
            ops.append(self._gemv(nt, [(lw.Wq, xs[0], q_out), (lw.Wk, xs[1], k_out), (lw.Wv, xs[2], v_out)], ystr=R))
        # ---- q/k/v post-processing and the KV cache writes
        nhl, nkvl = m.nhl, m.nkvl
        off_r = 2 * nhl * cfg.hd
        off_s = off_r + nhl * cfg.d_rel
        rk, rv, ra, rm = self.rings[app]
        kvp, kv8 = fused.kv_args(m, app)
        P = [_ptr(t) for t in (self.qkv, lw.q_scale, lw.rel_scale, lw.rel_proj, getattr(lw, "k_conv", None),
                               getattr(lw, "v_conv", None), getattr(lw, "k_static", None),
                               getattr(lw, "v_static", None), rk, rv, m.kc[app], m.vc[app], self.pos, self.q,
                               self.rel)] + kvp
        I = [off_r, nq_rows, nq_rows + nk, int(lw.full), m.kc[app].shape[0], nhl, nkvl, cfg.rel_extent, R, nt, kv8]
        D = [cfg.qk_clip, cfg.rel_clip, cfg.eps, cfg.log_alpha, cfg.log_floor]
        ops.append(("qkv_post", self.ext.v_qkv_post, P, I, D))
        # ---- attention (+ sink, sigmoid gate)
        n = m.kc[app].shape[0]
        S = (n + 63) // 64
        P = [_ptr(t) for t in (self.q, m.kc[app], m.vc[app], self.rel, self.pos, self.pm, self.pl, self.pacc,
                               self.qkv, self.og)] + kvp
        ops.append(("attn", self.ext.v_attn, P, [int(lw.full), cfg.window, n, nkvl, nhl // nkvl, cfg.rel_extent, S,
                                                 max(1, min(S, self.attn_ns[bool(lw.full)], MAX_SPLITS)), nt, R, off_s,
                                                 nhl * cfg.hd, kv8], None))
        ops.append(self._gemv(nt, [(lw.Wo, self.og, self.hp)], ll=True))
        # ---- residual, block attention residual, mlp input
        pvecs = [self.slots[i] for i in range(ns + 1)] if boundary else vecs
        d = dict(self.ar, part=self.hp, conv_w=lw.attn_conv, ring=ra, x=self.x, resid=self.resid, Q=lw.mlp_q,
                 pos=self.pos)
        for i, t in enumerate(pvecs):
            d[f"v{i}"] = t
        if msgs is None:
            d.update(norm=lw.mlp_norm, x16=self.x16)
            mode = 0
        else:
            d.update(mvec=msgs[3], gin=self.gin[0], hbuf=self.hb[0])
            mode = 1
        I = [int(boundary), len(pvecs), mode, nt] + self.ar_i
        # the router GEMV + top-k (per token, in the last router block) in extra blocks of the kernel that writes x16
        rt = ([_ptr(t) for t in (self.router16[L], lw.router_bias, self.rlog, self.ids, self.wts)]
              + [self.rcnt.data_ptr(), self.rcnt.data_ptr() + 4], [cfg.topk, self.rlog.shape[-1]], [cfg.route_scale])
        ts = self._slot("post_gate" if msgs is not None else "post", L, app)
        pp, pn = self._pf([self.ctrl16[L]["mlp"][0]] if msgs is not None else [])
        npf = 2 if any(pn) else 0  # (the mlp gate's first weights into L2)
        fn, tail, itail = self.ext.v_post3, [_ptr(self.arr)] + pp, [ts, npf] + pn
        if msgs is None:
            ops.append(("post", fn, _ptrs(POST_KEYS, d) + self._ll_in() + rt[0] + tail, I + rt[1] + itail,
                        [cfg.eps] + rt[2]))
        else:
            ops.append(("post", fn, _ptrs(POST_KEYS, d) + self._ll_in() + tail, I + itail, [cfg.eps]))
            ops += self._gates(nt, L, ["mlp"], [self.hb[0]], [msgs[3]], [self.gated[0]], [lw.mlp_norm], [self.x16],
                               router=rt)
        # ---- experts
        fmt = 0 if lw.efmt == "nvfp4" else 1
        assert lw.efmt in ("nvfp4", "mxfp8") and getattr(lw, "chunked", False)
        P = [_ptr(t) for t in (self.x16, lw.W13, lw.S13, lw.f13 if fmt == 0 else None, lw.W2, lw.S2,
                               lw.f2 if fmt == 0 else None, self.act, self.ids, self.wts, self.mo)] + self._ll_out()
        dd = self.moe_ddn[nt - 1]
        if dd & 16:
            P = P + [_ptr(self.act_hl)]
        I = [fmt, lw.W13.shape[2], cfg.H, cfg.topk, nt, self.moe_down, 3, dd]
        ops.append(("moe", self.ext.v_moe, P, I, [cfg.gate_cap, cfg.up_cap]))
        return ops

    # ------------------------------------------------------------------------------------------- run
    @torch.no_grad()
    def step(self, nt):
        """Run the nt tokens in self.tok[:nt] at positions self.pos .. + nt - 1; returns this rank's logits
        local16[:nt] (fp16 values before the softcap; gather / gather_raw for both halves)."""
        for name, fn, P, I, D in self.plan(nt):
            if D is None:
                fn(P, I)
            else:
                fn(P, I, D)
        return self.local16[:nt]

    def gather_raw(self, nt):
        """Both ranks' logits [2, nt, Vq] on both ranks: fp16 before the softcap, rank 0's vocabulary half first
        (spec_cuda lgx_kernel through HostAR's pinned slots)."""
        ar, g = self.m.tp.ar, self.g16[:2 * nt * self.Vq]
        self.ext.v_lgx([_ptr(self.local16), g.data_ptr(), ar.base, ar.base + 4096, _ptr(ar.counter),
                        _ptr(self.lgx_arrive)], [nt, self.Vq, ar.slot, ar.rank])
        return g.view(2, nt, self.Vq)

    def full(self, g):
        """[2, nt, Vq] (gather_raw) -> full-vocabulary fp32 logits [nt, V], softcapped as the decision sees them."""
        nt = g.shape[1]
        out = torch.empty(nt, 2 * self.Vl, device=g.device, dtype=torch.float32)
        self.ext.v_lgcap([g.data_ptr(), out.data_ptr()], [nt, self.Vl, self.Vq], [float(self.cfg.logit_cap)])
        return out

    def gather(self, nt):
        """Full-vocabulary logits [nt, V] on both ranks."""
        return self.full(self.gather_raw(nt))

    def n_kernels(self, nt):
        per = {"attn": 2, "moe": 2}
        return sum(per.get(op[0], 1) for op in self.plan(nt))
