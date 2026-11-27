"""Prompt attention kernel (pattn_cuda) against an fp32 reference and against the fused-attention path it replaces
(Model._attn_prefill_eff: PyTorch's efficient attention with an fp16 mask), both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.pattn_check DIR [T]

1. real inputs: the attention calls of a real-text chunk at depth T (after a first chunk), every layer visit: relative
   error of the kernel and of the old path against fp32 on the same keys (sampled rows);
2. random inputs on the model's caches at depths up to 126k (full: int8 cache; sliding: fp16 ring): errors and the
   time of one layer visit for both paths;
3. logits of 512 real-text positions at depth 2048 (window edges and far keys included), kernel vs old path, and the
   last-token logits after a 16k-token real-text prompt;
4. prefill throughput (2 chunks of T random tokens) with each path, and the GPU kernel profile with the kernel.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model, dequant_kv


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    DEEP = 131072
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=DEEP + 64)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_pattn")
    m.enable_w8(drop_fp16=True)  # as the server: int8 decode weights, int8 caches for the full-attention layers
    m.set_kv8(True)
    m.overlap = False
    cfg, dev = m.cfg, torch.device("cuda", rank)
    E, W, hd, nh, nkv = cfg.rel_extent, cfg.window, cfg.hd, m.nhl, m.nkvl
    G = nh // nkv
    t0 = time.time()
    _ = m.kern.pattn
    say(f"pattn extension ready in {time.time() - t0:.1f} s; kv8 {m.kv8}, heads {nh}/{nkv} per rank, window {W}, "
        f"extent {E}")

    def ref_rows(rows, q, r, sink, Kf, Vf, rel_proj, pos0, kbase, full):
        """fp32 attention of token rows over keys Kf / Vf [L, nkv, hd] (row j at position kbase + j)."""
        L = Kf.shape[0]
        kpos = kbase + torch.arange(L, device=dev)
        outs = []
        for i in range(0, len(rows), 8):
            rr = torch.tensor(rows[i:i + 8], device=dev)
            n = rr.numel()
            d = (pos0 + rr)[:, None] - kpos[None]
            ok = (d >= 0) if full else ((d >= 0) & (d < W))
            sc = torch.einsum("nkgd,lkd->nkgl", q[rr].float().view(n, nkv, G, hd), Kf) * hd ** -0.5
            b = (r[rr].float() @ rel_proj.float()).view(n, nkv, G, E)
            b = b.gather(3, d.clamp(0, E - 1)[:, None, None, :].expand(n, nkv, G, L))
            b = torch.where((d < E)[:, None, None, :], b, torch.zeros((), device=dev))
            x = torch.where(ok[:, None, None, :], sc + b, torch.full((), float("-inf"), device=dev))
            x = torch.cat([x, sink[rr].float().view(n, nkv, G, 1)], -1)
            p = torch.softmax(x, -1)[..., :-1]
            outs.append(torch.einsum("nkgl,lkd->nkgd", p, Vf).reshape(n, nh, hd))
        return torch.cat(outs)

    def sample_rows(Tn):
        g = torch.Generator().manual_seed(Tn)
        fixed = [0, 1, 15, 16, 63, 64, 127, 128, 129, Tn // 2, Tn - 2, Tn - 1]
        rnd = torch.randint(0, Tn, (20,), generator=g).tolist()
        return sorted({x for x in fixed + rnd if 0 <= x < Tn})

    def errs(out, ref, rows):
        o = out[rows].float()
        return ((o - ref).norm() / ref.norm()).item(), ((o - ref).abs().max() / ref.abs().max()).item()

    def keys_of(app, full, k, v, pos0, Tn):
        """fp32 keys / values the attention of this chunk sees (after the chunk is written) and the base position."""
        if full:
            kc, vc = m.kc[app][:pos0 + Tn], m.vc[app][:pos0 + Tn]
            if m.ksc[app] is not None:
                return (dequant_kv(kc, m.ksc[app][:pos0 + Tn], torch.float32),
                        dequant_kv(vc, m.vsc[app][:pos0 + Tn], torch.float32), 0)
            return kc.float(), vc.float(), 0
        Wr = m.kc[app].shape[0]
        kbase = max(0, pos0 - W + 1)
        old = torch.arange(kbase, pos0, device=dev) % Wr
        return (torch.cat([m.kc[app][old].float(), k.half().float()]),
                torch.cat([m.vc[app][old].float(), v.half().float()]), kbase)

    def both(app, lw, q, k, v, r, sink, pos0, ring=None):
        """(kernel output, old-path output), restoring the sliding ring before each."""
        rel = r.float() @ lw.rel_proj.float()
        if ring is not None:
            m.kc[app].copy_(ring[0]), m.vc[app].copy_(ring[1])
        old = m._attn_prefill_eff(app, lw.full, q, k, v, rel, sink, pos0)
        if ring is not None:
            m.kc[app].copy_(ring[0]), m.vc[app].copy_(ring[1])
        new = m._attn_prefill_pk(app, lw, q, k, v, r, sink, pos0)
        return new, old

    # 1. real inputs: capture every attention call of the second chunk of a real text
    from .kv_check import text_ids
    txt = text_ids(sys.argv[1], max(2 * T, 2048) + 512)
    caps = []
    orig = m._attn_prefill_pk

    def capture(app, lw, q, k, v, r, sink, pos0):
        caps.append((app, lw, q.cpu(), k.cpu(), v.cpu(), r.cpu(), sink.cpu(), pos0))
        return orig(app, lw, q, k, v, r, sink, pos0)

    m.use_pa = True
    m.reset()
    m.prefill(txt[:T], 0, chunk=T)
    torch.cuda.synchronize()
    rings = {a: (m.kc[a].clone(), m.vc[a].clone()) for a in range(cfg.n_apps) if not cfg.full[m.app_layer(a)]}
    m._attn_prefill_pk = capture
    m.prefill(txt[T:2 * T], T, chunk=T)
    m._attn_prefill_pk = orig
    torch.cuda.synchronize()
    say(f"captured {len(caps)} attention calls of a {T}-token real-text chunk at position {T}")
    rows = sample_rows(T)
    worst_new = worst_old = 0.0
    for i, (app, lw, q, k, v, r, sink, pos0) in enumerate(caps):
        q, k, v, r, sink = (x.to(dev) for x in (q, k, v, r, sink))
        ring = rings.get(app)
        new, old = both(app, lw, q, k, v, r, sink, pos0, ring)
        if ring is not None:
            m.kc[app].copy_(ring[0]), m.vc[app].copy_(ring[1])
        Kf, Vf, kb = keys_of(app, lw.full, k, v, pos0, T)
        ref = ref_rows(rows, q, r, sink, Kf, Vf, lw.rel_proj, pos0, kb, lw.full)
        en, eo = errs(new, ref, rows), errs(old, ref, rows)
        worst_new, worst_old = max(worst_new, en[0]), max(worst_old, eo[0])
        if i < 3 or lw.full or i % 8 == 0:
            say(f"  visit {app:2d} ({'full' if lw.full else 'sliding'}): vs fp32 kernel {en[0]:.2e} (max {en[1]:.2e}), "
                f"old path {eo[0]:.2e} (max {eo[1]:.2e}); kernel vs old {((new - old).norm() / old.norm()).item():.2e}")
        del Kf, Vf, new, old
    say(f"worst relative error vs fp32 over {len(caps)} visits: kernel {worst_new:.2e}, old path {worst_old:.2e}")
    del caps, rings

    # 2. random inputs at depth: errors and time of one visit
    def timed(fn, n=3):
        fn()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n

    full_app = next(a for a in range(cfg.n_apps) if cfg.full[m.app_layer(a)])
    slide_app = next(a for a in range(cfg.n_apps) if not cfg.full[m.app_layer(a)])
    gen = torch.Generator(device=dev).manual_seed(5 + rank)

    def rnd(*shape, s=1.0):
        return torch.randn(*shape, device=dev, generator=gen) * s

    filled = 0

    def fill_full(upto):
        nonlocal filled
        for a0 in range(filled, upto, 16384):  # random keys (quantized like real ones) below the chunk
            b0 = min(upto, a0 + 16384)
            m._kv_put(full_app, slice(a0, b0), rnd(b0 - a0, nkv, hd, s=1.5), rnd(b0 - a0, nkv, hd))
        filled = max(filled, upto)

    say("random inputs, one layer visit (this rank's 12 heads): error vs fp32 (sampled rows) and time")
    Tq = 4096
    for full, pos0, Tn in ((False, 0, Tq), (False, 8192, Tq), (False, 3000, 777), (True, 0, Tq), (True, 3000, 1000),
                           (True, 16384, Tq), (True, 65536, Tq), (True, DEEP - Tq, Tq), (True, 70000, 136)):
        app = full_app if full else slide_app
        lw = m.layers[m.app_layer(app)]
        q, k, v = rnd(Tn, nh, hd, s=1.5), rnd(Tn, nkv, hd, s=1.5), rnd(Tn, nkv, hd)
        r, sink = rnd(Tn, nh, 16, s=1.5), rnd(Tn, nh, s=2.0)
        ring = None
        if full:
            fill_full(pos0)
        else:
            m.kc[app].copy_(rnd(*m.kc[app].shape, s=1.5).half()), m.vc[app].copy_(rnd(*m.vc[app].shape).half())
            ring = (m.kc[app].clone(), m.vc[app].clone())
        new, old = both(app, lw, q, k, v, r, sink, pos0, ring)
        if ring is not None:  # the reference reads the window's earlier keys from the ring as it was
            m.kc[app].copy_(ring[0]), m.vc[app].copy_(ring[1])
        Kf, Vf, kb = keys_of(app, full, k, v, pos0, Tn)
        rws = sample_rows(Tn)
        ref = ref_rows(rws, q, r, sink, Kf, Vf, lw.rel_proj, pos0, kb, full)
        en, eo = errs(new, ref, rws), errs(old, ref, rws)
        del Kf, Vf
        rel = r @ lw.rel_proj
        tn = timed(lambda: m._attn_prefill_pk(app, lw, q, k, v, r, sink, pos0))
        to = timed(lambda: m._attn_prefill_eff(app, full, q, k, v, rel, sink, pos0))
        if ring is not None:
            m.kc[app].copy_(ring[0]), m.vc[app].copy_(ring[1])
        nk = torch.arange(pos0 + 1, pos0 + Tn + 1, dtype=torch.float64)
        pairs = (nk if full else nk.clamp(max=W)).sum().item() * nh
        fl = 4 * hd * pairs
        say(f"  {'full ' if full else 'slide'} pos {pos0:6d} T {Tn:4d}: kernel {tn * 1e3:7.2f} ms ({fl / tn / 1e12:5.1f} "
            f"TFLOPS useful), old {to * 1e3:7.2f} ms ({fl / to / 1e12:5.1f}) = {to / tn:4.2f}x | err vs fp32: kernel "
            f"{en[0]:.2e} (max {en[1]:.2e}), old {eo[0]:.2e} (max {eo[1]:.2e})")
        del new, old, rel
    lw = m.layers[m.app_layer(full_app)]
    for pos0, Tn in ((3000, 1000), (20000, 333)):
        Kc, Vc = rnd(pos0 + Tn, nkv, hd, s=1.5).half(), rnd(pos0 + Tn, nkv, hd).half()
        q, r, sink = rnd(Tn, nh, hd, s=1.5), rnd(Tn, nh, 16, s=1.5), rnd(Tn, nh, s=2.0)
        new = m.kern.pattn(q, r, sink, lw.pt16, Kc, Vc, None, None, pos0, 0, pos0 + Tn, True, W)
        rws = sample_rows(Tn)
        en = errs(new, ref_rows(rws, q, r, sink, Kc.float(), Vc.float(), lw.rel_proj, pos0, 0, True), rws)
        say(f"  full, fp16 cache, pos {pos0} T {Tn}: kernel err vs fp32 {en[0]:.2e} (max {en[1]:.2e})")
        del Kc, Vc, new
    # few tokens deep in the context (follow-up turns): the key tiles split over more blocks, same results
    for pos0, Tn in ((60000, 200), (100000, 600), (20000, 1000), (120000, 2000)):
        q, k, v = rnd(Tn, nh, hd, s=1.5), rnd(Tn, nkv, hd, s=1.5), rnd(Tn, nkv, hd)
        r, sink = rnd(Tn, nh, 16, s=1.5), rnd(Tn, nh, s=2.0)
        m._kv_put(full_app, slice(pos0, pos0 + Tn), k, v)
        args = (q, r, sink, lw.pt16, m.kc[full_app], m.vc[full_app], m.ksc[full_app], m.vsc[full_app], pos0, 0,
                pos0 + Tn, True, W)
        o1, oa = m.kern.pattn(*args, splits=1), m.kern.pattn(*args)
        t1, ta = timed(lambda: m.kern.pattn(*args, splits=1)), timed(lambda: m.kern.pattn(*args))
        fl = 4 * hd * nh * sum(range(pos0 + 1, pos0 + Tn + 1))
        say(f"  full pos {pos0:6d} T {Tn:4d}: one split {t1 * 1e3:7.2f} ms ({fl / t1 / 1e12:4.1f} TFLOPS), automatic "
            f"splits {ta * 1e3:7.2f} ms ({fl / ta / 1e12:4.1f}); max |diff| {(oa - o1).abs().max().item():.2e}")
        del o1, oa
    m.reset()

    # 3. logits: 512 real-text positions at depth 2048 (all), last token after 16k tokens
    res = {}
    for pa in (False, True):
        m.use_pa = pa
        m.reset()
        m.prefill(txt[:2048], 0, chunk=2048)
        res[pa] = m.prefill(txt[2048:2560], 2048, chunk=512, all_logits=True).float()
    a, b = res[False], res[True]
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (la.exp() * (la - lb)).sum(-1)
    say(f"logits, 512 real-text positions at depth 2048, kernel vs old path: KL mean {kl.mean().item():.2e} max "
        f"{kl.max().item():.2e}, top-1 agreement {(a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100:.2f}%")
    del res, a, b, la, lb, kl
    long_txt = text_ids(sys.argv[1], 16384)
    res = {}
    for pa in (False, True):
        m.use_pa = pa
        m.reset()
        t = time.time()
        res[pa] = m.prefill(long_txt, 0, chunk=4096).float()
        torch.cuda.synchronize()
        say(f"  16384-token real-text prompt, kernel {pa}: {time.time() - t:.2f} s")
    la, lb = torch.log_softmax(res[False], -1), torch.log_softmax(res[True], -1)
    say(f"last-token logits after 16384 real-text tokens, kernel vs old path: KL {(la.exp() * (la - lb)).sum().item():.2e}"
        f", same top-1 {bool(res[False].argmax() == res[True].argmax())}")
    del res, la, lb

    # 4. prefill throughput and profile
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (2 * T,), generator=g).tolist()

    def run():
        m.reset()
        m.prefill(ids[:T], 0, chunk=T)
        m.prefill(ids[T:], T, chunk=T)
        torch.cuda.synchronize()

    for pa in (False, True):
        m.use_pa = pa
        run()
        dt = timed(run, n=2)
        say(f"prefill 2 x {T} tokens, attention kernel {pa}: {dt:.2f} s = {2 * T / dt:.0f} tok/s")
    m.use_pa = True
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
    if rank == 0:
        ev = prof.key_averages()
        gpu = sorted([e for e in ev if e.device_type.name == "CUDA"], key=lambda e: -e.device_time_total)
        tot = sum(e.device_time_total for e in gpu) / 1e3
        print(f"GPU kernel time with the attention kernel: {tot:.0f} ms for {2 * T} tokens", flush=True)
        for e in gpu[:20]:
            print(f"  {e.device_time_total / 1e3:8.1f} ms {e.count:6d}x  {e.key[:95]}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
