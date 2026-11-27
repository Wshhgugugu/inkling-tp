"""Fused prompt MoE (pmoe_cuda) against the reference path (Model.moe_prompt: dequantized experts + cuBLAS), on the
activations and routing of a real-text prompt, both GPUs: torchrun --nproc_per_node 2 -m inkling_tp.pmoe_check DIR [T]

1. every layer visit: relative error of the fused output against the reference, and of both against an fp32
   computation on the same (fp16-dequantized) weights without the fp16 roundings (one NVFP4 and one MXFP8 visit);
2. time per layer visit, reference vs fused (all 48 visits in turn, so L2 does not hold the weights);
3. logits of every position of a real-text chunk with the fused path vs the reference path (KL, top-1 agreement);
4. prefill throughput (2 chunks of T random tokens) and the GPU kernel profile with the fused path.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=max(8192, 2 * T + 64))
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_pmoe")
    cfg = m.cfg
    m.overlap = False  # (tested on its own below)
    t0 = time.time()
    pm = m.kern.pmoe
    say(f"pmoe extension ready in {time.time() - t0:.1f} s")

    # unit checks of the two other prompt kernels against the PyTorch expressions they replace
    from .engine import attn_res, stack_norm
    dev = torch.device("cuda", rank)
    gen = torch.Generator(device=dev).manual_seed(1)
    worst_res = 0.0
    for n, Q in ((1, m.layers[0].mlp_q), (5, m.layers[6].mlp_q), (8, m.layers[7].mlp_q),
                 (4, m.layers[5].attn_q), (6, m.layers[11].attn_q), (4, m.msg_q[:4]), (3, m.msg_q[44:48])):
        Q = Q if Q.shape[0] in (1, 3, 4) else Q[:1]
        st = [torch.randn(T, cfg.H, device=dev, generator=gen) * (1 + i) for i in range(n)]
        ref = attn_res(stack_norm(st), Q, cfg.H)
        got = pm.attn_res(st, Q)
        worst_res = max(worst_res, ((got - ref).abs().max() / ref.abs().max()).item())
    say(f"attn_res kernel vs PyTorch: max relative difference {worst_res:.2e} (queries {tuple(m.layers[5].attn_q.shape)})")
    E, W = cfg.rel_extent, cfg.window
    bad = 0
    for full, pos0, tq, a in ((True, 0, 1024, 0), (True, 3000, 1024, 1024), (False, 0, 1024, 0),
                              (False, 5000, 777, 1024), (True, 70000, 512, 0)):
        rel = torch.randn(a + tq, m.nhl, E, device=dev, generator=gen)
        p_first, p_last = pos0 + a, pos0 + a + tq - 1
        reach = E if full else min(E, W)
        lo = max(0 if full else max(0, pos0 - W + 1), p_first - (reach - 1))
        Ln = p_last + 1 - lo
        Lp = (Ln + 15) // 16 * 16
        d = torch.arange(p_first, p_last + 1, device=dev)[:, None] - torch.arange(lo, p_last + 1, device=dev)[None]
        gb = torch.gather(rel[a:a + tq].half().permute(1, 0, 2), 2, d.clamp(0, E - 1).unsqueeze(0).expand(m.nhl, -1, -1))
        gb.masked_fill_(d >= E, 0.0)
        gb.masked_fill_((d < 0) if full else ((d < 0) | (d >= W)), float("-inf"))
        got = pm.attn_mask(rel, a, tq, W, full, p_first, lo, Ln, Lp).view(m.nhl, tq, Lp)[:, :, :Ln]
        bad += int(not torch.equal(got, gb))
    say(f"attn_mask kernel vs PyTorch (rel extent {E}, window {W}): {5 - bad}/5 identical")

    from .kv_check import text_ids
    txt = text_ids(sys.argv[1], T)
    caps = []
    orig = m.moe_prompt

    def capture(lw, x, idx, wts):
        caps.append((lw, x.clone(), idx.clone(), wts.clone()))
        return orig(lw, x, idx, wts)

    m.use_pmoe = m.use_pk = False
    m.moe_prompt = capture
    m.reset()
    m.prefill(txt, 0, chunk=T)
    m.moe_prompt = orig
    torch.cuda.synchronize()
    say(f"captured {len(caps)} layer visits of a {T}-token real-text chunk")

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item(), ((a - b).abs().max() / b.abs().max()).item()

    def exact32(lw, x, idx, wts):
        out = torch.zeros(x.shape[0], cfg.H, device=x.device)
        for e in idx.unique().tolist():
            tok, slot = (idx == e).nonzero(as_tuple=True)
            ids = torch.tensor([e], device=x.device)
            w13 = m.kern.deq_experts(lw, ids, 13)[0].float()
            w2 = m.kern.deq_experts(lw, ids, 2)[0].float()
            y = m._act(x[tok].float() @ w13.t()) @ w2.t()
            out.index_add_(0, tok, y * wts[tok, slot, None].float())
        return out

    worst, shown = 0.0, set()
    for i, (lw, x, idx, wts) in enumerate(caps):
        ref = orig(lw, x, idx, wts)
        new = pm(lw, x, idx, wts, cfg.gate_cap, cfg.up_cap, False)
        new16 = pm(lw, x, idx, wts, cfg.gate_cap, cfg.up_cap, True)
        r, mx = rel(new, ref)
        d16 = (new16.float() - new.half().float()).abs().max().item()
        worst = max(worst, r)
        line = f"  visit {i:2d} {lw.efmt}: fused vs reference rel {r:.2e} (max {mx:.2e}), fp16 out exact {d16 == 0}"
        if lw.efmt not in shown:
            ex = exact32(lw, x, idx, wts)
            line += f" | vs fp32: reference {rel(ref, ex)[0]:.2e}, fused {rel(new, ex)[0]:.2e}"
            shown.add(lw.efmt)
        if i < 4 or "fp32" in line or i % 12 == 0 or r > 5e-3:
            say(line)
        del ref, new, new16
    say(f"worst relative error over {len(caps)} visits: {worst:.2e}")

    def timed(fn, n=3):
        fn()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n

    tr = timed(lambda: [orig(*c) for c in caps])
    tn = timed(lambda: [pm(*c, cfg.gate_cap, cfg.up_cap, True) for c in caps])
    say(f"experts of {len(caps)} layer visits ({T} tokens, this rank): reference {tr * 1e3:.0f} ms "
        f"({tr / len(caps) * 1e3:.2f} ms/visit), fused {tn * 1e3:.0f} ms ({tn / len(caps) * 1e3:.2f} ms/visit)")
    flops = sum(c[2].numel() for c in caps) * (2 * m.Il * cfg.H * 2 + cfg.H * m.Il * 2)
    say(f"  fused: {flops / tn / 1e12:.1f} TFLOPS useful")
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for c in caps:
            pm(*c, cfg.gate_cap, cfg.up_cap, True)
        torch.cuda.synchronize()
    if rank == 0:
        for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:8]:
            if e.device_time_total > 0:
                print(f"    {e.device_time_total / 1e3:8.2f} ms {e.count:5d}x  {e.key[:90]}", flush=True)
    del caps

    # logits of every position: prompt kernels (experts; mask + block residual) against the PyTorch path
    Tc = min(T, 512)
    res = {}
    for key in ((False, False), (True, False), (True, True)):
        m.use_pmoe, m.use_pk = key
        m.reset()
        res[key] = m.prefill(txt[:Tc], 0, chunk=Tc, all_logits=True).float()
    a = res[(False, False)]
    la = torch.log_softmax(a, -1)
    for key in ((True, False), (True, True)):
        b = res[key]
        lb = torch.log_softmax(b, -1)
        kl = (la.exp() * (la - lb)).sum(-1)
        say(f"logits {'experts' if key == (True, False) else 'experts + mask + block residual'} kernels vs PyTorch, "
            f"{Tc} real-text positions: KL mean {kl.mean().item():.2e} max {kl.max().item():.2e}, top-1 agreement "
            f"{(a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100:.2f}%")
    del res, a, b, la, lb

    # overlapped prefill: a chunk of 2T as two halves in lockstep must equal two chunks of T one after the other
    txt2 = text_ids(sys.argv[1], 2 * T)
    m.use_pmoe = m.use_pk = True
    m.overlap = False
    m.reset()
    ref = m.prefill(txt2, 0, chunk=T).float()
    m.overlap = True
    m.reset()
    got = m.prefill(txt2, 0, chunk=2 * T).float()
    say(f"overlap: one {2 * T}-token chunk as two halves in lockstep vs two {T}-token chunks in turn: last-token "
        f"logits max |diff| {(got - ref).abs().max().item():.3g}")
    m.overlap = False
    m.reset()
    one = m.prefill(txt2, 0, chunk=2 * T).float()
    la, lb = torch.log_softmax(one, -1), torch.log_softmax(got, -1)
    say(f"  vs one {2 * T}-token chunk without overlap: KL {(la.exp() * (la - lb)).sum().item():.2e}, same top-1 "
        f"{bool(one.argmax() == got.argmax())}")
    del ref, got, one

    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (2 * T,), generator=g).tolist()

    def run2():
        m.reset()
        m.prefill(ids, 0, chunk=2 * T)
        torch.cuda.synchronize()

    for ov in (False, True):
        m.overlap = ov
        run2()
        dt = timed(run2, n=2)
        say(f"prefill one {2 * T}-token chunk, overlap {ov}: {dt:.2f} s = {2 * T / dt:.0f} tok/s")
    m.overlap = False

    def run():
        m.reset()
        m.prefill(ids[:T], 0, chunk=T)
        m.prefill(ids[T:], T, chunk=T)
        torch.cuda.synchronize()

    m.overlap = False
    for key in ((False, False), (True, False), (True, True)):
        m.use_pmoe, m.use_pk = key
        run()
        dt = timed(run, n=2)
        say(f"prefill 2 x {T} tokens, expert kernels {key[0]}, mask + residual kernels {key[1]}: {dt:.2f} s = "
            f"{2 * T / dt:.0f} tok/s")
    m.use_pmoe = m.use_pk = True
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
    if rank == 0:
        ev = prof.key_averages()
        gpu = sorted([e for e in ev if e.device_type.name == "CUDA"], key=lambda e: -e.device_time_total)
        tot = sum(e.device_time_total for e in gpu) / 1e3
        print(f"GPU kernel time with the fused experts: {tot:.0f} ms for {2 * T} tokens", flush=True)
        for e in gpu[:24]:
            print(f"  {e.device_time_total / 1e3:8.1f} ms {e.count:6d}x  {e.key[:95]}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
