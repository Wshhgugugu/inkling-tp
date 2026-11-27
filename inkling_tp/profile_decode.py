"""Where does a decode step spend its time? torchrun --nproc_per_node 2 -m inkling_tp.profile_decode MODEL_DIR"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from .engine import TP, Model


def timed(fn, n, sync=True):
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    x = torch.randn(2304, device="cuda")
    say(f"NCCL all_reduce of 2304 fp32 (eager): {timed(lambda: dist.all_reduce(x), 200):.3f} ms")
    from . import kernels
    from .cuda_ops import HostAR
    ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_profile")
    y = torch.randn(2304, device="cuda", generator=torch.Generator(device="cuda").manual_seed(rank))
    ref = y.clone()
    dist.all_reduce(ref)
    got = ar.all_reduce(y)
    lg = torch.randn(1, 100029, device="cuda")
    gat = ar.all_gather(lg)
    parts = [torch.empty_like(lg) for _ in range(2)]
    dist.all_gather(parts, lg)
    say(f"host all-reduce |diff| vs NCCL {(got - ref).abs().max().item():.1e}, gather |diff| "
        f"{(gat - torch.cat(parts, -1)).abs().max().item():.1e}; eager {timed(lambda: ar.all_reduce(y), 200):.3f} ms")
    for name, fn in (("host", lambda: ar.all_reduce(y)), ("NCCL", lambda: dist.all_reduce(y))):
        s0 = torch.cuda.Stream()
        s0.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s0):
            fn()
        torch.cuda.current_stream().wait_stream(s0)
        gg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gg, capture_error_mode="thread_local"):
            for _ in range(96):
                fn()
        say(f"96 {name} all-reduces in one CUDA graph: {timed(gg.replay, 10):.2f} ms")
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    m.tp.ar = ar
    t0 = time.time()
    tok = torch.tensor([1000], device="cuda")
    pos = torch.tensor([100], device="cuda")
    for _ in range(3):
        m.decode(tok, pos)
    torch.cuda.synchronize()
    say(f"warm-up (includes torch.compile): {time.time() - t0:.0f} s")
    say(f"eager decode step: {timed(lambda: m.decode(tok, pos), 10):.2f} ms")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        m.decode(tok, pos)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        m.decode(tok, pos)
    say(f"graph decode step: {timed(g.replay, 30):.2f} ms")
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            m.decode(tok, pos)
        torch.cuda.synchronize()
    if rank == 0:
        ev = prof.key_averages()
        rows = sorted(ev, key=lambda e: -e.device_time_total)
        total = sum(e.device_time_total for e in rows) / 3 / 1e3
        print(f"GPU kernel time per step (eager, sum of kernels): {total:.2f} ms; "
              f"{sum(e.count for e in rows) // 3} kernels per step")
        for e in rows[:28]:
            print(f"  {e.device_time_total / 3 / 1e3:7.3f} ms  {e.count // 3:5d}x  {e.key[:110]}")
    dist.barrier()


if __name__ == "__main__":
    main()
