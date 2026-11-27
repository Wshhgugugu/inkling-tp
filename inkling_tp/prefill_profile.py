"""Where does a prompt chunk spend its time? torchrun --nproc_per_node 2 -m inkling_tp.prefill_profile MODEL_DIR [T]"""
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
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_prefill")
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (2 * T,), generator=g).tolist()

    def run():
        m.reset()
        m.prefill(ids[:T], 0, chunk=T)
        m.prefill(ids[T:], T, chunk=T)  # second chunk attends to the first (sliding window full, longer full attn)
        torch.cuda.synchronize()

    t = time.time()
    run()
    say(f"first run (with any compiling): {time.time() - t:.1f} s")
    run()
    t = time.time()
    run()
    dt = time.time() - t
    say(f"prefill 2 x {T} tokens: {dt:.2f} s = {2 * T / dt:.0f} tok/s")
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run()
    if rank == 0:
        ev = prof.key_averages()
        gpu = sorted(ev, key=lambda e: -e.device_time_total)
        tot = sum(e.device_time_total for e in ev if e.device_type.name == "CUDA") / 1e3
        print(f"GPU kernel time: {tot:.0f} ms for {2 * T} tokens", flush=True)
        for e in [e for e in gpu if e.device_type.name == "CUDA"][:22]:
            print(f"  {e.device_time_total / 1e3:8.1f} ms {e.count:6d}x  {e.key[:95]}", flush=True)
        cpu = sorted([e for e in ev if e.device_type.name == "CPU"], key=lambda e: -e.self_cpu_time_total)
        print("CPU self time (top ops):", flush=True)
        for e in cpu[:16]:
            print(f"  {e.self_cpu_time_total / 1e3:8.1f} ms {e.count:6d}x  {e.key[:80]}", flush=True)
    # the prompt all-reduce in fp16 against fp32, on real text: logits of every position of one chunk
    from .kv_check import text_ids
    Tc = min(T, 512)  # (full-vocabulary logits of every position: 0.4 GB each at 512)
    txt = text_ids(sys.argv[1], Tc)
    res = {}
    for ar16 in (False, True):
        m.tp.ar16 = ar16
        m.reset()
        res[ar16] = m.prefill(txt, 0, chunk=Tc, all_logits=True).float()
    a, b = res[False], res[True]
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (la.exp() * (la - lb)).sum(-1)
    say(f"prompt all-reduce fp16 vs fp32, {Tc} tokens of real text: KL mean {kl.mean().item():.2e} max {kl.max().item():.2e}, "
        f"top-1 agreement {(a.argmax(-1) == b.argmax(-1)).float().mean().item() * 100:.2f}%, max |dlogit| "
        f"{(a - b).abs().max().item():.3f}")
    dist.barrier()


if __name__ == "__main__":
    main()
