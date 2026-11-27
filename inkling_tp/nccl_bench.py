"""All-reduce bandwidth of the prompt path's collective (NCCL) for one setting of the NCCL_* environment:
torchrun --nproc_per_node 2 -m inkling_tp.nccl_bench [MB ...]"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    sizes = [float(a) for a in sys.argv[1:]] or [9.4, 37.7]
    res = []
    for mb in sizes:
        x = torch.ones(int(mb * 2**20 / 4), device="cuda")
        for _ in range(3):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        t = time.time()
        n = 10
        for _ in range(n):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        ms = (time.time() - t) / n * 1e3
        res.append(f"{mb:.1f} MB {ms:.2f} ms ({mb / 1024 / ms * 1e3:.2f} GB/s)")
    if rank == 0:
        env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")) or "defaults"
        print(f"[nccl] {env}: " + "; ".join(res), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
