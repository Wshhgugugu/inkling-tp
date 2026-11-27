"""Prefill with and without the overlapped halves (Model.hidden_pair), optionally with NCCL on a high-priority stream:
torchrun --nproc_per_node 2 -m inkling_tp.overlap_bench MODEL_DIR   (INKLING_NCCL_HIPRI=1 for the high-priority stream;
INKLING_COMPILE_PROMPT as the server)"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import COMPILE_PROMPT, TP, Model


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    hipri = os.environ.get("INKLING_NCCL_HIPRI", "0") == "1"
    opts = None
    if hipri:
        opts = dist.ProcessGroupNCCL.Options()
        opts.is_high_priority_stream = True
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"), pg_options=opts)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=16384 + 64)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_overlap")
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (8192,), generator=g).tolist()

    def run(chunk):
        m.reset()
        m.prefill(ids, 0, chunk=chunk)
        torch.cuda.synchronize()

    t = time.time()
    m.overlap = False
    run(4096)
    m.overlap = True
    run(4096)
    say(f"warm-up (compile {COMPILE_PROMPT}): {time.time() - t:.0f} s")
    for rep in range(2):
        for ov in (False, True):
            m.overlap = ov
            t = time.time()
            for _ in range(2):
                run(4096)
            dt = (time.time() - t) / 2
            say(f"NCCL high-priority stream {hipri}, compile {COMPILE_PROMPT}, overlap {ov}: 8192 tokens in chunks of "
                f"4096: {dt:.2f} s = {8192 / dt:.0f} tok/s")
    dist.barrier()


if __name__ == "__main__":
    main()
