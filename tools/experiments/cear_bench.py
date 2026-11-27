"""Copy-engine all-reduce (cear_cuda) against NCCL for the prompt path's fp16 partial sums, both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.cear_bench MODEL_DIR [MODE]   (0: peer to peer, 1: through host memory)

1. correctness: the result equals NCCL's fp16 all-reduce bit for bit on both ranks, also with several rounds in flight
   and the slots wrapping around;
2. time of one all-reduce alone (1-19 MB);
3. interference: a matmul loop alone and with all-reduces in flight (NCCL, copy engines);
4. prefill of 8192 tokens in chunks of 4096 with NCCL / copy engines, without / with the overlapped halves
   (Model.hidden_pair), and the last-token logits of a real text for each (identical bits expected).
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from inkling_tp import kernels
from cear_cuda import CopyEngineAR
from inkling_tp.cuda_ops import HostAR
from inkling_tp.engine import COMPILE_PROMPT, TP, Model


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    H = 2304
    build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build"))
    mode = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    t0 = time.time()
    ce = CopyEngineAR(rank, world, "/dev/shm/inkling_cear_bench", 4096 * H * 2, build, mode=mode)
    say(f"copy-engine all-reduce ({'through host memory' if mode else 'peer to peer'}) ready in {time.time() - t0:.1f} s")

    # 1. correctness
    g = torch.Generator(device=dev).manual_seed(100 + rank)
    bad = 0
    sizes = [8, 1000 * 8 + 3, 256 * H, 2048 * H, 4096 * H]
    for n in sizes:
        x = (torch.randn(n, device=dev, generator=g) * 4).half()
        ref = x.clone()
        dist.all_reduce(ref)
        got = ce.all_reduce(x.clone())
        bad += int(not torch.equal(got, ref))
    # several rounds in flight (as the overlapped halves do), past the slot count
    xs = [(torch.randn(2048 * H, device=dev, generator=g) * 4).half() for _ in range(11)]
    refs = [x.clone() for x in xs]
    for r in refs:
        dist.all_reduce(r)
    pend = []
    for i, x in enumerate(xs):
        pend.append((x, ce.send(x)))
        if i >= 1:  # two in flight
            y, s = pend.pop(0)
            ce.finish(y, s)
    for y, s in pend:
        ce.finish(y, s)
    bad += sum(int(not torch.equal(x, r)) for x, r in zip(xs, refs))
    sums = [None, None]
    dist.all_gather_object(sums, [float(x.float().sum()) for x in xs])
    say(f"correctness: {len(sizes) + len(xs) - bad}/{len(sizes) + len(xs)} bit-identical to NCCL's fp16 sum; ranks "
        f"agree: {sums[0] == sums[1]}")

    # 2. one all-reduce alone
    def timed(fn, n=20):
        fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n

    for tok in (256, 1024, 2048, 4096):
        x = torch.randn(tok * H, device=dev).half()
        tn = timed(lambda: dist.all_reduce(x))
        tc = timed(lambda: ce.all_reduce(x))
        mb = x.numel() * 2 / 1e6
        say(f"  {tok:4d} tokens ({mb:5.1f} MB): NCCL {tn * 1e3:6.2f} ms ({mb / tn / 1e3:4.1f} GB/s), copy engines "
            f"{tc * 1e3:6.2f} ms ({mb / tc / 1e3:4.1f} GB/s)")

    # 3. interference with compute: 2048-token partials while matmuls run
    a = torch.randn(4096, H, device=dev).half()
    w = torch.randn(H, 4 * H, device=dev).half()
    x = torch.randn(2048 * H, device=dev).half()

    def mm(k):
        for _ in range(k):
            torch.matmul(a, w)

    tm = timed(lambda: mm(4), n=10)
    tn = timed(lambda: dist.all_reduce(x), n=10)
    tc = timed(lambda: ce.all_reduce(x), n=10)

    def with_nccl():
        work = dist.all_reduce(x, async_op=True)
        mm(4)
        work.wait()

    def with_ce():
        s = ce.send(x)
        mm(4)
        ce.finish(x, s)

    on = timed(with_nccl, n=10)
    oc = timed(with_ce, n=10)
    say(f"interference (4 matmuls {tm * 1e3:.2f} ms; all-reduce of 9.4 MB alone: NCCL {tn * 1e3:.2f}, copy engines "
        f"{tc * 1e3:.2f} ms): together with NCCL {on * 1e3:.2f} ms, with copy engines {oc * 1e3:.2f} ms")
    del a, w, x, xs, refs

    # 4. prefill
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=16384 + 64)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_cearb")
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    from inkling_tp.kv_check import text_ids
    txt = text_ids(sys.argv[1], 4096)
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (8192,), generator=gen).tolist()
    configs = [("nccl", False), ("nccl", True), ("ce", False), ("ce", True)]

    def setup(c):
        m.tp.ce = ce if c[0] == "ce" else None
        m.overlap = c[1]

    lg = {}
    for c in configs:
        setup(c)
        m.reset()
        lg[c] = m.prefill(txt, 0, chunk=4096).float()
    say("last-token logits of a 4096-token real text, copy engines vs NCCL: max |diff| without overlap "
        f"{(lg[('ce', False)] - lg[('nccl', False)]).abs().max().item():.3g}, with the overlapped halves "
        f"{(lg[('ce', True)] - lg[('nccl', True)]).abs().max().item():.3g} (halves vs one chunk, NCCL: "
        f"{(lg[('nccl', True)] - lg[('nccl', False)]).abs().max().item():.3g})")

    def run():
        m.reset()
        m.prefill(ids, 0, chunk=4096)
        torch.cuda.synchronize()

    t = time.time()
    for c in configs:
        setup(c)
        run()
    say(f"warm-up (compile {COMPILE_PROMPT}): {time.time() - t:.0f} s")
    # power and SM clock of both GPUs, sampled by rank 0 while the runs go (nvidia-smi every ~0.1 s)
    samples, stop_s = [], [False]

    def sampler():
        import subprocess
        while not stop_s[0]:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            try:
                vals = [[float(v) for v in ln.split(",")] for ln in out.strip().splitlines()]
                samples.append((time.time(), vals))
            except ValueError:
                pass
            time.sleep(0.1)

    import threading
    th = threading.Thread(target=sampler, daemon=True) if rank == 0 else None
    if th:
        th.start()
    order = [("nccl", False), ("ce", False)] * 8 + [("nccl", True), ("ce", True)] * 4
    res, spans = {c: [] for c in configs}, {c: [] for c in configs}
    for i, c in enumerate(order):
        c = order[i] if (i // 2) % 2 == 0 else order[i ^ 1]  # ABBA order: no config always first
        setup(c)
        dist.barrier()
        t = time.time()
        run()
        res[c].append(time.time() - t)
        spans[c].append((t, time.time()))
    stop_s[0] = True
    if th:
        th.join()
    for c in configs:
        v = sorted(res[c])
        med = v[len(v) // 2]
        sel = [x[1] for x in samples if any(a <= x[0] <= b for a, b in spans[c])]
        pw = [sum(g[0] for g in x) / len(x) for x in sel]
        ck = [sum(g[1] for g in x) / len(x) for x in sel]
        tp = [max(g[2] for g in x) for x in sel]
        extra = (f"; GPUs {sum(pw) / len(pw):.1f} W, {sum(ck) / len(ck):.0f} MHz, up to {max(tp):.0f} C"
                 if sel else "")
        say(f"prefill 8192 tokens in chunks of 4096, {c[0]:4s} overlap {str(c[1]):5s}: median {med:.2f} s = "
            f"{8192 / med:.0f} tok/s over {len(v)} runs (min {v[0]:.2f}, max {v[-1]:.2f}){extra}")
    m.tp.ce = None
    dist.barrier()


if __name__ == "__main__":
    main()
