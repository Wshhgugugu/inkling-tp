"""int8 dense projections for prompts (i8gemm_cuda) against the current path (fp16 activations x the per-64 int8
weights dequantized, cuBLAS), both GPUs, in the server's configuration (int8 weights only, int8 KV):
torchrun --nproc_per_node 2 -m inkling_tp.i8_check DIR

1. real inputs of every dense projection of a 2048-token real-text chunk: the kernel against its exact definition
   (int8 activations, fp64 sums), and both paths against fp64 with the dequantized weights;
2. time of each shape, current path vs int8 (M = 4096 and 2048), with GPU power;
3. logits of 512 real-text positions at depth 2048 and the last token after 16k real-text tokens: int8 vs current;
4. prefill of 8192 tokens in chunks of 4096: current vs int8, interleaved, medians, GPU power and clocks.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import kernels
from .cuda_ops import HostAR
from .engine import COMPILE_PROMPT, TP, Model
from .int8_probe import Sampler


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=16384 + 64)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_i8check")
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    t0 = time.time()
    i8 = m.kern.i8gemm
    say(f"i8gemm extension ready in {time.time() - t0:.1f} s; activation scales per token"
        f"{' and 64 columns' if i8.group else ''}")

    def deq(q, sc):
        n, K = q.shape
        return ((q.view(n, K // 64, 64).float() - 128.0) * sc.float().unsqueeze(-1)).view(n, K)

    def w8a8_exact(x, q, sc):
        xf = x.float()
        T, K = xf.shape
        if i8.group:  # one activation scale per token and 64 columns
            sx = xf.view(T, K // 64, 64).abs().amax(-1) / 127  # [T, G]
            xi = torch.round(xf.view(T, K // 64, 64) / torch.where(sx > 0, sx, torch.ones_like(sx))[..., None])
            xi = xi.clamp(-127, 127).view(T, K)
        else:
            sx = xf.abs().amax(-1, keepdim=True) / 127
            xi = torch.round(xf / torch.where(sx > 0, sx, torch.ones_like(sx))).clamp(-127, 127)
        wi = q.float() - 128
        acc = torch.zeros(T, q.shape[0], dtype=torch.float64, device=x.device)
        for g in range(K // 64):
            part = (xi[:, 64 * g:64 * g + 64] @ wi[:, 64 * g:64 * g + 64].t()).double() * sc[:, g].double()[None]
            acc += part * (sx[:, g:g + 1].double() if i8.group else 1.0)
        return acc if i8.group else acc * sx.double()

    # 1. real inputs
    from .kv_check import text_ids
    txt = text_ids(sys.argv[1], 2048)
    caps, orig = [], m.lin

    def cap(x, w):
        if m.w8_of(w) is not None and len(caps) < 200:
            caps.append((x.detach().clone(), w))
        return orig(x, w)

    m.lin = cap
    m.reset()
    m.prefill(txt, 0, chunk=2048)
    m.lin = orig
    worst = {}
    for i, (x, w) in enumerate(caps):
        if i % 4:
            continue
        q, sc = m.w8_of(w)
        wd = deq(q, sc).double()
        exact = x.double() @ wd.t()
        cur = F.linear(x.half(), deq(q, sc).half()).double()
        new = i8.linear(x, q, sc).double()
        ex8 = w8a8_exact(x, q, sc)
        name = f"{q.shape[0]}x{q.shape[1]}"
        e = worst.setdefault(name, [0, 0.0, 0.0, 0.0])
        e[0] += 1
        e[1] = max(e[1], ((new - ex8).abs().max() / ex8.abs().max()).item())
        e[2] = max(e[2], ((cur - exact).norm() / exact.norm()).item())
        e[3] = max(e[3], ((new - exact).norm() / exact.norm()).item())
    for name, (n, k8, ec, en) in worst.items():
        say(f"  weights {name:10s} ({n} calls): kernel vs its exact definition max {k8:.1e}; vs fp64 (same weights): "
            f"current path {ec:.2e}, int8 activations {en:.2e}")
    shapes = {}
    for x, w in caps:
        shapes.setdefault(tuple(m.w8_of(w)[0].shape), m.w8_of(w))
    del caps

    # 2. time per shape
    smp = Sampler() if rank == 0 else None

    def timed(fn, n=30):
        fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n, t, time.time()

    for (N, K), (q, sc) in shapes.items():
        for M in (4096, 2048):
            x = torch.randn(M, K, device=dev)
            tc, a, b = timed(lambda: F.linear(x.half(), deq(q, sc).half()).float())
            pc = smp.window(a, b) if smp else ""
            t16, _, _ = timed(lambda: F.linear(x.half(), deq(q, sc).half()))  # (dequant + matmul only)
            wd16 = deq(q, sc).half()
            tm, _, _ = timed(lambda: F.linear(x.half(), wd16))  # matmul only
            tn, a, b = timed(lambda: i8.linear(x, q, sc))
            pn = smp.window(a, b) if smp else ""
            fl = 2 * M * K * N
            say(f"  {M}x{K} -> {N}: current {tc * 1e3:6.2f} ms ({pc}; of it the fp16 matmul {tm * 1e3:5.2f} ms = "
                f"{fl / tm / 1e12:4.1f} TFLOPS), int8 {tn * 1e3:6.2f} ms ({fl / tn / 1e12:4.1f} TOPS; {pn})")
    if smp:
        smp.stop()

    # 3. logits
    m.use_i8 = False
    m.reset()
    m.prefill(txt, 0, chunk=2048)
    txt2 = text_ids(sys.argv[1], 2560)
    res = {}
    for flag in (False, True):
        m.use_i8 = flag
        m.reset()
        m.prefill(txt2[:2048], 0, chunk=2048)
        res[flag] = m.prefill(txt2[2048:], 2048, chunk=512, all_logits=True).float()
    la, lb = torch.log_softmax(res[False], -1), torch.log_softmax(res[True], -1)
    kl = (la.exp() * (la - lb)).sum(-1)
    say(f"logits of 512 real-text positions at depth 2048, int8 vs current: KL mean {kl.mean().item():.2e} max "
        f"{kl.max().item():.2e}, top-1 {(res[False].argmax(-1) == res[True].argmax(-1)).float().mean().item() * 100:.2f}%")
    del res, la, lb, kl
    long_txt = text_ids(sys.argv[1], 16384)
    res = {}
    for flag in (False, True):
        m.use_i8 = flag
        m.reset()
        res[flag] = m.prefill(long_txt, 0, chunk=4096).float()
    la, lb = torch.log_softmax(res[False], -1), torch.log_softmax(res[True], -1)
    say(f"last-token logits after 16384 real-text tokens, int8 vs current: KL {(la.exp() * (la - lb)).sum().item():.2e}, "
        f"same top-1 {bool(res[False].argmax() == res[True].argmax())}")
    del res, la, lb

    # 4. prefill throughput
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 150000, (8192,), generator=g).tolist()

    def run():
        m.reset()
        m.prefill(ids, 0, chunk=4096)
        torch.cuda.synchronize()

    for flag in (False, True):
        m.use_i8 = flag
        run()
    say(f"(prefill warm-up done, compile {COMPILE_PROMPT})")
    smp = Sampler() if rank == 0 else None
    res, spans = {False: [], True: []}, {False: [], True: []}
    for i in range(12):
        flag = [False, True, True, False][i % 4]
        m.use_i8 = flag
        dist.barrier()
        t = time.time()
        run()
        res[flag].append(time.time() - t)
        spans[flag].append((t, time.time()))
    if smp:
        smp.stop()
    for flag in (False, True):
        v = sorted(res[flag])
        med = v[len(v) // 2]
        pw = ""
        if smp:
            ws = [smp.window(a, b) for a, b in spans[flag]]
            pw = "; " + ws[len(ws) // 2]
        say(f"prefill 8192 tokens in chunks of 4096, int8 dense {flag}: median {med:.2f} s = {8192 / med:.0f} tok/s "
            f"over {len(v)} runs (min {v[0]:.2f}, max {v[-1]:.2f}){pw}")
    dist.barrier()


if __name__ == "__main__":
    main()
