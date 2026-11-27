"""Is int8 tensor-core math worth it for prompts on this T4? torchrun --nproc_per_node 2 -m inkling_tp.int8_probe DIR

1. raw tensor-core rate and power: a loop of mma.sync m16n8k8 fp16 (fp32 sums) against m8n8k16 int8 (int32 sums);
2. GEMMs of the prompt path's dense shapes: torch.matmul in fp16 against torch._int_mm (cuBLASLt int8);
3. accuracy on real activations (a 2048-token real-text chunk): the dense projections as the prompt path computes them
   (fp16 activations x the per-64 int8 weights dequantized) and with int8 activations (one scale per token, the same
   int8 weights, exact int32 sums per 64-column group), both against an fp64 computation with the fp16 originals;
4. attention scores of a full-attention layer with int8 queries (one scale per query) against fp16 queries, both on
   the int8 key cache, against fp32.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model, dequant_kv

PROBE_CPP = r"""
#include <torch/extension.h>
void mma_loop(torch::Tensor out, int64_t kind, int64_t iters, int64_t blocks);
"""

PROBE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

// 8 independent accumulator chains per warp, register operands only: the tensor pipe's rate
__global__ void mma_f16_loop(float* out, int iters) {
    uint32_t a0 = 0x3c003c00u ^ threadIdx.x, a1 = 0x3c003c00u, b = 0x3c003c00u;
    float c[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
                         "{%0, %1, %2, %3};"
                         : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a0), "r"(a1), "r"(b));
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void mma_s8_loop(float* out, int iters) {
    uint32_t a = 0x01010101u * (threadIdx.x & 7), b = 0x01020304u;
    int c[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) c[j][0] = c[j][1] = 0;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                         : "+r"(c[j][0]), "+r"(c[j][1]) : "r"(a), "r"(b));
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1];
    out[blockIdx.x * blockDim.x + threadIdx.x] = (float)s;
}

void mma_loop(torch::Tensor out, int64_t kind, int64_t iters, int64_t blocks) {
    auto st = at::cuda::getCurrentCUDAStream();
    if (kind == 0) mma_f16_loop<<<(int)blocks, 256, 0, st>>>(out.data_ptr<float>(), (int)iters);
    else mma_s8_loop<<<(int)blocks, 256, 0, st>>>(out.data_ptr<float>(), (int)iters);
}
"""


class Sampler:
    """nvidia-smi power / SM clock of both GPUs, every ~0.1 s, while active."""

    def __init__(self):
        self.samples, self.on = [], True
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        while self.on:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            try:
                self.samples.append((time.time(), [[float(v) for v in ln.split(",")] for ln in out.strip().splitlines()]))
            except ValueError:
                pass
            time.sleep(0.1)

    def window(self, a, b):
        sel = [s[1] for s in self.samples if a <= s[0] <= b]
        if not sel:
            return ""
        pw = sum(sum(g[0] for g in x) / len(x) for x in sel) / len(sel)
        ck = sum(sum(g[1] for g in x) / len(x) for x in sel) / len(sel)
        return f"{pw:.1f} W, {ck:.0f} MHz"

    def stop(self):
        self.on = False
        self.th.join()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    from torch.utils.cpp_extension import load_inline
    build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build")) + "_i8probe"
    os.makedirs(build, exist_ok=True)
    ext = load_inline(name="inkling_i8probe", cpp_sources=PROBE_CPP, cuda_sources=PROBE_CUDA, functions=["mma_loop"],
                      build_directory=build, extra_cuda_cflags=["-O3"], verbose=False)
    smp = Sampler() if rank == 0 else None

    def sustained(fn, seconds=4.0):
        """Run fn repeatedly for ~seconds after a 1 s warm-up; returns (calls per second, power window)."""
        t_end = time.time() + 1.0
        while time.time() < t_end:
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        n, t0 = 0, time.time()
        while time.time() - t0 < seconds:
            fn()
            n += 1
            if n % 8 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        t1 = time.time()
        dist.barrier()
        return n / (t1 - t0), (smp.window(t0, t1) if smp else "")

    # 1. tensor pipe
    out = torch.empty(160 * 256, device=dev)
    iters = 4096
    for kind, name, macs in ((0, "fp16 m16n8k8", 1024), (1, "int8 m8n8k16", 1024)):
        rate, pw = sustained(lambda: ext.mma_loop(out, kind, iters, 160))
        ops = 2 * macs * 8 * iters * 160 * 8 * rate
        say(f"tensor pipe, {name}: {ops / 1e12:6.1f} T(FL)OPS sustained ({pw})")

    # 2. GEMMs of the dense shapes (M tokens x K -> N)
    for M, K, N, what in ((4096, 2304, 4304, "Wq|Wk|Wv, sliding layers"), (4096, 1536, 2304, "Wo"),
                          (4096, 2304, 3280, "Wq, full layers")):
        a16 = torch.randn(M, K, device=dev).half()
        w16 = torch.randn(N, K, device=dev).half()
        r16, p16 = sustained(lambda: torch.nn.functional.linear(a16, w16), 3.0)
        line = (f"GEMM {M}x{K} -> {N} ({what}): fp16 {1e3 / r16:6.2f} ms ({2 * M * K * N * r16 / 1e12:5.1f} TFLOPS; "
                f"{p16})")
        try:
            a8 = torch.randint(-127, 128, (M, K), device=dev, dtype=torch.int8)
            w8 = torch.randint(-127, 128, (K, N), device=dev, dtype=torch.int8)
            r8, p8 = sustained(lambda: torch._int_mm(a8, w8), 3.0)
            w8t = w8.t().contiguous().t()  # column-major second operand
            r8t, p8t = sustained(lambda: torch._int_mm(a8, w8t), 3.0)
            line += (f" | int8 _int_mm {1e3 / r8:6.2f} ms ({2 * M * K * N * r8 / 1e12:5.1f} TOPS; {p8}), "
                     f"weights column-major {1e3 / r8t:6.2f} ms ({p8t})")
        except Exception as e:  # noqa: BLE001
            line += f" | int8 _int_mm unavailable: {e!r}"[:200]
        say(line)
        del a16, w16
    if smp:
        smp.stop()

    # 3. accuracy of int8 activations on real inputs of the dense projections
    m = Model(sys.argv[1], TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_i8probe")
    m.enable_w8(drop_fp16=False)  # int8 copies for the prompt path's values, fp16 originals for the reference
    m.set_kv8(True)
    from .kv_check import text_ids
    txt = text_ids(sys.argv[1], 2048)
    caps, orig_lin = [], m.lin

    def lin_cap(x, w):
        if len(caps) < 400 and m.w8_of(w) is not None:
            caps.append((x.detach().clone(), w))
        return orig_lin(x, w)

    m.lin = lin_cap
    m.reset()
    m.prefill(txt, 0, chunk=2048)
    m.lin = orig_lin
    torch.cuda.synchronize()

    def w8a8(x, q, sc):
        """int8 activations (per token) x per-64 int8 weights, exact int32 sums per group, fp64 scaling."""
        xf = x.float()
        sx = xf.abs().amax(-1, keepdim=True).clamp(min=1e-20) / 127
        xi = torch.round(xf / sx).clamp(-127, 127)
        wi = q.float() - 128
        T, K = x.shape
        ng = K // 64
        acc = torch.zeros(T, q.shape[0], dtype=torch.float64, device=x.device)
        for g in range(ng):  # (fp32 holds the int32 sums of 64 products of |values| <= 127 exactly)
            part = xi[:, 64 * g:64 * g + 64] @ wi[:, 64 * g:64 * g + 64].t()
            acc += part.double() * sc[:, g].double()[None]
        return (acc * sx.double()).float()

    def deq(q, sc):  # the prompt path's weights: per-64 int8 codes dequantized to fp16 (Model.dense16)
        n, K = q.shape
        return ((q.view(n, K // 64, 64).float() - 128.0) * sc.float().unsqueeze(-1)).view(n, K).half()

    errs = {}
    for i, (x, w) in enumerate(caps):
        q, sc = m.w8_of(w)
        name = "Wo" if w.shape[1] != m.cfg.H else ("Wqkv" if w.shape[0] > 3300 else ("Wq" if w.shape[0] > 3000 else "Wk/Wv"))
        exact = x.double() @ w.double().t()
        cur = torch.nn.functional.linear(x.half(), deq(q, sc)).double()
        new = w8a8(x, q, sc).double()
        e = errs.setdefault(name, [0, 0.0, 0.0])
        e[0] += 1
        e[1] = max(e[1], ((cur - exact).norm() / exact.norm()).item())
        e[2] = max(e[2], ((new - exact).norm() / exact.norm()).item())
        if i >= 60:
            break
    for name, (n, ec, en) in errs.items():
        say(f"dense {name:6s} ({n} calls): worst relative error vs fp64 with fp16 weights: prompt path (fp16 activations, "
            f"int8 weights) {ec:.2e}; int8 activations {en:.2e}")
    del caps

    # 4. int8 queries in a full-attention layer (scores against the int8 key cache)
    app = next(a for a in range(m.cfg.n_apps) if m.cfg.full[m.app_layer(a)])
    qs = []
    orig_pk = m._attn_prefill_pk

    def pk_cap(a, lw, q, k, v, r, sink, pos0):
        if a == app:
            qs.append(q.detach().clone())
        return orig_pk(a, lw, q, k, v, r, sink, pos0)

    m._attn_prefill_pk = pk_cap
    m.reset()
    m.prefill(txt, 0, chunk=2048)
    m._attn_prefill_pk = orig_pk
    q = qs[0].float()  # [T, nh, hd]
    K = dequant_kv(m.kc[app][:2048], m.ksc[app][:2048], torch.float32)  # [T, nkv, hd]
    G = q.shape[1] // K.shape[1]
    Kx = K.repeat_interleave(G, dim=1)
    rows = torch.arange(0, 2048, 37, device=dev)
    exact = torch.einsum("thd,khd->thk", q[rows], Kx) / 128 ** 0.5
    q16 = q[rows].half().float()
    sq = q[rows].abs().amax(-1, keepdim=True) / 127
    q8 = torch.round(q[rows] / sq).clamp(-127, 127) * sq
    s16 = torch.einsum("thd,khd->thk", q16, Kx) / 128 ** 0.5
    s8 = torch.einsum("thd,khd->thk", q8, Kx) / 128 ** 0.5
    causal = (torch.arange(2048, device=dev)[None, :] <= rows[:, None])[:, None, :]
    d16 = ((s16 - exact).abs() * causal).amax().item()
    d8 = ((s8 - exact).abs() * causal).amax().item()
    p = lambda s: torch.softmax(s.masked_fill(~causal, float("-inf")), -1)
    pe = p(exact)
    kl = lambda s: (pe * (pe.clamp(min=1e-30).log() - p(s).clamp(min=1e-30).log())).sum(-1).mean().item()
    say(f"full-attention scores (layer visit {app}, {rows.numel()} queries): max |error| vs fp32 with fp16 queries "
        f"{d16:.2e}, int8 queries {d8:.2e}; attention KL fp16 {kl(s16):.2e}, int8 {kl(s8):.2e}")
    dist.barrier()


if __name__ == "__main__":
    main()
