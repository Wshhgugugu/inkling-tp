"""Can the weights of the next GEMV be fetched into L2 while a latency-bound kernel runs? One GPU:
python -m inkling_tp.l2_probe

Each iteration: evict L2 (read 32 MB), then a scenario, then the verify step's int8 GEMV (the q/k/v shape, 4300 x 2304
rows, persistent kernel; or the out-projection, 2304 x 1536). Time per iteration minus the eviction alone:
  gemv                      the GEMV on cold weights
  wait + gemv               a one-block kernel that spins ~20 us (pre/post-like), then the GEMV
  wait(prefetch X) + gemv   the one-block kernel issues L2 prefetches for the first X MB of the weights as it starts
  prefetch-all(X) + gemv    a 40-block kernel prefetches X MB, then the GEMV (how fast an L2-resident start runs)
with prefetch.global.L2 or with discarded ld.global.cg loads.
"""
from __future__ import annotations

import os
import time

import torch

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__device__ __forceinline__ void ld_cg(const void* p) {
    unsigned v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
}

// one block: optionally prefetch [base, base + bytes) (128-byte lines; mode 1: prefetch.global.L2, 2: ld.global.cg),
// then spin until `cycles` have passed since the start
__global__ void wait_kernel(const char* base, long long bytes, int mode, long long cycles) {
    const long long t0 = clock64();
    if (mode != 0) {
        for (long long o = (long long)threadIdx.x * 128; o < bytes; o += (long long)blockDim.x * 128) {
            if (mode == 1) pf_l2(base + o);
            else ld_cg(base + o);
        }
    }
    if (threadIdx.x == 0) {
        while (clock64() - t0 < cycles) {
        }
    }
    __syncthreads();
}

// all blocks: prefetch [base, base + bytes)
__global__ void prefetch_kernel(const char* base, long long bytes, int mode) {
    for (long long o = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 128; o < bytes;
         o += (long long)gridDim.x * blockDim.x * 128) {
        if (mode == 1) pf_l2(base + o);
        else ld_cg(base + o);
    }
}

__global__ void evict_kernel(const float4* buf, long long n, float* sink) {
    float s = 0.f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const float4 v = __ldcg(buf + i);
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 12345.f) sink[0] = s;
}

void wait(int64_t base, int64_t bytes, int64_t mode, int64_t cycles, int64_t threads) {
    wait_kernel<<<1, (unsigned)threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const char*>(base), bytes, (int)mode, cycles);
}
void prefetch(int64_t base, int64_t bytes, int64_t mode, int64_t blocks) {
    prefetch_kernel<<<(unsigned)blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const char*>(base), bytes, (int)mode);
}
void evict(torch::Tensor buf, torch::Tensor sink) {
    evict_kernel<<<160, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(buf.data_ptr<float>()), buf.numel() / 4, sink.data_ptr<float>());
}
"""

CPP = """
void wait(int64_t base, int64_t bytes, int64_t mode, int64_t cycles, int64_t threads);
void prefetch(int64_t base, int64_t bytes, int64_t mode, int64_t blocks);
void evict(torch::Tensor buf, torch::Tensor sink);
"""


def main():
    from torch.utils.cpp_extension import load_inline
    from . import kernels
    build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build")) + "_l2probe"
    os.makedirs(build, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    t0 = time.time()
    pe = load_inline(name="inkling_tp_l2probe", cpp_sources=CPP, cuda_sources=SRC,
                     functions=["wait", "prefetch", "evict"], build_directory=build, extra_cuda_cflags=["-O3"],
                     verbose=False)
    ext = kernels.load().ext
    print(f"extensions ready in {time.time() - t0:.0f} s", flush=True)
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(0)
    ev = torch.empty(32 << 18, device=dev)  # 32 MB
    sink = torch.zeros(1, device=dev)
    mhz = int(os.popen("nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits -i 0").read().strip() or 1590)
    shapes = {"q/k/v GEMV 4300 x 2304": (4300, 2304), "out-projection GEMV 2304 x 1536": (2304, 1536)}
    for title, (R, K) in shapes.items():
        W = torch.randint(0, 256, (R, K), dtype=torch.uint8, device=dev, generator=g)
        SC = (torch.rand(R, K // 64, device=dev, generator=g) * 0.002).half()
        x = torch.randn(4, K, device=dev, generator=g)
        y = torch.zeros(4, R, device=dev)
        P = [W.data_ptr(), 0, 0, x.data_ptr(), 0, 0, y.data_ptr(), 0, 0, 0, 0, 0, 0, SC.data_ptr(), 0, 0]
        I = [1, R, 0, 0, K, 1, 0, R, 0, 0, 1]
        gemv = lambda: ext.v_gemv(P, I, [0.0, 1.0])  # noqa: E731
        wbytes = W.numel()
        cyc = int(20e-6 * mhz * 1e6)

        def timed(fn, n=40, reps=5):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, capture_error_mode="thread_local"):
                for _ in range(n):
                    fn()
            gr.replay()
            torch.cuda.synchronize()
            best = []
            for _ in range(reps):
                t = time.perf_counter()
                gr.replay()
                torch.cuda.synchronize()
                best.append((time.perf_counter() - t) / n * 1e6)
            return sorted(best)[reps // 2]

        base = timed(lambda: pe.evict(ev, sink))
        print(f"\n== {title} ({wbytes / 1e6:.2f} MB int8): us per iteration beyond the L2 eviction ({base:.1f} us)",
              flush=True)
        rows = [("gemv", lambda: (pe.evict(ev, sink), gemv())),
                ("wait 20 us + gemv", lambda: (pe.evict(ev, sink), pe.wait(W.data_ptr(), 0, 0, cyc, 512), gemv()))]
        for mode, mname in ((1, "prefetch.L2"), (2, "ld.cg")):
            for mb in (1.0, 2.0, 3.0, 3.6):
                nb = min(int(mb * 1e6), wbytes)
                rows.append((f"wait 20 us ({mname} {nb / 1e6:.1f} MB by the waiting block) + gemv",
                             lambda nb=nb, mode=mode: (pe.evict(ev, sink), pe.wait(W.data_ptr(), nb, mode, cyc, 512),
                                                       gemv())))
            for mb in (2.0, 3.6):
                nb = min(int(mb * 1e6), wbytes)
                rows.append((f"{mname} {nb / 1e6:.1f} MB by 40 blocks, then gemv",
                             lambda nb=nb, mode=mode: (pe.evict(ev, sink), pe.prefetch(W.data_ptr(), nb, mode, 40),
                                                       gemv())))
        rows.append(("wait 20 us alone", lambda: (pe.evict(ev, sink), pe.wait(W.data_ptr(), 0, 0, cyc, 512))))
        for name, fn in rows:
            print(f"  {timed(fn) - base:7.1f}  {name}", flush=True)


if __name__ == "__main__":
    main()
