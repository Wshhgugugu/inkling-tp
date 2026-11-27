"""Prompt-sized all-reduce: NCCL (fp16) against a multi-block kernel through pinned, mapped host memory shared by the
two processes (each block writes its slice, raises its flag, waits for the peer block's flag, reads the peer's slice
and adds): torchrun --nproc_per_node 2 -m inkling_tp.arbench
"""
from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

PAR_CPP = r"""
#include <torch/extension.h>
void par_run(torch::Tensor x, torch::Tensor out, int64_t base, int64_t cap16, int64_t rank, int64_t seq, int64_t nblk,
             int64_t nthr);
"""

PAR_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void par_st(void* p, const uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ uint4 par_ld(const void* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 par_add(const uint4 a, const uint4 b) {
    uint4 r;
    const __half2* x = reinterpret_cast<const __half2*>(&a);
    const __half2* y = reinterpret_cast<const __half2*>(&b);
    __half2* o = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int q = 0; q < 4; ++q) o[q] = __hadd2(x[q], y[q]);  // fp16(a + b), the same on both ranks
    return r;
}

// host layout: flags [rank][parity][block] (u64, 128 bytes apart) in the first 1 MB, then slots [parity][rank][cap16]
__global__ void par_kernel(const uint4* __restrict__ x, uint4* __restrict__ out, long long n16, int rank,
                           unsigned long long* flags, uint4* data, long long cap16, unsigned long long seq) {
    const int b = (int)(seq & 1ull), other = 1 - rank;
    uint4* mine = data + (long long)(b * 2 + rank) * cap16;
    const uint4* theirs = data + (long long)(b * 2 + other) * cap16;
    const long long per = (n16 + gridDim.x - 1) / gridDim.x;
    const long long lo = (long long)blockIdx.x * per, hi = min(n16, lo + per);
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) par_st(mine + i, x[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned long long* f = flags;
        f[((long long)(rank * 2 + b) * gridDim.x + blockIdx.x) * 16] = seq;
        __threadfence_system();
        while (f[((long long)(other * 2 + b) * gridDim.x + blockIdx.x) * 16] < seq) {
        }
        __threadfence_system();
    }
    __syncthreads();
    const int st = blockDim.x;
    long long i = lo + threadIdx.x;
    for (; i + 3 * st < hi; i += 4 * st) {  // four PCIe reads in flight per thread
        const uint4 t0 = par_ld(theirs + i), t1 = par_ld(theirs + i + st);
        const uint4 t2 = par_ld(theirs + i + 2 * st), t3 = par_ld(theirs + i + 3 * st);
        out[i] = par_add(x[i], t0);
        out[i + st] = par_add(x[i + st], t1);
        out[i + 2 * st] = par_add(x[i + 2 * st], t2);
        out[i + 3 * st] = par_add(x[i + 3 * st], t3);
    }
    for (; i < hi; i += st) out[i] = par_add(x[i], par_ld(theirs + i));
}

void par_run(torch::Tensor x, torch::Tensor out, int64_t base, int64_t cap16, int64_t rank, int64_t seq, int64_t nblk,
             int64_t nthr) {
    const long long n16 = x.numel() * x.element_size() / 16;
    unsigned long long* flags = reinterpret_cast<unsigned long long*>(base);
    uint4* data = reinterpret_cast<uint4*>(base + (1 << 20));
    par_kernel<<<(unsigned)nblk, (unsigned)nthr, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), n16, (int)rank, flags,
        data, cap16, (unsigned long long)seq);
}
"""


def build():
    from torch.utils.cpp_extension import load_inline
    d = os.path.expanduser("~/.cache/inkling_tp_build_arbench")
    os.makedirs(d, exist_ok=True)
    return load_inline(name="inkling_arbench", cpp_sources=PAR_CPP, cuda_sources=PAR_CUDA, functions=["par_run"],
                       build_directory=d, extra_cuda_cflags=["-O3", "-lineinfo"], verbose=False)


def main():
    import ctypes
    import mmap

    from . import kernels
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    st = os.statvfs("/dev/shm")
    say(f"/dev/shm free: {st.f_bavail * st.f_frsize / 2**20:.0f} MB")
    H = 2304
    Tmax = 4096
    cap16 = Tmax * H * 2 // 16
    nbytes = (1 << 20) + 4 * cap16 * 16
    path = "/dev/shm/inkling_arbench"
    if rank == 0:
        with open(path, "wb") as f:
            f.truncate(nbytes)
    dist.barrier()
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, nbytes)
    os.close(fd)
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    ops = kernels.load()
    base = ops.ext.ar_register(ptr, nbytes)
    ext = build()
    dist.barrier()
    seq = [0]

    def par(x, out, nblk, nthr):
        seq[0] += 1
        ext.par_run(x, out, base, cap16, rank, seq[0], nblk, nthr)

    def timed(fn, n=20):
        fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n

    g = torch.Generator(device=dev).manual_seed(rank)
    for T in (512, 2048, 4096):
        x = torch.randn(T, H, device=dev, generator=g).half()
        mb = x.numel() * 2 / 2**20
        ref = x.clone()
        dist.all_reduce(ref)
        tn = timed(lambda: dist.all_reduce(x.clone()))
        tc = timed(lambda: x.clone())
        line = f"T {T:5d} ({mb:5.1f} MB fp16): NCCL {(tn - tc) * 1e3:6.3f} ms"
        for nblk, nthr in ((40, 512), (80, 256), (80, 512), (160, 256)):
            out = torch.empty_like(x)
            par(x, out, nblk, nthr)
            torch.cuda.synchronize()
            ok = torch.equal(out, ref)
            tp = timed(lambda: par(x, out, nblk, nthr))
            line += f" | host {nblk}x{nthr}: {tp * 1e3:6.3f} ms {'ok' if ok else 'MISMATCH'}"
        say(line)
    dist.barrier()


if __name__ == "__main__":
    main()
