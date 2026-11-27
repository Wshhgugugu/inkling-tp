"""How fast can the two T4s exchange a decode step's partial sums inside a running kernel (no launches)?
One process drives both GPUs: python -m inkling_tp.ar_probe

Each GPU runs one 1024-thread block that, ITERS times: writes N floats and then an iteration number where the other
GPU reads them, waits for the other's iteration number, and adds the other's N floats to its own (an all-reduce, as
the decode step's pre/post kernels do). Time per iteration = one exchange. Data alternates between two buffers.

place  'host': mapped pinned host memory, written and polled over PCIe (the decode step's HostAR today);
       'peer': the receiver's own device memory, written over PCIe peer to peer and polled locally.
fence  0: none (handshake only; data unordered); 1: every thread __threadfence_system() after its data, the flag,
       then another fence (HostAR today); 2: barrier, then one thread fences and writes the flag;
       3: barrier, then one thread writes the flag with st.release.sys.
"""
from __future__ import annotations

import os
import time

import torch

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ void stv4(float* p, const float4 v) {
    asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ float4 ldv4(const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__global__ void __launch_bounds__(1024) xchg_kernel(unsigned long long* flag_out, const unsigned long long* flag_in,
        float* data_out, const float* data_in, const float* src, float* dst, int n, long long cap, int iters,
        int fence) {
    for (int it = 1; it <= iters; ++it) {
        const long long b = it & 1;
        float* dout = data_out + b * cap;
        const float* din = data_in + b * cap;
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) stv4(dout + 4 * i, reinterpret_cast<const float4*>(src)[i]);
        if (fence == 1) __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            if (fence == 2) __threadfence_system();
            if (fence == 3) st_release(flag_out, (unsigned long long)it);
            else *reinterpret_cast<volatile unsigned long long*>(flag_out) = (unsigned long long)it;
            if (fence == 1) __threadfence_system();
            while (*reinterpret_cast<const volatile unsigned long long*>(flag_in) < (unsigned long long)it) {
            }
            if (fence != 0) __threadfence_system();
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            const float4 a = ldv4(din + 4 * i), s = reinterpret_cast<const float4*>(src)[i];
            reinterpret_cast<float4*>(dst)[i] = make_float4(a.x + s.x, a.y + s.y, a.z + s.z, a.w + s.w);
        }
        __syncthreads();
    }
}

void enable_peer(int64_t dev, int64_t peer) {
    int cur;
    cudaGetDevice(&cur);
    cudaSetDevice((int)dev);
    cudaError_t e = cudaDeviceEnablePeerAccess((int)peer, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    else TORCH_CHECK(e == cudaSuccess, "cudaDeviceEnablePeerAccess: ", cudaGetErrorString(e));
    cudaSetDevice(cur);
}

int64_t host_alloc(int64_t nbytes) {  // mapped pinned host memory; returns the host pointer
    void* p = nullptr;
    TORCH_CHECK(cudaHostAlloc(&p, (size_t)nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess,
                "cudaHostAlloc");
    memset(p, 0, (size_t)nbytes);
    return reinterpret_cast<int64_t>(p);
}

int64_t dev_ptr(int64_t host) {
    void* d = nullptr;
    TORCH_CHECK(cudaHostGetDevicePointer(&d, reinterpret_cast<void*>(host), 0) == cudaSuccess,
                "cudaHostGetDevicePointer");
    return reinterpret_cast<int64_t>(d);
}

void xchg(int64_t flag_out, int64_t flag_in, int64_t data_out, int64_t data_in, torch::Tensor src, torch::Tensor dst,
          int64_t n, int64_t cap, int64_t iters, int64_t fence) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    xchg_kernel<<<1, 1024, 0, st>>>(reinterpret_cast<unsigned long long*>(flag_out),
                                     reinterpret_cast<const unsigned long long*>(flag_in),
                                     reinterpret_cast<float*>(data_out), reinterpret_cast<const float*>(data_in),
                                     src.data_ptr<float>(), dst.data_ptr<float>(), (int)n, cap, (int)iters, (int)fence);
}
"""

CPP = """
void enable_peer(int64_t dev, int64_t peer);
int64_t host_alloc(int64_t nbytes);
int64_t dev_ptr(int64_t host);
void xchg(int64_t flag_out, int64_t flag_in, int64_t data_out, int64_t data_in, torch::Tensor src, torch::Tensor dst,
          int64_t n, int64_t cap, int64_t iters, int64_t fence);
"""


def main():
    from torch.utils.cpp_extension import load_inline
    build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build")) + "_arprobe"
    os.makedirs(build, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    t0 = time.time()
    ext = load_inline(name="inkling_tp_arprobe", cpp_sources=CPP, cuda_sources=SRC,
                      functions=["enable_peer", "host_alloc", "dev_ptr", "xchg"], build_directory=build,
                      extra_cuda_cflags=["-O3"], verbose=False)
    print(f"probe extension ready in {time.time() - t0:.0f} s", flush=True)
    dev = [torch.device("cuda", 0), torch.device("cuda", 1)]
    p2p = torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)
    print(f"P2P: {p2p}", flush=True)
    if p2p:
        ext.enable_peer(0, 1)
        ext.enable_peer(1, 0)
    import ctypes
    cap = 4 * 2304 + 64  # floats per data buffer (4 tokens x 2304), two buffers per direction
    # host: [flag of rank r at 128 r bytes][data of rank r: two buffers]
    hbytes = 4096 + 2 * 2 * cap * 4
    hhost = ext.host_alloc(hbytes)
    hbase = ext.dev_ptr(hhost)
    hflag = [hbase + 128 * r for r in range(2)]
    hdata = [hbase + 4096 + r * 2 * cap * 4 for r in range(2)]
    # peer: each GPU's inbox (flag + two data buffers) in its own memory, written by the other GPU
    inbox = [torch.zeros(32 + 2 * cap, dtype=torch.float32, device=d) for d in dev]
    iflag = [t.data_ptr() for t in inbox]
    idata = [t.data_ptr() + 128 for t in inbox]
    src = [torch.randn(cap, device=d) for d in dev]
    dst = [torch.zeros(cap, device=d) for d in dev]
    streams = [torch.cuda.Stream(device=d) for d in dev]

    def run(place, n, fence, iters):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        for t in inbox:
            t.zero_()
        ctypes.memset(hhost, 0, 4096)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        t = time.perf_counter()
        for r in range(2):
            with torch.cuda.device(dev[r]), torch.cuda.stream(streams[r]):
                if place == "host":
                    ext.xchg(hflag[r], hflag[1 - r], hdata[r], hdata[1 - r], src[r], dst[r], n, cap, iters, fence)
                else:
                    ext.xchg(iflag[1 - r], iflag[r], idata[1 - r], idata[r], src[r], dst[r], n, cap, iters, fence)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        return (time.perf_counter() - t) / iters * 1e6

    print("exchange inside one running kernel per GPU (2000 iterations, both GPUs; us per exchange):", flush=True)
    rows = [("host", 0, 1), ("host", 0, 0), ("host", 0, 2), ("host", 0, 3), ("host", 2304, 1), ("host", 2304, 2),
            ("host", 2304, 3), ("host", 9216, 1), ("host", 9216, 2)]
    if p2p:
        rows += [("peer", 0, 1), ("peer", 0, 0), ("peer", 0, 2), ("peer", 0, 3), ("peer", 2304, 1), ("peer", 2304, 2),
                 ("peer", 2304, 3), ("peer", 9216, 1), ("peer", 9216, 2), ("peer", 9216, 3)]
    for place, n, fence in rows:
        run(place, n, fence, 200)
        us = sorted(run(place, n, fence, 2000) for _ in range(3))[1]
        print(f"  {place:4s} {n:5d} floats  fence {fence}: {us:6.2f} us", flush=True)
    # correctness of the peer push with the cheapest fence that orders data before the flag
    if p2p:
        for fence in (2, 3):
            for r in range(2):
                src[r].copy_(torch.randn(cap, device=dev[r]))
            run("peer", 9216, fence, 1001)
            ok = all(torch.equal(dst[r][:9216].cpu(), (src[r][:9216].cpu() + src[1 - r][:9216].cpu()))
                     for r in range(2))
            print(f"peer push, fence {fence}: last exchange {'correct' if ok else 'WRONG'}", flush=True)


if __name__ == "__main__":
    main()
