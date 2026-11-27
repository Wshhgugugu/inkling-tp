"""Candidate kernels against the current ones, both GPUs (own small extension, so the main one is not rebuilt):
torchrun --nproc_per_node 2 -m inkling_tp.opbench MODEL_DIR

1. All-reduce through GPU peer memory (CUDA IPC): each rank writes its slice into the peer's receive buffer, fences,
   raises a flag there and polls its own; microseconds per call by size (a CUDA graph of 200 calls) and a check.
2. MoE decode with int8 activations and dp4a (NVFP4 experts): the input is quantized per 32 values inside each warp,
   8 E2M1 codes become int8 (2x their value) through __byte_perm table lookups (as llama.cpp does), and dp4a does
   four multiply-adds per instruction. Time and GB/s against the current fp32 kernels on real expert weights of one
   layer (6 expert sets in rotation, so L2 does not hold them), and the difference of the outputs.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstring>

#define MT 256

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float2 e4m3x2(uint32_t w) {  // two e4m3 bytes -> value / 256
    uint32_t h = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
__device__ __forceinline__ float swiglu_cap(float g, float u, float gcap, float ucap) {
    return tanhf(g / gcap) * gcap * (1.f / (1.f + expf(-g))) * tanhf(u / ucap) * ucap;
}
// 8 E2M1 codes (low nibble first) -> int8 values 2x the code's value {0,1,2,3,4,6,8,12, negatives};
// .x = the even nibbles (codes 0, 2, 4, 6), .y = the odd ones (as llama.cpp get_int_from_table_16)
__device__ __forceinline__ int2 fp4x8(uint32_t q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t a = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
    const uint32_t b = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
    return make_int2((int)__byte_perm(a, b, 0x6420), (int)__byte_perm(a, b, 0x7531));
}
// quantize 32 floats (one per lane) to int8 with one scale, stored in the even/odd order fp4x8 produces:
// per chunk 8 ints {even0, odd0, even1, odd1, even2, odd2, even3, odd3}
__device__ __forceinline__ void quant32(float v, int8_t* chunk, float* scale) {
    const int lane = threadIdx.x & 31;
    const float m = wmax(fabsf(v));
    const int q = m > 0.f ? __float2int_rn(v * (127.f / m)) : 0;
    const int i = lane & 7;
    chunk[(lane >> 3) * 8 + (i & 1) * 4 + (i >> 1)] = (int8_t)q;
    if (lane == 0) *scale = m * (1.f / 127.f);
}
// one NVFP4 chunk (32 codes, 2 e4m3 scales) . one int8 chunk (8 ints): sum * scale_w(/256) * scale_x
__device__ __forceinline__ float chunk_q8(const uint4 w, uint32_t s, const int* a, float sx) {
    const int4 a0 = reinterpret_cast<const int4*>(a)[0], a1 = reinterpret_cast<const int4*>(a)[1];
    int s0 = 0, s1 = 0;
    int2 v = fp4x8(w.x); s0 = __dp4a(v.x, a0.x, s0); s0 = __dp4a(v.y, a0.y, s0);
    v = fp4x8(w.y);      s0 = __dp4a(v.x, a0.z, s0); s0 = __dp4a(v.y, a0.w, s0);
    v = fp4x8(w.z);      s1 = __dp4a(v.x, a1.x, s1); s1 = __dp4a(v.y, a1.y, s1);
    v = fp4x8(w.w);      s1 = __dp4a(v.x, a1.z, s1); s1 = __dp4a(v.y, a1.w, s1);
    const float2 sc = e4m3x2(s);
    return ((float)s0 * sc.x + (float)s1 * sc.y) * sx;
}

// gate/up: grid (R / 32, k); warp w handles chunks [w*CPK, (w+1)*CPK) of rows blockIdx.x*32 + lane and quantizes
// exactly those input chunks itself (no block barrier before the math)
template <int CPK>
__global__ void __launch_bounds__(MT) moe_gu_q8_kernel(const float* __restrict__ x, const int64_t* __restrict__ ids,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ act, int R, float gcap, float ucap) {
    constexpr int C = CPK * 8;
    __shared__ __align__(16) int xq[C * 8];
    __shared__ float xs[C];
    __shared__ float red[8][33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = blockIdx.y, r = blockIdx.x * 32 + lane, c0 = warp * CPK;
    const int64_t e = ids[j];
    const size_t base = ((size_t)e * C + c0) * R + r;
    uint4 w[CPK];
    uint32_t s[CPK];
#pragma unroll
    for (int c = 0; c < CPK; ++c) {
        w[c] = __ldg(reinterpret_cast<const uint4*>(W) + base + (size_t)c * R);
        s[c] = __ldg(reinterpret_cast<const unsigned short*>(S) + base + (size_t)c * R);
    }
#pragma unroll
    for (int c = 0; c < CPK; ++c)
        quant32(x[(c0 + c) * 32 + lane], reinterpret_cast<int8_t*>(xq + (c0 + c) * 8), xs + c0 + c);
    __syncwarp();
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < CPK; ++c) acc += chunk_q8(w[c], s[c], xq + (c0 + c) * 8, xs[c0 + c]);
    red[warp][lane] = acc;
    __syncthreads();
    if (tid < 16) {
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            g += red[p][2 * tid];
            u += red[p][2 * tid + 1];
        }
        const float sc = f[e] * 128.f;  // e4m3 / 256 and the 2x of the int8 codes
        act[(size_t)j * (R / 2) + blockIdx.x * 16 + tid] = swiglu_cap(g * sc, u * sc, gcap, ucap);
    }
}

// down: grid H / 16; warp j = expert slot (quantizes that expert's activations itself), half-warps split the chunks
template <int CH>
__global__ void __launch_bounds__(MT) moe_down_q8_kernel(const float* __restrict__ act,
        const int64_t* __restrict__ ids, const float* __restrict__ wts, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ out, int H, int k) {
    constexpr int Il = CH * 64, C = 2 * CH;
    __shared__ __align__(16) int aq[8 * C * 8];
    __shared__ float as[8 * C];
    __shared__ float red[8][16];
    const int tid = threadIdx.x, j = tid >> 5, lane = tid & 31, half = lane >> 4, rl = lane & 15;
    const int r = blockIdx.x * 16 + rl;
    const bool on = j < k;
    float acc = 0.f;
    if (on) {
        const int64_t e = ids[j];
        const int c0 = half * CH;
        const size_t base = ((size_t)e * C + c0) * H + r;
        uint4 w[CH];
        uint32_t s[CH];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            w[c] = __ldg(reinterpret_cast<const uint4*>(W) + base + (size_t)c * H);
            s[c] = __ldg(reinterpret_cast<const unsigned short*>(S) + base + (size_t)c * H);
        }
        for (int c = 0; c < C; ++c)
            quant32(act[(size_t)j * Il + c * 32 + lane], reinterpret_cast<int8_t*>(aq + (j * C + c) * 8),
                    as + j * C + c);
        __syncwarp();
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const int cc = j * C + c0 + c;
            acc += chunk_q8(w[c], s[c], aq + cc * 8, as[cc]);
        }
        acc *= f[e] * 128.f * wts[j];
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (half == 0) red[j][rl] = acc;
    __syncthreads();
    if (tid < 16) {
        float sum = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) sum += red[p][tid];
        out[blockIdx.x * 16 + tid] = sum;
    }
}

void moe_gu_q8(torch::Tensor x, torch::Tensor ids, torch::Tensor W, torch::Tensor S, torch::Tensor f,
               torch::Tensor act, double gcap, double ucap) {
    TORCH_CHECK(W.size(1) == 72 && W.size(3) == 16, "chunk-major NVFP4 gate/up expected");
    const int k = ids.size(0), R = W.size(2);
    moe_gu_q8_kernel<9><<<dim3(R / 32, k), MT, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
        ids.data_ptr<int64_t>(), W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), f.data_ptr<float>(),
        act.data_ptr<float>(), R, (float)gcap, (float)ucap);
}
void moe_down_q8(torch::Tensor act, torch::Tensor ids, torch::Tensor wts, torch::Tensor W, torch::Tensor S,
                 torch::Tensor f, torch::Tensor out) {
    TORCH_CHECK(W.size(1) == 18 && W.size(3) == 16, "chunk-major NVFP4 down expected");
    const int k = ids.size(0), H = W.size(2);
    moe_down_q8_kernel<9><<<H / 16, MT, 0, at::cuda::getCurrentCUDAStream()>>>(act.data_ptr<float>(),
        ids.data_ptr<int64_t>(), wts.data_ptr<float>(), W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(),
        f.data_ptr<float>(), out.data_ptr<float>(), H, k);
}


// ---- persistent, pipelined MoE for one token (fp32 math as the current kernels): units split evenly over all warps
__device__ __forceinline__ float2 e2m1x2(uint32_t b) {
    uint32_t h = ((b & 7u) << 9) | ((b & 8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
__device__ __forceinline__ float dot16_fp4(uint32_t wx, uint32_t wy, const float* __restrict__ x) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    float d = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w = h ? wy : wx;
        const float4 xa = xv[2 * h], xb = xv[2 * h + 1];
        const float2 v0 = e2m1x2(w & 0xFFu), v1 = e2m1x2((w >> 8) & 0xFFu);
        const float2 v2 = e2m1x2((w >> 16) & 0xFFu), v3 = e2m1x2(w >> 24);
        d += v0.x * xa.x + v0.y * xa.y + v1.x * xa.z + v1.y * xa.w + v2.x * xb.x + v2.y * xb.y + v3.x * xb.z + v3.y * xb.w;
    }
    return d;
}
struct Ck { uint4 w; uint32_t s; };
__device__ __forceinline__ Ck ck_load(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, size_t i) {
    Ck c;
    c.w = __ldg(reinterpret_cast<const uint4*>(W) + i);
    c.s = __ldg(reinterpret_cast<const unsigned short*>(S) + i);
    return c;
}
__device__ __forceinline__ float ck_math(const Ck& c, const float* x) {  // * 2^-22
    const float2 sc = e4m3x2(c.s);
    return dot16_fp4(c.w.x, c.w.y, x) * sc.x + dot16_fp4(c.w.z, c.w.w, x + 16) * sc.y;
}
// owner of unit i when n units are split evenly over NW warps (warp w starts at floor(w n / NW))
__device__ __forceinline__ int owner(long long i, long long n, int NW) { return (int)(((i + 1) * NW - 1) / n); }

#define PW 16          // warps per persistent block (512 threads)
#define GU_PMAX 8
#define DN_PMAX 16
// gate/up: units (slot j, row block rb of 32 rows, chunk c), c fastest; segment = (j, rb) = 72 units
__global__ void __launch_bounds__(512) moe_gu_p_kernel(const float* __restrict__ x, const int64_t* __restrict__ ids,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ act, float* __restrict__ part, int* __restrict__ cnt, int R, int k, float gcap, float ucap) {
    constexpr int C = 72;
    __shared__ __align__(16) float xs[2304];
    const int tid = threadIdx.x, lane = tid & 31, RBN = R / 32;
    const int NW = gridDim.x * PW, w = blockIdx.x * PW + (tid >> 5);
    const long long n = (long long)k * RBN * C;
    const int beg = (int)((long long)w * n / NW), end = (int)((long long)(w + 1) * n / NW);
    auto addr = [&](int i) {
        const int c = i % C, t = i / C, rb = t % RBN, j = t / RBN;
        return ((size_t)ids[j] * C + c) * R + rb * 32 + lane;
    };
    Ck b0, b1, b2, b3;
    if (beg + 0 < end) b0 = ck_load(W, S, addr(beg + 0));
    if (beg + 1 < end) b1 = ck_load(W, S, addr(beg + 1));
    if (beg + 2 < end) b2 = ck_load(W, S, addr(beg + 2));
    if (beg + 3 < end) b3 = ck_load(W, S, addr(beg + 3));
    for (int i = tid; i < 576; i += 512) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    float acc = 0.f;
    auto step = [&](const Ck& b, int i) {
        const int c = i % C;
        acc += ck_math(b, xs + c * 32);
        if (c == C - 1 || i == end - 1) {  // end of this warp's share of segment (j, rb)
            const int seg = i / C;
            const long long s0 = (long long)seg * C;
            const int first = owner(s0, n, NW), npc = owner(s0 + C - 1, n, NW) - first + 1;
            part[((size_t)seg * GU_PMAX + (w - first)) * 32 + lane] = acc;
            acc = 0.f;
            __threadfence();
            int last = 0;
            if (lane == 0) last = atomicAdd(cnt + seg, 1) == npc - 1;
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                __threadfence();
                float v = 0.f;
                for (int p = 0; p < npc; ++p) v += __ldcg(part + ((size_t)seg * GU_PMAX + p) * 32 + lane);
                const float u = __shfl_down_sync(0xffffffffu, v, 1);
                const int j = seg / RBN, rb = seg % RBN;
                const float sc = f[ids[j]] * 4194304.f;
                if ((lane & 1) == 0) act[(size_t)j * (R / 2) + rb * 16 + (lane >> 1)] = swiglu_cap(v * sc, u * sc, gcap, ucap);
                if (lane == 0) cnt[seg] = 0;
            }
        }
    };
    for (int i = beg; i < end; i += 4) {
        step(b0, i);
        if (i + 4 < end) b0 = ck_load(W, S, addr(i + 4));
        if (i + 1 < end) { step(b1, i + 1); if (i + 5 < end) b1 = ck_load(W, S, addr(i + 5)); }
        if (i + 2 < end) { step(b2, i + 2); if (i + 6 < end) b2 = ck_load(W, S, addr(i + 6)); }
        if (i + 3 < end) { step(b3, i + 3); if (i + 7 < end) b3 = ck_load(W, S, addr(i + 7)); }
    }
}
// down: units (row block rb of 32 rows, slot j, chunk c), c fastest; segment = rb = k * 18 units
__global__ void __launch_bounds__(512) moe_down_p_kernel(const float* __restrict__ act,
        const int64_t* __restrict__ ids, const float* __restrict__ wts, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ out, float* __restrict__ part,
        int* __restrict__ cnt, int H, int k) {
    constexpr int C = 18, Il = 576;
    __shared__ __align__(16) float as[8 * Il];
    __shared__ float fs[8];
    const int tid = threadIdx.x, lane = tid & 31;
    const int NW = gridDim.x * PW, w = blockIdx.x * PW + (tid >> 5);
    const int per = k * C;
    const long long n = (long long)(H / 32) * per;
    const int beg = (int)((long long)w * n / NW), end = (int)((long long)(w + 1) * n / NW);
    auto addr = [&](int i) {
        const int c = i % C, t = i / C, j = t % k, rb = t / k;
        return ((size_t)ids[j] * C + c) * H + rb * 32 + lane;
    };
    Ck b0, b1, b2, b3;
    if (beg + 0 < end) b0 = ck_load(W, S, addr(beg + 0));
    if (beg + 1 < end) b1 = ck_load(W, S, addr(beg + 1));
    if (beg + 2 < end) b2 = ck_load(W, S, addr(beg + 2));
    if (beg + 3 < end) b3 = ck_load(W, S, addr(beg + 3));
    for (int i = tid; i < k * Il / 4; i += 512) reinterpret_cast<float4*>(as)[i] = reinterpret_cast<const float4*>(act)[i];
    if (tid < k) fs[tid] = f[ids[tid]] * 4194304.f * wts[tid];
    __syncthreads();
    float acc = 0.f;
    auto step = [&](const Ck& b, int i) {
        const int c = i % C, t = i / C, j = t % k;
        acc += ck_math(b, as + j * Il + c * 32) * fs[j];
        const int rb = t / k;
        if ((c == C - 1 && j == k - 1) || i == end - 1) {
            const long long s0 = (long long)rb * per;
            const int first = owner(s0, n, NW), npc = owner(s0 + per - 1, n, NW) - first + 1;
            part[((size_t)rb * DN_PMAX + (w - first)) * 32 + lane] = acc;
            acc = 0.f;
            __threadfence();
            int last = 0;
            if (lane == 0) last = atomicAdd(cnt + rb, 1) == npc - 1;
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                __threadfence();
                float v = 0.f;
                for (int p = 0; p < npc; ++p) v += __ldcg(part + ((size_t)rb * DN_PMAX + p) * 32 + lane);
                out[rb * 32 + lane] = v;
                if (lane == 0) cnt[rb] = 0;
            }
        }
    };
    for (int i = beg; i < end; i += 4) {
        step(b0, i);
        if (i + 4 < end) b0 = ck_load(W, S, addr(i + 4));
        if (i + 1 < end) { step(b1, i + 1); if (i + 5 < end) b1 = ck_load(W, S, addr(i + 5)); }
        if (i + 2 < end) { step(b2, i + 2); if (i + 6 < end) b2 = ck_load(W, S, addr(i + 6)); }
        if (i + 3 < end) { step(b3, i + 3); if (i + 7 < end) b3 = ck_load(W, S, addr(i + 7)); }
    }
}
void moe_gu_p(torch::Tensor x, torch::Tensor ids, torch::Tensor W, torch::Tensor S, torch::Tensor f, torch::Tensor act,
              torch::Tensor part, torch::Tensor cnt, int64_t nblk, double gcap, double ucap) {
    TORCH_CHECK(W.size(1) == 72 && W.size(3) == 16, "chunk-major NVFP4 gate/up expected");
    moe_gu_p_kernel<<<(int)nblk, 512, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
        ids.data_ptr<int64_t>(), W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), f.data_ptr<float>(),
        act.data_ptr<float>(), part.data_ptr<float>(), cnt.data_ptr<int>(), (int)W.size(2), (int)ids.size(0),
        (float)gcap, (float)ucap);
}
void moe_down_p(torch::Tensor act, torch::Tensor ids, torch::Tensor wts, torch::Tensor W, torch::Tensor S,
                torch::Tensor f, torch::Tensor out, torch::Tensor part, torch::Tensor cnt, int64_t nblk) {
    TORCH_CHECK(W.size(1) == 18 && W.size(3) == 16, "chunk-major NVFP4 down expected");
    moe_down_p_kernel<<<(int)nblk, 512, 0, at::cuda::getCurrentCUDAStream()>>>(act.data_ptr<float>(),
        ids.data_ptr<int64_t>(), wts.data_ptr<float>(), W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(),
        f.data_ptr<float>(), out.data_ptr<float>(), part.data_ptr<float>(), cnt.data_ptr<int>(), (int)W.size(2),
        (int)ids.size(0));
}

// ---- peer-memory all-reduce
int64_t dev_alloc(int64_t nbytes) {
    void* p = nullptr;
    TORCH_CHECK(cudaMalloc(&p, (size_t)nbytes) == cudaSuccess, "cudaMalloc failed");
    TORCH_CHECK(cudaMemset(p, 0, (size_t)nbytes) == cudaSuccess, "cudaMemset failed");
    return reinterpret_cast<int64_t>(p);
}
torch::Tensor ipc_handle(int64_t ptr) {
    cudaIpcMemHandle_t h;
    cudaError_t e = cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr));
    TORCH_CHECK(e == cudaSuccess, "cudaIpcGetMemHandle: ", cudaGetErrorString(e));
    auto t = torch::empty({(int64_t)sizeof(h)}, torch::TensorOptions().dtype(torch::kUInt8));
    std::memcpy(t.data_ptr(), &h, sizeof(h));
    return t;
}
int64_t ipc_open(torch::Tensor t) {
    cudaIpcMemHandle_t h;
    std::memcpy(&h, t.data_ptr(), sizeof(h));
    void* p = nullptr;
    cudaError_t e = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(e == cudaSuccess, "cudaIpcOpenMemHandle: ", cudaGetErrorString(e));
    return reinterpret_cast<int64_t>(p);
}
// buffer of each rank: u64 flags [parity * 16], data at byte 4096: [parity][cap] floats
__global__ void ar_p2p_kernel(const float* __restrict__ x, float* __restrict__ out, int n,
                              unsigned long long* peer, unsigned long long* mine, long long cap, int64_t* counter) {
    __shared__ unsigned long long s_seq;
    if (threadIdx.x == 0) {
        const unsigned long long sq = (unsigned long long)counter[0] + 1ull;
        counter[0] = (int64_t)sq;
        s_seq = sq;
    }
    __syncthreads();
    const unsigned long long sq = s_seq;
    const int b = (int)(sq & 1ull), n4 = n / 4;
    float4* dst = reinterpret_cast<float4*>(reinterpret_cast<char*>(peer) + 4096) + b * (cap / 4);
    const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const char*>(mine) + 4096) + b * (cap / 4);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = reinterpret_cast<const float4*>(x)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned long long* pf = peer;
        volatile unsigned long long* mf = mine;
        pf[b * 16] = sq;
        while (mf[b * 16] < sq) {
        }
        __threadfence();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 t = __ldcg(src + i), a = reinterpret_cast<const float4*>(x)[i];
        reinterpret_cast<float4*>(out)[i] = make_float4(a.x + t.x, a.y + t.y, a.z + t.z, a.w + t.w);
    }
}
void ar_p2p(torch::Tensor x, torch::Tensor out, int64_t peer, int64_t mine, int64_t cap, torch::Tensor counter) {
    ar_p2p_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), out.data_ptr<float>(),
        (int)x.numel(), reinterpret_cast<unsigned long long*>(peer), reinterpret_cast<unsigned long long*>(mine),
        cap, counter.data_ptr<int64_t>());
}
"""

CPP = r"""
void moe_gu_q8(torch::Tensor x, torch::Tensor ids, torch::Tensor W, torch::Tensor S, torch::Tensor f,
               torch::Tensor act, double gcap, double ucap);
void moe_down_q8(torch::Tensor act, torch::Tensor ids, torch::Tensor wts, torch::Tensor W, torch::Tensor S,
                 torch::Tensor f, torch::Tensor out);
int64_t dev_alloc(int64_t nbytes);
torch::Tensor ipc_handle(int64_t ptr);
int64_t ipc_open(torch::Tensor t);
void ar_p2p(torch::Tensor x, torch::Tensor out, int64_t peer, int64_t mine, int64_t cap, torch::Tensor counter);
void moe_gu_p(torch::Tensor x, torch::Tensor ids, torch::Tensor W, torch::Tensor S, torch::Tensor f, torch::Tensor act,
              torch::Tensor part, torch::Tensor cnt, int64_t nblk, double gcap, double ucap);
void moe_down_p(torch::Tensor act, torch::Tensor ids, torch::Tensor wts, torch::Tensor W, torch::Tensor S,
                torch::Tensor f, torch::Tensor out, torch::Tensor part, torch::Tensor cnt, int64_t nblk);
"""


def build():
    from torch.utils.cpp_extension import load_inline
    d = os.path.join(os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build")) + "_opbench")
    os.makedirs(d, exist_ok=True)
    return load_inline(name="inkling_opbench", cpp_sources=CPP, cuda_sources=SRC,
                       functions=["moe_gu_q8", "moe_down_q8", "dev_alloc", "ipc_handle", "ipc_open", "ar_p2p",
                                  "moe_gu_p", "moe_down_p"],
                       extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], build_directory=d, verbose=False)


def timed(fn, n=10, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def graph_of(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fn()
    torch.cuda.synchronize()
    return g


def p2p_bench(ext, rank, dev, say):
    cap = 16384
    base = ext.dev_alloc(4096 + 2 * cap * 4)
    hs = [None, None]
    dist.all_gather_object(hs, bytes(ext.ipc_handle(base).numpy().tobytes()))
    try:
        peer, err = ext.ipc_open(torch.frombuffer(bytearray(hs[1 - rank]), dtype=torch.uint8)), ""
    except Exception as ex:  # noqa: BLE001
        peer, err = 0, repr(ex)
    oks = [None, None]
    dist.all_gather_object(oks, err)  # both ranks must have the peer's buffer, or neither runs (no lone spinner)
    if any(oks):
        say(f"peer-memory all-reduce unavailable: {oks}")
        return
    counter = torch.zeros(1, dtype=torch.int64, device=dev)
    x = torch.full((2304,), float(rank + 1), device=dev)
    out = torch.empty_like(x)
    ext.ar_p2p(x, out, peer, base, cap, counter)
    torch.cuda.synchronize()
    say(f"peer-memory all-reduce check: {out[:2].tolist()}, {out[-1].item()} (want 3.0)")
    for n in (4, 1152, 2304, 4608, 9216):
        xv = torch.randn(n, device=dev)
        ov = torch.empty_like(xv)
        gr = graph_of(lambda: [ext.ar_p2p(xv, ov, peer, base, cap, counter) for _ in range(200)])
        ms = timed(gr.replay, n=5, warm=1)
        say(f"peer-memory all-reduce of {n:5d} floats: {ms / 200 * 1e3:6.1f} us per call")
        del gr


def moe_bench(ext, rank, dev, say, model_dir):
    from . import kernels
    from .cuda_ops import HostAR
    from .engine import TP, Model
    m = Model(model_dir, TP(rank, 2), f"cuda:{rank}", max_ctx=4096)
    m.tp.ar = HostAR(kernels.load(), rank, 2, "/dev/shm/inkling_ar_opbench")
    cfg = m.cfg
    L = next(L for L in range(cfg.n_layers) if m.layers[L].efmt == "nvfp4")
    lw = m.layers[L]
    R, H, k = lw.W13.shape[2], cfg.H, cfg.topk
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(H, device=dev, generator=g)
    x = (x / x.pow(2).mean().sqrt()).half().float()  # rms-normed and fp16-rounded, like the decode step's x16
    perm = torch.randperm(cfg.E, generator=torch.Generator().manual_seed(1))
    sets = [perm[8 * i:8 * i + k].to(dev) for i in range(6)]  # 6 x 8 experts: 72 MB of gate/up weights, > L2
    wts = torch.rand(k, device=dev, generator=g)
    wts = wts / wts.sum()
    act_ref = torch.empty(k, R // 2, device=dev)
    out_ref = torch.empty(H, device=dev)
    act_new, out_new = torch.empty_like(act_ref), torch.empty_like(out_ref)
    ext_main = m.kern.ext
    D = [cfg.gate_cap, cfg.up_cap]

    def P(ids):
        return [x.data_ptr(), lw.W13.data_ptr(), lw.S13.data_ptr(), lw.f13.data_ptr(), lw.W2.data_ptr(),
                lw.S2.data_ptr(), lw.f2.data_ptr(), act_ref.data_ptr(), ids.data_ptr(), wts.data_ptr(),
                out_ref.data_ptr()]
    Ps = [P(ids) for ids in sets]
    old = lambda i: ext_main.f_moe(Ps[i], [0, R, H, k], D)  # noqa: E731
    gu = lambda i: ext.moe_gu_q8(x, sets[i], lw.W13, lw.S13, lw.f13, act_new, cfg.gate_cap, cfg.up_cap)  # noqa: E731
    dn = lambda i: ext.moe_down_q8(act_ref, sets[i], wts, lw.W2, lw.S2, lw.f2, out_new)  # noqa: E731
    old(0)
    gu(0)
    dn(0)
    torch.cuda.synchronize()

    def err(a, b):
        return ((a - b).abs().max() / b.abs().max()).item()
    say(f"\nMoE layer {L} (NVFP4), int8-activation dp4a kernels vs the current fp32 ones: gate/up output max rel err "
        f"{err(act_new, act_ref):.2e}, down output {err(out_new, out_ref):.2e} (same gate/up input)")
    eb = lambda W, S: W[0].numel() * W.element_size() + S[0].numel() * S.element_size()  # noqa: E731
    b_gu, b_dn = k * eb(lw.W13, lw.S13), k * eb(lw.W2, lw.S2)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    part_gu = torch.zeros(k * (R // 32) * 8 * 32, device=dev)
    part_dn = torch.zeros((H // 32) * 16 * 32, device=dev)
    cnt_gu = torch.zeros(k * (R // 32), dtype=torch.int32, device=dev)
    cnt_dn = torch.zeros(H // 32, dtype=torch.int32, device=dev)
    act_p, out_p = torch.empty_like(act_ref), torch.empty_like(out_ref)
    gup = lambda i: ext.moe_gu_p(x, sets[i], lw.W13, lw.S13, lw.f13, act_p, part_gu, cnt_gu, nsm,  # noqa: E731
                                 cfg.gate_cap, cfg.up_cap)
    dnp = lambda i: ext.moe_down_p(act_ref, sets[i], wts, lw.W2, lw.S2, lw.f2, out_p, part_dn, cnt_dn, nsm)  # noqa: E731
    old(0)
    gup(0)
    dnp(0)
    torch.cuda.synchronize()
    say(f"persistent fp32 kernels vs the current ones: gate/up max rel err {err(act_p, act_ref):.2e}, down "
        f"{err(out_p, out_ref):.2e} (summation order only)")
    for name, fn, nb in (("current gate/up + down (fp32 math)", old, b_gu + b_dn), ("dp4a gate/up", gu, b_gu),
                         ("dp4a down", dn, b_dn), ("dp4a gate/up + down", lambda i: (gu(i), dn(i)), b_gu + b_dn),
                         ("persistent gate/up (fp32)", gup, b_gu), ("persistent down (fp32)", dnp, b_dn),
                         ("persistent gate/up + down", lambda i: (gup(i), dnp(i)), b_gu + b_dn)):
        gr = graph_of(lambda fn=fn: [fn(i % 6) for i in range(48)])
        ms = timed(gr.replay, n=10, warm=2) / 48
        say(f"  {name:36s} {ms * 1e3:7.1f} us  {nb / ms / 1e6:5.0f} GB/s")
        del gr
    from torch.profiler import ProfilerActivity, profile
    gr = graph_of(lambda: [old(i % 6) for i in range(48)])
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        gr.replay()
        torch.cuda.synchronize()
    for e in prof.key_averages():
        if e.device_type.name == "CUDA" and "moe" in e.key:
            name = e.key.split("(")[0].replace("void ", "")
            us = e.device_time_total / max(e.count, 1)
            nb = b_gu if "gu" in name else b_dn
            say(f"  current {name[:30]:30s} {us:7.1f} us  {nb / us / 1e3:5.0f} GB/s")


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    dev = torch.device(f"cuda:{rank}")
    t0 = time.time()
    ext = build()
    say(f"candidate kernels built in {time.time() - t0:.0f} s")
    if os.environ.get("INKLING_OPBENCH_P2P", "1") == "1":
        p2p_bench(ext, rank, dev, say)
    dist.barrier()
    moe_bench(ext, rank, dev, say, sys.argv[1])
    dist.barrier()


if __name__ == "__main__":
    main()
