"""CUDA kernels for the decode step (compiled with torch.utils.cpp_extension.load_inline).

moe_*:   read the quantized expert weights directly (NVFP4: two E2M1 codes per byte and one e4m3 scale per 16 values,
         times a per-expert factor; MXFP8: e4m3 values with a power-of-two scale per 32). The weights are stored
         chunk-major, [expert][chunk of 32 inputs][output row][bytes] (engine.Model._relayout), so a warp reads one
         chunk of 32 consecutive rows as one contiguous 512/1024-byte span, and the input vector sits in shared memory.
         The gate/up kernel applies the softcapped SwiGLU; the down kernel sums the experts with their routing weights.
attn:    split-K decode attention over the KV cache with the relative position bias, the sink logit, and either a
         sliding-window ring buffer or a full cache. One block per (kv head, key chunk) serves the kv head's G query
         heads; a second kernel merges the chunks.
deq_*:   dequantize selected experts to fp16 rows for the prompt (prefill) path.
"""
from __future__ import annotations

import os

import torch

from .fused_cuda import FUSED_CPP, FUSED_CUDA, FUSED_FUNCS
from .spec_cuda import SPEC_CPP, SPEC_CUDA, SPEC_FUNCS
from .draft_cuda import DRAFT_CPP, DRAFT_CUDA, DRAFT_FUNCS

CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> moe_decode(torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor W13, torch::Tensor S13, torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2,
    int64_t fmt, double gcap, double ucap);
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor rel, torch::Tensor sink,
    torch::Tensor pos, int64_t full, int64_t window, int64_t ns, torch::Tensor ksc, torch::Tensor vsc);
torch::Tensor deq_experts(torch::Tensor W, torch::Tensor S, torch::Tensor f, torch::Tensor ids, int64_t fmt);
int64_t ar_register(int64_t ptr, int64_t nbytes);
torch::Tensor gather_rows(int64_t table, torch::Tensor idx, int64_t H);
torch::Tensor ar_run(torch::Tensor x, int64_t base, int64_t cap, int64_t rank, torch::Tensor counter, int64_t gather);
"""

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <cstring>

#define WARP 32

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// 16-byte volatile accesses for the host-memory all-reduce buffers (one PCIe transaction per float4)
__device__ __forceinline__ void st_vol4(float* p, const float4 v) {
    asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ float4 ld_vol4(const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float4 add4(const float4 a, const float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float pow2(uint32_t s) { return __int_as_float((int)(s << 23)); }  // 2^(s-127)

__device__ __constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                         -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// e4m3 byte -> float, exact: the bits placed in an fp16 give value / 256
__device__ __forceinline__ float e4m3f(uint32_t b) {
    return __half2float(__ushort_as_half((unsigned short)(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)))) * 256.f;
}
// two e4m3 bytes (bits 0-7, 8-15) -> float2 of value / 256
__device__ __forceinline__ float2 e4m3x2(uint32_t w) {
    uint32_t h = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
// one byte = two E2M1 codes (low nibble first) -> float2 of value * 2^-14 (fp16 bit trick, subnormals included)
__device__ __forceinline__ float2 e2m1x2(uint32_t b) {
    uint32_t h = ((b & 7u) << 9) | ((b & 8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}

// 8 packed bytes (16 FP4 values) . 16 floats at x (16-byte aligned); result is * 2^-14. The same fp16 bit trick as
// e2m1x2, on whole words: nibble n of a word (value n) and nibble n + 4 go to the two halves of one half2 in a shift
// and a masked merge (~3 integer ops per 2 values instead of ~11 per byte). Exact values; the sums are associated
// differently than before (round 14).
__device__ __forceinline__ float2 e2m1w(uint32_t a, uint32_t b) {  // a: magnitudes at bits 9-11 (+16), b: signs
    const uint32_t h = (a & 0x0E000E00u) | (b & 0x80008000u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ float dot16_fp4(uint2 p, const float* __restrict__ x) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    float d = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w = h ? p.y : p.x;
        const float4 xa = xv[2 * h], xb = xv[2 * h + 1];  // values 0..3, 4..7 of this word
        const float2 v04 = e2m1w(w << 9, w << 12), v15 = e2m1w(w << 5, w << 8);
        const float2 v26 = e2m1w(w << 1, w << 4), v37 = e2m1w(w >> 3, w);
        d += v04.x * xa.x + v15.x * xa.y + v26.x * xa.z + v37.x * xa.w
           + v04.y * xb.x + v15.y * xb.y + v26.y * xb.z + v37.y * xb.w;
    }
    return d;
}
// 16 e4m3 bytes . 16 floats; result is / 256
__device__ __forceinline__ float dot16_fp8(uint4 p, const float* __restrict__ x) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    uint32_t w[4] = {p.x, p.y, p.z, p.w};
    float d = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 xx = xv[q];
        float2 lo = e4m3x2(w[q]), hi = e4m3x2(w[q] >> 16);
        d += lo.x * xx.x + lo.y * xx.y + hi.x * xx.z + hi.y * xx.w;
    }
    return d;
}

__device__ __forceinline__ float swiglu_cap(float g, float u, float gcap, float ucap) {
    return tanhf(g / gcap) * gcap * (1.f / (1.f + expf(-g))) * tanhf(u / ucap) * ucap;
}

// ---------------------------------------------------------------- MoE decode on chunk-major expert weights
// W[e][c][r][CB], S[e][c][r][SB]; c = chunk of 32 values along the reduction dimension, r = output row.
// NVFP4: CB = 16 bytes (32 E2M1 codes, low nibble first), SB = 2 e4m3 scales (one per 16 values), times f[e].
// MXFP8: CB = 32 e4m3 bytes, SB = 1 power-of-two exponent.
#define MOE_THREADS 256

// chunk i = (e*C + c)*rows + r dotted with 32 floats at x (16-byte aligned). The NVFP4 result is * 2^-22 (E2M1 bit
// trick * 2^-14, scales / 256), the MXFP8 result is / 256.
template <int FMT>
__device__ __forceinline__ float chunk_dot(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, size_t i,
                                           const float* x) {
    if (FMT == 0) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(W) + i);
        const float2 sc = e4m3x2(__ldg(reinterpret_cast<const unsigned short*>(S) + i));
        return dot16_fp4(make_uint2(w.x, w.y), x) * sc.x + dot16_fp4(make_uint2(w.z, w.w), x + 16) * sc.y;
    } else {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(W) + 2 * i);
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(W) + 2 * i + 1);
        return (dot16_fp8(w0, x) + dot16_fp8(w1, x + 16)) * pow2(__ldg(S + i));
    }
}

// gate/up: grid (R / 32, k). Warp w sums chunks [w*CPK, (w+1)*CPK) for rows blockIdx.x*32 + lane of expert slot
// blockIdx.y (a warp reads 32 consecutive rows of a chunk: one contiguous span). Rows are interleaved (2i = gate_i,
// 2i+1 = up_i), so after the cross-warp sum 16 threads write 16 SwiGLU outputs.
template <int FMT, int CPK>
__global__ void __launch_bounds__(MOE_THREADS) moe_gu_kernel(
        const float* __restrict__ x, const int64_t* __restrict__ ids, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ act, int R,
        float gcap, float ucap) {
    constexpr int H = CPK * 8 * 32, C = H / 32;
    __shared__ __align__(16) float xs[H];
    __shared__ float red[8][33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < H / 4; i += MOE_THREADS)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const int j = blockIdx.y, r = blockIdx.x * 32 + lane, c0 = warp * CPK;
    const int64_t e = ids[j];
    const size_t base = ((size_t)e * C + c0) * R + r;
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < CPK; ++c) acc += chunk_dot<FMT>(W, S, base + (size_t)c * R, xs + (c0 + c) * 32);
    red[warp][lane] = acc;
    __syncthreads();
    if (tid < 16) {
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            g += red[p][2 * tid];
            u += red[p][2 * tid + 1];
        }
        const float sc = FMT == 0 ? f[e] * 4194304.f : 256.f;
        act[(size_t)j * (R / 2) + blockIdx.x * 16 + tid] = swiglu_cap(g * sc, u * sc, gcap, ucap);
    }
}

// down: grid H / 16. Warp j = expert slot; lanes 0-15 and 16-31 take the first and second half of the chunks for
// the block's 16 output rows (a half-warp reads 16 consecutive rows of a chunk). Slots are summed in a fixed order.
template <int FMT, int CH>
__global__ void __launch_bounds__(MOE_THREADS) moe_down_kernel(
        const float* __restrict__ act, const int64_t* __restrict__ ids, const float* __restrict__ wts,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ out, int H, int k) {
    constexpr int Il = CH * 64, C = 2 * CH;
    __shared__ __align__(16) float as[8 * Il];
    __shared__ float red[8][16];
    const int tid = threadIdx.x, j = tid >> 5, lane = tid & 31, half = lane >> 4, rl = lane & 15;
    for (int i = tid; i < k * Il / 4; i += MOE_THREADS)
        reinterpret_cast<float4*>(as)[i] = reinterpret_cast<const float4*>(act)[i];
    __syncthreads();
    const int r = blockIdx.x * 16 + rl;
    float acc = 0.f;
    if (j < k) {
        const int64_t e = ids[j];
        const int c0 = half * CH;
        const size_t base = ((size_t)e * C + c0) * H + r;
        const float* a = as + j * Il + c0 * 32;
#pragma unroll
        for (int c = 0; c < CH; ++c) acc += chunk_dot<FMT>(W, S, base + (size_t)c * H, a + c * 32);
        acc *= (FMT == 0 ? f[e] * 4194304.f : 256.f) * wts[j];
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (half == 0) red[j][rl] = acc;
    __syncthreads();
    if (tid < 16) {
        float s = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) s += red[p][tid];
        out[blockIdx.x * 16 + tid] = s;
    }
}

std::vector<torch::Tensor> moe_decode(torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor W13, torch::Tensor S13, torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2,
    int64_t fmt, double gcap, double ucap) {
    // W13 [E, H/32, R, CB] and W2 [E, Il/32, H, CB], chunk-major (engine.Model._relayout)
    const int k = ids.size(0), R = W13.size(2), H = W2.size(2), Il = R / 2;
    TORCH_CHECK(H == 2304 && Il == 576 && k <= 8 && W13.size(1) * 32 == H && W2.size(1) * 32 == Il,
                "moe_decode: unsupported shape");
    auto xf = x.to(torch::kFloat32).contiguous();
    auto ids64 = ids.to(torch::kInt64).contiguous();
    auto opt = xf.options();
    auto act = torch::empty({k, Il}, opt);
    auto out = torch::empty({H}, opt);
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 g1(R / 32, k);
    if (fmt == 0) {
        moe_gu_kernel<0, 9><<<g1, MOE_THREADS, 0, stream>>>(xf.data_ptr<float>(), ids64.data_ptr<int64_t>(),
            W13.data_ptr<uint8_t>(), S13.data_ptr<uint8_t>(), f13.data_ptr<float>(), act.data_ptr<float>(), R,
            (float)gcap, (float)ucap);
        moe_down_kernel<0, 9><<<H / 16, MOE_THREADS, 0, stream>>>(act.data_ptr<float>(), ids64.data_ptr<int64_t>(),
            wts.data_ptr<float>(), W2.data_ptr<uint8_t>(), S2.data_ptr<uint8_t>(), f2.data_ptr<float>(),
            out.data_ptr<float>(), H, k);
    } else {
        moe_gu_kernel<1, 9><<<g1, MOE_THREADS, 0, stream>>>(xf.data_ptr<float>(), ids64.data_ptr<int64_t>(),
            W13.data_ptr<uint8_t>(), S13.data_ptr<uint8_t>(), nullptr, act.data_ptr<float>(), R,
            (float)gcap, (float)ucap);
        moe_down_kernel<1, 9><<<H / 16, MOE_THREADS, 0, stream>>>(act.data_ptr<float>(), ids64.data_ptr<int64_t>(),
            wts.data_ptr<float>(), W2.data_ptr<uint8_t>(), S2.data_ptr<uint8_t>(), nullptr,
            out.data_ptr<float>(), H, k);
    }
    return {out, act};
}

// ---------------------------------------------------------------- decode attention
#define HD 128
#define CHUNK 64
#define GMAX 4

// merge the NS block partials of head h with the sink logit
__global__ void attn_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                    const float* __restrict__ pacc, const float* __restrict__ sink, int NS,
                                    float* __restrict__ out) {
    const int h = blockIdx.x, dim = threadIdx.x;
    float M = sink[h];
    for (int s = 0; s < NS; ++s) M = fmaxf(M, pm[h * NS + s]);
    float L = __expf(sink[h] - M), A = 0.f;
    for (int s = 0; s < NS; ++s) {
        const float m = pm[h * NS + s];
        if (m == -INFINITY) continue;
        const float w = __expf(m - M);
        L += pl[h * NS + s] * w;
        A += pacc[((size_t)h * NS + s) * HD + dim] * w;
    }
    out[h * HD + dim] = A / L;
}

// ---------------------------------------------------------------- decode attention kernel (tensor cores)
// grid (nkv, NS), 256 threads: block (kv head h, split y) takes the 64-key chunks y, y + NS, ... below the current
// position (full caches) or of the ring (sliding windows, a key counts if pos - W < its position <= pos) and merges
// them online into one partial per query row and split block: pm / pl [row][NS], pacc [row][NS][HD], row = u * nh +
// head for token u < nt at position pos + u (up to 16 rows: nt * G query heads of kv head h; the T = 1 step has 3,
// the verify step up to 12). Per chunk, four phases between barriers:
//   1. K and V of the chunk go to shared memory (int8 caches: codes - 128 in fp16, exact; the scales stay out);
//   2. S = Q K^T on tensor cores (WMMA 16x16x16, fp16 inputs, fp32 sums) on warps 0-3, keys 16 w .. + 15;
//   3. the chunk softmax in fp32 with the relative bias and the causal / window mask, a half-warp per query row
//      (keys hl + 16 j), all rows at once; int8: s_k scales the scores, s_v the probabilities that enter P V;
//   4. O = P V on all eight warps (dimensions 16 w .. + 15), merged into the row's running output by the softmax
//      threads (dimensions 8 hl .. + 7).
// The K/V loads of the next two chunks of a block are in flight (registers) while a chunk is computed. On fp16
// caches it reads ~250 GB/s on a T4 (a plain read: 275); on int8 caches it is bound by the per-chunk work.
#define LCK 136  // K/V rows in shared memory (halves)
#define TQ 136   // Q rows (halves), over the score buffer before the first chunk
#define TS 80    // score rows (floats): the two rows of a warp fall in disjoint banks
#define TP 72    // probability rows (halves)
#define TO 132   // chunk-output rows (floats)
#define TU (16 * TS + 16 * TQ / 2)  // floats: [Q (fp16, before the first chunk) | scores], then the chunk output
template <bool KV8> struct TcRegs {
    uint4 k[KV8 ? 2 : 4], v[KV8 ? 2 : 4];
    __half2 sk[2], sv[2];
};

template <bool KV8>
__device__ __forceinline__ void tc_load(TcRegs<KV8>& R, const void* kc, const void* vc, const __half* ksc,
                                        const __half* vsc, int split, int n, int nkv, int kvh) {
    const int tid = threadIdx.x, start = split * CHUNK;
    if (KV8) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + 256 * j, row = i >> 3, c8 = i & 7;
            const bool in = start + row < n;
            const size_t sl = (size_t)(in ? start + row : 0) * nkv + kvh;
            const uint4* kp = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kc) + sl * HD) + c8;
            const uint4* vp = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(vc) + sl * HD) + c8;
            R.k[j] = in ? __ldg(kp) : make_uint4(0u, 0u, 0u, 0u);
            R.v[j] = in ? __ldg(vp) : make_uint4(0u, 0u, 0u, 0u);
            R.sk[j] = __half2half2(in ? __ldg(ksc + sl) : __float2half_rn(0.f));
            R.sv[j] = __half2half2(in ? __ldg(vsc + sl) : __float2half_rn(0.f));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + 256 * j, row = i >> 4, c16 = i & 15;
            const bool in = start + row < n;
            const size_t o = ((size_t)(in ? start + row : 0) * nkv + kvh) * HD + c16 * 8;
            R.k[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(kc) + o))
                        : make_uint4(0u, 0u, 0u, 0u);
            R.v[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(vc) + o))
                        : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool KV8>
__device__ __forceinline__ void attn_store(const TcRegs<KV8>& R, __half* ks, __half* vs, float* ssk, float* ssv) {
    const int tid = threadIdx.x;
    if (KV8) {
        const __half2 off = __float2half2_rn(1152.f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + 256 * j, row = i >> 3, c8 = i & 7;
            uint4 lo, hi;
            const uint4 kw = R.k[j], vw = R.v[j];
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // K then V
                const uint4 w = h ? vw : kw;
                unsigned u[8];
                u[0] = __byte_perm(w.x, 0x64646464u, 0x4140u); u[1] = __byte_perm(w.x, 0x64646464u, 0x4342u);
                u[2] = __byte_perm(w.y, 0x64646464u, 0x4140u); u[3] = __byte_perm(w.y, 0x64646464u, 0x4342u);
                u[4] = __byte_perm(w.z, 0x64646464u, 0x4140u); u[5] = __byte_perm(w.z, 0x64646464u, 0x4342u);
                u[6] = __byte_perm(w.w, 0x64646464u, 0x4140u); u[7] = __byte_perm(w.w, 0x64646464u, 0x4342u);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    __half2 x = __hsub2(*reinterpret_cast<__half2*>(&u[t]), off);
                    u[t] = *reinterpret_cast<unsigned*>(&x);
                }
                lo = make_uint4(u[0], u[1], u[2], u[3]);
                hi = make_uint4(u[4], u[5], u[6], u[7]);
                __half* dst = (h ? vs : ks) + row * LCK + c8 * 16;
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
            }
            if (c8 == 0) {
                ssk[row] = __low2float(R.sk[j]);
                ssv[row] = __low2float(R.sv[j]);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + 256 * j, row = i >> 4, c16 = i & 15;
            *reinterpret_cast<uint4*>(ks + row * LCK + c16 * 8) = R.k[j];
            *reinterpret_cast<uint4*>(vs + row * LCK + c16 * 8) = R.v[j];
        }
    }
}

template <bool KV8>
__global__ void __launch_bounds__(256) attn_decode_kernel(
        const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
        const __half* __restrict__ ksc, const __half* __restrict__ vsc, const float* __restrict__ rel,
        const int64_t* __restrict__ pos_p, int full, int W, int n, int nkv, int G, int E, int S, int nt, float scale,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    using namespace nvcuda;
    __shared__ __align__(32) __half ks[CHUNK * LCK];
    __shared__ __align__(32) __half vs[CHUNK * LCK];
    __shared__ __align__(32) float ub[TU];
    __shared__ __align__(32) __half ph[16 * TP];
    __shared__ long long kpos[CHUNK];
    __shared__ float ssk[CHUNK], ssv[CHUNK];
    __half* qh = reinterpret_cast<__half*>(ub);  // Q rows (TQ halves each), before the first chunk
    float* sf = ub + 16 * TQ / 2;                // scores [16][TS]
    float* of = ub;                               // chunk output [16][TO] (Q dead, scores consumed)
    const int kvh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = tid >> 4, hl = tid & 15;
    const int nh = nkv * G, NR = nt * G, NSg = gridDim.y;
    const long long p0 = pos_p[0], plast = p0 + nt - 1;
    for (int idx = tid; idx < 16 * HD; idx += 256) {
        const int rr = idx / HD, d = idx % HD;
        const float v = rr < NR ? q[((size_t)(rr / G) * nh + kvh * G + rr % G) * HD + d] : 0.f;
        qh[rr * TQ + d] = __float2half_rn(v);
    }
    for (int idx = tid; idx < 16 * TP; idx += 256) ph[idx] = __float2half_rn(0.f);
    const bool rowon = r < NR;
    long long qp;
    const float* rrel;
    {
        const int u = rowon ? r / G : 0, g = rowon ? r % G : 0;
        qp = p0 + u;
        rrel = rel + ((size_t)u * nh + kvh * G + g) * E;
    }
    const unsigned hmask = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    const int Sv = full ? (int)min((long long)S, plast / CHUNK + 1LL) : S;
    float RM = -INFINITY, RL = 0.f;
    float4 A0 = make_float4(0.f, 0.f, 0.f, 0.f), A1 = make_float4(0.f, 0.f, 0.f, 0.f);
    TcRegs<KV8> PA, PB;
    int c = blockIdx.y;
    if (c < Sv) tc_load<KV8>(PA, kc, vc, ksc, vsc, c, n, nkv, kvh);
    if (c + NSg < Sv) tc_load<KV8>(PB, kc, vc, ksc, vsc, c + NSg, n, nkv, kvh);
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    if (warp < 4) {
#pragma unroll
        for (int k = 0; k < 8; ++k) wmma::load_matrix_sync(qa[k], qh + 16 * k, TQ);
    }
    auto chunk = [&](TcRegs<KV8>& R, int split) {
        // the previous chunk's readers of ks / vs / kpos / ssk / ssv / ph all passed its last barrier
        const int start = split * CHUNK, cnt = min(CHUNK, n - start);
        attn_store<KV8>(R, ks, vs, ssk, ssv);
        if (tid < CHUNK) {
            const long long slot = start + tid;
            long long kp;
            if (full) {
                kp = slot;
            } else {
                long long m = (plast - slot) % n;
                if (m < 0) m += n;
                kp = plast - m;
            }
            kpos[tid] = tid < cnt ? kp : -1;
        }
        __syncthreads();  // also: the previous chunk's merge read `of`, which the scores below overwrite
        if (split + 2 * NSg < Sv) tc_load<KV8>(R, kc, vc, ksc, vsc, split + 2 * NSg, n, nkv, kvh);
        if (warp < 4) {  // S = Q K^T for keys 16 warp .. 16 warp + 15 (int8: times s_k later)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(kb, ks + 16 * warp * LCK + 16 * k, LCK);
                wmma::mma_sync(sacc, qa[k], kb, sacc);
            }
            wmma::store_matrix_sync(sf + 16 * warp, sacc, TS, wmma::mem_row_major);
        }
        __syncthreads();
        float f1 = 1.f, f2 = 0.f;
        if (rowon) {  // softmax of row r: a half-warp, keys hl + 16 j
            float x[4], m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = hl + 16 * j;
                const long long kp = kpos[key], dd = qp - kp;
                const bool valid = kp >= 0 && dd >= 0 && (full || dd < W);
                const float bias = (valid && dd < E) ? rrel[dd] : 0.f;
                const float sk = KV8 ? ssk[key] * scale : scale;
                x[j] = valid ? sf[r * TS + key] * sk + bias : -INFINITY;
                m = fmaxf(m, x[j]);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(hmask, m, o));
            float l = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = hl + 16 * j;
                const float e = m == -INFINITY ? 0.f : __expf(x[j] - m);
                l += e;
                ph[r * TP + key] = __float2half_rn(KV8 ? e * ssv[key] : e);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) l += __shfl_xor_sync(hmask, l, o);
            if (m != -INFINITY) {
                const float M2 = fmaxf(RM, m);
                f1 = RM == -INFINITY ? 0.f : __expf(RM - M2);
                f2 = __expf(m - M2);
                RL = RL * f1 + l * f2;
                RM = M2;
            }
        }
        __syncthreads();  // P ready; the scores are consumed
        {  // O = P V for dimensions 16 warp .. 16 warp + 15
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc;
            wmma::fill_fragment(oacc, 0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(pa, ph + 16 * k, TP);
                wmma::load_matrix_sync(vb, vs + 16 * k * LCK + 16 * warp, LCK);
                wmma::mma_sync(oacc, pa, vb, oacc);
            }
            wmma::store_matrix_sync(of + 16 * warp, oacc, TO, wmma::mem_row_major);
        }
        __syncthreads();
        if (rowon) {  // merge row r, dimensions 8 hl .. + 7
            const float4 o0 = *reinterpret_cast<const float4*>(of + r * TO + 8 * hl);
            const float4 o1 = *reinterpret_cast<const float4*>(of + r * TO + 8 * hl + 4);
            A0 = make_float4(A0.x * f1 + o0.x * f2, A0.y * f1 + o0.y * f2, A0.z * f1 + o0.z * f2,
                             A0.w * f1 + o0.w * f2);
            A1 = make_float4(A1.x * f1 + o1.x * f2, A1.y * f1 + o1.y * f2, A1.z * f1 + o1.z * f2,
                             A1.w * f1 + o1.w * f2);
        }
    };
    for (; c < Sv; c += 2 * NSg) {
        chunk(PA, c);
        if (c + NSg < Sv) chunk(PB, c + NSg);
    }
    if (rowon) {
        const size_t row = (size_t)(r / G) * nh + kvh * G + r % G;
        if (RM != -INFINITY) {
            float4* dst = reinterpret_cast<float4*>(pacc + (row * NSg + blockIdx.y) * HD + 8 * hl);
            dst[0] = A0;
            dst[1] = A1;
        }
        if (hl == 0) {
            pm[row * NSg + blockIdx.y] = RM;
            pl[row * NSg + blockIdx.y] = RL;
        }
    }
}

// launch on the current stream; kv8: int8 caches (uint8 codes, fp16 scales ksc / vsc [n, nkv])
static void attn_launch(cudaStream_t st, int kv8, const float* q, const void* kc, const void* vc,
                        const __half* ksc, const __half* vsc, const float* rel, const int64_t* pos, int full, int W,
                        int n, int nkv, int G, int E, int S, int NS, int nt, float* pm, float* pl, float* pacc) {
    const float scale = 1.f / sqrtf((float)HD);
    const dim3 grid(nkv, NS);
    if (kv8)
        attn_decode_kernel<true><<<grid, 256, 0, st>>>(q, kc, vc, ksc, vsc, rel, pos, full, W, n, nkv, G, E, S, nt,
                                                       scale, pm, pl, pacc);
    else
        attn_decode_kernel<false><<<grid, 256, 0, st>>>(q, kc, vc, ksc, vsc, rel, pos, full, W, n, nkv, G, E, S, nt,
                                                        scale, pm, pl, pacc);
}

// one token's attention for Model.decode: ns split blocks per head (0: 10); ksc / vsc: fp16 scales of an int8 cache
// (uint8 kc / vc), else empty
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor rel, torch::Tensor sink,
    torch::Tensor pos, int64_t full, int64_t window, int64_t ns, torch::Tensor ksc, torch::Tensor vsc) {
    const int nh = q.size(0), n = kc.size(0), nkv = kc.size(1), G = nh / nkv, E = rel.size(-1);
    TORCH_CHECK(q.size(1) == HD && G <= GMAX, "attn_decode: unsupported shape");
    const int S = (n + CHUNK - 1) / CHUNK, NS = (int)std::min<int64_t>(S, ns > 0 ? ns : 10);
    auto opt = q.options().dtype(torch::kFloat32);
    auto pm = torch::empty({nh, NS}, opt), pl = torch::empty({nh, NS}, opt);
    auto pacc = torch::empty({nh, NS, HD}, opt);
    auto out = torch::empty({nh, HD}, opt);
    auto qc = q.to(torch::kFloat32).contiguous();
    auto relc = rel.to(torch::kFloat32).contiguous().view({nh, E});
    auto sinkc = sink.to(torch::kFloat32).contiguous().view({nh});
    auto stream = at::cuda::getCurrentCUDAStream();
    const int kv8 = ksc.numel() > 0;
    attn_launch(stream, kv8, qc.data_ptr<float>(), kc.data_ptr(), vc.data_ptr(),
                kv8 ? (const __half*)ksc.data_ptr<at::Half>() : nullptr,
                kv8 ? (const __half*)vsc.data_ptr<at::Half>() : nullptr, relc.data_ptr<float>(),
                pos.data_ptr<int64_t>(), (int)full, (int)window, n, nkv, G, E, S, NS, 1, pm.data_ptr<float>(),
                pl.data_ptr<float>(), pacc.data_ptr<float>());
    attn_combine_kernel<<<nh, HD, 0, stream>>>(pm.data_ptr<float>(), pl.data_ptr<float>(), pacc.data_ptr<float>(),
        sinkc.data_ptr<float>(), NS, out.data_ptr<float>());
    return out.view({1, nh, HD});
}

// ---------------------------------------------------------------- dequantize selected experts (chunk-major) to fp16
// out[j][r][c*32 + i] for the experts ids[j]: one thread per (row r, chunk c), chunks fastest so writes (4x the bytes
// read) are coalesced.
template <int FMT>
__global__ void deq_t_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                             const float* __restrict__ f, const int64_t* __restrict__ ids, __half* __restrict__ out,
                             int rows, int C) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (idx >= (long long)rows * C) return;
    const int r = (int)(idx / C), c = (int)(idx % C);  // chunks fastest: a warp writes one contiguous 2 KB span
    const int64_t e = ids[j];
    const size_t i = ((size_t)e * C + c) * rows + r;
    __align__(16) __half2 v[16];
    if (FMT == 0) {
        const uint4 w = reinterpret_cast<const uint4*>(W)[i];
        const float2 sc = e4m3x2(reinterpret_cast<const unsigned short*>(S)[i]);
        const float fe = f[e] * 4194304.f;  // E2M1 bit trick gives * 2^-14, the scales come / 256
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float s = (q < 2 ? sc.x : sc.y) * fe;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 t = e2m1x2((ws[q] >> (8 * b)) & 0xFFu);
                v[q * 4 + b] = __floats2half2_rn(t.x * s, t.y * s);
            }
        }
    } else {
        const uint4 w0 = reinterpret_cast<const uint4*>(W)[2 * i], w1 = reinterpret_cast<const uint4*>(W)[2 * i + 1];
        const float s = pow2(S[i]) * 256.f;
        const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 lo = e4m3x2(ws[q]), hi = e4m3x2(ws[q] >> 16);
            v[q * 2] = __floats2half2_rn(lo.x * s, lo.y * s);
            v[q * 2 + 1] = __floats2half2_rn(hi.x * s, hi.y * s);
        }
    }
    uint4* o = reinterpret_cast<uint4*>(out + ((size_t)j * rows + r) * ((size_t)C * 32) + (size_t)c * 32);
#pragma unroll
    for (int q = 0; q < 4; ++q) o[q] = reinterpret_cast<const uint4*>(v)[q];
}

torch::Tensor deq_experts(torch::Tensor W, torch::Tensor S, torch::Tensor f, torch::Tensor ids, int64_t fmt) {
    // W [E, C, rows, CB] chunk-major -> fp16 [n, rows, C*32]
    const int n = ids.size(0), C = W.size(1), rows = W.size(2);
    auto ids64 = ids.to(torch::kInt64).contiguous();
    auto out = torch::empty({n, rows, (int64_t)C * 32}, W.options().dtype(torch::kFloat16));
    const long long per = (long long)rows * C;
    const dim3 grid((unsigned)((per + 255) / 256), n);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (fmt == 0) {
        deq_t_kernel<0><<<grid, 256, 0, stream>>>(W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), f.data_ptr<float>(),
            ids64.data_ptr<int64_t>(), (__half*)out.data_ptr<at::Half>(), rows, C);
    } else {
        deq_t_kernel<1><<<grid, 256, 0, stream>>>(W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), nullptr,
            ids64.data_ptr<int64_t>(), (__half*)out.data_ptr<at::Half>(), rows, C);
    }
    return out;
}

// ---------------------------------------------------------------- two-rank all-reduce / all-gather through pinned,
// mapped host memory shared by both processes. Layout: flags (u64, one cache line apart) for [rank][buffer], then
// data slots [buffer][rank][cap] floats. Each call takes the next sequence number from a device counter, writes its
// slice, publishes the sequence number, waits for the peer's, and reads the peer's slice. Buffers alternate by
// sequence parity, which is enough because a rank can only start call s+2 after the peer finished reading call s.
__global__ void ar_kernel(const float* __restrict__ x, float* __restrict__ out, int n, int rank,
                          unsigned long long* flags, float* data, long long cap, int64_t* counter, int gather) {
    __shared__ unsigned long long s_seq;
    if (threadIdx.x == 0) {
        unsigned long long sq = (unsigned long long)counter[0] + 1ull;
        counter[0] = (int64_t)sq;
        s_seq = sq;
    }
    __syncthreads();
    const unsigned long long sq = s_seq;
    const int b = (int)(sq & 1ull), other = 1 - rank;
    volatile float* mine = data + ((long long)(b * 2 + rank)) * cap;
    volatile float* theirs = data + ((long long)(b * 2 + other)) * cap;
    const bool v4 = (n & 3) == 0;  // slots are 16-byte aligned; x, out come from the caching allocator
    if (v4) {
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x)
            st_vol4(const_cast<float*>(mine) + 4 * i, reinterpret_cast<const float4*>(x)[i]);
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) mine[i] = x[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned long long* f = flags;
        f[(rank * 2 + b) * 16] = sq;
        __threadfence_system();
        while (f[(other * 2 + b) * 16] < sq) {
        }
        __threadfence_system();
    }
    __syncthreads();
    if (v4) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float* th = const_cast<const float*>(theirs);
        float4* o_mine = reinterpret_cast<float4*>(out + (gather ? rank * n : 0));
        float4* o_peer = reinterpret_cast<float4*>(out + (gather ? other * n : 0));
        const int n4 = n / 4, st = blockDim.x;
        int i = threadIdx.x;
        for (; i + 3 * st < n4; i += 4 * st) {  // four PCIe reads in flight per thread
            const float4 t0 = ld_vol4(th + 4 * i), t1 = ld_vol4(th + 4 * (i + st));
            const float4 t2 = ld_vol4(th + 4 * (i + 2 * st)), t3 = ld_vol4(th + 4 * (i + 3 * st));
            if (!gather) {
                o_mine[i] = add4(x4[i], t0); o_mine[i + st] = add4(x4[i + st], t1);
                o_mine[i + 2 * st] = add4(x4[i + 2 * st], t2); o_mine[i + 3 * st] = add4(x4[i + 3 * st], t3);
            } else {
                o_mine[i] = x4[i]; o_mine[i + st] = x4[i + st]; o_mine[i + 2 * st] = x4[i + 2 * st];
                o_mine[i + 3 * st] = x4[i + 3 * st];
                o_peer[i] = t0; o_peer[i + st] = t1; o_peer[i + 2 * st] = t2; o_peer[i + 3 * st] = t3;
            }
        }
        for (; i < n4; i += st) {
            const float4 t0 = ld_vol4(th + 4 * i);
            if (!gather) {
                o_mine[i] = add4(x4[i], t0);
            } else {
                o_mine[i] = x4[i];
                o_peer[i] = t0;
            }
        }
    } else if (!gather) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] + theirs[i];  // a+b == b+a on both ranks
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            out[rank * n + i] = x[i];
            out[other * n + i] = theirs[i];
        }
    }
}

// rows idx of an fp16 [*, H] table given by a device-accessible pointer (e.g. mapped host memory): out [n, H]
__global__ void gather_rows_kernel(const __half* __restrict__ table, const int64_t* __restrict__ idx,
                                   __half* __restrict__ out, int H) {
    const long long t = idx[blockIdx.x];
    const uint4* src = reinterpret_cast<const uint4*>(table + t * H);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)blockIdx.x * H);
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

torch::Tensor gather_rows(int64_t table, torch::Tensor idx, int64_t H) {
    TORCH_CHECK(H % 8 == 0, "gather_rows: H must be a multiple of 8");
    auto ids = idx.to(torch::kInt64).contiguous().view({-1});
    auto out = torch::empty({ids.numel(), H}, ids.options().dtype(torch::kFloat16));
    if (ids.numel() > 0)
        gather_rows_kernel<<<(unsigned)ids.numel(), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __half*>(table), ids.data_ptr<int64_t>(), (__half*)out.data_ptr<at::Half>(), (int)H);
    return out;
}

int64_t ar_register(int64_t ptr, int64_t nbytes) {
    void* p = reinterpret_cast<void*>(ptr);
    cudaError_t e = cudaHostRegister(p, (size_t)nbytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    TORCH_CHECK(e == cudaSuccess, "cudaHostRegister failed: ", cudaGetErrorString(e));
    void* d = nullptr;
    e = cudaHostGetDevicePointer(&d, p, 0);
    TORCH_CHECK(e == cudaSuccess, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(e));
    return reinterpret_cast<int64_t>(d);
}

torch::Tensor ar_run(torch::Tensor x, int64_t base, int64_t cap, int64_t rank, torch::Tensor counter, int64_t gather) {
    auto xf = x.to(torch::kFloat32).contiguous().view({-1});
    const int n = xf.numel();
    TORCH_CHECK(n <= cap, "ar_run: tensor larger than the shared slot");
    auto out = torch::empty({gather ? 2 * n : n}, xf.options());
    unsigned long long* flags = reinterpret_cast<unsigned long long*>(base);
    float* data = reinterpret_cast<float*>(base + 4096);
    ar_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(xf.data_ptr<float>(), out.data_ptr<float>(), n,
        (int)rank, flags, data, cap, counter.data_ptr<int64_t>(), (int)gather);
    return out;
}
"""


def host_mapped(ext, nbytes):
    """Page-aligned host memory pinned and mapped into the GPU address space: (mmap, uint8 tensor view, device
    pointer). Keep the mmap alive as long as the pointer is used."""
    import mmap
    mm = mmap.mmap(-1, nbytes)
    t = torch.frombuffer(mm, dtype=torch.uint8)
    return mm, t, ext.ar_register(t.data_ptr(), nbytes)


class HostAR:
    """Small all-reduce / all-gather for two ranks through shared pinned host memory (no NCCL, CUDA-graph safe)."""

    def __init__(self, ops, rank, world, path, cap=8192, gcap=131072):
        import ctypes
        import mmap
        import torch.distributed as dist
        assert world == 2
        self.ops, self.rank, self.cap, self.gcap = ops, rank, cap, gcap
        self.slot = max(cap, gcap)
        nbytes = 4096 + 4 * self.slot * 4
        if rank == 0:
            with open(path, "wb") as f:
                f.truncate(nbytes)
        dist.barrier()
        fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, nbytes)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.base = ops.ext.ar_register(self.ptr, nbytes)
        self.counter = torch.zeros(1, dtype=torch.int64, device=torch.device("cuda", torch.cuda.current_device()))
        dist.barrier()

    def all_reduce(self, t):
        return self.ops.ext.ar_run(t, self.base, self.slot, self.rank, self.counter, 0).view(t.shape)

    def all_gather(self, t):
        out = self.ops.ext.ar_run(t, self.base, self.slot, self.rank, self.counter, 1)
        return out.view(*t.shape[:-1], 2 * t.shape[-1])


class P2PInbox:
    """Peer-to-peer all-reduce for the verify step's pre/post kernels (spec_cuda pre3/post3): the out-projection GEMV
    and MoE-down kernels write their partial sums as tagged 4-byte words (spec_cuda LL4) straight into the other GPU's
    inbox (CUDA IPC, PCIe peer to peer), and pre/post poll their own inbox: no host-memory round trips, no fences. Two
    buffers of NTM x H words (p2p_alloc starts them as LL4 needs); `seq` counts the all-reduces (the same on both
    ranks, the graphs being identical)."""

    BYTES = 2 * 4 * 2304 * 8
    host = False

    def __init__(self, ops, rank, world):
        import torch.distributed as dist
        assert world == 2
        err, raw = "", b""
        try:  # every step below is collective: both ranks get the inbox, or neither
            if not torch.cuda.can_device_access_peer(rank, 1 - rank):
                raise RuntimeError("the GPUs cannot reach each other's memory (no P2P)")
            raw = bytes(ops.ext.p2p_alloc(self.BYTES).tolist())
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        got = [None, None]
        dist.all_gather_object(got, (err, raw[:64]))
        if got[0][0] or got[1][0]:
            raise RuntimeError(f"P2P inbox unavailable: {got[0][0] or got[1][0]}")
        self.inbox = int.from_bytes(raw[64:72], "little")
        self.peer = 0
        try:
            self.peer = ops.ext.p2p_open(torch.frombuffer(bytearray(got[1 - rank][1]), dtype=torch.uint8))
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        errs = [None, None]
        dist.all_gather_object(errs, err)
        if any(errs):
            raise RuntimeError(f"P2P inbox unavailable: {errs}")
        self.seq = torch.zeros(1, dtype=torch.int64, device=torch.device("cuda", torch.cuda.current_device()))
        dist.barrier()


class HostInbox:
    """P2PInbox's interface (inbox, peer, seq) over pinned host memory that both ranks map: the tagged-word all-reduce
    for GPUs without peer access. The producers' words cross PCIe into host memory while they run; pre3/post3 read
    their own inbox back (16-byte loads, all in flight). Bit-identical to the flag-based host all-reduce it replaced
    (round 15), and no slower at any draft length; round 16's 4-byte words (spec_cuda LL4) halve the bytes the
    consumer reads back over PCIe."""

    BYTES = P2PInbox.BYTES
    LL4_BUF = 4 * 2304 * 4  # one LL4 buffer: NTM x H words of 4 bytes
    host = True

    def __init__(self, ops, rank, world, path):
        import ctypes
        import mmap
        import torch.distributed as dist
        assert world == 2
        nbytes = 2 * self.BYTES
        if rank == 0:
            with open(path, "wb") as f:
                f.truncate(nbytes)
                # LL4: no word may match a tag before it is written: each rank's buffer 0 (even tags) starts with odd
                # words (bytes 0x01), buffer 1 with even ones (zeros)
                for r in range(2):
                    f.seek(r * self.BYTES)
                    f.write(b"\x01" * self.LL4_BUF)
        dist.barrier()
        fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, nbytes)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        base = ops.ext.ar_register(self.ptr, nbytes)
        self.inbox, self.peer = base + rank * self.BYTES, base + (1 - rank) * self.BYTES
        self.seq = torch.zeros(1, dtype=torch.int64, device=torch.device("cuda", torch.cuda.current_device()))
        dist.barrier()


def attach_p2p(m, ops, rank, world, tag="0"):
    """m.tp.p2p = the verify step's all-reduce inbox (collective on both ranks): a P2PInbox in the other GPU's memory when
    the GPUs reach each other (unless INKLING_P2P=0), else a HostInbox in pinned host memory (tag names its shared
    buffer). Returns a line for the log."""
    if world != 2:
        return "one GPU: no all-reduce"
    if getattr(m.tp, "p2p", None) is not None:
        return "all-reduce inbox already attached"
    why = "INKLING_P2P=0"
    if os.environ.get("INKLING_P2P", "1") == "1":
        try:
            m.tp.p2p = P2PInbox(ops, rank, world)
            return "peer-to-peer all-reduce inbox for the decode steps"
        except RuntimeError as e:
            why = str(e)
    m.tp.p2p = HostInbox(ops, rank, world, f"/dev/shm/inkling_ll_{tag}")
    return f"no peer-to-peer inbox ({why}); the decode steps all-reduce through a host-memory inbox"


class CudaOps:
    def __init__(self):
        from torch.utils.cpp_extension import load_inline
        build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build"))
        os.makedirs(build, exist_ok=True)
        self.build, self._pmoe, self._pattn, self._i8 = build, None, None, None
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        self.ext = load_inline(
            name="inkling_tp_ops", cpp_sources=CPP + FUSED_CPP + SPEC_CPP + DRAFT_CPP,
            cuda_sources=CUDA + FUSED_CUDA + SPEC_CUDA + DRAFT_CUDA,
            functions=["moe_decode", "attn_decode", "deq_experts", "ar_register", "ar_run", "gather_rows"] + FUSED_FUNCS
            + SPEC_FUNCS
            + DRAFT_FUNCS,
            build_directory=build,
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=False)

    @property
    def pmoe(self):
        """Prompt-chunk experts (pmoe_cuda.PMoE, its own extension, compiled on first use)."""
        if self._pmoe is None:
            from .pmoe_cuda import PMoE
            self._pmoe = PMoE(self.build)
        return self._pmoe

    @property
    def pattn(self):
        """Prompt attention with the relative bias inside (pattn_cuda.PAttn, its own extension, compiled on first use)."""
        if self._pattn is None:
            from .pattn_cuda import PAttn
            self._pattn = PAttn(self.build)
        return self._pattn

    @property
    def i8gemm(self):
        """int8 tensor-core matmuls for the prompt path's dense projections (i8gemm_cuda.I8Gemm, its own extension)."""
        if self._i8 is None:
            from .i8gemm_cuda import I8Gemm
            self._i8 = I8Gemm(self.build)
        return self._i8

    def moe_decode(self, lw, x, idx, wts, gcap, ucap):
        fmt = 0 if lw.efmt == "nvfp4" else 1
        f13 = lw.f13 if fmt == 0 else wts
        f2 = lw.f2 if fmt == 0 else wts
        out, _ = self.ext.moe_decode(x.contiguous(), idx.contiguous(), wts.contiguous().float(), lw.W13, lw.S13, f13,
                                     lw.W2, lw.S2, f2, fmt, gcap, ucap)
        return out

    def attn_decode(self, q, kc, vc, rel, sink, P, full, window, ns=0, ksc=None, vsc=None):
        """One token's decode attention (int8 caches: uint8 kc / vc with fp16 scales ksc / vsc); ns: split blocks."""
        e = torch.empty(0, device=kc.device, dtype=torch.float16)
        return self.ext.attn_decode(q[0], kc, vc, rel[0].float(), sink[0].float(), P, int(full), int(window), int(ns),
                                    e if ksc is None else ksc, e if vsc is None else vsc)

    def deq_experts(self, lw, ids, which):
        """Dense fp16 [n, rows, cols] weights of experts `ids` from the chunk-major layout."""
        fmt = 0 if lw.efmt == "nvfp4" else 1
        W, S = (lw.W13, lw.S13) if which == 13 else (lw.W2, lw.S2)
        f = (lw.f13 if which == 13 else lw.f2) if fmt == 0 else W.new_zeros(1, dtype=torch.float32)
        return self.ext.deq_experts(W, S, f, ids.contiguous(), fmt)
