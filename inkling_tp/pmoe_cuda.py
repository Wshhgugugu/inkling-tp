"""Prompt-path MoE on tensor cores, straight from the quantized expert weights (an extension of its own, so the
large decode extension is not rebuilt when this one changes).

For a prompt chunk of T tokens with k experts each (P = T * k pairs):
  route:   one block sorts the pairs by expert on the GPU. Each expert's pairs fill whole tiles of 64 rows (padding
           rows have token -1) and tiles are numbered in expert order, so tile i covers rows [64 i, 64 i + 64). No host
           sync: the matmuls launch an upper bound of tiles and the extra blocks return at once.
  gate/up: grouped matmul over the tiles. Block (N-tile, tile) multiplies 64 gathered token rows of x by 128 rows of
           the tile's expert's w13: NVFP4 / MXFP8 chunks are dequantized into shared memory as fp16 (the same values,
           computed the same way, as deq_experts gives) and mma.sync m16n8k8 runs on them with fp32 accumulators.
           A thread's accumulator holds two adjacent output columns, which are a (gate, up) pair because w13's rows
           are interleaved, so the softcapped SwiGLU is applied in registers (on the fp16-rounded matmul outputs, as
           the fp16 matmul of the reference path gives them) and written as fp16.
  down:    the same over the activations and w2 (fp16 output per pair; padding rows are not written).
  combine: out[t] = sum over the token's k pairs of weight * output, in fp32, written as fp16 (for the fp16 prompt
           all-reduce) or fp32.
Each output row depends only on its own input row and the expert's weights, so the order of the pairs inside an
expert (from shared-memory atomics) does not change any result. NVFP4 layers use pmoe_mm2_kernel (each warp covers
all 64 rows and builds its weight fragments in registers; same results, ~10% faster); MXFP8 layers pmoe_mm_kernel.

The same extension has two more prompt-path kernels: attn_mask (the relative-bias / causal / window mask of the near
keys for the fused attention, in one pass) and attn_res (the block attention residual, reading the states once).
"""
from __future__ import annotations

PMOE_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> pmoe(torch::Tensor x, torch::Tensor idx, torch::Tensor w, torch::Tensor W13,
    torch::Tensor S13, torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2, int64_t fmt,
    double gcap, double ucap, int64_t out16);
torch::Tensor attn_mask(torch::Tensor rel, int64_t a, int64_t tq, int64_t W, int64_t full, int64_t p_first,
    int64_t lo, int64_t Ln, int64_t Lp);
torch::Tensor attn_res(std::vector<torch::Tensor> states, torch::Tensor Q);
"""

PMOE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define PM_BM 64        // rows (token, expert pairs) per tile
#define PM_BN 128       // output columns per block
#define PM_LD 40        // shared row stride in halves: 32 + 8, so the 8 rows of an ldmatrix hit distinct banks
#define PM_THREADS 256  // 8 warps: 2 (rows) x 4 (columns), 32 x 32 outputs each

__device__ __forceinline__ float pm_pow2(uint32_t s) { return __int_as_float((int)(s << 23)); }  // 2^(s-127)
// two e4m3 bytes (bits 0-7, 8-15) -> float2 of value / 256
__device__ __forceinline__ float2 pm_e4m3x2(uint32_t w) {
    uint32_t h = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
// one e4m3 byte -> value / 256 (as one half of pm_e4m3x2)
__device__ __forceinline__ float pm_e4m3(uint32_t b) {
    return __half2float(__ushort_as_half((unsigned short)(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
}
// one byte = two E2M1 codes (low nibble first) -> float2 of value * 2^-14
__device__ __forceinline__ float2 pm_e2m1x2(uint32_t b) {
    uint32_t h = ((b & 7u) << 9) | ((b & 8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
__device__ __forceinline__ float pm_swiglu(float g, float u, float gcap, float ucap) {
    return tanhf(g / gcap) * gcap * (1.f / (1.f + expf(-g))) * tanhf(u / ucap) * ucap;
}
__device__ __forceinline__ void pm_ldsm4(uint32_t* r, const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void pm_mma(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ void pm_mma_nv(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

// ---------------------------------------------------------------- route: pairs sorted by expert, tile-padded
// pos[i]: row of pair i (= token i / k, slot i % k); rows[r]: token of row r (-1 for padding); tile_e[t]: expert of
// tile t; meta = {tiles, rows}. One block (blockDim >= E).
__global__ void pmoe_route_kernel(const int64_t* __restrict__ idx, int P, int k, int E, int* __restrict__ pos,
                                  int* __restrict__ rows, int* __restrict__ tile_e, int* __restrict__ meta) {
    extern __shared__ int pm_sh[];
    int* cnt = pm_sh;      // [E] pairs per expert, then the expert's first row
    int* inc = pm_sh + E;  // [E] inclusive scan of the tiles per expert
    __shared__ int total;
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += blockDim.x) pos[i] = atomicAdd(&cnt[(int)idx[i]], 1);
    __syncthreads();
    int n = 0;
    if (tid < E) {
        n = (cnt[tid] + PM_BM - 1) / PM_BM;
        inc[tid] = n;
    }
    __syncthreads();
    for (int d = 1; d < E; d <<= 1) {
        int v = 0;
        if (tid < E && tid >= d) v = inc[tid - d];
        __syncthreads();
        if (tid < E) inc[tid] += v;
        __syncthreads();
    }
    if (tid < E) {
        const int t0 = inc[tid] - n;
        for (int t = t0; t < t0 + n; ++t) tile_e[t] = tid;
        cnt[tid] = t0 * PM_BM;
    }
    if (tid == 0) {
        total = inc[E - 1] * PM_BM;
        meta[0] = inc[E - 1];
        meta[1] = total;
    }
    __syncthreads();
    for (int r = tid; r < total; r += blockDim.x) rows[r] = -1;
    __syncthreads();
    for (int i = tid; i < P; i += blockDim.x) {
        const int p = cnt[(int)idx[i]] + pos[i];
        pos[i] = p;
        rows[p] = i / k;
    }
}

// ---------------------------------------------------------------- grouped matmul on dequantized expert chunks
// W chunk-major [E][C][R][CB] (NVFP4: CB = 16 bytes + 2 e4m3 scales per chunk row, times f[e]; MXFP8: 32 bytes + one
// power-of-two exponent), C = K / 32.
// MODE 0 (gate/up): A = x [T][K], rows gathered through rows[]; out = act [rows][R / 2] (softcapped SwiGLU).
// MODE 1 (down):    A = act [rows][K]; out = y [rows][R].
// VAR: PM_PIPE2 = chunk loads two stages ahead, PM_FAST = NVFP4 dequantized in packed fp16; benchmark ablations:
// 1 = no ldmatrix / mma, 2 = no dequantization arithmetic (raw bits), 4 = mma as non-volatile asm
#define PM_PIPE2 8
#define PM_FAST 16
#ifndef PM_VAR
#define PM_VAR 0
#endif
template <int FMT, int MODE, int VAR = PM_VAR>
__global__ void __launch_bounds__(PM_THREADS, 2) pmoe_mm_kernel(
    const __half* __restrict__ A, const int* __restrict__ rows, const int* __restrict__ tile_e,
    const int* __restrict__ meta, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const float* __restrict__ f, __half* __restrict__ out, int K, int R, float gcap, float ucap) {
    const int tile = blockIdx.y;
    if (tile >= __ldg(meta)) return;
    __shared__ __align__(16) __half smem[2 * PM_BM * PM_LD + 2 * PM_BN * PM_LD];
    __half* As = smem;                      // [2][64][PM_LD]
    __half* Bs = smem + 2 * PM_BM * PM_LD;  // [2][128][PM_LD]
    const int e = __ldg(tile_e + tile), r0 = tile * PM_BM, n0 = blockIdx.x * PM_BN, C = K >> 5;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;

    // loaders: A = 64 rows x 32 halves per chunk (16 bytes per thread), B = 128 rows x 32 values (16 per thread)
    const int arow = tid >> 2, aseg = tid & 3, brow = tid >> 1, bh = tid & 1;
    bool aok = true;
    const __half* ap;
    if (MODE == 0) {
        const int t = __ldg(rows + r0 + arow);
        aok = t >= 0;
        ap = A + (size_t)(aok ? t : 0) * K + aseg * 8;
    } else {
        ap = A + (size_t)(r0 + arow) * K + aseg * 8;
    }
    const size_t ib = (size_t)e * C * R + n0 + brow;  // chunk c: + c * R
    const float fraw = FMT == 0 ? __ldg(f + e) : 0.f;
    const float fe = fraw * 4194304.f;  // E2M1 trick gives * 2^-14, the scales come / 256
    uint4 ra[2], rb[2];  // two register sets: chunk loads in flight (two chunks ahead with PM_PIPE2)
    uint32_t rs[2];
    auto gload = [&](int c, int k) {
        ra[k] = aok ? __ldg(reinterpret_cast<const uint4*>(ap + c * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const size_t i = ib + (size_t)c * R;
        if (FMT == 0) {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(W + i * 16 + bh * 8));
            rb[k] = make_uint4(w.x, w.y, 0u, 0u);
            rs[k] = __ldg(S + i * 2 + bh);
        } else {
            rb[k] = __ldg(reinterpret_cast<const uint4*>(W + i * 32 + bh * 16));
            rs[k] = __ldg(S + i);
        }
    };
    auto sstore = [&](int buf, int k) {
        *reinterpret_cast<uint4*>(As + (buf * PM_BM + arow) * PM_LD + aseg * 8) = ra[k];
        __align__(16) __half2 v[8];
        if (VAR & 2) {
            const uint32_t ws[4] = {rb[k].x, rb[k].y, rb[k].z ^ rs[k], rb[k].w ^ rs[k]};
#pragma unroll
            for (int q = 0; q < 8; ++q) v[q] = *reinterpret_cast<const __half2*>(&ws[q & 3]);
        } else if (FMT == 0 && (VAR & PM_FAST)) {
            // packed fp16: the code's value (exact) times fp16(scale * f), i.e. one rounding more than the fp32 path
            const __half2 s2 = __float2half2_rn(pm_e4m3(rs[k]) * 256.f * fraw);
            const __half2 k14 = __float2half2_rn(16384.f);
            const uint32_t ws[2] = {rb[k].x, rb[k].y};
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t vv = ((ws[q] >> (8 * b)) & 0xFFu) * 4097u;  // byte | byte << 12: nibbles at 0, 16
                    const uint32_t h = ((vv << 9) & 0x0E000E00u) | ((vv << 12) & 0x80008000u);
                    v[q * 4 + b] = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h), k14), s2);
                }
        } else if (FMT == 0) {
            const float s = pm_e4m3(rs[k]) * fe;
            const uint32_t ws[2] = {rb[k].x, rb[k].y};
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float2 t = pm_e2m1x2((ws[q] >> (8 * b)) & 0xFFu);
                    v[q * 4 + b] = __floats2half2_rn(t.x * s, t.y * s);
                }
        } else {
            const float s = pm_pow2(rs[k]) * 256.f;
            const uint32_t ws[4] = {rb[k].x, rb[k].y, rb[k].z, rb[k].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 lo = pm_e4m3x2(ws[q]), hi = pm_e4m3x2(ws[q] >> 16);
                v[2 * q] = __floats2half2_rn(lo.x * s, lo.y * s);
                v[2 * q + 1] = __floats2half2_rn(hi.x * s, hi.y * s);
            }
        }
        uint4* bp = reinterpret_cast<uint4*>(Bs + (buf * PM_BN + brow) * PM_LD + bh * 16);
        bp[0] = reinterpret_cast<const uint4*>(v)[0];
        bp[1] = reinterpret_cast<const uint4*>(v)[1];
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    // ldmatrix row addresses: A x4 = rows 0-7 / 8-15 at k 0-7, then at k 8-15 (the m16n8k8 A fragments of two
    // k-steps); B x4 = n-tile j at k 0-7, k 8-15, then n-tile j+1
    const int a_off = (wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8) * PM_LD + (lane >> 4) * 8;
    const int b_off = (wn * 32 + (lane >> 4) * 8 + (lane & 7)) * PM_LD + ((lane >> 3) & 1) * 8;
    auto mma_stage = [&](int buf) {
        if (VAR & 1) return;
        const __half* as = As + buf * PM_BM * PM_LD + a_off;
        const __half* bs = Bs + buf * PM_BN * PM_LD + b_off;
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a[2][4], b[4][2], t4[4];
            pm_ldsm4(a[0], as + ks);
            pm_ldsm4(a[1], as + 16 * PM_LD + ks);
            pm_ldsm4(t4, bs + ks);
            b[0][0] = t4[0]; b[0][1] = t4[1]; b[1][0] = t4[2]; b[1][1] = t4[3];
            pm_ldsm4(t4, bs + 16 * PM_LD + ks);
            b[2][0] = t4[0]; b[2][1] = t4[1]; b[3][0] = t4[2]; b[3][1] = t4[3];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (VAR & 4) pm_mma_nv(acc[mt][nt], a[mt][2 * kk], a[mt][2 * kk + 1], b[nt][kk]);
                        else pm_mma(acc[mt][nt], a[mt][2 * kk], a[mt][2 * kk + 1], b[nt][kk]);
                    }
        }
    };
    if (VAR & PM_PIPE2) {
        // register sets alternate: set 1 holds chunk c + 1 and set 0 chunk c + 2 when chunk c's tensor work starts,
        // so each load has two stages of tensor work to arrive
        gload(0, 0);
        sstore(0, 0);
        if (C > 1) gload(1, 1);
        if (C > 2) gload(2, 0);
        __syncthreads();
        for (int c = 0; c < C; c += 2) {
            mma_stage(0);
            if (c + 1 < C) sstore(1, 1);
            __syncthreads();
            if (c + 1 >= C) break;
            if (c + 3 < C) gload(c + 3, 1);
            mma_stage(1);
            if (c + 2 < C) sstore(0, 0);
            __syncthreads();
            if (c + 4 < C) gload(c + 4, 0);
        }
    } else {
        gload(0, 0);
        sstore(0, 0);
        __syncthreads();
        for (int c = 0; c < C; ++c) {
            const int buf = c & 1;
            if (c + 1 < C) gload(c + 1, 0);
            mma_stage(buf);
            if (c + 1 < C) sstore(buf ^ 1, 0);
            __syncthreads();
        }
    }

    // epilogue through shared memory (16-byte stores; padding rows are skipped). Accumulator (mt, nt): c0, c1 =
    // row g, columns 2 tig, 2 tig + 1; c2, c3 = row g + 8.
    const int g = lane >> 2, tig = lane & 3;
    if (MODE == 0) {
        __half* cs = smem;  // [64][72]: 64 activations per row
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = wm * 32 + mt * 16 + g + hh * 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float gt = __half2float(__float2half_rn(acc[mt][nt][2 * hh]));
                    const float up = __half2float(__float2half_rn(acc[mt][nt][2 * hh + 1]));
                    cs[row * 72 + wn * 16 + nt * 4 + tig] = __float2half_rn(pm_swiglu(gt, up, gcap, ucap));
                }
            }
        __syncthreads();
        const int Il = R >> 1, row = tid >> 2, seg = tid & 3;  // 4 threads per row, 16 activations each
        if (__ldg(rows + r0 + row) >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(cs + row * 72 + seg * 16);
            uint4* dst = reinterpret_cast<uint4*>(out + (size_t)(r0 + row) * Il + (n0 >> 1) + seg * 16);
            dst[0] = src[0];
            dst[1] = src[1];
        }
    } else {
        __half* cs = smem;  // [64][136]: 128 outputs per row
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = wm * 32 + mt * 16 + g + hh * 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    *reinterpret_cast<__half2*>(cs + row * 136 + wn * 32 + nt * 8 + 2 * tig) =
                        __floats2half2_rn(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
            }
        __syncthreads();
        for (int q = tid; q < PM_BM * 16; q += PM_THREADS) {
            const int row = q >> 4, c16 = q & 15;
            if (__ldg(rows + r0 + row) >= 0)
                *reinterpret_cast<uint4*>(out + (size_t)(r0 + row) * R + n0 + c16 * 8) =
                    *reinterpret_cast<const uint4*>(cs + row * 136 + c16 * 8);
        }
    }
}

// ---------------------------------------------------------------- v2 (NVFP4): weight fragments built in registers
// Every warp covers all 64 rows of the tile and 32 output columns (4 n8 tiles), so a block of NW warps covers 32 NW
// columns and the token rows (A, the larger stream) are read once per 32 NW columns. For each of its n8 tiles a thread
// loads the 16-byte chunk of the weight row it needs (the 4 threads of a row share it) and dequantizes its own 8
// values into the chunk's 4 m16n8k8 B fragments (k = 8 q + 2 tig, + 1 is byte 4 q + tig): B needs no shared memory and
// no value is dequantized twice. The per-element accumulation order is pmoe_mm_kernel's: identical results.
template <int MODE, int NW>
__global__ void __launch_bounds__(NW * 32, (NW <= 8 ? 2 : 1)) pmoe_mm2_kernel(
    const __half* __restrict__ A, const int* __restrict__ rows, const int* __restrict__ tile_e,
    const int* __restrict__ meta, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const float* __restrict__ f, __half* __restrict__ out, int K, int R, float gcap, float ucap) {
    const int tile = blockIdx.y;
    if (tile >= __ldg(meta)) return;
    __shared__ __align__(16) __half As[2 * PM_BM * PM_LD];
    const int e = __ldg(tile_e + tile), r0 = tile * PM_BM, C = K >> 5;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wn0 = blockIdx.x * (32 * NW) + warp * 32;  // this warp's first output column (weight row)

    // A loaders: 64 rows x 32 halves = 256 segments of 16 bytes per chunk; segment s = tid + j NW 32
    constexpr int NTH = NW * 32, ASEG = (256 + NTH - 1) / NTH;
    bool aldr[ASEG], aok[ASEG];
    const __half* ap[ASEG];
    int aso[ASEG];  // shared-memory offset (halves) of the segment in a buffer
#pragma unroll
    for (int j = 0; j < ASEG; ++j) {
        const int sg = tid + j * NTH, arow = (sg >> 2) & 63, aseg = sg & 3;
        aldr[j] = sg < 256;
        aso[j] = arow * PM_LD + aseg * 8;
        aok[j] = aldr[j];
        ap[j] = A;
        if (aldr[j]) {
            if (MODE == 0) {
                const int t = __ldg(rows + r0 + arow);
                aok[j] = t >= 0;
                ap[j] = A + (size_t)(aok[j] ? t : 0) * K + aseg * 8;
            } else {
                ap[j] = A + (size_t)(r0 + arow) * K + aseg * 8;
            }
        }
    }
    const size_t wrow0 = (size_t)e * C * R + wn0 + g;  // chunk-row index of (chunk 0, row wn0 + g)
    const float fe = __ldg(f + e) * 4194304.f;
    const int sh = 8 * tig;
    uint4 ra[ASEG];
    uint4 bw[4];
    uint32_t bsc[4];
    auto gload = [&](int c) {
#pragma unroll
        for (int j = 0; j < ASEG; ++j)
            if (aldr[j]) ra[j] = aok[j] ? __ldg(reinterpret_cast<const uint4*>(ap[j] + c * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const size_t i0 = wrow0 + (size_t)c * R;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            bw[nt] = __ldg(reinterpret_cast<const uint4*>(W) + i0 + nt * 8);
            bsc[nt] = __ldg(reinterpret_cast<const unsigned short*>(S) + i0 + nt * 8);
        }
    };
    uint32_t bq[4][4];  // [n8 tile][k8 step] B fragments of the current chunk
    auto deq = [&]() {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float2 sc = pm_e4m3x2(bsc[nt]);
            const float s0 = sc.x * fe, s1 = sc.y * fe;
            const uint32_t wq[4] = {bw[nt].x, bw[nt].y, bw[nt].z, bw[nt].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 t = pm_e2m1x2((wq[q] >> sh) & 0xFFu);
                const float s = q < 2 ? s0 : s1;
                __half2 h = __floats2half2_rn(t.x * s, t.y * s);
                bq[nt][q] = *reinterpret_cast<uint32_t*>(&h);
            }
        }
    };
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    const int a_off = ((lane & 7) + ((lane >> 3) & 1) * 8) * PM_LD + (lane >> 4) * 8;
    auto mma_chunk = [&](int buf) {
        const __half* as = As + buf * PM_BM * PM_LD + a_off;
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            uint32_t a[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) pm_ldsm4(a[mt], as + mt * 16 * PM_LD + k16 * 16);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        pm_mma(acc[mt][nt], a[mt][2 * kk], a[mt][2 * kk + 1], bq[nt][2 * k16 + kk]);
        }
    };
    auto astore = [&](int buf) {
#pragma unroll
        for (int j = 0; j < ASEG; ++j)
            if (aldr[j]) *reinterpret_cast<uint4*>(As + buf * PM_BM * PM_LD + aso[j]) = ra[j];
    };
    gload(0);
    astore(0);
    deq();
    __syncthreads();
    for (int c = 0; c < C; ++c) {
        const int buf = c & 1;
        if (c + 1 < C) gload(c + 1);
        mma_chunk(buf);
        if (c + 1 < C) {
            astore(buf ^ 1);
            deq();
        }
        __syncthreads();
    }
    // epilogue straight from registers: accumulator (mt, nt) c0, c1 = row 16 mt + g, columns wn0 + 8 nt + 2 tig, + 1;
    // c2, c3 = row + 8. Padding rows (token -1) are skipped.
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int row = mt * 16 + g + 8 * hh;
            if (__ldg(rows + r0 + row) < 0) continue;
            if (MODE == 0) {
                __half* o = out + (size_t)(r0 + row) * (R >> 1) + (wn0 >> 1) + tig;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float gt = __half2float(__float2half_rn(acc[mt][nt][2 * hh]));
                    const float up = __half2float(__float2half_rn(acc[mt][nt][2 * hh + 1]));
                    o[nt * 4] = __float2half_rn(pm_swiglu(gt, up, gcap, ucap));
                }
            } else {
                __half* o = out + (size_t)(r0 + row) * R + wn0 + 2 * tig;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    *reinterpret_cast<__half2*>(o + nt * 8) = __floats2half2_rn(acc[mt][nt][2 * hh],
                                                                                acc[mt][nt][2 * hh + 1]);
            }
        }
}

// ---------------------------------------------------------------- combine: out[t] = sum_j w[t][j] * y[pos[t k + j]]
template <bool OUT16>
__global__ void pmoe_combine_kernel(const __half* __restrict__ y, const int* __restrict__ pos,
                                    const float* __restrict__ w, void* __restrict__ out, int H, int k) {
    const int t = blockIdx.x, c = threadIdx.x;  // c: 8 consecutive outputs
    if (c * 8 >= H) return;
    float acc[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) acc[q] = 0.f;
    for (int j = 0; j < k; ++j) {
        const int p = __ldg(pos + t * k + j);
        const float wj = __ldg(w + t * k + j);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(y + (size_t)p * H) + c);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 fv = __half22float2(h[q]);
            acc[2 * q] = __fadd_rn(acc[2 * q], __fmul_rn(fv.x, wj));
            acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], __fmul_rn(fv.y, wj));
        }
    }
    if (OUT16) {
        __align__(16) __half2 o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) o[q] = __floats2half2_rn(acc[2 * q], acc[2 * q + 1]);
        reinterpret_cast<uint4*>(reinterpret_cast<__half*>(out) + (size_t)t * H)[c] =
            *reinterpret_cast<const uint4*>(o);
    } else {
        float4* o = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)t * H + c * 8);
        o[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        o[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

static bool pm_carveout_set = false;

std::vector<torch::Tensor> pmoe(torch::Tensor x, torch::Tensor idx, torch::Tensor w, torch::Tensor W13,
    torch::Tensor S13, torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2, int64_t fmt,
    double gcap, double ucap, int64_t out16) {
    // x [T, H] fp16, idx [T, k] int64, w [T, k] fp32 (all contiguous); W13 [E, H/32, 2 Il, CB], W2 [E, Il/32, H, CB]
    const int T = x.size(0), H = x.size(1), k = idx.size(1), E = W13.size(0);
    const int C1 = W13.size(1), R1 = W13.size(2), C2 = W2.size(1), R2 = W2.size(2);
    TORCH_CHECK(C1 * 32 == H && R2 == H && C2 * 64 == R1 && R1 % PM_BN == 0 && R2 % PM_BN == 0 && H % 8 == 0 &&
                H / 8 <= 1024 && E <= 1024, "pmoe: unexpected shapes");
    const int P = T * k, tiles = (P + PM_BM - 1) / PM_BM + E, cap = tiles * PM_BM;
    auto oi = x.options().dtype(torch::kInt32);
    auto pos = torch::empty({P}, oi);
    auto rows = torch::empty({cap}, oi);
    auto tile_e = torch::empty({tiles}, oi);
    auto meta = torch::empty({2}, oi);
    auto act = torch::empty({cap, R1 / 2}, x.options());
    auto y = torch::empty({cap, H}, x.options());
    auto out = torch::empty({T, H}, out16 ? x.options() : x.options().dtype(torch::kFloat32));
    if (!pm_carveout_set) {  // two blocks of 30 KB shared memory per SM
        cudaFuncSetAttribute(pmoe_mm_kernel<0, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(pmoe_mm_kernel<0, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(pmoe_mm_kernel<1, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(pmoe_mm_kernel<1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(pmoe_mm2_kernel<0, 6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(pmoe_mm2_kernel<1, 12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        pm_carveout_set = true;
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    int* posp = pos.data_ptr<int>();
    int* rowsp = rows.data_ptr<int>();
    int* tep = tile_e.data_ptr<int>();
    int* metap = meta.data_ptr<int>();
    pmoe_route_kernel<<<1, 1024, 2 * E * sizeof(int), stream>>>(idx.data_ptr<int64_t>(), P, k, E, posp, rowsp, tep,
                                                                 metap);
    const dim3 g1(R1 / PM_BN, tiles), g2(R2 / PM_BN, tiles);
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    __half* actp = reinterpret_cast<__half*>(act.data_ptr<at::Half>());
    __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    if (fmt == 0 && R1 % 192 == 0 && R2 % 384 == 0) {  // NVFP4: v2 (fragments in registers), 6 / 12 warps
        pmoe_mm2_kernel<0, 6><<<dim3(R1 / 192, tiles), 192, 0, stream>>>(xp, rowsp, tep, metap,
            W13.data_ptr<uint8_t>(), S13.data_ptr<uint8_t>(), f13.data_ptr<float>(), actp, H, R1, (float)gcap,
            (float)ucap);
        pmoe_mm2_kernel<1, 12><<<dim3(R2 / 384, tiles), 384, 0, stream>>>(actp, rowsp, tep, metap,
            W2.data_ptr<uint8_t>(), S2.data_ptr<uint8_t>(), f2.data_ptr<float>(), yp, R1 / 2, R2, 0.f, 0.f);
    } else if (fmt == 0) {
        pmoe_mm_kernel<0, 0><<<g1, PM_THREADS, 0, stream>>>(xp, rowsp, tep, metap, W13.data_ptr<uint8_t>(),
            S13.data_ptr<uint8_t>(), f13.data_ptr<float>(), actp, H, R1, (float)gcap, (float)ucap);
        pmoe_mm_kernel<0, 1><<<g2, PM_THREADS, 0, stream>>>(actp, rowsp, tep, metap, W2.data_ptr<uint8_t>(),
            S2.data_ptr<uint8_t>(), f2.data_ptr<float>(), yp, R1 / 2, R2, 0.f, 0.f);
    } else {
        pmoe_mm_kernel<1, 0><<<g1, PM_THREADS, 0, stream>>>(xp, rowsp, tep, metap, W13.data_ptr<uint8_t>(),
            S13.data_ptr<uint8_t>(), nullptr, actp, H, R1, (float)gcap, (float)ucap);
        pmoe_mm_kernel<1, 1><<<g2, PM_THREADS, 0, stream>>>(actp, rowsp, tep, metap, W2.data_ptr<uint8_t>(),
            S2.data_ptr<uint8_t>(), nullptr, yp, R1 / 2, R2, 0.f, 0.f);
    }
    if (out16)
        pmoe_combine_kernel<true><<<T, H / 8, 0, stream>>>(yp, posp, w.data_ptr<float>(), out.data_ptr(), H, k);
    else
        pmoe_combine_kernel<false><<<T, H / 8, 0, stream>>>(yp, posp, w.data_ptr<float>(), out.data_ptr(), H, k);
    return {out, meta};
}

// ---------------------------------------------------------------- prompt attention: additive mask of the near keys
// mask[h][t][j] (row h * tq + t, Lp halves per row; j < Ln written) for query position p_first + t and key position
// lo + j, d = their distance: -inf outside the causal (and sliding-window) range, else the relative bias
// fp16(rel[a + t][h][d]) for d < E and 0 beyond (Model._attn_prefill_eff builds the same with gather/masked_fill).
__global__ void attn_mask_kernel(const float* __restrict__ rel, __half* __restrict__ mask, int a, int tq, int nh,
                                 int E, int W, int full, long long dq0, int Ln, int Lp) {
    const int row = blockIdx.x, h = row / tq, t = row - h * tq;
    const float* r = rel + ((size_t)(a + t) * nh + h) * E;
    __half* m = mask + (size_t)row * Lp;
    const long long dq = dq0 + t;  // d = dq - j
    for (int j = threadIdx.x; j < Ln; j += blockDim.x) {
        const long long d = dq - j;
        float v;
        if (d < 0 || (!full && d >= W)) v = -INFINITY;
        else if (d >= E) v = 0.f;
        else v = __ldg(r + d);
        m[j] = __float2half_rn(v);
    }
}

torch::Tensor attn_mask(torch::Tensor rel, int64_t a, int64_t tq, int64_t W, int64_t full, int64_t p_first,
    int64_t lo, int64_t Ln, int64_t Lp) {
    // rel [T, nh, E] fp32 contiguous -> fp16 [nh * tq * Lp]
    const int nh = rel.size(1), E = rel.size(2);
    auto mask = torch::empty({(int64_t)nh * tq * Lp}, rel.options().dtype(torch::kFloat16));
    attn_mask_kernel<<<(unsigned)(nh * tq), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        rel.data_ptr<float>(), reinterpret_cast<__half*>(mask.data_ptr<at::Half>()), (int)a, (int)tq, nh, E, (int)W,
        (int)full, (long long)(p_first - lo), (int)Ln, (int)Lp);
    return mask;
}

// ---------------------------------------------------------------- block attention residual over n state vectors
// out[t][q] = sum_v softmax_v(<s_v / rms(s_v), Q_q> / sqrt(H)) * s_v / rms(s_v) (Model: attn_res(stack_norm(states),
// Q)), the states read once: one block per token, 256 threads x PER elements of each state in registers.
struct ResPtrs { const float* p[8]; };

template <int NQ, int PER>
__global__ void __launch_bounds__(256) attn_res_kernel(const ResPtrs sp, int n, const float* __restrict__ Q,
                                                       float* __restrict__ out, float scale) {
    constexpr int H = 256 * PER, NV = 8 + 8 * NQ;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v[8][PER], part[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) part[i] = 0.f;
    float qv[NQ][PER];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < PER; ++i) qv[q][i] = __ldg(Q + q * H + tid + 256 * i);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < n) {
            const float* src = sp.p[s] + (size_t)t * H;
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                const float x = __ldg(src + tid + 256 * i);
                v[s][i] = x;
                part[s] += x * x;
#pragma unroll
                for (int q = 0; q < NQ; ++q) part[8 + s * NQ + q] += x * qv[q][i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < PER; ++i) v[s][i] = 0.f;
        }
    }
    __shared__ float red[8][NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        float x = part[k];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) red[warp][k] = x;
    }
    __syncthreads();
    float tot[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        float x = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) x += red[w][k];
        tot[k] = x;
    }
    float coef[8][NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float lg[8], mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            lg[s] = s < n ? tot[8 + s * NQ + q] * rsqrtf(tot[s] / H + 1e-6f) * scale : -INFINITY;
            mx = fmaxf(mx, lg[s]);
        }
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            lg[s] = s < n ? expf(lg[s] - mx) : 0.f;
            sum += lg[s];
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) coef[s][q] = s < n ? lg[s] / sum * rsqrtf(tot[s] / H + 1e-6f) : 0.f;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float* o = out + ((size_t)t * NQ + q) * H;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) acc += coef[s][q] * v[s][i];
            o[tid + 256 * i] = acc;
        }
    }
}

torch::Tensor attn_res(std::vector<torch::Tensor> states, torch::Tensor Q) {
    // states: n <= 8 fp32 [T, H] contiguous; Q [nq, H] fp32 (nq 1, 3 or 4) -> [T, nq, H] fp32
    const int n = states.size(), T = states[0].size(0), H = states[0].size(1), nq = Q.size(0);
    TORCH_CHECK(n >= 1 && n <= 8 && H == 2304 && (nq == 1 || nq == 3 || nq == 4), "attn_res: unsupported shapes");
    ResPtrs sp;
    for (int i = 0; i < 8; ++i) sp.p[i] = i < n ? states[i].data_ptr<float>() : nullptr;
    auto out = torch::empty({(int64_t)T, (int64_t)nq, (int64_t)H}, states[0].options());
    auto st = at::cuda::getCurrentCUDAStream();
    const float scale = 1.f / sqrtf((float)H);
    if (nq == 1) attn_res_kernel<1, 9><<<T, 256, 0, st>>>(sp, n, Q.data_ptr<float>(), out.data_ptr<float>(), scale);
    else if (nq == 3) attn_res_kernel<3, 9><<<T, 256, 0, st>>>(sp, n, Q.data_ptr<float>(), out.data_ptr<float>(), scale);
    else attn_res_kernel<4, 9><<<T, 256, 0, st>>>(sp, n, Q.data_ptr<float>(), out.data_ptr<float>(), scale);
    return out;
}
"""


PMOE_BENCH_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> pmoe_bench(torch::Tensor x, torch::Tensor idx, torch::Tensor W13, torch::Tensor S13,
    torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2, int64_t reps);
"""

PMOE_BENCH_VARS = [0, 8, 16, 24, 9, 10, 11]  # PM_PIPE2 = 8, PM_FAST = 16; 1 no mma, 2 no dequant math

PMOE_BENCH_CUDA = PMOE_CUDA + r"""
template <int MODE, int VAR>
static double pm_time(dim3 g, const __half* A, const int* rows, const int* te, const int* meta, const uint8_t* W,
                      const uint8_t* S, const float* f, __half* out, int K, int R, int reps, cudaStream_t st) {
    cudaFuncSetAttribute(pmoe_mm_kernel<0, MODE, VAR>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    pmoe_mm_kernel<0, MODE, VAR><<<g, PM_THREADS, 0, st>>>(A, rows, te, meta, W, S, f, out, K, R, 30.f, 30.f);
    pmoe_mm_kernel<0, MODE, VAR><<<g, PM_THREADS, 0, st>>>(A, rows, te, meta, W, S, f, out, K, R, 30.f, 30.f);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < reps; ++i)
        pmoe_mm_kernel<0, MODE, VAR><<<g, PM_THREADS, 0, st>>>(A, rows, te, meta, W, S, f, out, K, R, 30.f, 30.f);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / reps;
}

template <int MODE, int NW>
static double pm_time2(dim3 g, const __half* A, const int* rows, const int* te, const int* meta, const uint8_t* W,
                       const uint8_t* S, const float* f, __half* out, int K, int R, int reps, cudaStream_t st) {
    cudaFuncSetAttribute(pmoe_mm2_kernel<MODE, NW>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    for (int i = 0; i < 2; ++i)
        pmoe_mm2_kernel<MODE, NW><<<g, NW * 32, 0, st>>>(A, rows, te, meta, W, S, f, out, K, R, 30.f, 30.f);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < reps; ++i)
        pmoe_mm2_kernel<MODE, NW><<<g, NW * 32, 0, st>>>(A, rows, te, meta, W, S, f, out, K, R, 30.f, 30.f);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / reps;
}

// NVFP4 only: route once, then ms per call of gate/up and down for each VAR of PMOE_BENCH_VARS (twice over, to see
// clock drift), then the number of tiles; outputs: [times], act and y of VAR 0, act and y of VAR 24 (from VAR 0's act)
std::vector<torch::Tensor> pmoe_bench(torch::Tensor x, torch::Tensor idx, torch::Tensor W13, torch::Tensor S13,
    torch::Tensor f13, torch::Tensor W2, torch::Tensor S2, torch::Tensor f2, int64_t reps) {
    const int T = x.size(0), H = x.size(1), k = idx.size(1), E = W13.size(0), R1 = W13.size(2), R2 = W2.size(2);
    const int P = T * k, tiles = (P + PM_BM - 1) / PM_BM + E, cap = tiles * PM_BM;
    auto oi = x.options().dtype(torch::kInt32);
    auto pos = torch::empty({P}, oi);
    auto rows = torch::empty({cap}, oi);
    auto tile_e = torch::empty({tiles}, oi);
    auto meta = torch::empty({2}, oi);
    auto act = torch::zeros({cap, R1 / 2}, x.options());
    auto y = torch::zeros({cap, H}, x.options());
    auto act2 = torch::zeros({cap, R1 / 2}, x.options());
    auto y2 = torch::zeros({cap, H}, x.options());
    auto scratch = torch::zeros({cap, H}, x.options());
    auto st = at::cuda::getCurrentCUDAStream();
    pmoe_route_kernel<<<1, 1024, 2 * E * sizeof(int), st>>>(idx.data_ptr<int64_t>(), P, k, E, pos.data_ptr<int>(),
        rows.data_ptr<int>(), tile_e.data_ptr<int>(), meta.data_ptr<int>());
    const dim3 g1(R1 / PM_BN, tiles), g2(R2 / PM_BN, tiles);
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    __half* ap = reinterpret_cast<__half*>(act.data_ptr<at::Half>());
    __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    __half* ap2 = reinterpret_cast<__half*>(act2.data_ptr<at::Half>());
    __half* yp2 = reinterpret_cast<__half*>(y2.data_ptr<at::Half>());
    __half* sp = reinterpret_cast<__half*>(scratch.data_ptr<at::Half>());
    const int* rp = rows.data_ptr<int>();
    const int* tp = tile_e.data_ptr<int>();
    const int* mp = meta.data_ptr<int>();
    const uint8_t *w1 = W13.data_ptr<uint8_t>(), *s1 = S13.data_ptr<uint8_t>(), *w2 = W2.data_ptr<uint8_t>(),
                  *s2 = S2.data_ptr<uint8_t>();
    const float *f1 = f13.data_ptr<float>(), *ff2 = f2.data_ptr<float>();
    std::vector<double> r;
    // outputs for the accuracy check: VAR 0 (act, y) and VAR 24 (act2, y2 from act)
    pmoe_mm_kernel<0, 0, 0><<<g1, PM_THREADS, 0, st>>>(xp, rp, tp, mp, w1, s1, f1, ap, H, R1, 30.f, 30.f);
    pmoe_mm_kernel<0, 1, 0><<<g2, PM_THREADS, 0, st>>>(ap, rp, tp, mp, w2, s2, ff2, yp, R1 / 2, R2, 0.f, 0.f);
    pmoe_mm_kernel<0, 0, 24><<<g1, PM_THREADS, 0, st>>>(xp, rp, tp, mp, w1, s1, f1, ap2, H, R1, 30.f, 30.f);
    pmoe_mm_kernel<0, 1, 24><<<g2, PM_THREADS, 0, st>>>(ap, rp, tp, mp, w2, s2, ff2, yp2, R1 / 2, R2, 0.f, 0.f);
#define PMB(V) r.push_back(pm_time<0, V>(g1, xp, rp, tp, mp, w1, s1, f1, sp, H, R1, (int)reps, st)); \
               r.push_back(pm_time<1, V>(g2, ap, rp, tp, mp, w2, s2, ff2, sp, R1 / 2, R2, (int)reps, st));
    for (int pass = 0; pass < 2; ++pass) {
        PMB(0) PMB(8) PMB(16) PMB(24) PMB(9) PMB(10) PMB(11)
    }
#undef PMB
    // v2: outputs (identity check against v1 in act / y) and times for 6 and 12 warps
    auto act3 = torch::zeros({cap, R1 / 2}, x.options());
    auto y3 = torch::zeros({cap, H}, x.options());
    __half* ap3 = reinterpret_cast<__half*>(act3.data_ptr<at::Half>());
    __half* yp3 = reinterpret_cast<__half*>(y3.data_ptr<at::Half>());
    pmoe_mm2_kernel<0, 12><<<dim3(R1 / 384, tiles), 384, 0, st>>>(xp, rp, tp, mp, w1, s1, f1, ap3, H, R1, 30.f, 30.f);
    pmoe_mm2_kernel<1, 12><<<dim3(R2 / 384, tiles), 384, 0, st>>>(ap, rp, tp, mp, w2, s2, ff2, yp3, R1 / 2, R2, 0.f,
                                                                 0.f);
    for (int pass = 0; pass < 2; ++pass) {
        r.push_back(pm_time2<0, 6>(dim3(R1 / 192, tiles), xp, rp, tp, mp, w1, s1, f1, sp, H, R1, (int)reps, st));
        r.push_back(pm_time2<1, 6>(dim3(R2 / 192, tiles), ap, rp, tp, mp, w2, s2, ff2, sp, R1 / 2, R2, (int)reps, st));
        r.push_back(pm_time2<0, 12>(dim3(R1 / 384, tiles), xp, rp, tp, mp, w1, s1, f1, sp, H, R1, (int)reps, st));
        r.push_back(pm_time2<1, 12>(dim3(R2 / 384, tiles), ap, rp, tp, mp, w2, s2, ff2, sp, R1 / 2, R2, (int)reps,
                                    st));
    }
    r.push_back((double)meta.cpu().data_ptr<int>()[0]);
    auto times = torch::empty({(int64_t)r.size()}, torch::TensorOptions().dtype(torch::kFloat64));
    for (size_t i = 0; i < r.size(); ++i) times.data_ptr<double>()[i] = r[i];
    return {times, act, y, act2, y2, rows, act3, y3};
}
"""

PMOE_FUNCS = ["pmoe", "attn_mask", "attn_res"]


class PMoE:
    """The compiled extension and the call from the model's prompt path."""

    def __init__(self, build_root):
        import os

        from torch.utils.cpp_extension import load_inline
        build = build_root + "_pmoe"  # load_inline writes main.cpp / cuda.cu per directory: one per extension
        os.makedirs(build, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        self.ext = load_inline(name="inkling_tp_pmoe", cpp_sources=PMOE_CPP, cuda_sources=PMOE_CUDA,
                               functions=PMOE_FUNCS, build_directory=build,
                               extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=False)

    def attn_mask(self, rel, a, tq, W, full, p_first, lo, Ln, Lp):
        """fp16 additive mask [nh * tq * Lp] of the near keys (see attn_mask_kernel)."""
        return self.ext.attn_mask(rel.contiguous(), int(a), int(tq), int(W), int(full), int(p_first), int(lo),
                                  int(Ln), int(Lp))

    def attn_res(self, states, Q):
        """Block attention residual: states (fp32 [T, H] each, <= 8) and queries Q [nq, H] -> [T, nq, H]."""
        return self.ext.attn_res([s.contiguous() for s in states], Q.contiguous())

    def __call__(self, lw, x, idx, wts, gcap, ucap, out16=False):
        """Experts of a prompt chunk: x [T, H] fp16, idx [T, k] int64, wts [T, k] -> [T, H] (fp16 if out16, else
        fp32): this rank's partial sum, before the all-reduce."""
        import torch
        fmt = 0 if lw.efmt == "nvfp4" else 1
        if fmt == 0:
            f13, f2 = lw.f13, lw.f2
        else:
            f13 = f2 = x.new_zeros(1, dtype=torch.float32)
        return self.ext.pmoe(x.to(torch.float16).contiguous(), idx.contiguous(), wts.float().contiguous(), lw.W13,
                             lw.S13, f13, lw.W2, lw.S2, f2, fmt, float(gcap), float(ucap), int(out16))[0]
