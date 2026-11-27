"""Prompt attention on tensor cores with the relative-position bias computed in the kernel (an extension of its own).

One launch covers a whole prompt chunk of one layer visit (Model._attn_prefill_pk), full or sliding-window:
  grid (token blocks, query heads), 8 warps per block, 16 consecutive tokens of one head per warp (128 per block);
  the block walks the 64-key tiles its tokens can see (full layers: every earlier position; sliding: the window),
  in FlashAttention-2 form: per tile, K and V go to shared memory (int8 caches: codes - 128 in fp16, exact, the scales
  apart), S = Q K^T and O += P V run on mma.sync m16n8k8 (fp16 inputs, fp32 sums), the softmax is online in fp32
  (exp2 with log2(e) folded into the scale, the bias and the sink), the sink logit (a key with a zero value) starts
  every row. The next tile's loads are in flight in registers while a tile is computed.
Relative bias: rel[t, h, d] = r[t, h] . rel_proj[:, d] for distance d = query - key < rel_extent (0 beyond), and
r has only 16 dimensions, so the kernel never reads a [T, heads, extent] tensor: per tile a warp multiplies its 16
rows of r by the 48 columns of rel_proj (fp16, log2(e) folded in) that its keys can reach, on the tensor cores, and
moves each value to the thread that needs it (distance = row - key + const) through a small shared exchange area
laid out so that both the writes and the shifted reads are free of bank conflicts.
A warp skips tiles it cannot see (later keys, keys out of its window); tiles at least rel_extent behind all its rows
("far", full layers) take no bias and no mask, and only tiles that cross the diagonal, the window edge or the bias
extent compute per-element limits.
A block needs all of a T4 SM's shared memory, so a chunk of few tokens deep in the context (a follow-up turn) has
few blocks: then every block's tiles are split over several blocks (blockIdx.z), each starting at the sink logit
(counted once), and a small kernel merges their partial results through their row maxima and sums.
"""
from __future__ import annotations

PATTN_CPP = r"""
#include <torch/extension.h>
torch::Tensor pattn(torch::Tensor q, torch::Tensor r, torch::Tensor sink, torch::Tensor pt, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, int64_t pos0, int64_t kbase, int64_t nkeys, int64_t full,
    int64_t W, int64_t splits);
"""

PATTN_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define PA_HD 128                // head dimension
#define PA_DR 16                 // dimensions of the relative-bias query r
#define PA_BN 64                 // keys per tile
#define PA_NW 8                  // warps per block
#define PA_BM (16 * PA_NW)       // tokens per block (one head), 16 per warp
#define PA_XC 48                 // bias columns per half tile (32 keys)
#define PA_XS 20                 // floats per bias column in the exchange area: 16 rows + 4
#define PA_LOG2E 1.4426950408889634f
#define PA_SMEM (2 * PA_BN * PA_HD * 2 + (PA_NW * PA_XC * PA_XS + 2 * PA_BN) * 4)

struct PAArgs {
    const float* q;      // [T, nh, HD]
    const float* r;      // [T, nh, DR]
    const float* sink;   // [T, nh]
    const __half* pt;    // [E, DR]: rel_proj^T * log2(e); thread tig's two k-steps at columns 4 tig .. 4 tig + 3
    const void* kc;      // keys [rows, nkv, HD]: fp16, or uint8 codes c standing for (c - 128) * scale
    const void* vc;
    const __half* ksc;   // [rows, nkv] scales of int8 caches
    const __half* vsc;
    float* out;          // [T, nh, HD]
    float* po;           // S > 1: per split, unnormalized outputs [S, T, nh, HD], row maxima / sums (log2) [S, T, nh]
    float* pm;
    float* pl;
    long long pos0;      // position of token 0
    long long kbase;     // position of key row 0
    long long nkeys;     // key rows holding keys (a tile's later rows read as zeros)
    int T, nh, nkv, G, E, W, full;
    int S;               // splits of every block's key tiles (blockIdx.z), merged by pattn_combine_kernel
    float sl2;           // softmax scale * log2(e)
};

__device__ __forceinline__ uint32_t pa_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void pa_ldsm4(uint32_t* r, const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void pa_ldsm4t(uint32_t* r, const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void pa_mma(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

// one tile's K and V (and int8 scales) in flight: fp16 rows are 16 chunks of 8 halves, int8 rows 8 chunks of 16 codes
template <bool KV8> struct PAStage {
    uint4 k[KV8 ? 2 : 4], v[KV8 ? 2 : 4];
    __half s;
};

template <bool KV8>
__device__ __forceinline__ void pa_load(PAStage<KV8>& st, const PAArgs& a, int kvh, long long kr0) {
    const int tid = threadIdx.x;
    if (KV8) {
        const uint4 zero = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);  // codes 128: value 0
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + PA_NW * 32 * j, row = i >> 3, c8 = i & 7;
            const long long kr = kr0 + row;
            const bool in = kr < a.nkeys;
            const size_t o = ((size_t)(in ? kr : 0) * a.nkv + kvh) * PA_HD + c8 * 16;
            st.k[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a.kc) + o)) : zero;
            st.v[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a.vc) + o)) : zero;
        }
        if (tid < 2 * PA_BN) {
            const long long kr = kr0 + (tid & (PA_BN - 1));
            const __half* sp = tid < PA_BN ? a.ksc : a.vsc;
            st.s = kr < a.nkeys ? __ldg(sp + (size_t)kr * a.nkv + kvh) : __float2half_rn(0.f);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + PA_NW * 32 * j, row = i >> 4, c = i & 15;
            const long long kr = kr0 + row;
            const bool in = kr < a.nkeys;
            const size_t o = ((size_t)(in ? kr : 0) * a.nkv + kvh) * PA_HD + c * 8;
            st.k[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.kc) + o))
                         : make_uint4(0u, 0u, 0u, 0u);
            st.v[j] = in ? __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.vc) + o))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// shared K / V: row = key, 16-byte chunk c of a row stored at chunk c ^ (row & 7), so the 8 rows an ldmatrix reads
// hit distinct banks. int8: (1024 + c) - 1152 = c - 128 exactly in fp16; sks holds scale * softmax scale * log2(e)
template <bool KV8>
__device__ __forceinline__ void pa_store(const PAStage<KV8>& st, __half* Ks, __half* Vs, float* sks, float* svs,
                                         float sl2) {
    const int tid = threadIdx.x;
    if (KV8) {
        const __half2 off = __float2half2_rn(1152.f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + PA_NW * 32 * j, row = i >> 3, c8 = i & 7, sw = row & 7;
#pragma unroll
            for (int hv = 0; hv < 2; ++hv) {
                const uint4 w = hv ? st.v[j] : st.k[j];
                uint32_t u[8];
                u[0] = __byte_perm(w.x, 0x64646464u, 0x4140u);
                u[1] = __byte_perm(w.x, 0x64646464u, 0x4342u);
                u[2] = __byte_perm(w.y, 0x64646464u, 0x4140u);
                u[3] = __byte_perm(w.y, 0x64646464u, 0x4342u);
                u[4] = __byte_perm(w.z, 0x64646464u, 0x4140u);
                u[5] = __byte_perm(w.z, 0x64646464u, 0x4342u);
                u[6] = __byte_perm(w.w, 0x64646464u, 0x4140u);
                u[7] = __byte_perm(w.w, 0x64646464u, 0x4342u);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    __half2 x = __hsub2(*reinterpret_cast<__half2*>(&u[t]), off);
                    u[t] = *reinterpret_cast<uint32_t*>(&x);
                }
                __half* base = (hv ? Vs : Ks) + row * PA_HD;
                *reinterpret_cast<uint4*>(base + (((2 * c8) ^ sw) << 3)) = make_uint4(u[0], u[1], u[2], u[3]);
                *reinterpret_cast<uint4*>(base + (((2 * c8 + 1) ^ sw) << 3)) = make_uint4(u[4], u[5], u[6], u[7]);
            }
        }
        if (tid < PA_BN) sks[tid] = __half2float(st.s) * sl2;
        else if (tid < 2 * PA_BN) svs[tid - PA_BN] = __half2float(st.s);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + PA_NW * 32 * j, row = i >> 4, c = i & 15;
            *reinterpret_cast<uint4*>(Ks + row * PA_HD + ((c ^ (row & 7)) << 3)) = st.k[j];
            *reinterpret_cast<uint4*>(Vs + row * PA_HD + ((c ^ (row & 7)) << 3)) = st.v[j];
        }
    }
}

// Fragments (mma m16n8k8, g = lane / 4, tig = lane % 4): a thread's accumulators are rows g and g + 8 of its warp's
// 16 tokens, at keys (S) or dimensions (O) 8 n + 2 tig, + 1. The P fragments of O += P V are S's accumulators.
template <bool KV8>
__global__ void __launch_bounds__(PA_NW * 32, 1) pattn_kernel(const PAArgs a) {
    extern __shared__ __align__(16) unsigned char pa_smem[];
    __half* Ks = reinterpret_cast<__half*>(pa_smem);
    __half* Vs = Ks + PA_BN * PA_HD;
    float* X = reinterpret_cast<float*>(Vs + PA_BN * PA_HD);
    float* sks = X + PA_NW * PA_XC * PA_XS;
    float* svs = sks + PA_BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int lr = lane & 7, lq = lane >> 3;
    const int nblk = (a.T + PA_BM - 1) / PA_BM;
    const int tb = (nblk - 1 - (int)blockIdx.x) * PA_BM;  // the latest tokens (most keys) first
    const int h = blockIdx.y, kvh = h / a.G;
    const int tw = tb + 16 * warp;
    const bool wact = tw < a.T;
    const long long qw = a.pos0 + tw;  // position of the warp's first row
    X += warp * PA_XC * PA_XS;
    const int r0 = min(tw + g, a.T - 1), r1 = min(tw + g + 8, a.T - 1);
    uint32_t qa[16][2], ra[2][2];
    float m0, m1;
    {
        const float* q0 = a.q + ((size_t)r0 * a.nh + h) * PA_HD + 2 * tig;
        const float* q1 = a.q + ((size_t)r1 * a.nh + h) * PA_HD + 2 * tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float2 x0 = *reinterpret_cast<const float2*>(q0 + 8 * s);
            const float2 x1 = *reinterpret_cast<const float2*>(q1 + 8 * s);
            qa[s][0] = pa_h2(x0.x, x0.y);
            qa[s][1] = pa_h2(x1.x, x1.y);
        }
        const float* p0 = a.r + ((size_t)r0 * a.nh + h) * PA_DR + 2 * tig;
        const float* p1 = a.r + ((size_t)r1 * a.nh + h) * PA_DR + 2 * tig;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(p0 + 8 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(p1 + 8 * k);
            ra[k][0] = pa_h2(x0.x, x0.y);
            ra[k][1] = pa_h2(x1.x, x1.y);
        }
        m0 = a.sink[(size_t)r0 * a.nh + h] * PA_LOG2E;
        m1 = a.sink[(size_t)r1 * a.nh + h] * PA_LOG2E;
    }
    const int sp = blockIdx.z;  // split: every split starts at the sink logit, only split 0 counts it
    float l0 = (tig == 0 && sp == 0) ? 1.f : 0.f, l1 = l0;
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    const long long qb0 = a.pos0 + tb, qb1 = a.pos0 + min(tb + PA_BM, a.T) - 1;
    const long long klo = a.full ? a.kbase : max(a.kbase, qb0 - a.W + 1);
    const int nt = (int)((qb1 - klo) / PA_BN) + 1;
    const int it0 = (int)((long long)nt * sp / a.S), it1 = (int)((long long)nt * (sp + 1) / a.S);
    PAStage<KV8> st;
    if (it0 < it1) pa_load<KV8>(st, a, kvh, klo + (long long)it0 * PA_BN - a.kbase);
    for (int it = it0; it < it1; ++it) {
        const long long k0 = klo + (long long)it * PA_BN;
        __syncthreads();  // the previous tile's readers are done
        pa_store<KV8>(st, Ks, Vs, sks, svs, a.sl2);
        __syncthreads();
        if (it + 1 < it1) pa_load<KV8>(st, a, kvh, k0 + PA_BN - a.kbase);
        const long long dmax = qw + 15 - k0, dmin = qw - (k0 + PA_BN - 1);  // query - key positions in this warp
        if (!wact || dmax < 0 || (!a.full && dmin >= a.W)) continue;
        const bool far = a.full && dmin >= a.E;
        const bool edge = dmin < 0 || (a.full ? (!far && dmax >= a.E) : dmax >= a.W);
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {  // S = Q K^T: one ldmatrix gives 4 key groups' fragments of a k-step
#pragma unroll
            for (int n4 = 0; n4 < 8; n4 += 4) {
                uint32_t b[4];
                pa_ldsm4(b, Ks + (8 * (n4 + lq) + lr) * PA_HD + ((k ^ lr) << 3));
#pragma unroll
                for (int q = 0; q < 4; ++q) pa_mma(s[n4 + q], qa[k][0], qa[k][1], b[q]);
            }
        }
        if (far) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float f0 = a.sl2, f1 = a.sl2;
                if (KV8) {
                    const float2 f = *reinterpret_cast<const float2*>(sks + 8 * n + 2 * tig);
                    f0 = f.x;
                    f1 = f.y;
                }
                s[n][0] *= f0;
                s[n][1] *= f1;
                s[n][2] *= f0;
                s[n][3] *= f1;
            }
        } else {
            // bias of (row i, key j) = r_i . pt[D0 + i - j]: per half tile hf (keys 32 hf .. 32 hf + 31; c0 = 32 - 32 hf),
            // C = R x pt[D0 - 63 + c0 + col] for the 48 columns its pairs reach, stored as X[col][row] and read back at
            // col = 63 + i - j - c0
            const int D0 = (int)(qw - k0);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int c0 = hf ? 0 : 32;
#pragma unroll
                for (int m = 0; m < PA_XC / 8; ++m) {
                    const int d = D0 - 63 + c0 + 8 * m + g;
                    const int dc = d < 0 ? 0 : (d >= a.E ? a.E - 1 : d);  // columns out of range are never used
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(a.pt) + (size_t)dc * 4 + tig);
                    float c[4] = {0.f, 0.f, 0.f, 0.f};
                    pa_mma(c, ra[0][0], ra[0][1], b.x);
                    pa_mma(c, ra[1][0], ra[1][1], b.y);
                    float* xc = X + (8 * m + 2 * tig) * PA_XS + g;
                    xc[0] = c[0];
                    xc[PA_XS] = c[1];
                    xc[8] = c[2];
                    xc[PA_XS + 8] = c[3];
                }
                __syncwarp();
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    const int n = 4 * hf + nn;  // keys 8 n .. 8 n + 7 of half hf
                    float f0 = a.sl2, f1 = a.sl2;
                    if (KV8) {
                        const float2 f = *reinterpret_cast<const float2*>(sks + 8 * n + 2 * tig);
                        f0 = f.x;
                        f1 = f.y;
                    }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int cg = 63 - 8 * n + g - 2 * tig - e - c0;
                        float b0 = X[cg * PA_XS + g], b1 = X[(cg + 8) * PA_XS + g + 8];
                        if (edge) {  // per element: causal / window limits (-inf), no bias beyond the extent
                            const int d0 = D0 + g - (8 * n + 2 * tig + e), d1 = d0 + 8;
                            if (a.full) {
                                b0 = d0 < 0 ? -INFINITY : (d0 < a.E ? b0 : 0.f);
                                b1 = d1 < 0 ? -INFINITY : (d1 < a.E ? b1 : 0.f);
                            } else {
                                b0 = (d0 < 0 || d0 >= a.W) ? -INFINITY : b0;
                                b1 = (d1 < 0 || d1 >= a.W) ? -INFINITY : b1;
                            }
                        }
                        const float fk = e ? f1 : f0;
                        s[n][e] = fmaf(s[n][e], fk, b0);
                        s[n][2 + e] = fmaf(s[n][2 + e], fk, b1);
                    }
                }
                __syncwarp();
            }
        }
        // online softmax (log2 domain); m0 / m1 start at the sink logit, so they are always finite
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            mx0 = fmaxf(mx0, fmaxf(s[n][0], s[n][1]));
            mx1 = fmaxf(mx1, fmaxf(s[n][2], s[n][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - n0), al1 = exp2f(m1 - n1);
        m0 = n0;
        m1 = n1;
        uint32_t pa[8][2];
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = exp2f(s[n][0] - n0), p1 = exp2f(s[n][1] - n0);
            const float p2 = exp2f(s[n][2] - n1), p3 = exp2f(s[n][3] - n1);
            ls0 += p0 + p1;
            ls1 += p2 + p3;
            if (KV8) {  // the value scales enter P (as in the decode kernel)
                const float2 v = *reinterpret_cast<const float2*>(svs + 8 * n + 2 * tig);
                pa[n][0] = pa_h2(p0 * v.x, p1 * v.y);
                pa[n][1] = pa_h2(p2 * v.x, p3 * v.y);
            } else {
                pa[n][0] = pa_h2(p0, p1);
                pa[n][1] = pa_h2(p2, p3);
            }
        }
        l0 = fmaf(l0, al0, ls0);
        l1 = fmaf(l1, al1, ls1);
        if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                o[d][0] *= al0;
                o[d][1] *= al0;
                o[d][2] *= al1;
                o[d][3] *= al1;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {  // O += P V: one transposed ldmatrix gives 4 dimension groups of 8 keys
            const __half* vr = Vs + (8 * j + lr) * PA_HD;
#pragma unroll
            for (int d4 = 0; d4 < 16; d4 += 4) {
                uint32_t b[4];
                pa_ldsm4t(b, vr + (((d4 + lq) ^ lr) << 3));
#pragma unroll
                for (int q = 0; q < 4; ++q) pa_mma(o[d4 + q], pa[j][0], pa[j][1], b[q]);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (a.S > 1) {  // partial results of this split
        if (wact) {
            const int t0 = tw + g, t1 = tw + g + 8;
            const size_t base = (size_t)sp * a.T;
            if (t0 < a.T) {
                const size_t row = (base + t0) * a.nh + h;
                float* op = a.po + row * PA_HD + 2 * tig;
#pragma unroll
                for (int d = 0; d < 16; ++d) *reinterpret_cast<float2*>(op + 8 * d) = make_float2(o[d][0], o[d][1]);
                if (tig == 0) {
                    a.pm[row] = m0;
                    a.pl[row] = l0;
                }
            }
            if (t1 < a.T) {
                const size_t row = (base + t1) * a.nh + h;
                float* op = a.po + row * PA_HD + 2 * tig;
#pragma unroll
                for (int d = 0; d < 16; ++d) *reinterpret_cast<float2*>(op + 8 * d) = make_float2(o[d][2], o[d][3]);
                if (tig == 0) {
                    a.pm[row] = m1;
                    a.pl[row] = l1;
                }
            }
        }
        return;
    }
    if (wact) {
        const float i0 = 1.f / l0, i1 = 1.f / l1;
        const int t0 = tw + g, t1 = tw + g + 8;
        if (t0 < a.T) {
            float* op = a.out + ((size_t)t0 * a.nh + h) * PA_HD + 2 * tig;
#pragma unroll
            for (int d = 0; d < 16; ++d) *reinterpret_cast<float2*>(op + 8 * d) = make_float2(o[d][0] * i0, o[d][1] * i0);
        }
        if (t1 < a.T) {
            float* op = a.out + ((size_t)t1 * a.nh + h) * PA_HD + 2 * tig;
#pragma unroll
            for (int d = 0; d < 16; ++d) *reinterpret_cast<float2*>(op + 8 * d) = make_float2(o[d][2] * i1, o[d][3] * i1);
        }
    }
}

// merge the S splits of row (t, h) = blockIdx.x: one thread per dimension
__global__ void pattn_combine_kernel(const float* __restrict__ po, const float* __restrict__ pm,
                                     const float* __restrict__ pl, float* __restrict__ out, int S, int rows) {
    const int row = blockIdx.x, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(size_t)s * rows + row]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < S; ++s) {
        const size_t i = (size_t)s * rows + row;
        const float w = exp2f(pm[i] - M);
        L += pl[i] * w;
        A += po[i * PA_HD + d] * w;
    }
    out[(size_t)row * PA_HD + d] = A / L;
}

// q [T, nh, 128], r [T, nh, 16], sink [T, nh] fp32; pt [E, 16] fp16 (see PAArgs); kc / vc [rows, nkv, 128] fp16 or
// uint8 with ksc / vsc [rows, nkv] fp16 scales (else empty); key row j holds position kbase + j, rows < nkeys valid.
// Token t (position pos0 + t) sees keys at distance 0 <= d (< W for sliding windows), with bias for d < E.
// splits: key-tile splits per block (0: enough for about two waves of blocks when a chunk has few tokens).
torch::Tensor pattn(torch::Tensor q, torch::Tensor r, torch::Tensor sink, torch::Tensor pt, torch::Tensor kc,
    torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, int64_t pos0, int64_t kbase, int64_t nkeys, int64_t full,
    int64_t W, int64_t splits) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kFloat32 && q.dim() == 3 && q.size(2) == PA_HD &&
                q.is_contiguous(), "pattn: q");
    TORCH_CHECK(r.scalar_type() == torch::kFloat32 && r.dim() == 3 && r.size(2) == PA_DR && r.is_contiguous() &&
                r.size(0) == q.size(0) && r.size(1) == q.size(1), "pattn: r");
    TORCH_CHECK(sink.scalar_type() == torch::kFloat32 && sink.is_contiguous() && sink.numel() == q.size(0) * q.size(1),
                "pattn: sink");
    TORCH_CHECK(pt.scalar_type() == torch::kHalf && pt.dim() == 2 && pt.size(1) == PA_DR && pt.is_contiguous(),
                "pattn: pt");
    TORCH_CHECK(kc.dim() == 3 && kc.size(2) == PA_HD && kc.is_contiguous() && vc.is_contiguous() &&
                vc.sizes() == kc.sizes() && vc.scalar_type() == kc.scalar_type(), "pattn: caches");
    const int T = q.size(0), nh = q.size(1), nkv = kc.size(1), E = pt.size(0);
    TORCH_CHECK(nh % nkv == 0 && (full || W <= E) && nkeys <= kc.size(0) && kbase >= 0, "pattn: shapes");
    const bool kv8 = kc.scalar_type() == torch::kUInt8;
    TORCH_CHECK(kv8 || kc.scalar_type() == torch::kHalf, "pattn: cache dtype");
    if (kv8)
        TORCH_CHECK(ksc.scalar_type() == torch::kHalf && vsc.scalar_type() == torch::kHalf &&
                    ksc.numel() == kc.size(0) * nkv && vsc.numel() == kc.size(0) * nkv, "pattn: scales");
    auto out = torch::empty({T, nh, PA_HD}, q.options());
    if (T == 0) return out;
    PAArgs a;
    a.q = q.data_ptr<float>();
    a.r = r.data_ptr<float>();
    a.sink = sink.data_ptr<float>();
    a.pt = reinterpret_cast<const __half*>(pt.data_ptr<at::Half>());
    a.kc = kc.data_ptr();
    a.vc = vc.data_ptr();
    a.ksc = kv8 ? reinterpret_cast<const __half*>(ksc.data_ptr<at::Half>()) : nullptr;
    a.vsc = kv8 ? reinterpret_cast<const __half*>(vsc.data_ptr<at::Half>()) : nullptr;
    a.out = out.data_ptr<float>();
    a.pos0 = pos0;
    a.kbase = kbase;
    a.nkeys = nkeys;
    a.T = T;
    a.nh = nh;
    a.nkv = nkv;
    a.G = nh / nkv;
    a.E = E;
    a.W = (int)W;
    a.full = (int)full;
    a.sl2 = PA_LOG2E / sqrtf((float)PA_HD);
    const int nblk = (T + PA_BM - 1) / PA_BM;
    int S = (int)splits;
    if (S <= 0) {  // one block per SM (shared memory): split the key tiles when there are few blocks
        static int nsm = 0;
        if (!nsm) {
            int dev;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        }
        const long long nb = (long long)nblk * nh;
        const long long tiles = (full ? pos0 + T - kbase : W + PA_BM) / PA_BN + 1;  // the most tiles of a block
        S = 1;
        if (nb < 2 * nsm) {  // fewest waves per unit of work, at least 8 tiles per split
            double best = 1e30;
            for (int s = 1; s <= 16 && s * 8 <= tiles; ++s) {
                const double cost = (double)((nb * s + nsm - 1) / nsm) / s + 0.02 * s;
                if (cost < best) {
                    best = cost;
                    S = s;
                }
            }
        }
    }
    a.S = S;
    torch::Tensor po, pm, pl;
    if (S > 1) {
        po = torch::empty({S, T, nh, PA_HD}, q.options());
        pm = torch::empty({S, T, nh}, q.options());
        pl = torch::empty({S, T, nh}, q.options());
        a.po = po.data_ptr<float>();
        a.pm = pm.data_ptr<float>();
        a.pl = pl.data_ptr<float>();
    } else {
        a.po = a.pm = a.pl = nullptr;
    }
    const dim3 grid(nblk, nh, S);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (kv8) {
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(pattn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM);
            attr = true;
        }
        pattn_kernel<true><<<grid, PA_NW * 32, PA_SMEM, stream>>>(a);
    } else {
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(pattn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM);
            attr = true;
        }
        pattn_kernel<false><<<grid, PA_NW * 32, PA_SMEM, stream>>>(a);
    }
    if (S > 1)
        pattn_combine_kernel<<<T * nh, PA_HD, 0, stream>>>(a.po, a.pm, a.pl, a.out, S, T * nh);
    return out;
}
"""

PATTN_FUNCS = ["pattn"]

# rel_proj^T columns in the order the kernel's B fragments read them: thread tig's (2 tig, 2 tig + 1, 8 + 2 tig,
# 9 + 2 tig) at 4 tig .. 4 tig + 3 (k-steps 0 and 1 of a 16-dimension dot product in one 8-byte load)
PT_PERM = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]
LOG2E = 1.4426950408889634


def pt16(rel_proj):
    """rel_proj [16, E] -> the kernel's [E, 16] fp16 table (log2(e) folded in, columns in PT_PERM order)."""
    import torch
    return (rel_proj.float().t() * LOG2E)[:, PT_PERM].to(torch.float16).contiguous()


class PAttn:
    """The compiled extension and the call from the model's prompt path."""

    def __init__(self, build_root):
        import os

        from torch.utils.cpp_extension import load_inline
        build = build_root + "_pattn"  # one directory per extension
        os.makedirs(build, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        self.ext = load_inline(name="inkling_tp_pattn", cpp_sources=PATTN_CPP, cuda_sources=PATTN_CUDA,
                               functions=PATTN_FUNCS, build_directory=build,
                               extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=False)

    def __call__(self, q, r, sink, pt, K, V, ks, vs, pos0, kbase, nkeys, full, W, splits=0):
        """Attention of a prompt chunk: q [T, nh, 128], r [T, nh, 16], sink [T, nh] (fp32), pt = pt16(rel_proj); keys
        K / V [rows, nkv, 128] (fp16, or uint8 codes with fp16 scales ks / vs [rows, nkv]), row j at position
        kbase + j, rows < nkeys valid -> [T, nh, 128] fp32. splits: key-tile splits per block (0: automatic)."""
        import torch
        e = K.new_empty(0, dtype=torch.float16)
        return self.ext.pattn(q.float().contiguous(), r.float().contiguous(), sink.float().contiguous(), pt, K, V,
                              e if ks is None else ks, e if vs is None else vs, int(pos0), int(kbase), int(nkeys),
                              int(full), int(W), int(splits))
