"""int8 tensor-core matmuls for the prompt path's dense projections (an extension of its own).

y[m, n] = sx[m] * sum_g sw[n, g] * sum_{k in group g} xi[m, k] * (q[n, k] - 128)
  x  -> xi, sx: the activations rounded to int8 with one scale per token (max |x| / 127), by i8_quant;
  q, sw: the weights' existing int8 copies (Model.enable_w8: codes q + 128, one fp16 scale per 64 inputs of a row),
         i.e. exactly the weights the prompt path already multiplies (it dequantizes these to fp16);
so the only new rounding is that of the activations. The 64 products of a group are summed exactly in int32 by four
mma.sync m8n8k16 s8 steps (twice the T4's fp16 tensor rate), then scaled into fp32: int32 -> float with the
magic-number trick (two full-rate operations instead of a quarter-rate conversion) and one FMA.

Tiles: 128 x 128 outputs per block, 8 warps of 64 x 32 (8 x 4 m8n8k16 tiles), k-tiles of one 64-wide group; A and
B tiles in shared memory as 64-byte rows with XOR-swizzled 16-byte chunks (conflict-free ldmatrix, whose b16 view
hands every thread exactly the 4 int8 of its m8n8k16 fragment); the next group's loads are in flight in registers.
Weight codes become signed int8 (c ^ 0x80 = c - 128) when stored to shared memory.
"""
from __future__ import annotations

I8_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> i8_quant(torch::Tensor x, int64_t group);
torch::Tensor i8_gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b, torch::Tensor sb);
"""

I8_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define IG_BM 128
#define IG_BN 128
#define IG_BK 64
#define IG_THREADS 256
#define IG_GROUP_M 8   // blocks run in groups of 8 row tiles: a wave's A and B tiles stay in L2

__device__ __forceinline__ float ig_f(float v) { return v; }
__device__ __forceinline__ float ig_f(__half v) { return __half2float(v); }

// one warp per row: s = max |x| / 127, q = round(x / s), over the whole row (group 0) or per 64 columns (group 64,
// two columns per lane: scales [M, K / 64])
template <typename T>
__global__ void i8_quant_kernel(const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int M, int K,
                                int group) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= M) return;
    const T* xr = x + (size_t)row * K;
    int8_t* qr = q + (size_t)row * K;
    if (group == 0) {
        float mx = 0.f;
        for (int i = lane; i < K; i += 32) mx = fmaxf(mx, fabsf(ig_f(xr[i])));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float inv = mx > 0.f ? 127.f / mx : 0.f;
        if (lane == 0) s[row] = mx / 127.f;
        for (int i = lane; i < K; i += 32) {
            const int v = __float2int_rn(ig_f(xr[i]) * inv);
            qr[i] = (int8_t)max(-127, min(127, v));
        }
    } else {
        for (int g = 0; g < K / 64; ++g) {
            const float a = ig_f(xr[64 * g + 2 * lane]), b = ig_f(xr[64 * g + 2 * lane + 1]);
            float mx = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float inv = mx > 0.f ? 127.f / mx : 0.f;
            if (lane == 0) s[(size_t)row * (K / 64) + g] = mx / 127.f;
            qr[64 * g + 2 * lane] = (int8_t)max(-127, min(127, __float2int_rn(a * inv)));
            qr[64 * g + 2 * lane + 1] = (int8_t)max(-127, min(127, __float2int_rn(b * inv)));
        }
    }
}

__device__ __forceinline__ void ig_ldsm4(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ig_mma(int* c, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
// byte offset of 16-byte chunk c of shared row r (64-byte rows): 8 consecutive rows of one chunk hit distinct banks
__device__ __forceinline__ int ig_off(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

// AG: activation scales per (token, 64-column group) [M, K / 64] instead of per token [M]
template <bool AG>
__global__ void __launch_bounds__(IG_THREADS, 1) i8gemm_kernel(
        const int8_t* __restrict__ A, const float* __restrict__ sa, const uint8_t* __restrict__ B,
        const __half* __restrict__ sb, float* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) uint8_t As[IG_BM * IG_BK];
    __shared__ __align__(16) uint8_t Bs[IG_BN * IG_BK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: rows 64 wm .. + 63, columns 32 wn .. + 31
    int bm, bn;
    {
        const int nbm = (M + IG_BM - 1) / IG_BM, nbn = (N + IG_BN - 1) / IG_BN, pid = blockIdx.x;
        const int group = pid / (IG_GROUP_M * nbn), first = group * IG_GROUP_M;
        const int gsize = min(nbm - first, IG_GROUP_M);
        bm = first + (pid % (IG_GROUP_M * nbn)) % gsize;
        bn = (pid % (IG_GROUP_M * nbn)) / gsize;
    }
    const int m0 = bm * IG_BM, n0 = bn * IG_BN;
    const int G = K / IG_BK;
    uint4 ra[2], rb[2];
    auto load = [&](int g) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + IG_THREADS * j, row = idx >> 2, ch = idx & 3;
            const int m = m0 + row, n = n0 + row;
            ra[j] = m < M ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)m * K + (size_t)g * IG_BK) + ch)
                          : make_uint4(0u, 0u, 0u, 0u);
            rb[j] = n < N ? __ldg(reinterpret_cast<const uint4*>(B + (size_t)n * K + (size_t)g * IG_BK) + ch)
                          : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
    };
    float acc[8][4][2];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = 0.f;
    load(0);
    for (int g = 0; g < G; ++g) {
        __syncthreads();  // the previous group's ldmatrix reads are done
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + IG_THREADS * j, row = idx >> 2, ch = idx & 3;
            *reinterpret_cast<uint4*>(As + ig_off(row, ch)) = ra[j];
            uint4 v = rb[j];
            v.x ^= 0x80808080u;
            v.y ^= 0x80808080u;
            v.z ^= 0x80808080u;
            v.w ^= 0x80808080u;
            *reinterpret_cast<uint4*>(Bs + ig_off(row, ch)) = v;
        }
        __syncthreads();
        if (g + 1 < G) load(g + 1);
        int ci[8][4][2];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) ci[i][j][0] = ci[i][j][1] = 0;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[8], bf[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) ig_ldsm4(af + 4 * h, As + ig_off(wm * 64 + 8 * (4 * h + (lane >> 3)) + (lane & 7), ks));
            ig_ldsm4(bf, Bs + ig_off(wn * 32 + 8 * (lane >> 3) + (lane & 7), ks));
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ig_mma(ci[i][j], af[i], bf[j]);
        }
        float s[4][2], ag[8];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int n = n0 + wn * 32 + 8 * j + 2 * (lane & 3) + e;
                s[j][e] = n < N ? __half2float(__ldg(sb + (size_t)n * G + g)) : 0.f;
            }
        if (AG) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + wm * 64 + 8 * i + (lane >> 2);
                ag[i] = m < M ? __ldg(sa + (size_t)m * G + g) : 0.f;
            }
        }
        // |sum| <= 64 * 127 * 127 < 2^22: (bits + 0x4B400000) as float = 12582912 + sum exactly
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    acc[i][j][e] = fmaf(AG ? ag[i] * s[j][e] : s[j][e],
                                        __int_as_float(ci[i][j][e] + 0x4B400000) - 12582912.f, acc[i][j][e]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + wm * 64 + 8 * i + (lane >> 2);
        if (m >= M) continue;
        const float am = AG ? 1.f : sa[m];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + wn * 32 + 8 * j + 2 * (lane & 3);
            float* cp = C + (size_t)m * N + n;
            if (n + 1 < N && (N & 1) == 0) {
                *reinterpret_cast<float2*>(cp) = make_float2(acc[i][j][0] * am, acc[i][j][1] * am);
            } else {
                if (n < N) cp[0] = acc[i][j][0] * am;
                if (n + 1 < N) cp[1] = acc[i][j][1] * am;
            }
        }
    }
}

std::vector<torch::Tensor> i8_quant(torch::Tensor x, int64_t group) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "i8_quant: x");
    const int M = x.size(0), K = x.size(1);
    TORCH_CHECK(group == 0 || (group == 64 && K % 64 == 0), "i8_quant: group");
    auto q = torch::empty({M, K}, x.options().dtype(torch::kInt8));
    auto s = group ? torch::empty({M, K / 64}, x.options().dtype(torch::kFloat32))
                   : torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto st = at::cuda::getCurrentCUDAStream();
    const int blocks = (M + 7) / 8;
    if (x.scalar_type() == torch::kFloat32)
        i8_quant_kernel<float><<<blocks, 256, 0, st>>>(x.data_ptr<float>(), q.data_ptr<int8_t>(), s.data_ptr<float>(),
                                                       M, K, (int)group);
    else
        i8_quant_kernel<__half><<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                                                        q.data_ptr<int8_t>(), s.data_ptr<float>(), M, K, (int)group);
    return {q, s};
}

// a int8 [M, K], sa fp32 [M]; b uint8 [N, K] (codes q + 128), sb fp16 [N, K / 64] -> fp32 [M, N]
torch::Tensor i8_gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b, torch::Tensor sb) {
    TORCH_CHECK(a.scalar_type() == torch::kInt8 && b.scalar_type() == torch::kUInt8 && sa.scalar_type() == torch::kFloat32
                && sb.scalar_type() == torch::kHalf, "i8_gemm: dtypes");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && sb.is_contiguous() && sa.is_contiguous(), "i8_gemm: layout");
    const int M = a.size(0), K = a.size(1), N = b.size(0);
    TORCH_CHECK(b.size(1) == K && K % IG_BK == 0 && sb.size(0) == N && sb.size(1) == K / IG_BK, "i8_gemm: shapes");
    auto c = torch::empty({M, N}, a.options().dtype(torch::kFloat32));
    if (M == 0 || N == 0) return c;
    const int grid = ((N + IG_BN - 1) / IG_BN) * ((M + IG_BM - 1) / IG_BM);
    const bool ag = sa.dim() == 2;
    TORCH_CHECK(ag ? (sa.size(0) == M && sa.size(1) == K / IG_BK) : sa.numel() == M, "i8_gemm: activation scales");
    auto st = at::cuda::getCurrentCUDAStream();
    if (ag)
        i8gemm_kernel<true><<<grid, IG_THREADS, 0, st>>>(a.data_ptr<int8_t>(), sa.data_ptr<float>(), b.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(sb.data_ptr<at::Half>()), c.data_ptr<float>(), M, N, K);
    else
        i8gemm_kernel<false><<<grid, IG_THREADS, 0, st>>>(a.data_ptr<int8_t>(), sa.data_ptr<float>(), b.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(sb.data_ptr<at::Half>()), c.data_ptr<float>(), M, N, K);
    return c;
}
"""

I8_FUNCS = ["i8_quant", "i8_gemm"]


class I8Gemm:
    """The compiled extension: linear(x, q, sw) = x @ dequant(q, sw)^T with int8 activations and tensor cores."""

    def __init__(self, build_root):
        import os

        from torch.utils.cpp_extension import load_inline
        build = build_root + "_i8gemm"
        os.makedirs(build, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        self.ext = load_inline(name="inkling_tp_i8gemm", cpp_sources=I8_CPP, cuda_sources=I8_CUDA, functions=I8_FUNCS,
                               build_directory=build, extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                               verbose=False)
        self.group = int(os.environ.get("INKLING_I8_GROUP", "64"))

    group = 64  # activation scales: 64 one per token and 64 columns (default), 0 one per token (INKLING_I8_GROUP)

    def linear(self, x, q, sw):
        """x [M, K] (fp32 / fp16), q uint8 [N, K], sw fp16 [N, K / 64] -> fp32 [M, N]."""
        xi, sx = self.ext.i8_quant(x.contiguous(), self.group)
        return self.ext.i8_gemm(xi, sx, q, sw)
