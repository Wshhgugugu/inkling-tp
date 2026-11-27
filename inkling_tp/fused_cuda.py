"""CUDA source of the fused decode step (see fused.py). Compiled into the same extension as cuda_ops, after it, so it
reuses its helpers (warp_sum, e2m1x2, e4m3x2, chunk_dot, the MoE down kernel, the attention kernels).

Kernels per layer application: pre (1 block: all-reduce of the previous MoE output, mlp short conv and residual, block
attention residual, input norms or message-gate inputs), [gate1, gate2, norm16 when the layer gets loop messages],
gemv (q/k/v), qkv_post (clips, rel bias, k/v short convs, KV cache write), attn + combine (with the sigmoid gate),
gemv (wo), post (1 block: all-reduce, attn short conv, residual, block attention residual, mlp norm or gate inputs),
[gate1, gate2, norm16], gemv (router), moe gate/up (with top-k) and moe down.

Every kernel is deterministic (fixed reduction orders), so the computations replicated on both ranks stay identical.
Pointers arrive as int64 lists; the order is documented at each wrapper and mirrored in fused.py.
"""

FUSED_CPP = r"""
void f_pre(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_norm16(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_gate1(std::vector<int64_t> P, std::vector<int64_t> I);
void f_gate2(std::vector<int64_t> P, std::vector<int64_t> I);
void f_gemv(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_qkv_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_attn(std::vector<int64_t> P, std::vector<int64_t> I);
void f_moe(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void f_msgs(std::vector<int64_t> P, std::vector<int64_t> I);
"""

FUSED_FUNCS = ["f_pre", "f_post", "f_norm16", "f_gate1", "f_gate2", "f_gemv", "f_qkv_post", "f_attn", "f_moe",
               "f_msgs"]

FUSED_CUDA = r"""
// ==================================================================================================== fused decode
#define FH 2304   // hidden size of this build
#define FT 1024   // threads of the single-block kernels

__device__ __forceinline__ float r16(float v) { return __half2float(__float2half_rn(v)); }

// 8 fp16 weights . 8 floats (x 16-byte aligned)
__device__ __forceinline__ float dot8h(const uint4 w, const float* x) {
    const float4 xa = reinterpret_cast<const float4*>(x)[0], xb = reinterpret_cast<const float4*>(x)[1];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
    return f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
}

// Block-wide sums of NV values; every thread gets the totals. red: shared, >= 33 * NV floats. Fixed order.
template <int NV>
__device__ __forceinline__ void block_sum(float (&v)[NV], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = warp_sum(v[k]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) red[k * 32 + warp] = v[k];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            float s = lane < nw ? red[k * 32 + lane] : 0.f;
            s = warp_sum(s);
            if (lane == 0) red[32 * NV + k] = s;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = red[32 * NV + k];
}

struct ARArgs {
    unsigned long long* flags;
    float* data;
    long long cap;
    int rank;
    int64_t* counter;
};

// Two-rank all-reduce of FH floats inside one block (same protocol and buffers as ar_kernel in cuda_ops).
// out = x + peer's x, computed as a + b on both ranks, so both get identical values.
__device__ void block_allreduce(const float* __restrict__ x, float* out, const ARArgs& a) {
    __shared__ unsigned long long s_seq;
    if (threadIdx.x == 0) {
        const unsigned long long sq = (unsigned long long)a.counter[0] + 1ull;
        a.counter[0] = (int64_t)sq;
        s_seq = sq;
    }
    __syncthreads();
    const unsigned long long sq = s_seq;
    const int b = (int)(sq & 1ull), other = 1 - a.rank;
    float* mine = a.data + ((long long)(b * 2 + a.rank)) * a.cap;
    const float* theirs = a.data + ((long long)(b * 2 + other)) * a.cap;
    for (int i = threadIdx.x; i < FH / 4; i += blockDim.x) st_vol4(mine + 4 * i, reinterpret_cast<const float4*>(x)[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned long long* f = a.flags;
        f[(a.rank * 2 + b) * 16] = sq;
        __threadfence_system();
        while (f[(other * 2 + b) * 16] < sq) {
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < FH / 4; i += blockDim.x)
        reinterpret_cast<float4*>(out)[i] = add4(reinterpret_cast<const float4*>(x)[i], ld_vol4(theirs + 4 * i));
    __syncthreads();
}

// Block attention residual (one block): V = (vecs[0..ng), loc); for each query q:
// out[q] = sum_v softmax_v(<V_v / rms(V_v), Q_q> / sqrt(H)) * V_v / rms(V_v)   (Model: attn_res(stack_norm(V), Q))
__device__ void attn_res_block(const float* const* vecs, int ng, const float* loc, const float* __restrict__ Q,
                               int nq, float (*out)[FH], float* red) {
    const int tid = threadIdx.x, n = ng + 1;
    float acc[24];  // [v]: sum of squares of vector v (v < 6); [6 + 3v + q]: <V_v, Q_q>
#pragma unroll
    for (int k = 0; k < 24; ++k) acc[k] = 0.f;
    for (int i = tid; i < FH; i += blockDim.x) {
        float qv[3];
#pragma unroll
        for (int q = 0; q < 3; ++q) qv[q] = q < nq ? Q[q * FH + i] : 0.f;
#pragma unroll
        for (int v = 0; v < 6; ++v) {
            if (v < n) {
                const float val = v < ng ? vecs[v][i] : loc[i];
                acc[v] += val * val;
#pragma unroll
                for (int q = 0; q < 3; ++q) acc[6 + 3 * v + q] += val * qv[q];
            }
        }
    }
    block_sum<24>(acc, red);
    __shared__ float coef[3][6];
    if (tid < nq) {
        const int q = tid;
        float lg[6], rv[6], mx = -INFINITY;
#pragma unroll
        for (int v = 0; v < 6; ++v) {
            rv[v] = rsqrtf(acc[v] / FH + 1e-6f);
            lg[v] = v < n ? acc[6 + 3 * v + q] * rv[v] * (1.f / 48.f) : -INFINITY;  // H ** -0.5 = 1/48
            mx = fmaxf(mx, lg[v]);
        }
        float s = 0.f;
#pragma unroll
        for (int v = 0; v < 6; ++v) {
            lg[v] = v < n ? __expf(lg[v] - mx) : 0.f;
            s += lg[v];
        }
#pragma unroll
        for (int v = 0; v < 6; ++v) coef[q][v] = lg[v] / s * rv[v];
    }
    __syncthreads();
    for (int i = tid; i < FH; i += blockDim.x) {
        float val[6];
#pragma unroll
        for (int v = 0; v < 6; ++v) val[v] = v < n ? (v < ng ? vecs[v][i] : loc[i]) : 0.f;
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            if (q < nq) {
                float o = 0.f;
#pragma unroll
                for (int v = 0; v < 6; ++v)
                    if (v < n) o += coef[q][v] * val[v];
                out[q][i] = o;
            }
        }
    }
    __syncthreads();
}

// static short conv (tap 3 = current) + residual, scaled: ((s0 w0 + s1 w1) + s2 w2) + v w3, then (. + v) / sqrt(5);
// the state shifts by one token
__device__ __forceinline__ float sconv(float* st, int stride, int c, const float4 w, float v) {
    const float s0 = st[c], s1 = st[stride + c], s2 = st[2 * stride + c];
    st[c] = s1;
    st[stride + c] = s2;
    st[2 * stride + c] = v;
    return ((((s0 * w.x + s1 * w.y) + s2 * w.z) + v * w.w) + v) * 0.4472135954999579f;
}

// ------------------------------------------------------------------------------------------------ pre (1 block)
struct PreArgs {
    const float* fin_part; const float* fin_conv_w; float* fin_conv_state; const float* fin_resid;
    const float* src_x; const __half* embed; const int64_t* tok; const float* embed_norm;
    float* x; float* save0; float* save1;
    const float* vecs[5]; const float* Q;
    const float* norm[3]; float* xn[3];
    const float* mvec[3]; float* gin[3]; float* hbuf[3];
    ARArgs ar;
    int ng, first, fin_only, nq, mode, ngate;
    float eps;
};

__global__ void __launch_bounds__(FT) pre_kernel(const PreArgs p) {
    __shared__ __align__(16) float xs[FH];
    __shared__ __align__(16) float av[3][FH];
    __shared__ float red[33 * 24];
    const int tid = threadIdx.x;
    // ---- the layer input x: finish the previous layer, or the embedding, or a copy
    if (p.fin_part != nullptr) {
        block_allreduce(p.fin_part, xs, p.ar);
        for (int i = tid; i < FH; i += FT) {
            const float y = sconv(p.fin_conv_state, FH, i, reinterpret_cast<const float4*>(p.fin_conv_w)[i], xs[i]);
            const float xv = p.fin_resid[i] + y;
            xs[i] = xv;
            p.x[i] = xv;
        }
    } else if (p.embed != nullptr) {
        const long long t = (long long)p.tok[0];
        float ss[1] = {0.f};
        for (int i = tid; i < FH; i += FT) {
            const float e = __half2float(p.embed[t * FH + i]);
            xs[i] = e;
            ss[0] += e * e;
        }
        block_sum<1>(ss, red);
        const float r = rsqrtf(ss[0] / FH + p.eps);
        for (int i = tid; i < FH; i += FT) {
            const float xv = xs[i] * r * p.embed_norm[i];
            xs[i] = xv;
            p.x[i] = xv;
        }
    } else {
        const float* src = p.src_x != nullptr ? p.src_x : p.x;
        for (int i = tid; i < FH; i += FT) {
            const float xv = src[i];
            xs[i] = xv;
            if (p.src_x != nullptr) p.x[i] = xv;
        }
    }
    for (int i = tid; i < FH; i += FT) {
        if (p.save0 != nullptr) p.save0[i] = xs[i];
        if (p.save1 != nullptr) p.save1[i] = xs[i];
    }
    __syncthreads();
    if (p.fin_only) return;
    // ---- a = block attention residual over (states, x), or x itself in layer 0
    if (p.first) {
        for (int i = tid; i < FH; i += FT) av[0][i] = xs[i];
        __syncthreads();
    } else {
        attn_res_block(p.vecs, p.ng, xs, p.Q, p.nq, av, red);
    }
    if (p.mode == 0) {  // xn[q] = fp16(rms(a_q) * norm_q)
        float ss[3] = {0.f, 0.f, 0.f};
        for (int i = tid; i < FH; i += FT) {
#pragma unroll
            for (int q = 0; q < 3; ++q)
                if (q < p.nq) ss[q] += av[q][i] * av[q][i];
        }
        block_sum<3>(ss, red);
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            if (q < p.nq) {
                const float r = rsqrtf(ss[q] / FH + p.eps);
                for (int i = tid; i < FH; i += FT) p.xn[q][i] = r16(av[q][i] * r * p.norm[q][i]);
            }
        }
    } else {  // message gates g: h = a_g (or the one a), m = mvec[g]; gin = fp16([rms(h), rms(m)]), hbuf = h
        float ss[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = tid; i < FH; i += FT) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                if (g < p.ngate) {
                    const float h = av[g < p.nq ? g : 0][i], m = p.mvec[g][i];
                    ss[2 * g] += h * h;
                    ss[2 * g + 1] += m * m;
                }
            }
        }
        block_sum<6>(ss, red);
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            if (g < p.ngate) {
                const float rh = rsqrtf(ss[2 * g] / FH + p.eps), rm = rsqrtf(ss[2 * g + 1] / FH + p.eps);
                for (int i = tid; i < FH; i += FT) {
                    const float h = av[g < p.nq ? g : 0][i], m = p.mvec[g][i];
                    p.gin[g][i] = r16(h * rh);
                    p.gin[g][FH + i] = r16(m * rm);
                    p.hbuf[g][i] = h;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ post (1 block)
struct PostArgs {
    const float* part; const float* conv_w; float* conv_state; const float* x; float* resid;
    const float* vecs[5]; const float* Q;
    const float* norm; float* x16;
    const float* mvec; float* gin; float* hbuf;
    ARArgs ar;
    int boundary, ng, mode;
    float eps;
};

__global__ void __launch_bounds__(FT) post_kernel(const PostArgs p) {
    __shared__ __align__(16) float rs[FH];
    __shared__ __align__(16) float mv[1][FH];
    __shared__ float red[33 * 24];
    const int tid = threadIdx.x;
    block_allreduce(p.part, rs, p.ar);
    for (int i = tid; i < FH; i += FT) {
        const float h = sconv(p.conv_state, FH, i, reinterpret_cast<const float4*>(p.conv_w)[i], rs[i]);
        const float r = p.boundary ? h : p.x[i] + h;
        rs[i] = r;
        p.resid[i] = r;
    }
    __syncthreads();
    attn_res_block(p.vecs, p.ng, rs, p.Q, 1, mv, red);
    if (p.mode == 0) {
        float ss[1] = {0.f};
        for (int i = tid; i < FH; i += FT) ss[0] += mv[0][i] * mv[0][i];
        block_sum<1>(ss, red);
        const float r = rsqrtf(ss[0] / FH + p.eps);
        for (int i = tid; i < FH; i += FT) p.x16[i] = r16(mv[0][i] * r * p.norm[i]);
    } else {
        float ss[2] = {0.f, 0.f};
        for (int i = tid; i < FH; i += FT) {
            const float m = mv[0][i], g = p.mvec[i];
            ss[0] += m * m;
            ss[1] += g * g;
        }
        block_sum<2>(ss, red);
        const float rh = rsqrtf(ss[0] / FH + p.eps), rm = rsqrtf(ss[1] / FH + p.eps);
        for (int i = tid; i < FH; i += FT) {
            const float m = mv[0][i], g = p.mvec[i];
            p.gin[i] = r16(m * rh);
            p.gin[FH + i] = r16(g * rm);
            p.hbuf[i] = m;
        }
    }
}

// ------------------------------------------------------------------------------------------------ norm16 (1 block)
struct NormArgs { const float* in[3]; const float* w[3]; float* out[3]; int n; float eps; };

__global__ void __launch_bounds__(FT) norm16_kernel(const NormArgs p) {
    __shared__ float red[33 * 3];
    float ss[3] = {0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < FH; i += FT) {
#pragma unroll
        for (int v = 0; v < 3; ++v)
            if (v < p.n) ss[v] += p.in[v][i] * p.in[v][i];
    }
    block_sum<3>(ss, red);
#pragma unroll
    for (int v = 0; v < 3; ++v) {
        if (v < p.n) {
            const float r = rsqrtf(ss[v] / FH + p.eps);
            for (int i = threadIdx.x; i < FH; i += FT) p.out[v][i] = r16(p.in[v][i] * r * p.w[v][i]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ message gates
// gate1: gd[g] = fp16(down_g @ gin_g), down [64, 2H] fp16. grid (8, ng), warp per row.
struct Gate1Args { const float* gin[3]; const __half* W[3]; float* out[3]; };

__global__ void __launch_bounds__(256) gate1_kernel(const Gate1Args p) {
    constexpr int K = 2 * FH, KC = K / 256;
    __shared__ __align__(16) float xs[K];
    const int g = blockIdx.y;
    for (int i = threadIdx.x; i < K / 4; i += 256)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(p.gin[g])[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    const uint4* Wr = reinterpret_cast<const uint4*>(p.W[g] + (size_t)r * K);
    uint4 w[KC];
#pragma unroll
    for (int i = 0; i < KC; ++i) w[i] = __ldg(Wr + lane + 32 * i);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < KC; ++i) acc += dot8h(w[i], xs + (lane + 32 * i) * 8);
    acc = warp_sum(acc);
    if (lane == 0) p.out[g][r] = r16(acc);
}

// gate2: out_g = (1 - tanh(F_g gd_g)) * h_g + tanh(G_g gd_g) * m_g, F/G [H, 64] fp16. grid (H / 256, ng).
struct Gate2Args { const float* gd[3]; const __half* F[3]; const __half* G[3]; const float* h[3]; const float* m[3];
                   float* out[3]; };

__global__ void __launch_bounds__(256) gate2_kernel(const Gate2Args p) {
    __shared__ __align__(16) float gd[64];
    const int g = blockIdx.y;
    if (threadIdx.x < 64) gd[threadIdx.x] = p.gd[g][threadIdx.x];
    __syncthreads();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const uint4* fr = reinterpret_cast<const uint4*>(p.F[g] + (size_t)c * 64);
    const uint4* gr = reinterpret_cast<const uint4*>(p.G[g] + (size_t)c * 64);
    uint4 wf[8], wg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wf[i] = __ldg(fr + i);
        wg[i] = __ldg(gr + i);
    }
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a += dot8h(wf[i], gd + 8 * i);
        b += dot8h(wg[i], gd + 8 * i);
    }
    p.out[g][c] = (1.f - tanhf(a)) * p.h[g][c] + tanhf(b) * p.m[g][c];
}

// ------------------------------------------------------------------------------------------------ GEMV
// y_s = W_s @ fp16(x_s) for up to 3 segments, fp16 weights, fp32 accumulation; output optionally rounded to fp16
// (like F.linear in fp16) and softcapped. Each block works on RB consecutive rows of one segment (blk0 = first block of
// each segment), so it stages only that segment's x. Warps take RPW rows at a time; lanes own 8-wide columns. The
// first rows' weight loads are issued before x is staged. With `counter` set (router), the last block to finish picks
// the top-k experts from the logits.
struct GemvArgs { const __half* W[3]; const float* x[3]; float* y[3]; int rows[3]; int blk0[3]; int round_out;
                  float softcap; const float* bias; int64_t* ids; float* wts; int* counter; int topk;
                  float route_scale; const __half* SC[3]; };

// 8 int8 weights (stored q + 128, see engine.quant8) . 8 floats (x 16-byte aligned), times the group scale s.
// float(0x4B0000uu) = 2^23 + u exactly, so subtracting 2^23 + 128 gives q.
__device__ __forceinline__ float dot8q(const uint2 w, const float s, const float* x) {
    const float4 xa = reinterpret_cast<const float4*>(x)[0], xb = reinterpret_cast<const float4*>(x)[1];
    const float k = 8388736.f;
    const float w0 = __int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7650)) - k;
    const float w1 = __int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7651)) - k;
    const float w2 = __int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7652)) - k;
    const float w3 = __int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7653)) - k;
    const float w4 = __int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7650)) - k;
    const float w5 = __int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7651)) - k;
    const float w6 = __int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7652)) - k;
    const float w7 = __int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7653)) - k;
    return s * (w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w);
}

__device__ void topk128(const float* __restrict__ logit, const float* __restrict__ bias, int k, float route_scale,
                        int64_t* ids, float* w);

// Persistent int8 GEMV (K = 2304: q/k/v, logits; one block per SM): every warp takes rows w, w + NW, ... of the
// virtual row space of up to 3 segments (row offsets in a.blk0; each segment's x staged in shared memory) and
// keeps the next row's weights in flight while it computes the current one. No tail of partly filled waves: 12-15%
// faster than gemv_w8_kernel (blocks of 32 rows) on q/k/v and 11% on the logits.
template <int KC> struct Row8 { uint2 w[KC]; __half s[KC]; };  // scales fp16 until used (no wait at the load)

template <int KC>
__device__ __forceinline__ void row8_load(Row8<KC>& R, const GemvArgs& a, int vr, int total) {
    if (vr >= total) return;
    const int sg = vr >= a.blk0[2] ? 2 : (vr >= a.blk0[1] ? 1 : 0);
    const int r = vr - (sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : 0));
    const uint8_t* W = reinterpret_cast<const uint8_t*>(sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]));
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const int lane = threadIdx.x & 31;
    const uint2* Wr = reinterpret_cast<const uint2*>(W + (size_t)r * (KC * 256));
#pragma unroll
    for (int i = 0; i < KC; ++i) {
        R.w[i] = __ldg(Wr + lane + 32 * i);
        R.s[i] = __ldg(SC + (size_t)r * (KC * 4) + ((lane + 32 * i) >> 3));
    }
}

template <int KC>
__device__ __forceinline__ void row8_dot(const Row8<KC>& R, const GemvArgs& a, int vr, const float* xs) {
    const int sg = vr >= a.blk0[2] ? 2 : (vr >= a.blk0[1] ? 1 : 0);
    const int r = vr - (sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : 0));
    const int lane = threadIdx.x & 31;
    const float* x = xs + sg * (KC * 256);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < KC; ++i) acc += dot8q(R.w[i], __half2float(R.s[i]), x + (lane + 32 * i) * 8);
    acc = warp_sum(acc);
    if (lane == 0) {
        if (a.round_out) acc = r16(acc);
        if (a.softcap > 0.f) acc = tanhf(acc / a.softcap) * a.softcap;
        (sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]))[r] = acc;
    }
}

template <int KC>
__global__ void __launch_bounds__(256) gemv8p_kernel(const GemvArgs a, int total, int nseg) {
    constexpr int K = KC * 256;
    extern __shared__ __align__(16) float xs[];
    const int NW = gridDim.x * 8;
    int vr = blockIdx.x * 8 + (threadIdx.x >> 5);
    Row8<KC> A, B;
    row8_load<KC>(A, a, vr, total);  // the first rows' loads go out before x is staged
    row8_load<KC>(B, a, vr + NW, total);
    for (int s = 0; s < nseg; ++s) {
        const float* x = s == 2 ? a.x[2] : (s == 1 ? a.x[1] : a.x[0]);
        for (int i = threadIdx.x; i < K / 4; i += 256) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
            reinterpret_cast<float4*>(xs + s * K)[i] = v;
        }
    }
    __syncthreads();
    for (; vr < total; vr += 2 * NW) {
        row8_dot<KC>(A, a, vr, xs);
        row8_load<KC>(A, a, vr + 2 * NW, total);
        if (vr + NW < total) {
            row8_dot<KC>(B, a, vr + NW, xs);
            row8_load<KC>(B, a, vr + 3 * NW, total);
        }
    }
}

template <int KC, int RPW, int RB>
__global__ void __launch_bounds__(256) gemv_kernel(const GemvArgs a) {
    constexpr int K = KC * 256;
    __shared__ __align__(16) float xs[K];
    __shared__ int s_last;
    const int b = blockIdx.x;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const __half* W = sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r0 = r_beg + warp * RPW;
    uint4 w[RPW][KC];
#pragma unroll
    for (int t = 0; t < RPW; ++t) {
        const uint4* Wr = reinterpret_cast<const uint4*>(W + (size_t)min(r0 + t, rows - 1) * K);
#pragma unroll
        for (int i = 0; i < KC; ++i) w[t][i] = __ldg(Wr + lane + 32 * i);
    }
    for (int i = threadIdx.x; i < K / 4; i += 256) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
        reinterpret_cast<float4*>(xs)[i] = v;
    }
    __syncthreads();
    while (r0 < r_end) {
#pragma unroll
        for (int t = 0; t < RPW; ++t) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < KC; ++i) acc += dot8h(w[t][i], xs + (lane + 32 * i) * 8);
            acc = warp_sum(acc);
            if (lane == 0 && r0 + t < r_end) {
                if (a.round_out) acc = r16(acc);
                if (a.softcap > 0.f) acc = tanhf(acc / a.softcap) * a.softcap;
                y[r0 + t] = acc;
            }
        }
        r0 += 8 * RPW;
        if (r0 >= r_end) break;
#pragma unroll
        for (int t = 0; t < RPW; ++t) {
            const uint4* Wr = reinterpret_cast<const uint4*>(W + (size_t)min(r0 + t, rows - 1) * K);
#pragma unroll
            for (int i = 0; i < KC; ++i) w[t][i] = __ldg(Wr + lane + 32 * i);
        }
    }
    if (a.counter != nullptr) {  // router: the last block selects the experts
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) s_last = atomicAdd(a.counter, 1) == (int)gridDim.x - 1;
        __syncthreads();
        if (s_last) {
            __threadfence();
            if (warp == 0) topk128(a.y[0], a.bias, a.topk, a.route_scale, a.ids, a.wts);
            if (threadIdx.x == 0) *a.counter = 0;  // ready for the next step (graph replay)
        }
    }
}

// gemv_kernel with int8 weights (W: uint8 rows of K, SC: fp16 scales [rows, K / 64]); lanes keep the same columns.
// Used for K = 1536 (the out-projection); K = 2304 goes to gemv8p_kernel.
template <int KC, int RPW, int RB>
__global__ void __launch_bounds__(256) gemv_w8_kernel(const GemvArgs a) {
    constexpr int K = KC * 256;
    __shared__ __align__(16) float xs[K];
    const int b = blockIdx.x;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]));
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r0 = r_beg + warp * RPW;
    uint2 w[RPW][KC];
    __half s[RPW][KC];  // fp16 until used (no wait at the load)
#pragma unroll
    for (int t = 0; t < RPW; ++t) {
        const int rr = min(r0 + t, rows - 1);
        const uint2* Wr = reinterpret_cast<const uint2*>(W + (size_t)rr * K);
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            w[t][i] = __ldg(Wr + lane + 32 * i);
            s[t][i] = __ldg(SC + (size_t)rr * (K / 64) + ((lane + 32 * i) >> 3));
        }
    }
    for (int i = threadIdx.x; i < K / 4; i += 256) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
        reinterpret_cast<float4*>(xs)[i] = v;
    }
    __syncthreads();
    while (r0 < r_end) {
#pragma unroll
        for (int t = 0; t < RPW; ++t) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < KC; ++i) acc += dot8q(w[t][i], __half2float(s[t][i]), xs + (lane + 32 * i) * 8);
            acc = warp_sum(acc);
            if (lane == 0 && r0 + t < r_end) {
                if (a.round_out) acc = r16(acc);
                if (a.softcap > 0.f) acc = tanhf(acc / a.softcap) * a.softcap;
                y[r0 + t] = acc;
            }
        }
        r0 += 8 * RPW;
        if (r0 >= r_end) break;
#pragma unroll
        for (int t = 0; t < RPW; ++t) {
            const int rr = min(r0 + t, rows - 1);
            const uint2* Wr = reinterpret_cast<const uint2*>(W + (size_t)rr * K);
#pragma unroll
            for (int i = 0; i < KC; ++i) {
                w[t][i] = __ldg(Wr + lane + 32 * i);
                s[t][i] = __ldg(SC + (size_t)rr * (K / 64) + ((lane + 32 * i) >> 3));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ q/k/v post-processing
// Blocks [0, nh): q head (scale, l2 clip, tau); [nh, 2nh): rel head (scale, l2 clip, tau, @ rel_proj);
// then nkv k heads and nkv v heads (short conv, static or dynamic; k l2 clip, v rms; write the KV cache slot).
struct QkvArgs {
    const float* qkv; const float* q_scale; const float* rel_scale; const float* rel_proj;
    const float* kconv; const float* vconv; const float* kstatic; const float* vstatic; float* kstate; float* vstate;
    __half* kc; __half* vc; const int64_t* pos; float* q_out; float* rel_out;
    __half* ksc; __half* vsc;  // int8 caches (kv8, full layers): fp16 scales [n, nkv]; kc / vc hold uint8 codes
    int off_r, off_k, off_v, full, ring, nh, nkv, E, kv8;
    float qk_clip, rel_clip, eps, log_alpha, log_floor;
};

__device__ __forceinline__ float bsum128(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

__device__ __forceinline__ float bmax128(float v, float* red) {
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

// one int8 KV-cache row element: code round(o / s) + 128 with s = fp16(max |o| over the head's 128 values / 127);
// thread 0 of the head writes s (engine.quant_kv does the same for the prompt path)
__device__ __forceinline__ void kv8_put(uint8_t* codes, __half* scales, size_t row, int t, float o, float amax) {
    const __half s16 = __float2half_rn(amax * (1.f / 127.f));
    const float s = __half2float(s16);
    const int c = s > 0.f ? max(-127, min(127, __float2int_rn(o / s))) : 0;
    codes[row * 128 + t] = (uint8_t)(c + 128);
    if (t == 0) scales[row] = s16;
}

__global__ void __launch_bounds__(128) qkv_post_kernel(const QkvArgs p) {
    __shared__ float red[4];
    __shared__ float rv[16];
    const int b = blockIdx.x, t = threadIdx.x;
    const long long pos = (long long)p.pos[0];
    const float tau = p.full ? 1.f + p.log_alpha * logf(fmaxf((float)(pos + 1) / p.log_floor, 1.f)) : 1.f;
    if (b < p.nh) {
        const int h = b;
        float q = p.qkv[h * 128 + t] * p.q_scale[h * 128 + t];
        const float n = sqrtf(bsum128(q * q, red));
        q *= fminf(p.qk_clip / (n + 1e-6f), 1.f);
        p.q_out[h * 128 + t] = q * tau;
    } else if (b < 2 * p.nh) {
        const int h = b - p.nh;
        const float r = t < 16 ? p.qkv[p.off_r + h * 16 + t] * p.rel_scale[h * 16 + t] : 0.f;
        const float n = sqrtf(bsum128(r * r, red));
        if (t < 16) rv[t] = r * fminf(p.rel_clip / (n + 1e-6f), 1.f) * tau;
        __syncthreads();
        for (int e = t; e < p.E; e += 128) {
            float s = 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) s += rv[d] * p.rel_proj[d * p.E + e];
            p.rel_out[h * p.E + e] = s;
        }
    } else {
        const int kv = (b - 2 * p.nh) / p.nkv, h = (b - 2 * p.nh) % p.nkv;  // kv 0: keys, 1: values
        const int C = p.nkv * 128, c = h * 128 + t, off = kv ? p.off_v : p.off_k;
        const float x = p.qkv[off + c];
        float* st = kv ? p.vstate : p.kstate;
        float y;
        if (p.full) {  // dynamic conv: tap lag = static[lag] + per-head weight; lag 0 = current token
            const float* sw = kv ? p.vstatic : p.kstatic;
            const float* dyn = p.qkv + off + C + h * 4;
            const float s0 = st[c], s1 = st[C + c], s2 = st[2 * C + c];
            y = x * (sw[c] + dyn[0]);
            y += s2 * (sw[C + c] + dyn[1]);
            y += s1 * (sw[2 * C + c] + dyn[2]);
            y += s0 * (sw[3 * C + c] + dyn[3]);
            y = (y + x) * (1.f / 3.f);
            st[c] = s1;
            st[C + c] = s2;
            st[2 * C + c] = x;
        } else {
            y = sconv(st, C, c, reinterpret_cast<const float4*>(kv ? p.vconv : p.kconv)[c], x);
        }
        const float ss = bsum128(y * y, red);
        const float o = kv == 0 ? y * fminf(p.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) : y * rsqrtf(ss / 128.f + p.eps);
        const long long slot = p.full ? pos : pos % p.ring;
        if (p.kv8 && p.full)
            kv8_put(reinterpret_cast<uint8_t*>(kv ? p.vc : p.kc), kv ? p.vsc : p.ksc, (size_t)slot * p.nkv + h, t, o,
                    bmax128(fabsf(o), red));
        else
            (kv ? p.vc : p.kc)[((size_t)slot * p.nkv + h) * 128 + t] = __float2half_rn(o);
    }
}

// ------------------------------------------------------------------------------------------------ attention combine
// merge the split-K partials with the sink logit, then multiply by sigmoid(gate): og = o * sigmoid(g)
__global__ void attn_combine_gate_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                         const float* __restrict__ pacc, const float* __restrict__ sink,
                                         const float* __restrict__ g, int NS, float* __restrict__ og) {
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
    const float gv = g[h * HD + dim];
    og[h * HD + dim] = A / L * (1.f / (1.f + __expf(-gv)));
}

// ------------------------------------------------------------------------------------------------ MoE with top-k
// Warp-level top-k of 128 experts by sigmoid(logit) + bias (ties: lower index); weights = normalized sigmoid scores
// times route_scale. Lane 0 writes ids/w.
__device__ void topk128(const float* __restrict__ logit, const float* __restrict__ bias, int k, float route_scale,
                        int64_t* ids, float* w) {
    const int lane = threadIdx.x & 31;
    float sc[4], key[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int e = lane + 32 * t;
        sc[t] = 1.f / (1.f + __expf(-__ldcg(logit + e)));
        key[t] = sc[t] + bias[e];
    }
    float wsum = 0.f, wl[8];
    int il[8];
    for (int n = 0; n < k; ++n) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = lane + 32 * t;
            if (key[t] > bv || (key[t] == bv && e < bi)) {
                bv = key[t];
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const int owner = bi & 31, slot = bi >> 5;
        float mine = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            if (t == slot) mine = sc[t];
        const float s = __shfl_sync(0xffffffffu, mine, owner);
        if (lane == owner) {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                if (t == slot) key[t] = -INFINITY;
        }
        il[n] = bi;
        wl[n] = s;
        wsum += s;
    }
    if (lane == 0) {
        for (int n = 0; n < k; ++n) {
            ids[n] = il[n];
            w[n] = wl[n] / (wsum + 1e-20f) * route_scale;
        }
    }
}

// chunk loads and math split, so a kernel can issue all its weight loads before staging its input vector
template <int FMT> struct Chunk { uint4 w[FMT == 0 ? 1 : 2]; uint32_t s; };
template <int FMT>
__device__ __forceinline__ Chunk<FMT> chunk_load(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, size_t i) {
    Chunk<FMT> c;
    if (FMT == 0) {
        c.w[0] = __ldg(reinterpret_cast<const uint4*>(W) + i);
        c.s = __ldg(reinterpret_cast<const unsigned short*>(S) + i);
    } else {
        c.w[0] = __ldg(reinterpret_cast<const uint4*>(W) + 2 * i);
        c.w[FMT == 0 ? 0 : 1] = __ldg(reinterpret_cast<const uint4*>(W) + 2 * i + 1);
        c.s = __ldg(S + i);
    }
    return c;
}
template <int FMT>
__device__ __forceinline__ float chunk_math(const Chunk<FMT>& c, const float* x) {
    if (FMT == 0) {
        const float2 sc = e4m3x2(c.s);
        return dot16_fp4(make_uint2(c.w[0].x, c.w[0].y), x) * sc.x + dot16_fp4(make_uint2(c.w[0].z, c.w[0].w), x + 16) * sc.y;
    } else {
        return (dot16_fp8(c.w[0], x) + dot16_fp8(c.w[FMT == 0 ? 0 : 1], x + 16)) * pow2(c.s);
    }
}

// gate/up for the experts the router picked (ids). grid (R / 32, k); warp w sums chunks [w*CPK, (w+1)*CPK) of rows
// blockIdx.x*32 + lane; interleaved gate/up rows finish as 16 SwiGLU outputs per block.
template <int FMT, int CPK>
__global__ void __launch_bounds__(MOE_THREADS) moe_gu2_kernel(
        const float* __restrict__ x, const int64_t* __restrict__ ids, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ act, int R,
        float gcap, float ucap) {
    constexpr int H = CPK * 8 * 32, C = H / 32;
    __shared__ __align__(16) float xs[H];
    __shared__ float red[8][33];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = blockIdx.y, r = blockIdx.x * 32 + lane, c0 = warp * CPK;
    const int64_t e = (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + j);
    const size_t base = ((size_t)e * C + c0) * R + r;
    Chunk<FMT> ch[CPK];
#pragma unroll
    for (int c = 0; c < CPK; ++c) ch[c] = chunk_load<FMT>(W, S, base + (size_t)c * R);
    for (int i = tid; i < H / 4; i += MOE_THREADS)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < CPK; ++c) acc += chunk_math<FMT>(ch[c], xs + (c0 + c) * 32);
    red[warp][lane] = acc;
    __syncthreads();
    if (tid < 16) {
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            g += red[q][2 * tid];
            u += red[q][2 * tid + 1];
        }
        const float sc = FMT == 0 ? f[e] * 4194304.f : 256.f;
        act[(size_t)j * (R / 2) + blockIdx.x * 16 + tid] = swiglu_cap(g * sc, u * sc, gcap, ucap);
    }
}

// down for the routed experts: grid H / 16, warp j = expert slot, half-warps split the chunks; loads first
template <int FMT, int CH>
__global__ void __launch_bounds__(MOE_THREADS) moe_down2_kernel(
        const float* __restrict__ act, const int64_t* __restrict__ ids, const float* __restrict__ wts,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ out, int H, int k) {
    constexpr int Il = CH * 64, C = 2 * CH;
    __shared__ __align__(16) float as[8 * Il];
    __shared__ float red[8][16];
    const int tid = threadIdx.x, j = tid >> 5, lane = tid & 31, half = lane >> 4, rl = lane & 15;
    const int r = blockIdx.x * 16 + rl;
    const bool on = j < k;
    const int64_t e = on ? (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + j) : 0;
    const int c0 = half * CH;
    const size_t base = ((size_t)e * C + c0) * H + r;
    Chunk<FMT> ch[CH];
    if (on) {
#pragma unroll
        for (int c = 0; c < CH; ++c) ch[c] = chunk_load<FMT>(W, S, base + (size_t)c * H);
    }
    for (int i = tid; i < k * Il / 4; i += MOE_THREADS)
        reinterpret_cast<float4*>(as)[i] = reinterpret_cast<const float4*>(act)[i];
    __syncthreads();
    float acc = 0.f;
    if (on) {
        const float* a = as + j * Il + c0 * 32;
#pragma unroll
        for (int c = 0; c < CH; ++c) acc += chunk_math<FMT>(ch[c], a + c * 32);
        acc *= (FMT == 0 ? f[e] * 4194304.f : 256.f) * __ldcg(wts + j);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (half == 0) red[j][rl] = acc;
    __syncthreads();
    if (tid < 16) {
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) s += red[q][tid];
        out[blockIdx.x * 16 + tid] = s;
    }
}

// ------------------------------------------------------------------------------------------------ loop messages
// out[q] = attn_res(stack_norm([v0, v1]), Q[q]); one block per query
__global__ void __launch_bounds__(256) msgs_kernel(const float* __restrict__ v0, const float* __restrict__ v1,
                                                   const float* __restrict__ Q, float* __restrict__ out) {
    __shared__ float red[33 * 4];
    const int q = blockIdx.x;
    const float* Qq = Q + (size_t)q * FH;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < FH; i += 256) {
        const float a = v0[i], b = v1[i], qq = Qq[i];
        acc[0] += a * a;
        acc[1] += b * b;
        acc[2] += a * qq;
        acc[3] += b * qq;
    }
    block_sum<4>(acc, red);
    const float r0 = rsqrtf(acc[0] / FH + 1e-6f), r1 = rsqrtf(acc[1] / FH + 1e-6f);
    const float l0 = acc[2] * r0 * (1.f / 48.f), l1 = acc[3] * r1 * (1.f / 48.f);
    const float mx = fmaxf(l0, l1), e0 = __expf(l0 - mx), e1 = __expf(l1 - mx), s = e0 + e1;
    const float c0 = e0 / s * r0, c1 = e1 / s * r1;
    for (int i = threadIdx.x; i < FH; i += 256) out[(size_t)q * FH + i] = c0 * v0[i] + c1 * v1[i];
}

// ================================================================================================ host wrappers
template <typename T> static inline T PT(int64_t v) { return reinterpret_cast<T>(v); }
static inline ARArgs make_ar(int64_t flags, int64_t data, int64_t counter, int64_t cap, int64_t rank) {
    ARArgs a;
    a.flags = PT<unsigned long long*>(flags);
    a.data = PT<float*>(data);
    a.counter = PT<int64_t*>(counter);
    a.cap = cap;
    a.rank = (int)rank;
    return a;
}
static inline cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }

// P: fin_part fin_conv_w fin_conv_state fin_resid src_x embed tok embed_norm x save0 save1 vecs[5] Q norm[3] xn[3]
//    mvec[3] gin[3] hbuf[3] ar_flags ar_data ar_counter (35)   I: ng first fin_only nq mode ngate ar_cap ar_rank   D: eps
void f_pre(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 35 && I.size() == 8 && D.size() == 1, "f_pre: bad arguments");
    PreArgs a;
    a.fin_part = PT<const float*>(P[0]); a.fin_conv_w = PT<const float*>(P[1]); a.fin_conv_state = PT<float*>(P[2]);
    a.fin_resid = PT<const float*>(P[3]); a.src_x = PT<const float*>(P[4]); a.embed = PT<const __half*>(P[5]);
    a.tok = PT<const int64_t*>(P[6]); a.embed_norm = PT<const float*>(P[7]); a.x = PT<float*>(P[8]);
    a.save0 = PT<float*>(P[9]); a.save1 = PT<float*>(P[10]);
    for (int i = 0; i < 5; ++i) a.vecs[i] = PT<const float*>(P[11 + i]);
    a.Q = PT<const float*>(P[16]);
    for (int i = 0; i < 3; ++i) {
        a.norm[i] = PT<const float*>(P[17 + i]);
        a.xn[i] = PT<float*>(P[20 + i]);
        a.mvec[i] = PT<const float*>(P[23 + i]);
        a.gin[i] = PT<float*>(P[26 + i]);
        a.hbuf[i] = PT<float*>(P[29 + i]);
    }
    a.ar = make_ar(P[32], P[33], P[34], I[6], I[7]);
    a.ng = (int)I[0]; a.first = (int)I[1]; a.fin_only = (int)I[2]; a.nq = (int)I[3]; a.mode = (int)I[4];
    a.ngate = (int)I[5]; a.eps = (float)D[0];
    TORCH_CHECK(a.ng <= 5 && a.nq <= 3 && a.ngate <= 3, "f_pre: too many vectors");
    pre_kernel<<<1, FT, 0, cur()>>>(a);
}

// P: part conv_w conv_state x resid vecs[5] Q norm x16 mvec gin hbuf ar_flags ar_data ar_counter (19)
// I: boundary ng mode ar_cap ar_rank   D: eps
void f_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 19 && I.size() == 5 && D.size() == 1, "f_post: bad arguments");
    PostArgs a;
    a.part = PT<const float*>(P[0]); a.conv_w = PT<const float*>(P[1]); a.conv_state = PT<float*>(P[2]);
    a.x = PT<const float*>(P[3]); a.resid = PT<float*>(P[4]);
    for (int i = 0; i < 5; ++i) a.vecs[i] = PT<const float*>(P[5 + i]);
    a.Q = PT<const float*>(P[10]); a.norm = PT<const float*>(P[11]); a.x16 = PT<float*>(P[12]);
    a.mvec = PT<const float*>(P[13]); a.gin = PT<float*>(P[14]); a.hbuf = PT<float*>(P[15]);
    a.ar = make_ar(P[16], P[17], P[18], I[3], I[4]);
    a.boundary = (int)I[0]; a.ng = (int)I[1]; a.mode = (int)I[2]; a.eps = (float)D[0];
    TORCH_CHECK(a.ng <= 5, "f_post: too many vectors");
    post_kernel<<<1, FT, 0, cur()>>>(a);
}

// P: in[3] w[3] out[3]   I: n   D: eps
void f_norm16(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 9 && I.size() == 1 && D.size() == 1, "f_norm16: bad arguments");
    NormArgs a;
    for (int i = 0; i < 3; ++i) {
        a.in[i] = PT<const float*>(P[i]);
        a.w[i] = PT<const float*>(P[3 + i]);
        a.out[i] = PT<float*>(P[6 + i]);
    }
    a.n = (int)I[0]; a.eps = (float)D[0];
    norm16_kernel<<<1, FT, 0, cur()>>>(a);
}

// P: gin[3] W[3] out[3]   I: ng
void f_gate1(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 9 && I.size() == 1, "f_gate1: bad arguments");
    Gate1Args a;
    for (int i = 0; i < 3; ++i) {
        a.gin[i] = PT<const float*>(P[i]);
        a.W[i] = PT<const __half*>(P[3 + i]);
        a.out[i] = PT<float*>(P[6 + i]);
    }
    gate1_kernel<<<dim3(8, (unsigned)I[0]), 256, 0, cur()>>>(a);
}

// P: gd[3] F[3] G[3] h[3] m[3] out[3]   I: ng
void f_gate2(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 18 && I.size() == 1, "f_gate2: bad arguments");
    Gate2Args a;
    for (int i = 0; i < 3; ++i) {
        a.gd[i] = PT<const float*>(P[i]);
        a.F[i] = PT<const __half*>(P[3 + i]);
        a.G[i] = PT<const __half*>(P[6 + i]);
        a.h[i] = PT<const float*>(P[9 + i]);
        a.m[i] = PT<const float*>(P[12 + i]);
        a.out[i] = PT<float*>(P[15 + i]);
    }
    gate2_kernel<<<dim3(FH / 256, (unsigned)I[0]), 256, 0, cur()>>>(a);
}

// P: W[3] x[3] y[3] bias ids wts counter [SC[3]] (13 or 16: int8 weights with scales)   I: nseg rows[3] K
// round_out topk   D: softcap route_scale
void f_gemv(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 13 || P.size() == 16) && I.size() == 7 && D.size() == 2, "f_gemv: bad arguments");
    GemvArgs a;
    const bool w8 = P.size() == 16;
    for (int i = 0; i < 3; ++i) a.SC[i] = w8 ? PT<const __half*>(P[13 + i]) : nullptr;
    const int nseg = (int)I[0], K = (int)I[4];
    const int RB = w8 ? (K == 2304 ? 32 : 64) : (K == 2304 ? 16 : 64);
    int nblk = 0;
    for (int i = 0; i < 3; ++i) {
        a.W[i] = PT<const __half*>(P[i]);
        a.x[i] = PT<const float*>(P[3 + i]);
        a.y[i] = PT<float*>(P[6 + i]);
        a.rows[i] = i < nseg ? (int)I[1 + i] : 0;
        a.blk0[i] = i < nseg ? nblk : 1 << 30;
        nblk += (a.rows[i] + RB - 1) / RB;
    }
    a.round_out = (int)I[5];
    a.topk = (int)I[6];
    a.softcap = (float)D[0];
    a.route_scale = (float)D[1];
    a.bias = PT<const float*>(P[9]);
    a.ids = PT<int64_t*>(P[10]);
    a.wts = PT<float*>(P[11]);
    a.counter = PT<int*>(P[12]);
    TORCH_CHECK(a.counter == nullptr || (nseg == 1 && a.rows[0] == 128), "f_gemv: top-k needs the 128-row router");
    TORCH_CHECK(!w8 || a.counter == nullptr, "f_gemv: the router stays fp16");
    if (w8) {
        if (K == 2304) {  // persistent: one block per SM, segments by row offsets
            static int nsm = 0;
            if (nsm == 0) {
                int dev = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
            }
            int off = 0;
            for (int i = 0; i < 3; ++i) {
                a.blk0[i] = i < nseg ? off : 1 << 30;
                off += a.rows[i];
            }
            gemv8p_kernel<9><<<nsm, 256, (size_t)nseg * K * sizeof(float), cur()>>>(a, off, nseg);
        } else if (K == 1536) {  // (the persistent kernel measured no faster here: 7.2 rows per warp)
            gemv_w8_kernel<6, 2, 64><<<nblk, 256, 0, cur()>>>(a);
        } else {
            TORCH_CHECK(false, "f_gemv: unsupported K ", K);
        }
        return;
    }
    if (K == 2304) gemv_kernel<9, 2, 16><<<nblk, 256, 0, cur()>>>(a);
    else if (K == 1536) gemv_kernel<6, 1, 64><<<nblk, 256, 0, cur()>>>(a);
    else TORCH_CHECK(false, "f_gemv: unsupported K ", K);
}

// P: qkv q_scale rel_scale rel_proj kconv vconv kstatic vstatic kstate vstate kc vc pos q_out rel_out [ksc vsc] (15/17)
// I: off_r off_k off_v full ring nh nkv E [kv8]   D: qk_clip rel_clip eps log_alpha log_floor
void f_qkv_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 15 || P.size() == 17) && (I.size() == 8 || I.size() == 9) && D.size() == 5,
                "f_qkv_post: bad arguments");
    QkvArgs a;
    a.qkv = PT<const float*>(P[0]); a.q_scale = PT<const float*>(P[1]); a.rel_scale = PT<const float*>(P[2]);
    a.rel_proj = PT<const float*>(P[3]); a.kconv = PT<const float*>(P[4]); a.vconv = PT<const float*>(P[5]);
    a.kstatic = PT<const float*>(P[6]); a.vstatic = PT<const float*>(P[7]); a.kstate = PT<float*>(P[8]);
    a.vstate = PT<float*>(P[9]); a.kc = PT<__half*>(P[10]); a.vc = PT<__half*>(P[11]);
    a.pos = PT<const int64_t*>(P[12]); a.q_out = PT<float*>(P[13]); a.rel_out = PT<float*>(P[14]);
    a.off_r = (int)I[0]; a.off_k = (int)I[1]; a.off_v = (int)I[2]; a.full = (int)I[3]; a.ring = (int)I[4];
    a.nh = (int)I[5]; a.nkv = (int)I[6]; a.E = (int)I[7]; a.kv8 = I.size() > 8 ? (int)I[8] : 0;
    a.ksc = P.size() > 15 ? PT<__half*>(P[15]) : nullptr; a.vsc = P.size() > 16 ? PT<__half*>(P[16]) : nullptr;
    TORCH_CHECK(!a.kv8 || (a.ksc && a.vsc), "f_qkv_post: int8 caches need the scales");
    a.qk_clip = (float)D[0]; a.rel_clip = (float)D[1]; a.eps = (float)D[2]; a.log_alpha = (float)D[3];
    a.log_floor = (float)D[4];
    qkv_post_kernel<<<2 * a.nh + 2 * a.nkv, 128, 0, cur()>>>(a);
}

// P: q kc vc rel pos pm pl pacc sink g og [ksc vsc] (11 or 13)   I: full window n nkv G E S NS [kv8]
void f_attn(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK((P.size() == 11 || P.size() == 13) && (I.size() == 8 || I.size() == 9), "f_attn: bad arguments");
    const int full = (int)I[0], window = (int)I[1], n = (int)I[2], nkv = (int)I[3], G = (int)I[4], E = (int)I[5];
    const int S = (int)I[6], NS = (int)I[7], kv8 = I.size() > 8 ? (int)I[8] : 0;
    TORCH_CHECK(G <= GMAX, "f_attn: too many query heads per kv head");
    TORCH_CHECK(!kv8 || P.size() == 13, "f_attn: int8 caches need the scales");
    attn_launch(cur(), kv8, PT<const float*>(P[0]), PT<const void*>(P[1]), PT<const void*>(P[2]),
                kv8 ? PT<const __half*>(P[11]) : nullptr, kv8 ? PT<const __half*>(P[12]) : nullptr,
                PT<const float*>(P[3]), PT<const int64_t*>(P[4]), full, window, n, nkv, G, E, S, NS, 1,
                PT<float*>(P[5]), PT<float*>(P[6]), PT<float*>(P[7]));
    attn_combine_gate_kernel<<<nkv * G, HD, 0, cur()>>>(PT<const float*>(P[5]), PT<const float*>(P[6]),
        PT<const float*>(P[7]), PT<const float*>(P[8]), PT<const float*>(P[9]), NS, PT<float*>(P[10]));
}

// P: x16 W13 S13 f13 W2 S2 f2 act ids wts out (11)   I: fmt R H k   D: gcap ucap
void f_moe(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 11 && I.size() == 4 && D.size() == 2, "f_moe: bad arguments");
    const int fmt = (int)I[0], R = (int)I[1], H = (int)I[2], k = (int)I[3];
    TORCH_CHECK(H == FH && R == 1152 && k <= 8, "f_moe: unsupported shape");
    const float gcap = (float)D[0], ucap = (float)D[1];
    const dim3 g1(R / 32, k);
    if (fmt == 0) {
        moe_gu2_kernel<0, 9><<<g1, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[8]),
            PT<const uint8_t*>(P[1]), PT<const uint8_t*>(P[2]), PT<const float*>(P[3]), PT<float*>(P[7]), R, gcap, ucap);
        moe_down2_kernel<0, 9><<<H / 16, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]), PT<const int64_t*>(P[8]),
            PT<const float*>(P[9]), PT<const uint8_t*>(P[4]), PT<const uint8_t*>(P[5]), PT<const float*>(P[6]),
            PT<float*>(P[10]), H, k);
    } else {
        moe_gu2_kernel<1, 9><<<g1, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[8]),
            PT<const uint8_t*>(P[1]), PT<const uint8_t*>(P[2]), nullptr, PT<float*>(P[7]), R, gcap, ucap);
        moe_down2_kernel<1, 9><<<H / 16, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]), PT<const int64_t*>(P[8]),
            PT<const float*>(P[9]), PT<const uint8_t*>(P[4]), PT<const uint8_t*>(P[5]), nullptr,
            PT<float*>(P[10]), H, k);
    }
}

// P: v0 v1 Q out   I: nq
void f_msgs(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 4 && I.size() == 1, "f_msgs: bad arguments");
    msgs_kernel<<<(unsigned)I[0], 256, 0, cur()>>>(PT<const float*>(P[0]), PT<const float*>(P[1]),
                                                   PT<const float*>(P[2]), PT<float*>(P[3]));
}
"""
