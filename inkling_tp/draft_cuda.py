"""CUDA source of the draft model step (Inkling 2 "DSpark", see draft.py for the math), TP=2: each rank holds half of
the draft attention heads, half of the MLP width and half of the vocabulary; the block rows (anchor + 7 masks) and the
recurrent head state are replicated. Compiled after spec_cuda into the same extension.

Kernels: dctx (context features of verified tokens), dkv_ctx (their K/V into the draft caches), dsel (head inputs),
demb (block input rows + first norm), gemv8 (GEMV for up to 8 rows), dqk (head norms + NeoX RoPE), dattn (context +
block attention), dpost (all-reduce + residual + next norm), dact (SwiGLU), dhead_a / dhead_b (one recurrent head
step: GRU-like state update, then the low-rank vocabulary logits and a first-maximum argmax across both ranks),
dbase4 (Round 21: the base logits from an NVFP4 copy of the unembedding on tensor cores).
"""

DRAFT_CPP = r"""
void d_ctx(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_kv_ctx(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_sel(std::vector<int64_t> P, std::vector<int64_t> I);
void d_emb(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_gemv8(std::vector<int64_t> P, std::vector<int64_t> I);
void d_gemv8tc(std::vector<int64_t> P, std::vector<int64_t> I);
void d_qk(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_attn(std::vector<int64_t> P, std::vector<int64_t> I);
void d_attn_init();
void d_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_act(std::vector<int64_t> P, std::vector<int64_t> I);
void d_head_a(std::vector<int64_t> P, std::vector<int64_t> I);
void d_head_b(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void d_base4(std::vector<int64_t> P, std::vector<int64_t> I);
void d_head_c(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
"""

DRAFT_FUNCS = ["d_ctx", "d_kv_ctx", "d_sel", "d_emb", "d_gemv8", "d_gemv8tc", "d_qk", "d_attn", "d_attn_init",
               "d_post", "d_act", "d_head_a", "d_head_b", "d_base4", "d_head_c"]

DRAFT_CUDA = r"""
// ==================================================================================================== draft model
#define DB 8        // block rows: anchor + 7 masks
#define DRING 16    // f_rnn ring slots, indexed by position & (DRING - 1)

// NeoX RoPE of one 128-dim head held one value per thread (d = threadIdx.x); angles in double (fast-math safe)
__device__ __forceinline__ float rope_neox_d(float y, int d, long long p, float* xs, double theta) {
    xs[d] = y;
    __syncthreads();
    const double ang = (double)p * pow(theta, -2.0 * (double)(d & 63) / 128.0);
    double s, c;
    sincos(ang, &s, &c);
    const float other = xs[d ^ 64];
    __syncthreads();
    return d < 64 ? y * (float)c - other * (float)s : y * (float)c + other * (float)s;
}

// Two-rank exchange of n floats inside one block: peer gets the other rank's x (protocol of block_allreduce).
__device__ void block_exchange_n(const float* x, float* peer, int n, const ARArgs& a) {
    __shared__ unsigned long long s_seq;
    if (threadIdx.x == 0) {
        const unsigned long long sq = (unsigned long long)a.counter[0] + 1ull;
        a.counter[0] = (int64_t)sq;
        s_seq = sq;
    }
    __syncthreads();
    const unsigned long long sq = s_seq;
    const int b = (int)(sq & 1ull), other = 1 - a.rank;
    volatile float* mine = a.data + ((long long)(b * 2 + a.rank)) * a.cap;
    volatile float* theirs = a.data + ((long long)(b * 2 + other)) * a.cap;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mine[i] = x[i];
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) peer[i] = theirs[i];
    __syncthreads();
}

// out[i] += x[i] + peer's x[i] (both ranks get identical values: a + b == b + a)
__device__ void block_allreduce_add(const float* __restrict__ x, float* out, int n, const ARArgs& a) {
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
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) st_vol4(mine + 4 * i, reinterpret_cast<const float4*>(x)[i]);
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
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {  // n is a multiple of 4
        const float4 s = add4(reinterpret_cast<const float4*>(x)[i], ld_vol4(theirs + 4 * i));
        float4 o = reinterpret_cast<float4*>(out)[i];
        reinterpret_cast<float4*>(out)[i] = add4(o, s);
    }
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------ context features
// grid (4, nt), 256 threads: row r < 3 -> ctx16[r][t] = fp16(rms(mix_r) * norm_r); r = 3 -> frnn ring slot of position
// pos + t = rms(mix_3) * norm_3 (fp32). mix_r = sum_k fuse[r][k] taps[t][k] (fuse already softmaxed).
struct DCtxArgs { const float* taps; const float* fuse; const float* norm[4]; float* ctx16; float* frnn;
                  const int64_t* pos; int ntap; float eps; };

__global__ void __launch_bounds__(256) dctx_kernel(const DCtxArgs a) {
    __shared__ float red[33];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* tp = a.taps + (size_t)t * a.ntap * FH;
    float w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = k < a.ntap ? a.fuse[r * a.ntap + k] : 0.f;
    float v[FH / 256], ss[1] = {0.f};
#pragma unroll
    for (int j = 0; j < FH / 256; ++j) {
        const int i = threadIdx.x + 256 * j;
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k < a.ntap) m += w[k] * tp[(size_t)k * FH + i];
        v[j] = m;
        ss[0] += m * m;
    }
    block_sum<1>(ss, red);
    const float rr = rsqrtf(ss[0] / FH + a.eps);
    if (r < 3) {
#pragma unroll
        for (int j = 0; j < FH / 256; ++j) {
            const int i = threadIdx.x + 256 * j;
            a.ctx16[((size_t)r * DB + t) * FH + i] = r16(v[j] * rr * a.norm[r][i]);
        }
    } else {
        const long long slot = (a.pos[0] + t) & (DRING - 1);
#pragma unroll
        for (int j = 0; j < FH / 256; ++j) {
            const int i = threadIdx.x + 256 * j;
            a.frnn[slot * FH + i] = v[j] * rr * a.norm[3][i];
        }
    }
}

// K/V of the context rows into the draft caches: grid (3 * 2 * nkv, nt), 128 threads. kvctx [3][DB][2 nkv 128]
// (per layer: k heads then v heads). K: rms over the head * k_norm_ctx, then RoPE at pos + t. ring[l] = 0: full cache.
struct DKvArgs { const float* kvctx; const float* knorm[3]; __half* kc[3]; __half* vc[3]; int ring[3];
                 const int64_t* pos; int nkv; float eps; double theta; };

__global__ void __launch_bounds__(128) dkv_ctx_kernel(const DKvArgs a) {
    __shared__ float xs[128];
    __shared__ float red[4];
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int l = b / (2 * a.nkv), rem = b % (2 * a.nkv), kind = rem / a.nkv, h = rem % a.nkv;
    const long long p = a.pos[0] + t;
    const float x = a.kvctx[((size_t)l * DB + t) * (2 * a.nkv * 128) + kind * a.nkv * 128 + h * 128 + d];
    const long long slot = a.ring[l] > 0 ? p % a.ring[l] : p;
    float o = x;
    if (kind == 0) {
        const float ss = bsum128(x * x, red);
        o = rope_neox_d(x * rsqrtf(ss / 128.f + a.eps) * a.knorm[l][d], d, p, xs, a.theta);
    }
    (kind ? a.vc[l] : a.kc[l])[((size_t)slot * a.nkv + h) * 128 + d] = __float2half_rn(o);
}

// head inputs for a draft at anchor position pos: ctx = frnn ring row of pos - 1, state = 0, prev = anchor token
__global__ void dsel_kernel(const float* frnn, const int64_t* pos, const int64_t* tok, float* ctx, float* state,
                            int64_t* prev, int R, int* cn) {
    const long long slot = (pos[0] - 1) & (DRING - 1);
    for (int i = threadIdx.x; i < FH; i += blockDim.x) ctx[i] = frnn[slot * FH + i];
    for (int i = threadIdx.x; i < R; i += blockDim.x) state[i] = 0.f;
    if (threadIdx.x == 0) prev[0] = tok[0];
    if (cn != nullptr && threadIdx.x < DB) cn[threadIdx.x] = 0;  // (argmax drafts unless dhead_c samples them)
}

// block rows: x[0] = rms(embed[anchor]) * embed_norm, x[1..7] = mask; h16 = fp16(rms(x) * w). One block, 8 groups.
struct DEmbArgs { const __half* embed; const int64_t* tok; const float* embed_norm; const float* mask; const float* w;
                  float* x; float* h16; float teps; float eps; };

__global__ void __launch_bounds__(FT) demb_kernel(const DEmbArgs a) {
    __shared__ float red[32 + DB];
    const int tid = threadIdx.x, gs = FT / DB, t = tid / gs, li = tid % gs;
    const long long tk = a.tok[0];
    float ss[1] = {0.f};
    if (t == 0)
        for (int i = li; i < FH; i += gs) {
            const float e = __half2float(a.embed[tk * FH + i]);
            ss[0] += e * e;
        }
    group_sum<1>(ss, red, gs);
    const float r0 = rsqrtf(ss[0] / FH + a.teps);
    float s2[1] = {0.f};
    for (int i = li; i < FH; i += gs) {
        const float v = t == 0 ? __half2float(a.embed[tk * FH + i]) * r0 * a.embed_norm[i] : a.mask[i];
        a.x[t * FH + i] = v;
        s2[0] += v * v;
    }
    group_sum<1>(s2, red, gs);
    const float r = rsqrtf(s2[0] / FH + a.eps);
    for (int i = li; i < FH; i += gs) a.h16[t * FH + i] = r16(a.x[t * FH + i] * r * a.w[i]);
}

// ------------------------------------------------------------------------------------------------ GEMV, <= 8 rows
// y_s[t] (=|+=) W_s @ fp16(x_s[t]) for up to 3 segments, nt <= DB input rows (x_s[t] at x_s + t * xstr_s, staged in
// shared memory as fp16), y_s[t] at y_s + t * ystr_s.
struct Gemv8Args { const __half* W[3]; const float* x[3]; float* y[3]; int rows[3]; int blk0[3]; int xstr[3];
                   int ystr[3]; int nt; int accumulate; const __half* SC[3]; };

template <int KC>
__device__ __forceinline__ void gemv8_row(const uint4 (&w)[KC], const __half* xs, int nt, int lane, int r, int r_end,
                                          float* y, int ystr, int accumulate) {
    constexpr int K = KC * 256;
    float acc[DB];
#pragma unroll
    for (int u = 0; u < DB; ++u) acc[u] = 0.f;
#pragma unroll
    for (int i = 0; i < KC; ++i) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].w));
#pragma unroll
        for (int u = 0; u < DB; ++u) {
            if (u < nt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xs + u * K + (lane + 32 * i) * 8);
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc[u] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y + f2.x * x2.x + f2.y * x2.y +
                          f3.x * x3.x + f3.y * x3.y;
            }
        }
    }
#pragma unroll
    for (int u = 0; u < DB; ++u) {
        if (u < nt) {
            const float v = warp_sum(acc[u]);
            if (lane == 0 && r < r_end) {
                float* yp = y + (size_t)u * ystr + r;
                *yp = accumulate ? *yp + v : v;
            }
        }
    }
}

// int8 weights (quant8) version of gemv8_row
template <int KC>
__device__ __forceinline__ void gemv8_row8(const uint2 (&w)[KC], const __half (&sc)[KC], const __half* xs, int nt,
                                           int lane, int r, int r_end, float* y, int ystr, int accumulate) {
    constexpr int K = KC * 256;
    const float k = 8388736.f;
    float acc[DB];
#pragma unroll
    for (int u = 0; u < DB; ++u) acc[u] = 0.f;
#pragma unroll
    for (int i = 0; i < KC; ++i) {
        const float w0 = __int_as_float(__byte_perm(w[i].x, 0x4B000000u, 0x7650)) - k;
        const float w1 = __int_as_float(__byte_perm(w[i].x, 0x4B000000u, 0x7651)) - k;
        const float w2 = __int_as_float(__byte_perm(w[i].x, 0x4B000000u, 0x7652)) - k;
        const float w3 = __int_as_float(__byte_perm(w[i].x, 0x4B000000u, 0x7653)) - k;
        const float w4 = __int_as_float(__byte_perm(w[i].y, 0x4B000000u, 0x7650)) - k;
        const float w5 = __int_as_float(__byte_perm(w[i].y, 0x4B000000u, 0x7651)) - k;
        const float w6 = __int_as_float(__byte_perm(w[i].y, 0x4B000000u, 0x7652)) - k;
        const float w7 = __int_as_float(__byte_perm(w[i].y, 0x4B000000u, 0x7653)) - k;
#pragma unroll
        for (int u = 0; u < DB; ++u) {
            if (u < nt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xs + u * K + (lane + 32 * i) * 8);
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc[u] += __half2float(sc[i]) * (w0 * x0.x + w1 * x0.y + w2 * x1.x + w3 * x1.y + w4 * x2.x + w5 * x2.y +
                                   w6 * x3.x + w7 * x3.y);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < DB; ++u) {
        if (u < nt) {
            const float v = warp_sum(acc[u]);
            if (lane == 0 && r < r_end) {
                float* yp = y + (size_t)u * ystr + r;
                *yp = accumulate ? *yp + v : v;
            }
        }
    }
}

template <int KC, int RB>
__global__ void __launch_bounds__(256) gemv8_w8_kernel(const Gemv8Args a) {
    constexpr int K = KC * 256, NR = RB / 8;
    extern __shared__ __align__(16) unsigned char dsm[];
    __half* xs = reinterpret_cast<__half*>(dsm);
    const int b = blockIdx.x, nt = a.nt;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]));
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int xstr = sg == 2 ? a.xstr[2] : (sg == 1 ? a.xstr[1] : a.xstr[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r = r_beg + warp;
    uint2 wa[KC], wb[KC];
    __half sa[KC], sb[KC];
    load_row8<KC>(wa, sa, W, SC, min(r, rows - 1), lane);
    for (int i = threadIdx.x; i < nt * (K / 2); i += 256) {
        const int u = i / (K / 2), c = i % (K / 2);
        const float2 v = reinterpret_cast<const float2*>(x + (size_t)u * xstr)[c];
        reinterpret_cast<__half2*>(xs)[i] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < NR; it += 2) {
        if (it + 1 < NR) load_row8<KC>(wb, sb, W, SC, min(r + 8, rows - 1), lane);
        gemv8_row8<KC>(wa, sa, xs, nt, lane, r, r_end, y, ystr, a.accumulate);
        r += 8;
        if (it + 1 < NR) {
            if (it + 2 < NR) load_row8<KC>(wa, sa, W, SC, min(r + 8, rows - 1), lane);
            gemv8_row8<KC>(wb, sb, xs, nt, lane, r, r_end, y, ystr, a.accumulate);
            r += 8;
        }
    }
}

// As gemv_n_kernel (double-buffered rows, RB rows per block), inputs staged as fp16 (nt * K halves, dynamic).
template <int KC, int RB>
__global__ void __launch_bounds__(256) gemv8_kernel(const Gemv8Args a) {
    constexpr int K = KC * 256, NR = RB / 8;
    extern __shared__ __align__(16) unsigned char dsm[];
    __half* xs = reinterpret_cast<__half*>(dsm);
    const int b = blockIdx.x, nt = a.nt;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const __half* W = sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int xstr = sg == 2 ? a.xstr[2] : (sg == 1 ? a.xstr[1] : a.xstr[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r = r_beg + warp;
    uint4 wa[KC], wb[KC];
    load_row<KC>(wa, W, min(r, rows - 1), lane);
    for (int i = threadIdx.x; i < nt * (K / 2); i += 256) {
        const int u = i / (K / 2), c = i % (K / 2);
        const float2 v = reinterpret_cast<const float2*>(x + (size_t)u * xstr)[c];
        reinterpret_cast<__half2*>(xs)[i] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < NR; it += 2) {
        if (it + 1 < NR) load_row<KC>(wb, W, min(r + 8, rows - 1), lane);
        gemv8_row<KC>(wa, xs, nt, lane, r, r_end, y, ystr, a.accumulate);
        r += 8;
        if (it + 1 < NR) {
            if (it + 2 < NR) load_row<KC>(wa, W, min(r + 8, rows - 1), lane);
            gemv8_row<KC>(wb, xs, nt, lane, r, r_end, y, ystr, a.accumulate);
            r += 8;
        }
    }
}

// ------------------------------------------------------------------------------------------------ q/k/v post
// grid (nh + 2 nkv, nt), 128 threads: q and k heads: rms over the head * norm, RoPE at pos + t; v heads copied.
// qkv rows [DB][qkvstr]: q heads, k heads, v heads. q [DB][nh][128], kb/vb [DB][nkv][128].
struct DQkArgs { const float* qkv; const float* qn; const float* kn; float* q; float* kb; float* vb; const int64_t* pos;
                 int nh, nkv, qkvstr; float eps; double theta; };

__global__ void __launch_bounds__(128) dqk_kernel(const DQkArgs a) {
    __shared__ float xs[128];
    __shared__ float red[4];
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long p = a.pos[0] + t;
    const float* row = a.qkv + (size_t)t * a.qkvstr;
    if (b < a.nh) {
        const float x = row[b * 128 + d];
        const float ss = bsum128(x * x, red);
        a.q[((size_t)t * a.nh + b) * 128 + d] = rope_neox_d(x * rsqrtf(ss / 128.f + a.eps) * a.qn[d], d, p, xs, a.theta);
    } else if (b < a.nh + a.nkv) {
        const int h = b - a.nh;
        const float x = row[a.nh * 128 + h * 128 + d];
        const float ss = bsum128(x * x, red);
        a.kb[((size_t)t * a.nkv + h) * 128 + d] = rope_neox_d(x * rsqrtf(ss / 128.f + a.eps) * a.kn[d], d, p, xs,
                                                              a.theta);
    } else {
        const int h = b - a.nh - a.nkv;
        a.vb[((size_t)t * a.nkv + h) * 128 + d] = row[(a.nh + a.nkv) * 128 + h * 128 + d];
    }
}

// ------------------------------------------------------------------------------------------------ attention
// grid (nkv, NS + 1), 256 threads; query rows r = t * G + g (t < DB). Blocks y < NS loop over 64-slot chunks of the
// context cache (keys at positions lo <= kp < pos, lo = pos - W for sliding layers, 0 for the full one; rings of n
// slots map a slot to its newest position below pos); block y = NS takes the DB block keys (all visible).
// Partials [DB * nh][S + 1] (column S: the block).
// Round 19: ring chunks that hold no live position are skipped (they only added -inf scores). The server's draft
// keeps its full-attention layer in a ring of 32,832 slots (contexts over DRAFT_CTX), and every drafting cycle
// scanned all 513 chunks (65 MB per GPU) whatever the depth; now the scan covers min(depth, 32k) positions. Same
// outputs: a skipped chunk's scores were all -inf, which the online softmax ignores.
// a ring of n slots (position q in slot q % n) whose live positions are the L below p: does chunk s (slots CHUNK s ..
// + cnt - 1) hold one? Slot 64 s + j lies (p - 1 - slot) mod n positions back; those distances run d .. d + cnt - 1
// (mod n) from the chunk's last slot down to its first.
__device__ __forceinline__ bool ring_chunk_live(long long p, long long L, int n, int s, int cnt) {
    long long d = (p - 1 - (long long)s * CHUNK - (cnt - 1)) % n;
    if (d < 0) d += n;
    return d < L || d + cnt - 1 >= n;  // (the second: the run passes distance 0, the newest position)
}

// Round 19: on tensor cores, cuda_ops attn_decode_kernel's scheme for 32 query rows (DB block rows x G <= 3 heads,
// padded). Per 64-key chunk: K and V to shared memory; S = Q K^T (WMMA 16x16x16, fp16 inputs, fp32 sums; Q rounded to
// fp16 as in the target's attention) on 8 warps (rows 16 (w >> 2) .. + 15, keys 16 (w & 3) .. + 15); the chunk
// softmax in fp32, 8 threads per row; O = P V (P in fp16) on 8 warps (rows 16 (w >> 2), dimensions 32 (w & 3) .. + 31),
// merged into the row's running output by its 8 softmax threads (16 dimensions each). The next live chunks' K/V loads
// are in flight in registers while a chunk is computed. The CUDA-core kernel it replaces (fp32 dot products, one row
// per warp at a time) spent ~3.5 us per chunk and kv head: at 34k tokens of context its drafting cycles were 1.6-1.8
// ms slower. Dynamic shared memory: DATT_SMEM bytes (d_attn_init raises the 48 KB default once).
#define DQR 32                              // query rows per block (padded)
#define DTS 80                              // score rows (floats)
#define DTO 132                             // chunk-output rows (floats)
#define DTU (DQR * TQ / 2 + DQR * DTS)      // floats: [Q fp16 | scores], later the chunk output (DQR * DTO <= DTU)
constexpr int DATT_SMEM = 2 * CHUNK * LCK * 2 + DTU * 4 + DQR * TP * 2 + CHUNK * 4;

__global__ void __launch_bounds__(256) dattn_tc_kernel(
        const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
        const float* __restrict__ kb, const float* __restrict__ vb, const int64_t* __restrict__ pos_p, int full, int W,
        int n, int nkv, int G, int S, float scale, float* __restrict__ pm, float* __restrict__ pl,
        float* __restrict__ pacc, int skip) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char dsm[];
    __half* ks = reinterpret_cast<__half*>(dsm);
    __half* vs = ks + CHUNK * LCK;
    float* ub = reinterpret_cast<float*>(vs + CHUNK * LCK);
    __half* ph = reinterpret_cast<__half*>(ub + DTU);
    int* kok = reinterpret_cast<int*>(ph + DQR * TP);
    __half* qh = reinterpret_cast<__half*>(ub);  // Q rows (TQ halves each), before the first chunk
    float* sf = ub + DQR * TQ / 2;               // scores [DQR][DTS]
    float* of = ub;                              // chunk output [DQR][DTO] (Q dead, scores consumed)
    const int kvh = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, mt = warp >> 2, wq = warp & 3;
    const int r = tid >> 3, q8 = tid & 7;        // softmax and merge: row r, keys q8 + 8 j, dimensions 16 q8 .. + 15
    const int nh = nkv * G, NQ = DB * G, NS = gridDim.y - 1;
    const long long p = pos_p[0], lo = full ? 0 : p - W;
    const bool blk = blockIdx.y == NS;
    const int Sv = blk ? 1 : (full ? (int)min((long long)S, (p - 1) / CHUNK + 1LL) : S);
    const long long live = full ? p : min(p, (long long)W);
    auto nxt = [&](int c) {  // this block's first chunk at or after c that holds a live key
        if (!blk && !full && skip)
            while (c < Sv && !ring_chunk_live(p, live, n, c, min(CHUNK, n - c * CHUNK))) c += NS;
        return c;
    };
    auto load = [&](TcRegs<false>& R, int c) {
        if (!blk) {
            tc_load<false>(R, kc, vc, nullptr, nullptr, c, n, nkv, kvh);
            return;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // the block keys: DB rows of kb / vb (fp32) as fp16
            const int i = tid + 256 * j, row = i >> 4, c16 = i & 15;
            uint4 kk = make_uint4(0u, 0u, 0u, 0u), vv = kk;
            if (row < DB) {
                const size_t o = ((size_t)row * nkv + kvh) * HD + c16 * 8;
                const float4 k0 = *reinterpret_cast<const float4*>(kb + o), k1 = *reinterpret_cast<const float4*>(kb + o + 4);
                const float4 v0 = *reinterpret_cast<const float4*>(vb + o), v1 = *reinterpret_cast<const float4*>(vb + o + 4);
                __half2 h[4];
                h[0] = __floats2half2_rn(k0.x, k0.y); h[1] = __floats2half2_rn(k0.z, k0.w);
                h[2] = __floats2half2_rn(k1.x, k1.y); h[3] = __floats2half2_rn(k1.z, k1.w);
                kk = *reinterpret_cast<const uint4*>(h);
                h[0] = __floats2half2_rn(v0.x, v0.y); h[1] = __floats2half2_rn(v0.z, v0.w);
                h[2] = __floats2half2_rn(v1.x, v1.y); h[3] = __floats2half2_rn(v1.z, v1.w);
                vv = *reinterpret_cast<const uint4*>(h);
            }
            R.k[j] = kk;
            R.v[j] = vv;
        }
    };
    int c0 = nxt(blk ? 0 : (int)blockIdx.y);
    int c1 = c0 < Sv ? nxt(c0 + (blk ? 1 : NS)) : Sv;
    TcRegs<false> PA, PB;
    if (c0 < Sv) load(PA, c0);
    if (c1 < Sv) load(PB, c1);
    for (int idx = tid; idx < DQR * HD; idx += 256) {
        const int rr = idx / HD, d = idx % HD;
        const float v = rr < NQ ? q[((size_t)(rr / G) * nh + kvh * G + rr % G) * HD + d] : 0.f;
        qh[rr * TQ + d] = __float2half_rn(v);
    }
    for (int idx = tid; idx < DQR * TP; idx += 256) ph[idx] = __float2half_rn(0.f);
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) wmma::load_matrix_sync(qa[k], qh + 16 * mt * TQ + 16 * k, TQ);
    float RM = -INFINITY, RL = 0.f;
    float4 A[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) A[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    auto chunk = [&](TcRegs<false>& R, int c, int cnext) {
        // (the previous chunk's readers of ks / vs / kok / ph / of all passed its last barrier)
        attn_store<false>(R, ks, vs, nullptr, nullptr);
        if (tid < CHUNK) {
            bool ok;
            if (blk) {
                ok = tid < DB;
            } else {
                const int start = c * CHUNK;
                ok = tid < min(CHUNK, n - start);
                if (ok) {
                    const long long slot = start + tid;
                    long long kp;
                    if (full) {
                        kp = slot;
                    } else {
                        long long m = (p - 1 - slot) % n;
                        if (m < 0) m += n;
                        kp = p - 1 - m;
                    }
                    ok = kp >= 0 && kp >= lo && kp < p;
                }
            }
            kok[tid] = ok ? 1 : 0;
        }
        __syncthreads();  // (also: Q's fragments were loaded before the first chunk's scores overwrite nothing of Q)
        if (cnext < Sv) load(R, cnext);
        {  // S = Q K^T: rows 16 mt .. + 15, keys 16 wq .. + 15
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kbf;
                wmma::load_matrix_sync(kbf, ks + 16 * wq * LCK + 16 * k, LCK);
                wmma::mma_sync(sacc, qa[k], kbf, sacc);
            }
            wmma::store_matrix_sync(sf + 16 * mt * DTS + 16 * wq, sacc, DTS, wmma::mem_row_major);
        }
        __syncthreads();
        float f1 = 1.f, f2 = 0.f;
        if (r < NQ) {  // softmax of row r (a group of 8 threads; NQ is a multiple of 4: whole warps)
            float x[8], m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = q8 + 8 * j;
                x[j] = kok[key] ? sf[r * DTS + key] * scale : -INFINITY;
                m = fmaxf(m, x[j]);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float l = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = m == -INFINITY ? 0.f : __expf(x[j] - m);
                l += e;
                ph[r * TP + q8 + 8 * j] = __float2half_rn(e);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            if (m != -INFINITY) {
                const float M2 = fmaxf(RM, m);
                f1 = RM == -INFINITY ? 0.f : __expf(RM - M2);
                f2 = __expf(m - M2);
                RL = RL * f1 + l * f2;
                RM = M2;
            }
        }
        __syncthreads();  // P ready; the scores are consumed
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // O = P V: rows 16 mt .. + 15, dimensions 32 wq + 16 h .. + 15
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc;
            wmma::fill_fragment(oacc, 0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vbf;
                wmma::load_matrix_sync(pa, ph + 16 * mt * TP + 16 * k, TP);
                wmma::load_matrix_sync(vbf, vs + 16 * k * LCK + 32 * wq + 16 * h, LCK);
                wmma::mma_sync(oacc, pa, vbf, oacc);
            }
            wmma::store_matrix_sync(of + 16 * mt * DTO + 32 * wq + 16 * h, oacc, DTO, wmma::mem_row_major);
        }
        __syncthreads();
        if (r < NQ) {  // merge row r, dimensions 16 q8 .. + 15
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 o = *reinterpret_cast<const float4*>(of + r * DTO + 16 * q8 + 4 * i);
                A[i] = make_float4(A[i].x * f1 + o.x * f2, A[i].y * f1 + o.y * f2, A[i].z * f1 + o.z * f2,
                                   A[i].w * f1 + o.w * f2);
            }
        }
    };
    const int step = blk ? 1 : NS;
    while (c0 < Sv) {
        const int c2 = c1 < Sv ? nxt(c1 + step) : Sv;
        chunk(PA, c0, c2);
        if (c1 >= Sv) break;
        const int c3 = c2 < Sv ? nxt(c2 + step) : Sv;
        chunk(PB, c1, c3);
        c0 = c2;
        c1 = c3;
    }
    if (r < NQ) {  // one partial per block: column blockIdx.y (the block keys: column NS); row stride NS + 1
        const size_t row = (size_t)(r / G) * nh + kvh * G + r % G;
        float4* dst = reinterpret_cast<float4*>(pacc + (row * (NS + 1) + blockIdx.y) * HD + 16 * q8);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = A[i];
        if (q8 == 0) {
            pm[row * (NS + 1) + blockIdx.y] = RM;
            pl[row * (NS + 1) + blockIdx.y] = RL;
        }
    }
}

// merge the NS context partials and the block partial of row (t, h); grid DB * nh, HD threads; out [DB][nh * HD]
__global__ void dattn_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                     const float* __restrict__ pacc, int NS, int nh, float* __restrict__ out) {
    const int row = blockIdx.x, u = row / nh, h = row % nh, dim = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s <= NS; ++s) M = fmaxf(M, pm[(size_t)row * (NS + 1) + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s <= NS; ++s) {
        const float m = pm[(size_t)row * (NS + 1) + s];
        if (m == -INFINITY) continue;
        const float w = __expf(m - M);
        L += pl[(size_t)row * (NS + 1) + s] * w;
        A += pacc[((size_t)row * (NS + 1) + s) * HD + dim] * w;
    }
    out[(size_t)u * nh * HD + h * HD + dim] = A / L;
}

// ------------------------------------------------------------------------------------------------ post / activation
// x[t] += part[t] + peer's part[t] (all DB rows), then h16[t] = fp16(rms(x[t]) * w) when w is set. One block.
struct DPostArgs { const float* part; float* x; const float* w; float* h16; ARArgs ar; float eps; };

__global__ void __launch_bounds__(FT) dpost_kernel(const DPostArgs a) {
    __shared__ float red[32 + DB];
    block_allreduce_add(a.part, a.x, DB * FH, a.ar);
    if (a.w == nullptr) return;
    const int tid = threadIdx.x, gs = FT / DB, t = tid / gs, li = tid % gs;
    float ss[1] = {0.f};
    for (int i = li; i < FH; i += gs) ss[0] += a.x[t * FH + i] * a.x[t * FH + i];
    group_sum<1>(ss, red, gs);
    const float r = rsqrtf(ss[0] / FH + a.eps);
    for (int i = li; i < FH; i += gs) a.h16[t * FH + i] = r16(a.x[t * FH + i] * r * a.w[i]);
}

// a[t][i] = fp16(silu(g) * u); gu [nt][2 Il] (gate rows, then up rows)
__global__ void dact_kernel(const float* __restrict__ gu, float* __restrict__ act, int Il, int nt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nt * Il) return;
    const int t = idx / Il, i = idx % Il;
    const float g = gu[(size_t)t * 2 * Il + i], u = gu[(size_t)t * 2 * Il + Il + i];
    act[idx] = r16(g / (1.f + __expf(-g)) * u);
}

// ------------------------------------------------------------------------------------------------ recurrent head
// part A: j = Wsx @ [state, W1[prev]] + jc + jx + b (Wsx: rnn_proj columns 0..2R-1, fp16 [3R, 2R]); 16 rows per block
// (8 warps x 2). The last block updates the state: gate = sigmoid(j0), cand = tanh(j1), state = cand + gate *
// (state - cand), latent = tanh(j2).
struct DHeadAArgs { const __half* Wsx; const __half* W1; const int64_t* prev; float* state; const float* jc;
                    const float* jx; const float* b; float* j; float* latent; int* counter; };

__global__ void __launch_bounds__(256) dhead_a_kernel(const DHeadAArgs a) {
    constexpr int R = 256, K = 2 * R, KC = K / 256;
    __shared__ __align__(16) float xs[K];
    __shared__ int s_last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const long long pv = a.prev[0];
    for (int i = tid; i < R; i += 256) {
        xs[i] = a.state[i];
        xs[R + i] = __half2float(a.W1[pv * R + i]);
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = blockIdx.x * 16 + warp * 2 + rr;
        const uint4* Wr = reinterpret_cast<const uint4*>(a.Wsx + (size_t)r * K);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < KC; ++i) acc += dot8h(__ldg(Wr + lane + 32 * i), xs + (lane + 32 * i) * 8);
        acc = warp_sum(acc);
        if (lane == 0) a.j[r] = acc + a.jc[r] + a.jx[r] + a.b[r];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(a.counter, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (s_last) {
        __threadfence();
        for (int i = tid; i < R; i += 256) {
            const float g = 1.f / (1.f + __expf(-__ldcg(a.j + i))), c = tanhf(__ldcg(a.j + R + i));
            a.state[i] = c + g * (a.state[i] - c);
            a.latent[i] = tanhf(__ldcg(a.j + 2 * R + i));
        }
        if (tid == 0) *a.counter = 0;
    }
}

// (value, index) -> the warp's first maximum (ties to the lower index), in every lane
__device__ __forceinline__ void warp_first_max(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
}

// part B: logit[v] = softcap(base[v] + M[v] . latent + Mb[v]) over the local vocabulary; first maximum per block,
// then the last block takes the local first maximum, exchanges it with the peer rank (rank 0 holds the lower token
// ids) and writes the global first argmax to prev and tok_out. M (the step's largest read): F4 = 0, int8 [Vl, R] as
// engine.quant8 with fp16 scales Msc [Vl, R / 64] (27 MB per GPU); F4 = 1 (Round 21), NVFP4 rows (draft_tp.nvfp4:
// E2M1 codes [Vl, R / 2], e4m3 scales Ms [Vl, R / 16], fp32 row scales Mf; 15 MB)
struct DHeadBArgs { const uint8_t* M; const __half* Msc; const uint8_t* Ms; const float* Mf; const float* Mb;
                    const float* base; const float* latent; float* bval; int* bidx; int* counter; int64_t* prev;
                    int64_t* tok_out; int Vl; float cap; ARArgs ar; };

#define HB_RPW 16
template <int F4>
__global__ void __launch_bounds__(256) dhead_b_kernel(const DHeadBArgs a) {
    __shared__ __align__(16) float xs[256];
    __shared__ float wv[8], wv4[32];
    __shared__ int wi[8], wi4[32];
    __shared__ int s_last;
    __shared__ float ex[2], px[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    xs[tid] = a.latent[tid];
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * HB_RPW;
    uint2 w[F4 ? 1 : HB_RPW];
    uint32_t w4[F4 ? HB_RPW : 1];
    float sc[HB_RPW];
#pragma unroll
    for (int k = 0; k < HB_RPW; ++k) {
        const int r = min(r0 + k, a.Vl - 1);
        if (F4) {  // lane: values 8 lane .. + 7 (one code word), their block's scale times the row's (and 2^14)
            w4[k] = __ldg(reinterpret_cast<const uint32_t*>(a.M + (size_t)r * 128) + lane);
            sc[k] = e4m3f(__ldg(a.Ms + (size_t)r * 16 + (lane >> 1))) * (__ldg(a.Mf + r) * 16384.f);
        } else {
            w[k] = __ldg(reinterpret_cast<const uint2*>(a.M + (size_t)r * 256) + lane);
            sc[k] = __half2float(__ldg(a.Msc + (size_t)r * 4 + (lane >> 3)));
        }
    }
    const float4 xa = *reinterpret_cast<const float4*>(xs + lane * 8);
    const float4 xb = *reinterpret_cast<const float4*>(xs + lane * 8 + 4);
    float best = -INFINITY, mine = -INFINITY;  // (F4 2: lane k holds row r0 + k's value)
    int bi = 0x7fffffff;
#pragma unroll
    for (int k = 0; k < HB_RPW; ++k) {
        float dot;
        if (F4) {  // E2M1 values * 2^-14 (cuda_ops e2m1w): nibble n and n + 4 per half2
            const uint32_t q = w4[k];
            const float2 v04 = e2m1w(q << 9, q << 12), v15 = e2m1w(q << 5, q << 8);
            const float2 v26 = e2m1w(q << 1, q << 4), v37 = e2m1w(q >> 3, q);
            const float d4 = v04.x * xa.x + v15.x * xa.y + v26.x * xa.z + v37.x * xa.w +
                             v04.y * xb.x + v15.y * xb.y + v26.y * xb.z + v37.y * xb.w;
            dot = warp_sum(sc[k] * d4);
        } else {
            const float kk = 8388736.f;  // int8 codes q + 128 -> q via the 2^23 mantissa trick (gemv_n_row8)
            const float d8 = (__int_as_float(__byte_perm(w[k].x, 0x4B000000u, 0x7650)) - kk) * xa.x +
                             (__int_as_float(__byte_perm(w[k].x, 0x4B000000u, 0x7651)) - kk) * xa.y +
                             (__int_as_float(__byte_perm(w[k].x, 0x4B000000u, 0x7652)) - kk) * xa.z +
                             (__int_as_float(__byte_perm(w[k].x, 0x4B000000u, 0x7653)) - kk) * xa.w +
                             (__int_as_float(__byte_perm(w[k].y, 0x4B000000u, 0x7650)) - kk) * xb.x +
                             (__int_as_float(__byte_perm(w[k].y, 0x4B000000u, 0x7651)) - kk) * xb.y +
                             (__int_as_float(__byte_perm(w[k].y, 0x4B000000u, 0x7652)) - kk) * xb.z +
                             (__int_as_float(__byte_perm(w[k].y, 0x4B000000u, 0x7653)) - kk) * xb.w;
            dot = warp_sum(sc[k] * d8);
        }
        const int r = r0 + k;
        if (F4 == 2) {
            if (lane == k && r < a.Vl) mine = a.base[r] + dot + a.Mb[r];  // (the softcap keeps the order)
        } else if (r < a.Vl) {
            const float lg = tanhf((a.base[r] + dot + a.Mb[r]) / a.cap) * a.cap;
            if (lg > best) {
                best = lg;
                bi = r;
            }
        }
    }
    if (F4 == 2) {  // the warp's 4 best rows, then the block's 4 best of those 32, into cval / cidx [block][4]
        float* cv = wv4;
        int* ci = wi4;
        int idx = r0 + lane;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = mine;
            int i = lane < HB_RPW ? idx : 0x7fffffff;
            warp_first_max(v, i);
            if (lane == 0) {
                cv[warp * 4 + t] = v;
                ci[warp * 4 + t] = i;
            }
            if (lane < HB_RPW && idx == i) mine = -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            float v0 = cv[lane];
            int i0 = ci[lane];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float v = v0;
                int i = i0;
                warp_first_max(v, i);
                if (lane == 0) {
                    a.bval[blockIdx.x * 4 + t] = v;
                    a.bidx[blockIdx.x * 4 + t] = i;
                }
                if (i0 == i) v0 = -INFINITY;
            }
        }
        return;
    }
    if (lane == 0) {
        wv[warp] = best;
        wi[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float bb = -INFINITY;
        int ii = 0x7fffffff;
        for (int q = 0; q < 8; ++q)
            if (wv[q] > bb) {
                bb = wv[q];
                ii = wi[q];
            }
        a.bval[blockIdx.x] = bb;
        a.bidx[blockIdx.x] = ii;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(a.counter, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < 32) {  // warp 0: first maximum over the blocks (in block order)
        float bb = -INFINITY;
        int ii = 0x7fffffff;
        for (int q = lane; q < (int)gridDim.x; q += 32) {
            const float v = __ldcg(a.bval + q);
            const int i = __ldcg(a.bidx + q);
            if (v > bb || (v == bb && i < ii)) {
                bb = v;
                ii = i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
            const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
            if (ov > bb || (ov == bb && oi < ii)) {
                bb = ov;
                ii = oi;
            }
        }
        if (lane == 0) {
            ex[0] = bb;
            ex[1] = (float)(ii + a.ar.rank * a.Vl);  // global token id (exact in fp32 below 2^24)
        }
    }
    __syncthreads();
    block_exchange_n(ex, px, 2, a.ar);
    if (tid == 0) {
        const bool mine = ex[0] > px[0] || (ex[0] == px[0] && ex[1] < px[1]);
        const long long g = (long long)(mine ? ex[1] : px[1]);
        a.prev[0] = g;
        a.tok_out[0] = g;
        *a.counter = 0;
    }
}

// part C (Round 21, after part B with F4 = 2): the HC_C best of the blocks' candidates (NVFP4 values) rescored from
// the int8 copies (the unembedding's row-major quant8 copy, M), softcap, the local first maximum exchanged with the
// peer rank: the int8 drafts' token whenever it is among those candidates, at the NVFP4 read cost.
// Round 22, sampling cycles (the decision's prm[0] = 1): both ranks' HC_C rescored candidates are exchanged instead,
// and the token is drawn from q = softmax(logit / T) over those 2 HC_C (rank 0's first; the same arithmetic on both
// ranks) with a counter-based uniform of (seed, the token's position); q goes to the decision (cn / ctok / cq of this
// draft row: spec_cuda dec5_kernel's speculative sampling keeps the draft with probability min(1, p / q)).
struct DHeadCArgs { const float* cval; const int* cidx; const uint8_t* U8; const __half* Usc; const uint8_t* M8;
                    const __half* Msc; const float* Mb; const float* h; const float* latent; int64_t* prev;
                    int64_t* tok_out; int ncand, Vl; float cap; ARArgs ar;
                    const int64_t* prm; const int64_t* pos; int step; int* cn; long long* ctok; double* cq;
                    float* conf; };

__device__ __forceinline__ unsigned long long dmix64(unsigned long long z) {  // splitmix64 (spec_cuda smix64)
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

#define HC_C 16
#define HC_PER 16  // candidates per thread: <= 4096 per launch
__global__ void __launch_bounds__(256) dhead_c_kernel(const DHeadCArgs a) {
    __shared__ float wv[8 * HC_C], rv[HC_C];
    __shared__ int wi[8 * HC_C], sel[HC_C], ri[HC_C];
    __shared__ float ex[3], px[3], sx[2 * HC_C], spx[2 * HC_C];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {  // each warp's HC_C best of its share, then warp 0's HC_C best of those
        float v[HC_PER];
        int ix[HC_PER];
#pragma unroll
        for (int j = 0; j < HC_PER; ++j) {
            const int c = tid + 256 * j;
            v[j] = c < a.ncand ? __ldcg(a.cval + c) : -INFINITY;
            ix[j] = c < a.ncand ? __ldcg(a.cidx + c) : 0x7fffffff;
        }
        for (int t = 0; t < HC_C; ++t) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < HC_PER; ++j)
                if (v[j] > bv || (v[j] == bv && ix[j] < bi)) {
                    bv = v[j];
                    bi = ix[j];
                }
            warp_first_max(bv, bi);
            if (lane == 0) {
                wv[warp * HC_C + t] = bv;
                wi[warp * HC_C + t] = bi;
            }
#pragma unroll
            for (int j = 0; j < HC_PER; ++j)
                if (ix[j] == bi) v[j] = -INFINITY;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float v[8 * HC_C / 32];
        int ix[8 * HC_C / 32];
#pragma unroll
        for (int j = 0; j < 8 * HC_C / 32; ++j) {
            v[j] = wv[lane + 32 * j];
            ix[j] = wi[lane + 32 * j];
        }
        for (int t = 0; t < HC_C; ++t) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8 * HC_C / 32; ++j)
                if (v[j] > bv || (v[j] == bv && ix[j] < bi)) {
                    bv = v[j];
                    bi = ix[j];
                }
            warp_first_max(bv, bi);
            if (lane == 0) sel[t] = bv > -INFINITY ? bi : -1;
#pragma unroll
            for (int j = 0; j < 8 * HC_C / 32; ++j)
                if (ix[j] == bi) v[j] = -INFINITY;
        }
    }
    __syncthreads();
    const float kk = 8388736.f;  // int8 codes q + 128 -> q (the 2^23 mantissa trick)
    auto dot8 = [&](uint2 w, float4 p, float4 q) {
        return (__int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7650)) - kk) * p.x +
               (__int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7651)) - kk) * p.y +
               (__int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7652)) - kk) * p.z +
               (__int_as_float(__byte_perm(w.x, 0x4B000000u, 0x7653)) - kk) * p.w +
               (__int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7650)) - kk) * q.x +
               (__int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7651)) - kk) * q.y +
               (__int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7652)) - kk) * q.z +
               (__int_as_float(__byte_perm(w.y, 0x4B000000u, 0x7653)) - kk) * q.w;
    };
    for (int q = warp; q < HC_C; q += 8) {  // warp: candidate q's int8 logit (base row and M row: quant8 layouts)
        const int r = sel[q];
        float u = 0.f, mm = 0.f;
        if (r >= 0) {
            const uint2* ur = reinterpret_cast<const uint2*>(a.U8 + (size_t)r * FH);
#pragma unroll
            for (int it = 0; it < FH / 256; ++it) {  // bytes 8 i .. + 7, i = lane + 32 it (scale group i / 8)
                const int i = lane + 32 * it;
                const float4 p = *reinterpret_cast<const float4*>(a.h + 8 * i);
                const float4 pq = *reinterpret_cast<const float4*>(a.h + 8 * i + 4);
                u += dot8(__ldg(ur + i), p, pq) * __half2float(__ldg(a.Usc + (size_t)r * (FH / 64) + (i >> 3)));
            }
            const float4 p = *reinterpret_cast<const float4*>(a.latent + 8 * lane);
            const float4 pq = *reinterpret_cast<const float4*>(a.latent + 8 * lane + 4);
            mm = dot8(__ldg(reinterpret_cast<const uint2*>(a.M8 + (size_t)r * 256) + lane), p, pq) *
                 __half2float(__ldg(a.Msc + (size_t)r * 4 + (lane >> 3)));
        }
        u = warp_sum(u);
        mm = warp_sum(mm);
        if (lane == 0) {
            rv[q] = r >= 0 ? tanhf((u + mm + a.Mb[r]) / a.cap) * a.cap : -INFINITY;
            ri[q] = r >= 0 ? r : 0x7fffffff;
        }
    }
    __syncthreads();
    const bool samp = a.prm != nullptr && a.prm[0] == 1;
    if (samp) {  // both ranks' candidates: logits, then global ids (-1: none)
        if (tid < HC_C) {
            const bool on = ri[tid] != 0x7fffffff;
            sx[tid] = on ? rv[tid] : -INFINITY;
            sx[HC_C + tid] = on ? (float)(ri[tid] + a.ar.rank * a.Vl) : -1.f;
        }
        __syncthreads();
        block_exchange_n(sx, spx, 2 * HC_C, a.ar);
        if (tid == 0) {
            const float* lo = a.ar.rank == 0 ? sx : spx;
            const float* hi = a.ar.rank == 0 ? spx : sx;
            float lg[2 * HC_C];
            long long tk[2 * HC_C];
            float mx = -INFINITY;
            for (int c = 0; c < 2 * HC_C; ++c) {
                const float* src = c < HC_C ? lo : hi;
                const int j = c < HC_C ? c : c - HC_C;
                lg[c] = src[HC_C + j] >= 0.f ? src[j] : -INFINITY;
                tk[c] = src[HC_C + j] >= 0.f ? (long long)src[HC_C + j] : -1ll;
                mx = fmaxf(mx, lg[c]);
            }
            const double invT = 1.0 / __longlong_as_double((long long)a.prm[3]);
            double w[2 * HC_C], W = 0.0;
            for (int c = 0; c < 2 * HC_C; ++c) {
                w[c] = tk[c] >= 0 ? exp((double)(lg[c] - mx) * invT) : 0.0;
                W += w[c];
            }
            const long long P = a.pos[0] + 1 + a.step;  // the drafted token's position
            const unsigned long long z = dmix64(dmix64((unsigned long long)a.prm[2] ^ 0x6A09E667F3BCC909ull) ^
                                                dmix64((unsigned long long)P));
            const double u = (double)(z >> 11) * 0x1.0p-53;
            int pick = -1;
            double cum = 0.0;
            for (int c = 0; c < 2 * HC_C; ++c) {
                const double q = w[c] / W;
                a.ctok[c] = tk[c];
                a.cq[c] = q;
                if (q > 0.0) {
                    if (pick < 0 || u >= cum) pick = c;
                    cum += q;
                }
            }
            a.cn[0] = 2 * HC_C;
            a.prev[0] = tk[pick];
            a.tok_out[0] = tk[pick];
            if (a.conf != nullptr) a.conf[0] = (float)(1.0 / W);  // the top candidate's q
        }
        return;
    }
    if (warp == 0) {
        const float own = lane < HC_C ? rv[lane] : -INFINITY;
        float bv = own;
        int bi = lane < HC_C ? ri[lane] : 0x7fffffff;
        warp_first_max(bv, bi);
        // the local candidates' softmax mass at T = 1 relative to the local maximum (for the confidence)
        const float w = warp_sum(own > -INFINITY ? __expf(own - bv) : 0.f);
        if (lane == 0) {
            ex[0] = bv;
            ex[1] = (float)(bi + a.ar.rank * a.Vl);  // global token id (exact in fp32 below 2^24)
            ex[2] = w;
        }
    }
    __syncthreads();
    block_exchange_n(ex, px, 3, a.ar);
    if (tid == 0) {
        const bool mine = ex[0] > px[0] || (ex[0] == px[0] && ex[1] < px[1]);
        const long long g = (long long)(mine ? ex[1] : px[1]);
        a.prev[0] = g;
        a.tok_out[0] = g;
        if (a.conf != nullptr) {  // the draft's confidence: the top candidate's softmax over both ranks' 16 at T = 1
            const float m = fmaxf(ex[0], px[0]);
            const float z = (ex[0] > -INFINITY ? ex[2] * __expf(ex[0] - m) : 0.f) +
                            (px[0] > -INFINITY ? px[2] * __expf(px[0] - m) : 0.f);
            a.conf[0] = z > 0.f ? 1.f / z : 0.f;
        }
    }
}

// ------------------------------------------------------------------------------------------------ base logits, NVFP4
// Round 21. out[s][v] = U4[v] . h[1 + s] for s < k (the draft rows 1..k) over the local vocabulary, from an NVFP4 copy
// of the unembedding (draft_tp.nvfp4: E2M1 values v, e4m3 scales s per 16, fp32 row scales f; 134 MB per GPU instead
// of the int8 copy's 245 MB, read once per drafting cycle; only the proposals depend on it). Chunk-major like the
// experts (W[c][v][16 B], S[c][v][2 B], c = 32 inputs, rows padded to Vp = 32 n) so that moe_gu_t_kernel's warp tile
// and decode apply: A = (v * 2^-14) * (s * 2^7) exact in fp16, B = the h rows as fp16 pairs (fp16-exact values), fp32
// sums, times f * 128. Persistent blocks over 32-row tiles (block b: tiles b, b + grid, ...); a thread loads the next
// tile's group while it computes the current one (moe_down_p_kernel's pipelining).
struct DBase4Args { const uint8_t* W; const uint8_t* S; const float* f; const float* h; float* out; int Vl, Vp, k; };

__global__ void __launch_bounds__(256, 2) dbase4_kernel(const DBase4Args a) {
    constexpr int C = FH / 32, XS = C * 16 + 4;
    extern __shared__ __align__(16) unsigned b4sm[];
    unsigned* xb = b4sm;                                                          // [k][XS]
    float (*red)[32][9] = reinterpret_cast<float (*)[32][9]>(b4sm + a.k * XS);   // [4][32][9]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, kq = warp >> 1;
    const int k = a.k, ntile = a.Vp / 32, c0 = kq * 18, rw = (warp & 1) * 16 + g;
    int T = (int)blockIdx.x;
    if (T >= ntile) return;
    uint2 wa[9], wb[9];
    unsigned sab[9];
#pragma unroll
    for (int G = 0; G < 9; ++G) {
        const size_t ia = (size_t)(c0 + 2 * G + (t >> 1)) * a.Vp + T * 32 + rw;
        wa[G] = __ldg(reinterpret_cast<const uint2*>(a.W + ia * 16 + (t & 1) * 8));
        wb[G] = __ldg(reinterpret_cast<const uint2*>(a.W + (ia + 8) * 16 + (t & 1) * 8));
        sab[G] = (unsigned)__ldg(a.S + ia * 2 + (t & 1)) | ((unsigned)__ldg(a.S + (ia + 8) * 2 + (t & 1)) << 8);
    }
    for (int i = tid; i < k * C * 4; i += 256) {  // h rows 1..k as fp16 pairs (moe_gu_t_kernel's xb)
        const int u = i / (C * 4), r = i - u * (C * 4), c = r >> 2, w = r & 3;
        const float4* hs = reinterpret_cast<const float4*>(a.h + (size_t)(1 + u) * FH + 32 * c + 8 * w);
        const float4 p = hs[0], q = hs[1];
        *reinterpret_cast<uint4*>(&xb[u * XS + 16 * c + 4 * w]) =
            make_uint4(h2pack(p.x, q.x), h2pack(p.y, q.y), h2pack(p.z, q.z), h2pack(p.w, q.w));
    }
    __syncthreads();
    const bool bon = g < k;
    const unsigned* xr = xb + (bon ? g : 0) * XS + 16 * c0 + 8 * t;
    for (; T < ntile; T += (int)gridDim.x) {
        const int Tn = T + (int)gridDim.x;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int G = 0; G < 9; ++G) {
            unsigned sa, sb;
            e4m3sp(sab[G], sa, sb);
            const uint2 ua2 = wa[G], ub2 = wb[G];
            if (Tn < ntile) {  // the next tile's group G
                const size_t ia = (size_t)(c0 + 2 * G + (t >> 1)) * a.Vp + Tn * 32 + rw;
                wa[G] = __ldg(reinterpret_cast<const uint2*>(a.W + ia * 16 + (t & 1) * 8));
                wb[G] = __ldg(reinterpret_cast<const uint2*>(a.W + (ia + 8) * 16 + (t & 1) * 8));
                sab[G] = (unsigned)__ldg(a.S + ia * 2 + (t & 1)) | ((unsigned)__ldg(a.S + (ia + 8) * 2 + (t & 1)) << 8);
            }
            uint4 bq[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            if (bon) {
                bq[0] = *reinterpret_cast<const uint4*>(xr + 32 * G);
                bq[1] = *reinterpret_cast<const uint4*>(xr + 32 * G + 4);
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint32_t ua = (m >> 2) ? ua2.y : ua2.x, ub = (m >> 2) ? ub2.y : ub2.x;
                const uint4 bv = bq[m >> 2];
                const unsigned b0 = (m & 3) == 0 ? bv.x : (m & 3) == 1 ? bv.y : (m & 3) == 2 ? bv.z : bv.w;
                mma1688(acc[m & 1], hmul2u(e2m1p(ua, m & 3), sa), hmul2u(e2m1p(ub, m & 3), sb), b0);
            }
        }
        // C: rows rw (0, 1) and rw + 8 (2, 3), columns 2t, 2t + 1
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            red[kq][rw][2 * t + cc] = acc[0][cc] + acc[1][cc];
            red[kq][rw + 8][2 * t + cc] = acc[0][2 + cc] + acc[1][2 + cc];
        }
        __syncthreads();
        for (int i = tid; i < 32 * k; i += 256) {
            const int col = i >> 5, row = i & 31, v = T * 32 + row;
            if (v < a.Vl) {
                const float sm = (red[0][row][col] + red[1][row][col]) + (red[2][row][col] + red[3][row][col]);
                a.out[(size_t)col * a.Vl + v] = sm * (__ldg(a.f + v) * 128.f);
            }
        }
        __syncthreads();
    }
}

// ================================================================================================ host wrappers
// P: taps fuse norm[4] ctx16 frnn pos (9)   I: nt ntap   D: eps
void d_ctx(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 9 && I.size() == 2 && D.size() == 1, "d_ctx: bad arguments");
    DCtxArgs a;
    a.taps = PT<const float*>(P[0]); a.fuse = PT<const float*>(P[1]);
    for (int i = 0; i < 4; ++i) a.norm[i] = PT<const float*>(P[2 + i]);
    a.ctx16 = PT<float*>(P[6]); a.frnn = PT<float*>(P[7]); a.pos = PT<const int64_t*>(P[8]);
    a.ntap = (int)I[1]; a.eps = (float)D[0];
    TORCH_CHECK(a.ntap <= 4 && I[0] >= 1 && I[0] <= DB, "d_ctx: bad sizes");
    dctx_kernel<<<dim3(4, (unsigned)I[0]), 256, 0, cur()>>>(a);
}

// P: kvctx knorm[3] kc[3] vc[3] pos (11)   I: nt nkv ring[3]   D: eps theta
void d_kv_ctx(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 11 && I.size() == 5 && D.size() == 2, "d_kv_ctx: bad arguments");
    DKvArgs a;
    a.kvctx = PT<const float*>(P[0]);
    for (int i = 0; i < 3; ++i) {
        a.knorm[i] = PT<const float*>(P[1 + i]);
        a.kc[i] = PT<__half*>(P[4 + i]);
        a.vc[i] = PT<__half*>(P[7 + i]);
        a.ring[i] = (int)I[2 + i];
    }
    a.pos = PT<const int64_t*>(P[10]);
    a.nkv = (int)I[1]; a.eps = (float)D[0]; a.theta = D[1];
    dkv_ctx_kernel<<<dim3(3 * 2 * a.nkv, (unsigned)I[0]), 128, 0, cur()>>>(a);
}

// P: frnn pos tok ctx state prev [cn] (6, 7: the decision's candidate counts, cleared)   I: R
void d_sel(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK((P.size() == 6 || P.size() == 7) && I.size() == 1, "d_sel: bad arguments");
    dsel_kernel<<<1, 256, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[1]), PT<const int64_t*>(P[2]),
                                      PT<float*>(P[3]), PT<float*>(P[4]), PT<int64_t*>(P[5]), (int)I[0],
                                      P.size() == 7 ? PT<int*>(P[6]) : nullptr);
}

// P: embed tok embed_norm mask w x h16 (7)   I: -   D: teps eps
void d_emb(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 7 && D.size() == 2, "d_emb: bad arguments");
    DEmbArgs a;
    a.embed = PT<const __half*>(P[0]); a.tok = PT<const int64_t*>(P[1]); a.embed_norm = PT<const float*>(P[2]);
    a.mask = PT<const float*>(P[3]); a.w = PT<const float*>(P[4]); a.x = PT<float*>(P[5]); a.h16 = PT<float*>(P[6]);
    a.teps = (float)D[0]; a.eps = (float)D[1];
    demb_kernel<<<1, FT, 0, cur()>>>(a);
}

// P: W[3] x[3] y[3] [SC[3]] (9, or 12 with int8 weights)   I: nseg rows[3] K xstr[3] ystr[3] nt accumulate (13)
void d_gemv8(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK((P.size() == 9 || P.size() == 12) && I.size() == 13, "d_gemv8: bad arguments");
    Gemv8Args a;
    const bool w8 = P.size() == 12;
    for (int i = 0; i < 3; ++i) a.SC[i] = w8 ? PT<const __half*>(P[9 + i]) : nullptr;
    const int nseg = (int)I[0], K = (int)I[4];
    int maxrows = 0;
    for (int i = 0; i < nseg; ++i) maxrows = std::max(maxrows, (int)I[1 + i]);
    const int RB = maxrows >= 2048 ? 64 : 16;
    int nblk = 0;
    for (int i = 0; i < 3; ++i) {
        a.W[i] = PT<const __half*>(P[i]);
        a.x[i] = PT<const float*>(P[3 + i]);
        a.y[i] = PT<float*>(P[6 + i]);
        a.rows[i] = i < nseg ? (int)I[1 + i] : 0;
        a.blk0[i] = i < nseg ? nblk : 1 << 30;
        a.xstr[i] = (int)I[5 + i];
        a.ystr[i] = (int)I[8 + i];
        nblk += (a.rows[i] + RB - 1) / RB;
    }
    a.nt = (int)I[11];
    a.accumulate = (int)I[12];
    TORCH_CHECK(a.nt >= 1 && a.nt <= DB, "d_gemv8: bad row count");
    const size_t smem = (size_t)a.nt * K * sizeof(__half);
    if (w8) {
        if (K == 2304 && RB == 64) gemv8_w8_kernel<9, 64><<<nblk, 256, smem, cur()>>>(a);
        else if (K == 2304) gemv8_w8_kernel<9, 16><<<nblk, 256, smem, cur()>>>(a);
        else if (K == 1536 && RB == 64) gemv8_w8_kernel<6, 64><<<nblk, 256, smem, cur()>>>(a);
        else if (K == 1536) gemv8_w8_kernel<6, 16><<<nblk, 256, smem, cur()>>>(a);
        else TORCH_CHECK(false, "d_gemv8: unsupported K ", K);
        return;
    }
    if (K == 2304 && RB == 64) gemv8_kernel<9, 64><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 2304) gemv8_kernel<9, 16><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 1536 && RB == 64) gemv8_kernel<6, 64><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 1536) gemv8_kernel<6, 16><<<nblk, 256, smem, cur()>>>(a);
    else TORCH_CHECK(false, "d_gemv8: unsupported K ", K);
}

// P: W scales (int8 in the tiled layout: engine.tile8) x y   I: rows K xstr ystr nt accumulate: the DB block rows on
// tensor cores (spec_cuda gemv_tc_kernel)
void d_gemv8tc(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 4 && I.size() == 6, "d_gemv8tc: bad arguments");
    TcArgs t;
    for (int i = 0; i < 3; ++i) {
        t.W[i] = nullptr; t.SC[i] = nullptr; t.x[i] = nullptr; t.y[i] = nullptr;
        t.rows[i] = 0; t.ystr[i] = 0; t.xstr[i] = 0;
    }
    t.W[0] = PT<const uint8_t*>(P[0]); t.SC[0] = PT<const __half*>(P[1]);
    t.x[0] = PT<const float*>(P[2]); t.y[0] = PT<float*>(P[3]);
    t.rows[0] = (int)I[0]; t.K = (int)I[1]; t.xstr[0] = (int)I[2]; t.ystr[0] = (int)I[3]; t.nt = (int)I[4];
    t.accumulate = (int)I[5]; t.round_out = 0; t.softcap = 0.f; t.llo = nullptr; t.llseq = nullptr; t.out16 = 0;
    TORCH_CHECK(t.K % 64 == 0 && t.K <= 2304 && t.nt >= 1 && t.nt <= DB && t.xstr[0] % 2 == 0,
                "d_gemv8tc: bad sizes");
    tc_run(t, 1, false);
}

// P: qkv qn kn q kb vb pos (7)   I: nh nkv qkvstr nt   D: eps theta
void d_qk(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 7 && I.size() == 4 && D.size() == 2, "d_qk: bad arguments");
    DQkArgs a;
    a.qkv = PT<const float*>(P[0]); a.qn = PT<const float*>(P[1]); a.kn = PT<const float*>(P[2]);
    a.q = PT<float*>(P[3]); a.kb = PT<float*>(P[4]); a.vb = PT<float*>(P[5]); a.pos = PT<const int64_t*>(P[6]);
    a.nh = (int)I[0]; a.nkv = (int)I[1]; a.qkvstr = (int)I[2]; a.eps = (float)D[0]; a.theta = D[1];
    dqk_kernel<<<dim3(a.nh + 2 * a.nkv, (unsigned)I[3]), 128, 0, cur()>>>(a);
}

// P: q kc vc kb vb pos pm pl pacc out (10)   I: full W n nkv G S NS [skip] (skip 0: scan dead ring chunks too; tools)
// (d_attn_init first)
void d_attn(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 10 && (I.size() == 7 || I.size() == 8), "d_attn: bad arguments");
    const int full = (int)I[0], W = (int)I[1], n = (int)I[2], nkv = (int)I[3], G = (int)I[4], S = (int)I[5];
    const int NS = (int)I[6], skip = I.size() == 8 ? (int)I[7] : 1;
    TORCH_CHECK(G <= 3, "d_attn: too many query heads per kv head");
    dattn_tc_kernel<<<dim3(nkv, NS + 1), 256, DATT_SMEM, cur()>>>(PT<const float*>(P[0]), PT<const __half*>(P[1]),
        PT<const __half*>(P[2]), PT<const float*>(P[3]), PT<const float*>(P[4]), PT<const int64_t*>(P[5]), full, W, n,
        nkv, G, S, 1.f / sqrtf((float)HD), PT<float*>(P[6]), PT<float*>(P[7]), PT<float*>(P[8]), skip);
    dattn_combine_kernel<<<DB * nkv * G, HD, 0, cur()>>>(PT<const float*>(P[6]), PT<const float*>(P[7]),
        PT<const float*>(P[8]), NS, nkv * G, PT<float*>(P[9]));
}

// dattn_tc_kernel's dynamic shared memory over the 48 KB default (once, outside any graph capture)
void d_attn_init() {
    TORCH_CHECK(cudaFuncSetAttribute(dattn_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DATT_SMEM) ==
                cudaSuccess, "d_attn_init: cannot raise the shared memory limit");
}

// P: part x w h16 ar_flags ar_data ar_counter (7)   I: ar_cap ar_rank   D: eps
void d_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 7 && I.size() == 2 && D.size() == 1, "d_post: bad arguments");
    DPostArgs a;
    a.part = PT<const float*>(P[0]); a.x = PT<float*>(P[1]); a.w = PT<const float*>(P[2]); a.h16 = PT<float*>(P[3]);
    a.ar = make_ar(P[4], P[5], P[6], I[0], I[1]);
    a.eps = (float)D[0];
    dpost_kernel<<<1, FT, 0, cur()>>>(a);
}

// P: gu act   I: Il nt
void d_act(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 2 && I.size() == 2, "d_act: bad arguments");
    const int Il = (int)I[0], nt = (int)I[1];
    dact_kernel<<<(nt * Il + 255) / 256, 256, 0, cur()>>>(PT<const float*>(P[0]), PT<float*>(P[1]), Il, nt);
}

// P: Wsx W1 prev state jc jx b j latent counter (10)   I: rows
void d_head_a(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 10 && I.size() == 1 && I[0] == 768, "d_head_a: bad arguments");
    DHeadAArgs a;
    a.Wsx = PT<const __half*>(P[0]); a.W1 = PT<const __half*>(P[1]); a.prev = PT<const int64_t*>(P[2]);
    a.state = PT<float*>(P[3]); a.jc = PT<const float*>(P[4]); a.jx = PT<const float*>(P[5]); a.b = PT<const float*>(P[6]);
    a.j = PT<float*>(P[7]); a.latent = PT<float*>(P[8]); a.counter = PT<int*>(P[9]);
    dhead_a_kernel<<<768 / 16, 256, 0, cur()>>>(a);
}

// P: M Msc Mb base latent bval bidx counter prev tok_out ar_flags ar_data ar_counter (13: int8 M), or
// M Ms Mf Mb base ... (14: NVFP4 M)   I: Vl ar_cap ar_rank [cand]   D: cap. cand = 1 (NVFP4 M): no argmax, each
// block's 4 best rows into bval / bidx [block][4] for d_head_c
void d_head_b(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 13 || P.size() == 14) && (I.size() == 3 || I.size() == 4) && D.size() == 1,
                "d_head_b: bad arguments");
    const bool cand = I.size() == 4 && I[3] != 0;
    TORCH_CHECK(!cand || P.size() == 14, "d_head_b: candidates need the NVFP4 M");
    const int o = (int)P.size() - 13;
    DHeadBArgs a;
    a.M = PT<const uint8_t*>(P[0]);
    a.Msc = o ? nullptr : PT<const __half*>(P[1]);
    a.Ms = o ? PT<const uint8_t*>(P[1]) : nullptr;
    a.Mf = o ? PT<const float*>(P[2]) : nullptr;
    a.Mb = PT<const float*>(P[2 + o]); a.base = PT<const float*>(P[3 + o]); a.latent = PT<const float*>(P[4 + o]);
    a.bval = PT<float*>(P[5 + o]); a.bidx = PT<int*>(P[6 + o]); a.counter = PT<int*>(P[7 + o]);
    a.prev = PT<int64_t*>(P[8 + o]); a.tok_out = PT<int64_t*>(P[9 + o]);
    a.ar = make_ar(P[10 + o], P[11 + o], P[12 + o], I[1], I[2]);
    a.Vl = (int)I[0]; a.cap = (float)D[0];
    const int nblk = (a.Vl + 8 * HB_RPW - 1) / (8 * HB_RPW);
    if (cand) dhead_b_kernel<2><<<nblk, 256, 0, cur()>>>(a);
    else if (o) dhead_b_kernel<1><<<nblk, 256, 0, cur()>>>(a);
    else dhead_b_kernel<0><<<nblk, 256, 0, cur()>>>(a);
}

// P: cval cidx U8 Usc M8 Msc Mb h latent prev tok_out ar_flags ar_data ar_counter (14) [prm pos cn ctok cq (19): the
// decision's parameters and this draft row's candidate slots, for sampling cycles] [conf (15 / 20): where the draft's
// confidence goes, the top candidate's probability (sampling: q at T; greedy: the softmax at T = 1 over both ranks'
// candidates)]   I: ncand Vl ar_cap ar_rank [step]   D: cap
void d_head_c(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() >= 14 && P.size() <= 20 && P.size() != 16 && P.size() != 17 && P.size() != 18 &&
                (I.size() == 4 || I.size() == 5) && D.size() == 1, "d_head_c: bad arguments");
    DHeadCArgs a;
    a.cval = PT<const float*>(P[0]); a.cidx = PT<const int*>(P[1]); a.U8 = PT<const uint8_t*>(P[2]);
    a.Usc = PT<const __half*>(P[3]); a.M8 = PT<const uint8_t*>(P[4]); a.Msc = PT<const __half*>(P[5]);
    a.Mb = PT<const float*>(P[6]); a.h = PT<const float*>(P[7]); a.latent = PT<const float*>(P[8]);
    a.prev = PT<int64_t*>(P[9]); a.tok_out = PT<int64_t*>(P[10]);
    a.ar = make_ar(P[11], P[12], P[13], I[2], I[3]);
    a.ncand = (int)I[0]; a.Vl = (int)I[1]; a.cap = (float)D[0];
    const bool s = P.size() >= 19;
    a.conf = P.size() == 15 || P.size() == 20 ? PT<float*>(P.back()) : nullptr;
    a.prm = s ? PT<const int64_t*>(P[14]) : nullptr; a.pos = s ? PT<const int64_t*>(P[15]) : nullptr;
    a.cn = s ? PT<int*>(P[16]) : nullptr; a.ctok = s ? PT<long long*>(P[17]) : nullptr;
    a.cq = s ? PT<double*>(P[18]) : nullptr; a.step = I.size() == 5 ? (int)I[4] : 0;
    TORCH_CHECK(a.ncand >= HC_C && a.ncand <= 256 * HC_PER, "d_head_c: bad candidate count");
    TORCH_CHECK(2 * HC_C == 32, "d_head_c: the decision takes 32 candidates per draft row (spec_cuda DEC_NC)");
    dhead_c_kernel<<<1, 256, 0, cur()>>>(a);
}

// P: W S f h out (5)   I: Vl Vp k grid: the base logits of the draft rows 1..k from the NVFP4 unembedding (dbase4)
void d_base4(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 5 && I.size() == 4, "d_base4: bad arguments");
    DBase4Args a;
    a.W = PT<const uint8_t*>(P[0]); a.S = PT<const uint8_t*>(P[1]); a.f = PT<const float*>(P[2]);
    a.h = PT<const float*>(P[3]); a.out = PT<float*>(P[4]);
    a.Vl = (int)I[0]; a.Vp = (int)I[1]; a.k = (int)I[2];
    TORCH_CHECK(a.Vp % 32 == 0 && a.Vp >= a.Vl && a.k >= 1 && a.k <= DB - 1, "d_base4: bad sizes");
    const size_t smem = (size_t)a.k * (FH / 32 * 16 + 4) * 4 + 4 * 32 * 9 * 4;
    dbase4_kernel<<<(unsigned)I[3], 256, smem, cur()>>>(a);
}
"""
