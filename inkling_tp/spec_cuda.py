"""CUDA source of the multi-token target step (speculative decoding: the anchor token plus up to NTM - 1 drafts in one
pass). Same math as fused_cuda's single-token kernels, generalised to nt <= NTM consecutive positions pos..pos+nt-1:

* token-major buffers [nt, ...]; the replicated per-token work (all-reduce, short convs, block attention residuals,
  norms) runs in one block with one thread group per token, so a step costs about as many syncs as nt = 1;
* the all-reduces of the out-projection and MoE outputs: the producer kernels write tagged words straight into the
  other GPU's inbox while they run (cuda_ops.P2PInbox in its memory, or a HostInbox in pinned host memory without peer
  access), pre/post poll their own;
* the message gates (gate1 -> gate2 -> norm) run as one launch with in-kernel dependencies (gates3_kernel);
* short-conv states are rings of CR inputs indexed by position (CR >= NTM + 3), so a rejected draft needs no rollback:
  the next step simply overwrites its slots. Sliding-window KV caches are rings of window + 64 positions (engine);
* GEMVs load each weight once for all tokens; MoE runs every (token, expert) pair, sharing expert weights via L2;
* attention: one block per (kv head, 64-key chunk) serves the nt * G query rows with per-row causal/window masks.

Compiled after cuda_ops and fused_cuda into the same extension (reuses their helpers).
"""

SPEC_CPP = r"""
void v_gemv(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_qkv_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_attn(std::vector<int64_t> P, std::vector<int64_t> I);
void v_moe(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_msgs(std::vector<int64_t> P, std::vector<int64_t> I);
torch::Tensor p2p_alloc(int64_t nbytes);
int64_t p2p_open(torch::Tensor handle);
void v_pre3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_post3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_gates3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void tprobe_set(int64_t ptr);
std::vector<int64_t> moe_info();
void v_decide(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
void v_lgx(std::vector<int64_t> P, std::vector<int64_t> I);
void v_lgcap(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D);
"""

SPEC_FUNCS = ["v_gemv", "v_qkv_post", "v_attn", "v_moe", "v_msgs", "p2p_alloc", "p2p_open", "v_pre3", "v_post3",
              "v_gates3", "tprobe_set", "moe_info", "v_decide", "v_lgx", "v_lgcap"]

SPEC_CUDA = r"""
// ==================================================================================================== multi-token step
#define NTM 4    // tokens per step (anchor + drafts)
#define CR 8     // short-conv ring slots, indexed by position & (CR - 1)

__device__ __forceinline__ int cslot(long long p) { return (int)(p & (long long)(CR - 1)); }  // also for p < 0

// Sums NV values over thread groups of gs threads (gs: multiple of 32 dividing blockDim.x); every thread gets its
// group's totals. red: >= 32 * NV + (blockDim.x / gs) * NV floats. Fixed order (identical on both ranks).
template <int NV>
__device__ __forceinline__ void group_sum(float (&v)[NV], float* red, int gs) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpg = gs >> 5, g = warp / wpg;
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = warp_sum(v[k]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) red[k * 32 + warp] = v[k];
    }
    __syncthreads();
    if (warp % wpg == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            float s = lane < wpg ? red[k * 32 + warp + lane] : 0.f;
            s = warp_sum(s);
            if (lane == 0) red[32 * NV + g * NV + k] = s;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = red[32 * NV + g * NV + k];
}

// static short conv over a ring: inputs of positions p-3, p-2, p-1 come from `prev`, which shifts in v
__device__ __forceinline__ float sconv_r(float (&prev)[3], const float4 w, float v) {
    const float y = ((((prev[0] * w.x + prev[1] * w.y) + prev[2] * w.z) + v * w.w) + v) * 0.4472135954999579f;
    prev[0] = prev[1];
    prev[1] = prev[2];
    prev[2] = v;
    return y;
}

// ------------------------------------------------------------------------------------------------ pre / post arguments
// (kernels: pre3 / post3 below.) Per-token buffers are [nt, FH] (gin: [nt, 2 FH]); the short convs read/write rings
// [CR, FH] at positions pos..pos+nt-1.
struct PreNArgs {
    const float* fin_part; const float* fin_conv_w; float* fin_ring; const float* fin_resid;
    const float* src_x; const __half* embed; const int64_t* tok; const float* embed_norm;
    float* x; float* save0; float* save1;
    const float* vecs[5]; const float* Q;
    const float* norm[3]; float* xn[3];
    const float* mvec[3]; float* gin[3]; float* hbuf[3];
    const int64_t* pos;
    ARArgs ar;
    int ng, first, fin_only, nq, mode, ngate, nt;
    float eps;
};

struct PostNArgs {
    const float* part; const float* conv_w; float* ring; const float* x; float* resid;
    const float* vecs[5]; const float* Q;
    const float* norm; float* x16;
    const float* mvec; float* gin; float* hbuf;
    const int64_t* pos;
    ARArgs ar;
    int boundary, ng, mode, nt;
    float eps;
};

// ------------------------------------------------------------------------------------------------ GEMV, nt tokens
// y_s[t] = W_s @ fp16(x_s[t]) for up to 3 segments and nt <= NTM tokens: each weight is loaded once for all tokens.
// x_s: [nt, K]; y_s[t] at y_s + t * ystr_s. With `counter` (router, 128 rows) the last block picks the top-k
// experts of every token (ids, wts: [nt, topk]).
// ---- all-reduce words ("LL4", round 16): a value with its all-reduce's tag in the 4 lowest mantissa bits, one 4-byte
// word, written by a producer kernel straight into the other GPU's inbox, four consecutive elements per 16-byte store
// (a warp sends whole 128-byte lines); a word whose tag matches holds its value, so no fences or flags. Both GPUs add
// the two values rounded to a multiple of 16 ulp (rnd4: to nearest; the receiver rounds its own partial the same way),
// so both get the same sums: exact for the out-projection (fp16 outputs: the 13 low bits are zero), within 2^-20 for
// the experts' sums.
// Rounds 12-15 sent 8-byte words (value, 32-bit tag): twice the bytes, and without peer access the consumer's reads of
// host memory are the bottleneck.
// Two inbox buffers of NTM x FH words alternate by tag parity (buffer = tag & 1). A 4-bit tag would match a stale word
// written 16, 32, ... all-reduces earlier, so the consumer flips the parity bit of every word it has read: buffer b only
// ever expects tags of parity b, so a consumed word can never match again; the buffers start that way too (buffer 0's
// words odd, buffer 1's even: cuda_ops p2p_alloc / HostInbox). The consumer (pre3/post3) advances the counter. The inbox
// is in the consumer GPU's memory (cuda_ops.P2PInbox) or, without peer access, in pinned host memory (HostInbox).
#define LLN (NTM * FH)

// the value rounded to 16 ulp (adding 8 to the bits rounds the magnitude to nearest, ties away), the tag in the 4 bits
__device__ __forceinline__ unsigned rnd4b(float v) { return (__float_as_uint(v) + 8u) & ~0xFu; }
__device__ __forceinline__ unsigned ll4w(float v, unsigned tag) { return rnd4b(v) | (tag & 0xFu); }
__device__ __forceinline__ float rnd4(float v) { return __uint_as_float(rnd4b(v)); }
// four consecutive elements (p: 16-byte aligned) in one 16-byte store. No ordering with other memory operations is
// needed (a word carries its own tag), hence no "memory" clobbers.
__device__ __forceinline__ void st_ll4(unsigned* p, float a, float b, float c, float d, unsigned tag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(ll4w(a, tag)), "r"(ll4w(b, tag)),
                 "r"(ll4w(c, tag)), "r"(ll4w(d, tag)));
}
// producer side: tag of the next all-reduce; its buffer in the other GPU's inbox
__device__ __forceinline__ unsigned ll_next(const int64_t* seq) { return (unsigned)(seq[0] + 1); }
__device__ __forceinline__ unsigned* ll_slot(unsigned* inbox, unsigned tag) { return inbox + (size_t)(tag & 1u) * LLN; }

struct GemvNArgs { const __half* W[3]; const float* x[3]; float* y[3]; int rows[3]; int blk0[3]; int ystr[3];
                   int nt; int round_out; float softcap; const float* bias; int64_t* ids; float* wts; int* counter;
                   int topk; float route_scale; const __half* SC[3]; unsigned* llo; const int64_t* llseq; };

// One row of a GEMV for nt tokens: w = this lane's KC uint4 of the row; xs4 = the tokens' inputs in shared memory,
// per token [first 4 of each 8-column group][last 4] (so a quarter warp reads 128 contiguous bytes).
template <int KC>
__device__ __forceinline__ void gemv_n_row(const uint4 (&w)[KC], const float4* xs4, int nt, int lane, int r, int r_end,
                                           float* y, int ystr, int round_out, float softcap, float* ys = nullptr,
                                           int ys0 = 0) {
    constexpr int K = KC * 256;
    float acc[NTM];
#pragma unroll
    for (int u = 0; u < NTM; ++u) acc[u] = 0.f;
#pragma unroll
    for (int i = 0; i < KC; ++i) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].w));
        const int cg = lane + 32 * i;
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            if (u < nt) {
                const float4 xa = xs4[u * (K / 4) + cg], xb = xs4[u * (K / 4) + K / 8 + cg];
                acc[u] += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w + f2.x * xb.x + f2.y * xb.y +
                          f3.x * xb.z + f3.y * xb.w;
            }
        }
    }
#pragma unroll
    for (int u = 0; u < NTM; ++u) {
        if (u < nt) {
            float v = warp_sum(acc[u]);
            if (lane == 0 && r < r_end) {
                if (round_out) v = r16(v);
                if (softcap > 0.f) v = tanhf(v / softcap) * softcap;
                y[(size_t)u * ystr + r] = v;
                if (ys != nullptr) ys[u * 64 + (r - ys0)] = v;  // staged for the inbox (rows ys0 .. ys0 + 63)
            }
        }
    }
}

template <int KC>
__device__ __forceinline__ void load_row(uint4 (&w)[KC], const __half* W, int r, int lane) {
    const uint4* Wr = reinterpret_cast<const uint4*>(W + (size_t)r * (KC * 256));
#pragma unroll
    for (int i = 0; i < KC; ++i) w[i] = __ldg(Wr + lane + 32 * i);
}

// int8 weights (quant8): one row's KC uint2 (8 weights each) and their group scales. The scales stay fp16 until
// used: converting them here would make the warp wait for the loads before it computes the previous row.
template <int KC>
__device__ __forceinline__ void load_row8(uint2 (&w)[KC], __half (&s)[KC], const uint8_t* W, const __half* SC, int r,
                                          int lane) {
    constexpr int K = KC * 256;
    const uint2* Wr = reinterpret_cast<const uint2*>(W + (size_t)r * K);
#pragma unroll
    for (int i = 0; i < KC; ++i) {
        w[i] = __ldg(Wr + lane + 32 * i);
        s[i] = __ldg(SC + (size_t)r * (K / 64) + ((lane + 32 * i) >> 3));
    }
}

template <int KC>
__device__ __forceinline__ void gemv_n_row8(const uint2 (&w)[KC], const __half (&sc)[KC], const float4* xs4, int nt,
                                            int lane, int r, int r_end, float* y, int ystr, int round_out,
                                            float softcap, float* ys = nullptr,
                                           int ys0 = 0) {
    constexpr int K = KC * 256;
    const float k = 8388736.f;
    float acc[NTM];
#pragma unroll
    for (int u = 0; u < NTM; ++u) acc[u] = 0.f;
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
        const int cg = lane + 32 * i;
        const float si = __half2float(sc[i]);
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            if (u < nt) {
                const float4 xa = xs4[u * (K / 4) + cg], xb = xs4[u * (K / 4) + K / 8 + cg];
                acc[u] += si * (w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w + w4 * xb.x + w5 * xb.y +
                                   w6 * xb.z + w7 * xb.w);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < NTM; ++u) {
        if (u < nt) {
            float v = warp_sum(acc[u]);
            if (lane == 0 && r < r_end) {
                if (round_out) v = r16(v);
                if (softcap > 0.f) v = tanhf(v / softcap) * softcap;
                y[(size_t)u * ystr + r] = v;
                if (ys != nullptr) ys[u * 64 + (r - ys0)] = v;  // staged for the inbox (rows ys0 .. ys0 + 63)
            }
        }
    }
}

template <int KC, int RB>
__global__ void __launch_bounds__(256) gemv_n_w8_kernel(const GemvNArgs a) {
    constexpr int K = KC * 256, NR = RB / 8;
    extern __shared__ __align__(16) unsigned char dsm[];
    float4* xs4 = reinterpret_cast<float4*>(dsm);
    const int b = blockIdx.x, nt = a.nt;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]));
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r = r_beg + warp;
    __shared__ float ysm[NTM * 64];
    float* ys = a.llo != nullptr ? ysm : nullptr;
    uint2 wa[KC], wb[KC];
    __half sa[KC], sb[KC];
    load_row8<KC>(wa, sa, W, SC, min(r, rows - 1), lane);
    for (int i = threadIdx.x; i < nt * (K / 4); i += 256) {
        const int u = i / (K / 4), q = i % (K / 4);
        float4 v = reinterpret_cast<const float4*>(x)[i];
        v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
        xs4[u * (K / 4) + (q & 1) * (K / 8) + (q >> 1)] = v;
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < NR; it += 2) {
        if (it + 1 < NR) load_row8<KC>(wb, sb, W, SC, min(r + 8, rows - 1), lane);
        gemv_n_row8<KC>(wa, sa, xs4, nt, lane, r, r_end, y, ystr, a.round_out, a.softcap, ys, r_beg);
        r += 8;
        if (it + 1 < NR) {
            if (it + 2 < NR) load_row8<KC>(wa, sa, W, SC, min(r + 8, rows - 1), lane);
            gemv_n_row8<KC>(wb, sb, xs4, nt, lane, r, r_end, y, ystr, a.round_out, a.softcap, ys, r_beg);
            r += 8;
        }
    }
    if (ys != nullptr) {  // the block's outputs into the other GPU's inbox, four per 16-byte store
        __syncthreads();
        const unsigned tag = ll_next(a.llseq);
        unsigned* llo = ll_slot(a.llo, tag);
        const int nq = (r_end - r_beg) >> 2;  // (blocks own 64 rows; FH is a multiple of 64)
        for (int i = threadIdx.x; i < nt * nq; i += 256) {
            const int u = i / nq, k4 = 4 * (i % nq);
            const float* yq = ys + u * 64 + k4;
            st_ll4(llo + (size_t)u * FH + r_beg + k4, yq[0], yq[1], yq[2], yq[3], tag);
        }
    }
}

// Persistent gemv_n_w8_kernel for K = 2304 (q/k/v, logits): one block per SM, the blocks split among the segments in
// proportion to their rows (a.blk0: first block of each segment); the warps of a segment's blocks take its rows
// w, w + NW, ... (NW = 8 x its blocks) with the next row's weights in flight, so no partly filled last wave.
template <int KC>
__global__ void __launch_bounds__(256) gemv_n_w8p_kernel(const GemvNArgs a, int nseg) {
    constexpr int K = KC * 256;
    extern __shared__ __align__(16) unsigned char dsm[];
    float4* xs4 = reinterpret_cast<float4*>(dsm);
    const int b = blockIdx.x, nt = a.nt;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : 0);
    const int b1 = sg + 1 < nseg ? (sg == 0 ? a.blk0[1] : a.blk0[2]) : (int)gridDim.x;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]));
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = (b1 - b0) * 8;
    int r = (b - b0) * 8 + warp;
    uint2 wa[KC], wb[KC];
    __half sa[KC], sb[KC];
    if (r < rows) load_row8<KC>(wa, sa, W, SC, r, lane);
    for (int i = threadIdx.x; i < nt * (K / 4); i += 256) {
        const int u = i / (K / 4), q = i % (K / 4);
        float4 v = reinterpret_cast<const float4*>(x)[i];
        v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
        xs4[u * (K / 4) + (q & 1) * (K / 8) + (q >> 1)] = v;
    }
    __syncthreads();
#pragma unroll 1
    for (; r < rows; r += 2 * NW) {
        if (r + NW < rows) load_row8<KC>(wb, sb, W, SC, r + NW, lane);
        gemv_n_row8<KC>(wa, sa, xs4, nt, lane, r, rows, y, ystr, a.round_out, a.softcap);
        if (r + NW < rows) {
            if (r + 2 * NW < rows) load_row8<KC>(wa, sa, W, SC, r + 2 * NW, lane);
            gemv_n_row8<KC>(wb, sb, xs4, nt, lane, r + NW, rows, y, ystr, a.round_out, a.softcap);
        }
    }
}

// Each block: RB consecutive rows of one segment; warp w takes rows w, w + 8, ... and keeps the next row's weights in
// flight while it computes the current one (double-buffered registers), so loads continue even at one block per SM.
// Shared memory (dynamic): nt * K floats.
template <int KC, int RB>
__global__ void __launch_bounds__(256) gemv_n_kernel(const GemvNArgs a) {
    constexpr int K = KC * 256, NR = RB / 8;
    extern __shared__ __align__(16) unsigned char dsm[];
    float4* xs4 = reinterpret_cast<float4*>(dsm);
    __shared__ int s_last;
    const int b = blockIdx.x, nt = a.nt;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const __half* W = sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : a.blk0[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_beg = (b - b0) * RB, r_end = min(rows, r_beg + RB);
    int r = r_beg + warp;
    __shared__ float ysm[NTM * 64];
    float* ys = a.llo != nullptr ? ysm : nullptr;
    uint4 wa[KC], wb[KC];
    load_row<KC>(wa, W, min(r, rows - 1), lane);
    for (int i = threadIdx.x; i < nt * (K / 4); i += 256) {
        const int u = i / (K / 4), q = i % (K / 4);
        float4 v = reinterpret_cast<const float4*>(x)[i];
        v.x = r16(v.x); v.y = r16(v.y); v.z = r16(v.z); v.w = r16(v.w);
        xs4[u * (K / 4) + (q & 1) * (K / 8) + (q >> 1)] = v;
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < NR; it += 2) {
        if (it + 1 < NR) load_row<KC>(wb, W, min(r + 8, rows - 1), lane);
        gemv_n_row<KC>(wa, xs4, nt, lane, r, r_end, y, ystr, a.round_out, a.softcap, ys, r_beg);
        r += 8;
        if (it + 1 < NR) {
            if (it + 2 < NR) load_row<KC>(wa, W, min(r + 8, rows - 1), lane);
            gemv_n_row<KC>(wb, xs4, nt, lane, r, r_end, y, ystr, a.round_out, a.softcap, ys, r_beg);
            r += 8;
        }
    }
    if (ys != nullptr) {  // the block's outputs into the other GPU's inbox, four per 16-byte store
        __syncthreads();
        const unsigned tag = ll_next(a.llseq);
        unsigned* llo = ll_slot(a.llo, tag);
        const int nq = (r_end - r_beg) >> 2;  // (blocks own 64 rows; FH is a multiple of 64)
        for (int i = threadIdx.x; i < nt * nq; i += 256) {
            const int u = i / nq, k4 = 4 * (i % nq);
            const float* yq = ys + u * 64 + k4;
            st_ll4(llo + (size_t)u * FH + r_beg + k4, yq[0], yq[1], yq[2], yq[3], tag);
        }
    }
    if (a.counter != nullptr) {  // router: the last block selects every token's experts
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) s_last = atomicAdd(a.counter, 1) == (int)gridDim.x - 1;
        __syncthreads();
        if (s_last) {
            __threadfence();
            if (warp < nt) topk128(a.y[0] + (size_t)warp * a.ystr[0], a.bias, a.topk, a.route_scale,
                                   a.ids + (size_t)warp * a.topk, a.wts + (size_t)warp * a.topk);
            if (threadIdx.x == 0) *a.counter = 0;
        }
    }
}

// ------------------------------------------------------------------------------------------------ int8 GEMV on tensor cores
// y[n][r] = sum_k W[r][k] x[n][k] for up to 8 tokens, W int8 (engine.quant8: bytes q + 128, one fp16 scale per 64
// inputs) in the tiled layout of engine.tile8, x rounded to fp16 as in the CUDA-core kernels. Those pay ~25 us per
// extra token at q/k/v size (instruction-bound dequantization); mma.sync m16n8k8 (fp16 in, fp32 accumulate) covers 8
// tokens for the price of one. A warp takes a 16-row tile. Per 64-input group, thread (g = lane / 4, t = lane % 4)
// holds 16 bytes of rows g and g + 8 at offset 16 t, so step j (0..7) of the group's 8 mma steps sees inputs
// 16 t + 2 j + {0, 1}; the activations (B fragments, token g) are read in that order from shared memory, staged as
// halves with a row stride of K + 8 so the reads hit distinct banks. int8 x fp16 products are exact in fp32; each
// group's sum is scaled in fp32. The tiled layout makes every warp load 512 contiguous bytes and a tile one contiguous
// stream: on the row-major int8 weights (16 rows x 64 bytes per load) the same kernel reached only ~150 GB/s at any
// prefetch depth, tiled 250-260 GB/s (Round 14). TcPipe keeps D groups (D KB per warp) in flight.
__device__ __forceinline__ void mma1688(float (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
// two int8 codes of w (bytes 0, 1 for SEL = 0x5140, bytes 2, 3 for 0x5342; stored q + 128) -> half2 q: the bytes
// become the low mantissa bits of 1024 + (q + 128), then 1152 is subtracted (exact)
template <unsigned SEL>
__device__ __forceinline__ unsigned dq8h2(unsigned w) {
    const unsigned h = __byte_perm(w, 0x64646464u, SEL);
    unsigned r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x64806480u));
    return r;
}

template <int D>  // groups in flight per warp (1 KB each)
struct TcPipe {
    uint4 A[D], B[D];
    __half S[D], T[D];  // fp16 until used (a conversion here would wait for the load)
    const uint4* wa;
    const uint4* wb;
    const __half* sa;
    const __half* sb;
    // the 16-row tile from row r0 (a multiple of 16) of W: per (tile, group) 1 KB = 512 B of the lanes' row-g parts,
    // then 512 B of their row-(g + 8) parts; scales [tile][group][16 rows]
    __device__ __forceinline__ void init(const uint8_t* W, const __half* SC, int K, int r0, int lane) {
        const size_t tg = (size_t)(r0 >> 4) * (K >> 6);
        wa = reinterpret_cast<const uint4*>(W + tg * 1024) + lane;
        wb = wa + 32;
        sa = SC + tg * 16 + (lane >> 2);
        sb = sa + 8;
    }
    __device__ __forceinline__ void fetch(int d, int c) {
        A[d] = __ldg(wa + 64 * c);
        B[d] = __ldg(wb + 64 * c);
        S[d] = __ldg(sa + 16 * c);
        T[d] = __ldg(sb + 16 * c);
    }
    __device__ __forceinline__ void pro(int c0, int c1) {
#pragma unroll
        for (int d = 0; d < D; ++d)
            if (c0 + d < c1) fetch(d, c0 + d);
    }
    // groups [c0, c1), after pro(c0, c1); xg: this thread's B row (token g, offset 16 t), null when g >= nt.
    // acc: rows g (acc[0], acc[1]) and g + 8 (acc[2], acc[3]), tokens 2 t and 2 t + 1.
    __device__ __forceinline__ void run(int c0, int c1, const __half* xg, float (&acc)[4]) {
#pragma unroll 1
        for (int cb = c0; cb < c1; cb += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int c = cb + d;
                if (c < c1) {
                    const uint4 u = A[d], v = B[d];
                    const float s = __half2float(S[d]), s8 = __half2float(T[d]);
                    if (c + D < c1) fetch(d, c + D);
                    uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = xa;
                    if (xg != nullptr) {
                        xa = *reinterpret_cast<const uint4*>(xg + 64 * c);
                        xb = *reinterpret_cast<const uint4*>(xg + 64 * c + 8);
                    }
                    float p[4] = {0.f, 0.f, 0.f, 0.f};
                    mma1688(p, dq8h2<0x5140>(u.x), dq8h2<0x5140>(v.x), xa.x);
                    mma1688(p, dq8h2<0x5342>(u.x), dq8h2<0x5342>(v.x), xa.y);
                    mma1688(p, dq8h2<0x5140>(u.y), dq8h2<0x5140>(v.y), xa.z);
                    mma1688(p, dq8h2<0x5342>(u.y), dq8h2<0x5342>(v.y), xa.w);
                    mma1688(p, dq8h2<0x5140>(u.z), dq8h2<0x5140>(v.z), xb.x);
                    mma1688(p, dq8h2<0x5342>(u.z), dq8h2<0x5342>(v.z), xb.y);
                    mma1688(p, dq8h2<0x5140>(u.w), dq8h2<0x5140>(v.w), xb.z);
                    mma1688(p, dq8h2<0x5342>(u.w), dq8h2<0x5342>(v.w), xb.w);
                    acc[0] = fmaf(p[0], s, acc[0]);
                    acc[1] = fmaf(p[1], s, acc[1]);
                    acc[2] = fmaf(p[2], s8, acc[2]);
                    acc[3] = fmaf(p[3], s8, acc[3]);
                }
            }
        }
    }
};

struct TcArgs { const uint8_t* W[3]; const __half* SC[3]; const float* x[3]; float* y[3]; int rows[3]; int blk0[3];
                int ystr[3]; int xstr[3]; int K, nt, round_out, accumulate; float softcap; unsigned* llo;
                const int64_t* llseq; int out16; };  // out16: y holds halves, the fp16-rounded outputs before softcap

// x [nt rows of xstr floats] -> shared halves [nt][K + 8]
__device__ __forceinline__ void tc_stage_x(__half* xs, const float* x, int xstr, int nt, int K) {
    const int XS = K + 8, K2 = K >> 1;
    for (int i = threadIdx.x; i < nt * K2; i += blockDim.x) {
        const int n = i / K2, c = i - n * K2;
        const float2 v = reinterpret_cast<const float2*>(x + (size_t)n * xstr)[c];
        reinterpret_cast<__half2*>(xs + n * XS)[c] = __floats2half2_rn(v.x, v.y);
    }
}

__device__ __forceinline__ float tc_out(float v, int round_out, float softcap) {
    if (round_out) v = r16(v);
    if (softcap > 0.f) v = tanhf(v / softcap) * softcap;
    return v;
}

// Persistent (one block per SM, split among the segments in proportion to their rows: a.blk0). A segment's tiles go
// round-robin over its blocks, then warps (tile i: block i mod NB, warp i / NB), the next tile's first groups in
// flight during a tile's stores; the first tile's while the block stages x. accumulate: y += instead of y =.
template <int D>
__global__ void __launch_bounds__(256) gemv_tc_kernel(const TcArgs a, int nseg) {
    extern __shared__ __align__(16) unsigned char dsm[];
    __half* xs = reinterpret_cast<__half*>(dsm);
    const int b = blockIdx.x, nt = a.nt, K = a.K, XS = K + 8, NG = K >> 6;
    const int sg = b >= a.blk0[2] ? 2 : (b >= a.blk0[1] ? 1 : 0);
    const int b0 = sg == 2 ? a.blk0[2] : (sg == 1 ? a.blk0[1] : 0);
    const int b1 = sg + 1 < nseg ? (sg == 0 ? a.blk0[1] : a.blk0[2]) : (int)gridDim.x;
    const uint8_t* W = sg == 2 ? a.W[2] : (sg == 1 ? a.W[1] : a.W[0]);
    const __half* SC = sg == 2 ? a.SC[2] : (sg == 1 ? a.SC[1] : a.SC[0]);
    const float* x = sg == 2 ? a.x[2] : (sg == 1 ? a.x[1] : a.x[0]);
    float* y = sg == 2 ? a.y[2] : (sg == 1 ? a.y[1] : a.y[0]);
    const int rows = sg == 2 ? a.rows[2] : (sg == 1 ? a.rows[1] : a.rows[0]);
    const int ystr = sg == 2 ? a.ystr[2] : (sg == 1 ? a.ystr[1] : a.ystr[0]);
    const int xstr = sg == 2 ? a.xstr[2] : (sg == 1 ? a.xstr[1] : a.xstr[0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int NB = b1 - b0, tiles = (rows + 15) >> 4;
    int tile = warp * NB + (b - b0);
    TcPipe<D> pp;
    if (tile < tiles) {
        pp.init(W, SC, K, tile * 16, lane);
        pp.pro(0, NG);
    }
    tc_stage_x(xs, x, xstr, nt, K);
    __syncthreads();
    const __half* xg = g < nt ? xs + g * XS + 16 * t : nullptr;
    for (; tile < tiles; tile += 8 * NB) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        pp.run(0, NG, xg, acc);
        if (tile + 8 * NB < tiles) {
            pp.init(W, SC, K, (tile + 8 * NB) * 16, lane);
            pp.pro(0, NG);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = tile * 16 + g + (q >> 1) * 8, n = 2 * t + (q & 1);
            if (n < nt && r < rows) {
                if (a.out16) {  // (the logits: the decision applies the softcap, exactly as tc_out)
                    reinterpret_cast<__half*>(y)[(size_t)n * ystr + r] = __float2half_rn(acc[q]);
                } else {
                    float* yp = y + (size_t)n * ystr + r;
                    const float v = tc_out(acc[q], a.round_out, a.softcap);
                    *yp = a.accumulate ? *yp + v : v;
                }
            }
        }
    }
}

// The out-projection (one segment; 64 rows per block = 4 tiles x 2 halves of K over the 8 warps), its outputs also
// pushed into the other GPU's inbox when a.llo is set (as gemv_n_w8_kernel). nt <= NTM.
template <int D>
__global__ void __launch_bounds__(256) gemv_tc_o_kernel(const TcArgs a) {
    extern __shared__ __align__(16) unsigned char dsm[];
    __half* xs = reinterpret_cast<__half*>(dsm);
    __shared__ __align__(16) float red[4 * 32 * 4];
    __shared__ float ysm[NTM * 64];
    const int nt = a.nt, K = a.K, XS = K + 8, NG = K >> 6, rows = a.rows[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tl = warp & 3, hf = warp >> 2, r_beg = blockIdx.x * 64, r0 = r_beg + tl * 16;
    const int c0 = hf ? NG / 2 : 0, c1 = hf ? NG : NG / 2;
    TcPipe<D> pp;
    pp.init(a.W[0], a.SC[0], K, r0, lane);
    pp.pro(c0, c1);
    tc_stage_x(xs, a.x[0], a.xstr[0], nt, K);
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    pp.run(c0, c1, g < nt ? xs + g * XS + 16 * t : nullptr, acc);
    float4* rd = reinterpret_cast<float4*>(red) + tl * 32 + lane;
    if (hf) *rd = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (!hf) {
        const float4 o = *rd;
        const float sum[4] = {acc[0] + o.x, acc[1] + o.y, acc[2] + o.z, acc[3] + o.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + g + (q >> 1) * 8, n = 2 * t + (q & 1);
            if (n < nt && r < rows) {
                const float v = tc_out(sum[q], a.round_out, a.softcap);
                a.y[0][(size_t)n * a.ystr[0] + r] = v;
                ysm[n * 64 + (r - r_beg)] = v;
            }
        }
    }
    if (a.llo != nullptr) {  // the block's outputs into the other GPU's inbox, four per 16-byte store
        __syncthreads();
        const unsigned tag = ll_next(a.llseq);
        unsigned* llo = ll_slot(a.llo, tag);
        const int nq = (min(rows, r_beg + 64) - r_beg) >> 2;
        for (int i = threadIdx.x; i < nt * nq; i += 256) {
            const int u = i / nq, k4 = 4 * (i % nq);
            const float* yq = ysm + u * 64 + k4;
            st_ll4(llo + (size_t)u * FH + r_beg + k4, yq[0], yq[1], yq[2], yq[3], tag);
        }
    }
}

// split nsm persistent blocks among nseg segments in proportion to their rows (at least one each; the rest by largest
// rows per block); returns the grid size, fills blk0
static int tc_split(const int* rows, int nseg, int* blk0) {
    static int nsm = 0;
    if (nsm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    }
    int nb[3] = {0, 0, 0}, used = 0, total = 0;
    for (int i = 0; i < nseg; ++i) total += rows[i];
    for (int i = 0; i < nseg; ++i) {
        nb[i] = std::max(1, (int)((long long)nsm * rows[i] / std::max(total, 1)));
        used += nb[i];
    }
    while (used < nsm) {
        int best = 0;
        for (int i = 1; i < nseg; ++i)
            if ((long long)rows[i] * nb[best] > (long long)rows[best] * nb[i]) best = i;
        ++nb[best];
        ++used;
    }
    int off = 0;
    for (int i = 0; i < 3; ++i) {
        blk0[i] = i < nseg ? off : 1 << 30;
        off += i < nseg ? nb[i] : 0;
    }
    return off;
}

// launch: the out-projection kernel (64 rows per block, inbox outputs) or the persistent one (any segments)
static void tc_run(const TcArgs& t, int nseg, bool out_proj) {
    constexpr int D = 4;  // 4 or 8 groups in flight per warp: the same speed (tc_bench); 4 needs fewer registers
    const size_t tsm = (size_t)t.nt * (t.K + 8) * sizeof(__half);
    if (out_proj) {
        gemv_tc_o_kernel<D><<<(t.rows[0] + 63) / 64, 256, tsm, cur()>>>(t);
    } else {
        TcArgs u = t;
        const int grid = tc_split(u.rows, nseg, u.blk0);
        gemv_tc_kernel<D><<<grid, 256, tsm, cur()>>>(u, nseg);
    }
}

// ------------------------------------------------------------------------------------------------ q/k/v post, nt tokens
// Blocks [0, nh): q heads; [nh, 2nh): rel heads; then nkv k heads and nkv v heads (short convs over the token
// sequence with ring states [CR, C]; KV cache slots of positions pos..pos+nt-1).
struct QkvNArgs {
    const float* qkv; const float* q_scale; const float* rel_scale; const float* rel_proj;
    const float* kconv; const float* vconv; const float* kstatic; const float* vstatic; float* kring; float* vring;
    __half* kc; __half* vc; const int64_t* pos; float* q_out; float* rel_out;
    __half* ksc; __half* vsc;  // int8 caches (kv8, full layers), as QkvArgs
    int off_r, off_k, off_v, full, ring, nh, nkv, E, qstr, nt, kv8;
    float qk_clip, rel_clip, eps, log_alpha, log_floor;
};

// block (128 threads) sums of NTM values at once; same order as bsum128
__device__ __forceinline__ void bsum128v(float (&v)[NTM], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NTM; ++k) v[k] = warp_sum(v[k]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NTM; ++k) red[warp * NTM + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NTM; ++k) v[k] = (red[k] + red[NTM + k]) + (red[2 * NTM + k] + red[3 * NTM + k]);
    __syncthreads();
}

__device__ __forceinline__ void bmax128v(float (&v)[NTM], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NTM; ++k) v[k] = warp_max(v[k]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NTM; ++k) red[warp * NTM + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NTM; ++k)
        v[k] = fmaxf(fmaxf(red[k], red[NTM + k]), fmaxf(red[2 * NTM + k], red[3 * NTM + k]));
    __syncthreads();
}

__global__ void __launch_bounds__(128) qkv_post_n_kernel(const QkvNArgs p) {
    __shared__ float red[4 * NTM];
    __shared__ float rv[NTM][16];
    const int b = blockIdx.x, t = threadIdx.x, nt = p.nt;
    const long long pos0 = p.pos[0];
    float tau[NTM];
#pragma unroll
    for (int u = 0; u < NTM; ++u)
        tau[u] = p.full ? 1.f + p.log_alpha * logf(fmaxf((float)(pos0 + u + 1) / p.log_floor, 1.f)) : 1.f;
    if (b < p.nh) {
        const int h = b;
        float q[NTM], ss[NTM];
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            q[u] = u < nt ? p.qkv[(size_t)u * p.qstr + h * 128 + t] * p.q_scale[h * 128 + t] : 0.f;
            ss[u] = q[u] * q[u];
        }
        bsum128v(ss, red);
#pragma unroll
        for (int u = 0; u < NTM; ++u)
            if (u < nt)
                p.q_out[((size_t)u * p.nh + h) * 128 + t] = q[u] * fminf(p.qk_clip / (sqrtf(ss[u]) + 1e-6f), 1.f) * tau[u];
    } else if (b < 2 * p.nh) {
        const int h = b - p.nh;
        float r[NTM], ss[NTM];
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            r[u] = (u < nt && t < 16) ? p.qkv[(size_t)u * p.qstr + p.off_r + h * 16 + t] * p.rel_scale[h * 16 + t] : 0.f;
            ss[u] = r[u] * r[u];
        }
        bsum128v(ss, red);
        if (t < 16) {
#pragma unroll
            for (int u = 0; u < NTM; ++u) rv[u][t] = r[u] * fminf(p.rel_clip / (sqrtf(ss[u]) + 1e-6f), 1.f) * tau[u];
        }
        __syncthreads();
        if (p.E == 1024) {  // (round 15) each rel_proj column loaded once for every token, 4 columns in flight
            constexpr int E = 1024;
#pragma unroll 4
            for (int i = 0; i < E / 128; ++i) {
                const int e = t + 128 * i;
                float w[16];
#pragma unroll
                for (int d = 0; d < 16; ++d) w[d] = __ldg(p.rel_proj + d * E + e);
#pragma unroll
                for (int u = 0; u < NTM; ++u) {
                    if (u < nt) {
                        float acc = 0.f;
#pragma unroll
                        for (int d = 0; d < 16; ++d) acc += rv[u][d] * w[d];
                        p.rel_out[((size_t)u * p.nh + h) * E + e] = acc;
                    }
                }
            }
        } else {
            for (int u = 0; u < nt; ++u) {
                for (int e = t; e < p.E; e += 128) {
                    float acc = 0.f;
#pragma unroll
                    for (int d = 0; d < 16; ++d) acc += rv[u][d] * p.rel_proj[d * p.E + e];
                    p.rel_out[((size_t)u * p.nh + h) * p.E + e] = acc;
                }
            }
        }
    } else {
        const int kv = (b - 2 * p.nh) / p.nkv, h = (b - 2 * p.nh) % p.nkv;  // kv 0: keys, 1: values
        const int C = p.nkv * 128, c = h * 128 + t, off = kv ? p.off_v : p.off_k;
        float* ring = kv ? p.vring : p.kring;
        float prev[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) prev[j] = ring[cslot(pos0 - 3 + j) * C + c];
        float y[NTM], ss[NTM];
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            y[u] = 0.f;
            if (u < nt) {
                const float* row = p.qkv + (size_t)u * p.qstr;
                const float x = row[off + c];
                ring[cslot(pos0 + u) * C + c] = x;
                if (p.full) {  // dynamic conv: tap lag = static[lag] + per-head weight; lag 0 = current token
                    const float* sw = kv ? p.vstatic : p.kstatic;
                    const float* dyn = row + off + C + h * 4;
                    float v = x * (sw[c] + dyn[0]);
                    v += prev[2] * (sw[C + c] + dyn[1]);
                    v += prev[1] * (sw[2 * C + c] + dyn[2]);
                    v += prev[0] * (sw[3 * C + c] + dyn[3]);
                    y[u] = (v + x) * (1.f / 3.f);
                    prev[0] = prev[1];
                    prev[1] = prev[2];
                    prev[2] = x;
                } else {
                    y[u] = sconv_r(prev, reinterpret_cast<const float4*>(kv ? p.vconv : p.kconv)[c], x);
                }
            }
            ss[u] = y[u] * y[u];
        }
        bsum128v(ss, red);
        float o[NTM], am[NTM];
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            o[u] = kv == 0 ? y[u] * fminf(p.qk_clip / (sqrtf(ss[u]) + 1e-6f), 1.f) : y[u] * rsqrtf(ss[u] / 128.f + p.eps);
            am[u] = fabsf(o[u]);
        }
        const bool q8 = p.kv8 && p.full;
        if (q8) bmax128v(am, red);
#pragma unroll
        for (int u = 0; u < NTM; ++u) {
            if (u < nt) {
                const long long slot = p.full ? pos0 + u : (pos0 + u) % p.ring;
                if (q8)
                    kv8_put(reinterpret_cast<uint8_t*>(kv ? p.vc : p.kc), kv ? p.vsc : p.ksc,
                            (size_t)slot * p.nkv + h, t, o[u], am[u]);
                else
                    (kv ? p.vc : p.kc)[((size_t)slot * p.nkv + h) * 128 + t] = __float2half_rn(o[u]);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ attention, nt tokens
// cuda_ops attn_decode_kernel (up to 16 query rows per kv head) writes the split partials; this merges them.
// merge the split partials of row (token u, head h) with the sink logit, times sigmoid(gate); grid nt * nh, HD threads
__global__ void attn_n_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                      const float* __restrict__ pacc, const float* __restrict__ qkv, int qstr,
                                      int off_s, int off_g, int NS, int nh, float* __restrict__ og) {
    const int row = blockIdx.x, u = row / nh, h = row % nh, dim = threadIdx.x;
    const float sink = qkv[(size_t)u * qstr + off_s + h];
    float M = sink;
    for (int s = 0; s < NS; ++s) M = fmaxf(M, pm[(size_t)row * NS + s]);
    float L = __expf(sink - M), A = 0.f;
    for (int s = 0; s < NS; ++s) {
        const float m = pm[(size_t)row * NS + s];
        if (m == -INFINITY) continue;
        const float w = __expf(m - M);
        L += pl[(size_t)row * NS + s] * w;
        A += pacc[((size_t)row * NS + s) * HD + dim] * w;
    }
    const float gv = qkv[(size_t)u * qstr + off_g + h * HD + dim];
    og[(size_t)u * nh * HD + h * HD + dim] = A / L * (1.f / (1.f + __expf(-gv)));
}

// ------------------------------------------------------------------------------------------------ MoE, nt tokens
// gate/up for every (token, expert) pair j = t * k + slot, rows 32 by .. + 31 (blocks (nt * k, R / 32), pairs fastest so
// the pairs that share an expert run back to back and the repeated weight reads hit L2); x16 [nt, FH],
// act [nt * k, R / 2]
template <int FMT, int CPK>
__device__ __forceinline__ void moe_gu_body(const float* __restrict__ x, const int64_t* __restrict__ ids,
                                            const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                            const float* __restrict__ f, float* __restrict__ act, int R, int k,
                                            float gcap, float ucap, int j, int by, float* xs, float (*red)[33]) {
    constexpr int H = CPK * 8 * 32, C = H / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = by * 32 + lane, c0 = warp * CPK;
    const int64_t e = (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + j);
    const size_t base = ((size_t)e * C + c0) * R + r;
    Chunk<FMT> ch[CPK];
#pragma unroll
    for (int c = 0; c < CPK; ++c) ch[c] = chunk_load<FMT>(W, S, base + (size_t)c * R);
    const float* xt = x + (size_t)(j / k) * H;
    for (int i = tid; i < H / 4; i += MOE_THREADS)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(xt)[i];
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
        act[(size_t)j * (R / 2) + by * 16 + tid] = swiglu_cap(g * sc, u * sc, gcap, ucap);
    }
}

template <int FMT, int CPK>
__global__ void __launch_bounds__(MOE_THREADS) moe_gu_n_kernel(
        const float* __restrict__ x, const int64_t* __restrict__ ids, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ act, int R, int k,
        float gcap, float ucap) {
    __shared__ __align__(16) float xs[CPK * 8 * 32];
    __shared__ float red[8][33];
    moe_gu_body<FMT, CPK>(x, ids, W, S, f, act, R, k, gcap, ucap, blockIdx.x, blockIdx.y, xs, red);
}

// ------------------------------------------------------------------------------------------------ MoE gate/up, tensor cores
// Rounds 19-20 (NVFP4 layers, from 3 tokens on: VerifyDecoder.moe_ddn). The CUDA-core kernels spend ~4.2 instructions
// per weight (FP4 decode ~1.9, half -> float 1, FMA 1, shared-memory x); at nt >= 2 the per-pair kernel is bound by
// that work (nb.moe_probe: picks of 4 tokens among 8 distinct experts cost as much as among 16), and real text repeats
// ~40% of a 4-token step's picks (nb.moe_overlap). Here the decoded weights go straight into mma.sync m16n8k8 A
// fragments (no float conversion, no FMA: ~3 instructions per weight) and each distinct expert runs once with every
// token that picked it as a column of B (up to NTM of the 8). Alone (nb.moe_probe) this kernel is no faster at the
// real repetition; in whole decode cycles it is, because the T4s decode at their power cap: less work per cycle
// raises the SM clock for every kernel (cycle_ab's clock samples: 3-draft cycles ~1055 -> ~1110 MHz, -0.74 ms).
// Round 18's tensor-core version had 2 scalar loads per x pair and 2 of 20 chunk slots per warp empty.
// * block (q, by): the q-th distinct expert of the step's picks (in pick order; blocks past the count exit), rows
//   by * 32 .. + 31; warp w: rows 16 (w & 1) .. + 15, chunks 18 (w >> 1) .. + 17, as 9 groups of 2 chunks.
// * thread (g = lane / 4, t = lane % 4) loads 8 bytes (words 2 (t & 1), + 1) of chunk 2 G + (t >> 1) of rows g and
//   g + 8, and those rows' scale for that half; mma m (0..7) of group G takes from word m >> 2 the E2M1 pair
//   (jj, jj + 4), jj = m & 3, as the k-slots 2t, 2t + 1 (any pairing of k works when B follows it).
// * values: (v * 2^-14) * (s * 2^7) = v * s * 2^-7 is exact in fp16 (E2M1 v: 2 significant bits, e4m3 s: 4; fp16
//   subnormals included), x16 is fp16-exact, so every product is exact; the sums are fp32 in the tensor cores' order
//   (not the CUDA-core kernels' bits: within ~1e-6).
// * B: member token m's x as fp16 pairs xb[m][16 c + 8 h + 4 i + jj] = (x[32 c + 16 h + 8 i + jj], x[... + 4]) (h: half
//   of chunk c, i: word of the half); thread (g, t) of mma (G, m) reads xb[g][16 (c0 + 2 G) + 8 t + m] for member g.
//   Rows of 1156 words: a thread's 8 B words of a group are two 16-byte loads, and a quarter warp's hit distinct banks.
__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// E2M1 nibbles jj, jj + 4 of w as the fp16 bits of value * 2^-14 (cuda_ops e2m1w without the float conversion)
__device__ __forceinline__ unsigned e2m1p(uint32_t w, int jj) {
    const uint32_t a = jj == 0 ? w << 9 : jj == 1 ? w << 5 : jj == 2 ? w << 1 : w >> 3;
    const uint32_t b = jj == 0 ? w << 12 : jj == 1 ? w << 8 : jj == 2 ? w << 4 : w;
    return (a & 0x0E000E00u) | (b & 0x80008000u);
}
// e4m3 bytes (bits 0-7, 8-15) -> fp16 splats (s0 * 2^7, s0 * 2^7), (s1 * 2^7, s1 * 2^7): the bits placed in an fp16 give
// s / 256 (cuda_ops e4m3x2), times 2^15 (exact; s * 2^7 <= 57344)
__device__ __forceinline__ void e4m3sp(uint32_t w, unsigned& s0, unsigned& s1) {
    const unsigned h = ((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16);
    const unsigned s = hmul2u(h, 0x78007800u);
    s0 = __byte_perm(s, 0u, 0x1010);
    s1 = __byte_perm(s, 0u, 0x3232);
}
__device__ __forceinline__ unsigned h2pack(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}

template <int NM>  // most member tokens of an expert (NTM)
__global__ void __launch_bounds__(MOE_THREADS, 3) moe_gu_t_kernel(
        const float* __restrict__ x, const int64_t* __restrict__ ids, const uint8_t* __restrict__ W,
        const uint8_t* __restrict__ S, const float* __restrict__ f, float* __restrict__ act, int R, int k, int n,
        float gcap, float ucap, unsigned* __restrict__ ahl) {
    constexpr int C = FH / 32, XS = C * 16 + 4;
    __shared__ __align__(16) unsigned xb[NM][XS];
    __shared__ float red[4][32][NM];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q = blockIdx.x, by = blockIdx.y, kq = warp >> 1;
    const long long el = lane < n ? __ldcg(reinterpret_cast<const long long*>(ids) + lane) : -1ll - lane;
    const unsigned same = __match_any_sync(0xffffffffu, el);
    const bool first = lane < n && __ffs(same) - 1 == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, first);
    if (q >= __popc(firsts)) return;
    const unsigned hit = __ballot_sync(0xffffffffu, first && __popc(firsts & ((1u << lane) - 1u)) == q);
    const int j0 = __ffs(hit) - 1;
    const unsigned members = __shfl_sync(0xffffffffu, same, j0);
    const int64_t e = (int64_t)__shfl_sync(0xffffffffu, (unsigned long long)el, j0);
    // this thread's weights: 9 groups x rows g, g + 8: 8 code bytes and the half's scale byte each
    const int r0 = by * 32 + (warp & 1) * 16 + g, c0 = kq * 18;
    uint2 wa[9], wb[9];
    unsigned sab[9];
#pragma unroll
    for (int G = 0; G < 9; ++G) {
        const size_t ia = ((size_t)e * C + c0 + 2 * G + (t >> 1)) * R + r0;
        wa[G] = __ldg(reinterpret_cast<const uint2*>(W + ia * 16 + (t & 1) * 8));
        wb[G] = __ldg(reinterpret_cast<const uint2*>(W + (ia + 8) * 16 + (t & 1) * 8));
        sab[G] = (unsigned)__ldg(S + ia * 2 + (t & 1)) | ((unsigned)__ldg(S + (ia + 8) * 2 + (t & 1)) << 8);
    }
    // the member tokens' x as fp16 pairs
    int nm = 0, tok[NM], pick[NM];
    {
        unsigned mm = members;
#pragma unroll
        for (int u = 0; u < NM; ++u) {
            const int p = mm ? __ffs(mm) - 1 : j0;
            tok[u] = p / k;
            pick[u] = p;
            nm += mm ? 1 : 0;
            mm &= mm - 1u;
        }
    }
    for (int i = tid; i < nm * C * 4; i += MOE_THREADS) {
        const int u = i / (C * 4), r = i - u * (C * 4), c = r >> 2, w = r & 3;
        int tu = tok[0];
#pragma unroll
        for (int v = 1; v < NM; ++v)
            if (u == v) tu = tok[v];
        const float4* xs = reinterpret_cast<const float4*>(x + (size_t)tu * FH + 32 * c + 8 * w);
        const float4 a = xs[0], b = xs[1];
        *reinterpret_cast<uint4*>(&xb[u][16 * c + 4 * w]) =
            make_uint4(h2pack(a.x, b.x), h2pack(a.y, b.y), h2pack(a.z, b.z), h2pack(a.w, b.w));
    }
    __syncthreads();
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const bool bon = g < nm;
    const unsigned* xr = &xb[bon ? g : 0][16 * c0 + 8 * t];
#pragma unroll
    for (int G = 0; G < 9; ++G) {
        unsigned sa, sb;
        e4m3sp(sab[G], sa, sb);
        uint4 bq[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};  // B of mma 0..3, 4..7: two loads
        if (bon) {
            bq[0] = *reinterpret_cast<const uint4*>(xr + 32 * G);
            bq[1] = *reinterpret_cast<const uint4*>(xr + 32 * G + 4);
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t ua = (m >> 2) ? wa[G].y : wa[G].x, ub = (m >> 2) ? wb[G].y : wb[G].x;
            const uint4 bv = bq[m >> 2];
            const unsigned b0 = (m & 3) == 0 ? bv.x : (m & 3) == 1 ? bv.y : (m & 3) == 2 ? bv.z : bv.w;
            mma1688(acc[m & 1], hmul2u(e2m1p(ua, m & 3), sa), hmul2u(e2m1p(ub, m & 3), sb), b0);
        }
    }
    // C: rows g (0, 1) and g + 8 (2, 3), columns (members) 2t, 2t + 1
    const int rl = (warp & 1) * 16 + g;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int mm = 2 * t + cc;
        if (mm < NM && mm < nm) {
            red[kq][rl][mm < NM ? mm : 0] = acc[0][cc] + acc[1][cc];
            red[kq][rl + 8][mm < NM ? mm : 0] = acc[0][2 + cc] + acc[1][2 + cc];
        }
    }
    __syncthreads();
    if (tid < 64) {  // (warps 0-1 whole: the pairs below take a shuffle)
        const int u = tid >> 4, i = tid & 15;
        float a = 0.f;
        int pu = pick[0];
        if (u < nm) {
            float gg = 0.f, uu = 0.f;
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                gg += red[z][2 * i][u < NM ? u : 0];
                uu += red[z][2 * i + 1][u < NM ? u : 0];
            }
#pragma unroll
            for (int v = 1; v < NM; ++v)
                if (u == v) pu = pick[v];
            const float sc = f[e] * 128.f;
            a = swiglu_cap(gg * sc, uu * sc, gcap, ucap);
            act[(size_t)pu * (R / 2) + by * 16 + i] = a;
        }
        if (ahl != nullptr) {  // moe_down_t_kernel's B: value v and v + 4 of a word as fp16 pairs, hi and a - hi
            const float b = __shfl_down_sync(0xffffffffu, a, 4);
            if (u < nm && (i & 4) == 0) {
                const int w = 2 * (by & 1) + (i >> 3), jj = i & 3;  // word of the down input's chunk by / 2
                const int G = by >> 2, t = 2 * ((by >> 1) & 1) + (w >> 1), m = 4 * (w & 1) + jj;
                const __half ha = __float2half_rn(a), hb = __float2half_rn(b);
                const __half la = __float2half_rn(a - __half2float(ha)), lb = __float2half_rn(b - __half2float(hb));
                unsigned* o = ahl + (size_t)pu * 576 + ((G * 8 + m) * 2) * 4 + t;
                o[0] = h2pack(__half2float(ha), __half2float(hb));
                o[4] = h2pack(__half2float(la), __half2float(lb));
            }
        }
    }
}

// Round 20. The down projection on tensor cores over the step's distinct experts (from 3 tokens on, after
// moe_gu_t_kernel, which leaves each pick's activations in ahl as fp16 pairs: value hi and remainder lo, so the two
// B columns of a pick carry ~22 bits). Block: rows by * 16 .. + 15; warp w takes the distinct experts w, w + 8, ...;
// per expert one m16 tile x 18 chunks (the gate/up kernel's warp tile and decode), its member picks as B columns
// (hi, lo); C gives each member's 16 partial rows, scaled by f and the pick's routing weight into red[pick]; then each
// token's sum over its picks in slot order goes out and to the other GPU's inbox (moe_down_p_kernel's epilogue).
template <int NM>
__global__ void __launch_bounds__(MOE_THREADS, 2) moe_down_t_kernel(
        const unsigned* __restrict__ ahl, const int64_t* __restrict__ ids, const float* __restrict__ wts,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ out, int H, int k, int nt, unsigned* __restrict__ llo, const int64_t* __restrict__ llseq) {
    constexpr int C = 18;  // 576 inputs
    __shared__ float red[NTM * 8][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n = nt * k, by = blockIdx.x;
    const long long el = lane < n ? __ldcg(reinterpret_cast<const long long*>(ids) + lane) : -1ll - lane;
    const unsigned same = __match_any_sync(0xffffffffu, el);
    const bool first = lane < n && __ffs(same) - 1 == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, first);
    const int U = __popc(firsts);
    const unsigned below = firsts & ((1u << lane) - 1u);
    for (int q = warp; q < U; q += 8) {
        const int j0 = __ffs(__ballot_sync(0xffffffffu, first && __popc(below) == q)) - 1;
        const unsigned members = __shfl_sync(0xffffffffu, same, j0);
        const int64_t e = (int64_t)__shfl_sync(0xffffffffu, (unsigned long long)el, j0);
        int nm = 0, pk[NM];
        {
            unsigned mm = members;
#pragma unroll
            for (int u = 0; u < NM; ++u) {
                pk[u] = mm ? __ffs(mm) - 1 : j0;
                nm += mm ? 1 : 0;
                mm &= mm - 1u;
            }
        }
        const int r0 = by * 16 + g;
        uint2 wa[9], wb[9];
        unsigned sab[9];
#pragma unroll
        for (int G = 0; G < 9; ++G) {
            const size_t ia = ((size_t)e * C + 2 * G + (t >> 1)) * H + r0;
            wa[G] = __ldg(reinterpret_cast<const uint2*>(W + ia * 16 + (t & 1) * 8));
            wb[G] = __ldg(reinterpret_cast<const uint2*>(W + (ia + 8) * 16 + (t & 1) * 8));
            sab[G] = (unsigned)__ldg(S + ia * 2 + (t & 1)) | ((unsigned)__ldg(S + (ia + 8) * 2 + (t & 1)) << 8);
        }
        const int mi = g >> 1;  // B column g: member g / 2, part g % 2 (hi, lo)
        const bool bon = mi < nm;
        int pb = pk[0];
#pragma unroll
        for (int v = 1; v < NM; ++v)
            if (mi == v) pb = pk[v];
        const unsigned* br = ahl + (size_t)pb * 576 + (g & 1) * 4 + t;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int G = 0; G < 9; ++G) {
            unsigned sa, sb;
            e4m3sp(sab[G], sa, sb);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint32_t ua = (m >> 2) ? wa[G].y : wa[G].x, ub = (m >> 2) ? wb[G].y : wb[G].x;
                const unsigned b0 = bon ? __ldg(br + (G * 8 + m) * 8) : 0u;
                mma1688(acc[m & 1], hmul2u(e2m1p(ua, m & 3), sa), hmul2u(e2m1p(ub, m & 3), sb), b0);
            }
        }
        if (t < nm) {  // C columns 2t, 2t + 1: member t's hi and lo parts, rows g and g + 8
            int pt = pk[0];
#pragma unroll
            for (int v = 1; v < NM; ++v)
                if (t == v) pt = pk[v];
            const float sc = f[e] * 128.f * __ldcg(wts + pt);
            red[pt][g] = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) * sc;
            red[pt][g + 8] = ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3])) * sc;
        }
    }
    __syncthreads();
    if (tid < 64) {  // token u = tid / 16, row tid % 16
        const int u = tid >> 4, row = tid & 15;
        float sm = 0.f;
        if (u < nt) {
            for (int q = 0; q < k; ++q) sm += red[u * k + q][row];
            out[(size_t)u * H + by * 16 + row] = sm;
        }
        if (llo != nullptr) {  // the 16 sums straight into the other GPU's inbox, four per store
            const float s1 = __shfl_down_sync(0xffffffffu, sm, 1), s2 = __shfl_down_sync(0xffffffffu, sm, 2);
            const float s3 = __shfl_down_sync(0xffffffffu, sm, 3);
            if (u < nt && (row & 3) == 0) {
                const unsigned tag = ll_next(llseq);
                st_ll4(ll_slot(llo, tag) + (size_t)u * FH + by * 16 + row, sm, s1, s2, s3, tag);
            }
        }
    }
}

// down for token u's experts, rows 16 by .. + 15 (blocks (nt, H / 16), tokens fastest: shared experts hit L2);
// out [nt, H]
template <int FMT, int CH>
__device__ __forceinline__ void moe_down_body(const float* __restrict__ act, const int64_t* __restrict__ ids,
                                              const float* __restrict__ wts, const uint8_t* __restrict__ W,
                                              const uint8_t* __restrict__ S, const float* __restrict__ f,
                                              float* __restrict__ out, int H, int k, unsigned* __restrict__ llo,
                                              const int64_t* __restrict__ llseq, int u, int by, float* as,
                                              float (*red)[16]) {
    constexpr int Il = CH * 64, C = 2 * CH;
    const int tid = threadIdx.x, j = tid >> 5, lane = tid & 31, half = lane >> 4, rl = lane & 15;
    const int r = by * 16 + rl;
    const bool on = j < k;
    const int64_t e = on ? (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + u * k + j) : 0;
    const int c0 = half * CH;
    const size_t base = ((size_t)e * C + c0) * H + r;
    Chunk<FMT> ch[CH];
    if (on) {
#pragma unroll
        for (int c = 0; c < CH; ++c) ch[c] = chunk_load<FMT>(W, S, base + (size_t)c * H);
    }
    const float4* at = reinterpret_cast<const float4*>(act + (size_t)u * k * Il);
    for (int i = tid; i < k * Il / 4; i += MOE_THREADS) reinterpret_cast<float4*>(as)[i] = __ldcg(at + i);
    __syncthreads();
    float acc = 0.f;
    if (on) {
        const float* a = as + j * Il + c0 * 32;
#pragma unroll
        for (int c = 0; c < CH; ++c) acc += chunk_math<FMT>(ch[c], a + c * 32);
        acc *= (FMT == 0 ? f[e] * 4194304.f : 256.f) * __ldcg(wts + u * k + j);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if (half == 0) red[j][rl] = acc;
    __syncthreads();
    if (tid < 32) {
        float s = 0.f;
        if (tid < 16) {
#pragma unroll
            for (int q = 0; q < 8; ++q) s += red[q][tid];
            out[(size_t)u * H + by * 16 + tid] = s;
        }
        if (llo != nullptr) {  // the 16 sums straight into the other GPU's inbox, four per store
            const float s1 = __shfl_down_sync(0xffffffffu, s, 1), s2 = __shfl_down_sync(0xffffffffu, s, 2);
            const float s3 = __shfl_down_sync(0xffffffffu, s, 3);
            if (tid < 16 && (tid & 3) == 0) {
                const unsigned tag = ll_next(llseq);
                st_ll4(ll_slot(llo, tag) + (size_t)u * FH + by * 16 + tid, s, s1, s2, s3, tag);
            }
        }
    }
}

template <int FMT, int CH>
__global__ void __launch_bounds__(MOE_THREADS) moe_down_n_kernel(
        const float* __restrict__ act, const int64_t* __restrict__ ids, const float* __restrict__ wts,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ out, int H, int k, unsigned* __restrict__ llo, const int64_t* __restrict__ llseq) {
    __shared__ __align__(16) float as[8 * CH * 64];
    __shared__ float red[8][16];
    moe_down_body<FMT, CH>(act, ids, wts, W, S, f, out, H, k, llo, llseq, blockIdx.x, blockIdx.y, as, red);
}

// ------------------------------------------------------------------------------------------------ MoE down, persistent
// Round 18. moe_down_n_kernel's blocks (92 registers, 2 per SM) load all their chunks, wait, compute and exit: 1.8
// waves of 144 blocks at one token, 7.2 at four. Here G blocks walk the same items (block b: b, b + G, ...) and each
// thread loads the next item's chunks while it computes the current one (the compiler keeps both sets in registers
// at 2 blocks per SM). Same arithmetic in the same order: the same outputs. nb.moe_probe, us per launch, per item ->
// 72 blocks: 1 token 38.2 -> 34.9, 2 tokens 68.3 -> 61.3, 4 tokens 130.2 -> 112.0. (Gate/up the same way was not
// faster, nor on tensor cores, nor with the next weights prefetched into L2: see CHANGES.md, Round 18.)
// Items (token u, rows by * 16 ..) with u = item % nt (the per-item kernel's order); warp j: expert slot j.
template <int FMT, int CH>
__global__ void __launch_bounds__(MOE_THREADS, 2) moe_down_p_kernel(
        const float* __restrict__ act, const int64_t* __restrict__ ids, const float* __restrict__ wts,
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ f,
        float* __restrict__ out, int H, int k, int nt, unsigned* __restrict__ llo, const int64_t* __restrict__ llseq) {
    constexpr int Il = CH * 64, C = 2 * CH;
    __shared__ __align__(16) float as[8 * CH * 64];
    __shared__ float red[8][16];
    const int tid = threadIdx.x, j = tid >> 5, lane = tid & 31, half = lane >> 4, rl = lane & 15, c0 = half * CH;
    const bool on = j < k;
    const int items = nt * (H / 16), G = (int)gridDim.x;
    int i = (int)blockIdx.x;
    if (i >= items) return;
    Chunk<FMT> ch[CH];
    if (on) {
        const int u = i % nt, by = i / nt;
        const int64_t e = (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + u * k + j);
        const size_t b0 = ((size_t)e * C + c0) * H + by * 16 + rl;
#pragma unroll
        for (int c = 0; c < CH; ++c) ch[c] = chunk_load<FMT>(W, S, b0 + (size_t)c * H);
    }
    int tok = -1;
    for (; i < items; i += G) {
        const int u = i % nt, by = i / nt, in = i + G;
        const int64_t e = on ? (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + u * k + j) : 0;
        size_t nb = 0;
        if (on && in < items) {
            const int u2 = in % nt, by2 = in / nt;
            const int64_t e2 = (int64_t)__ldcg(reinterpret_cast<const long long*>(ids) + u2 * k + j);
            nb = ((size_t)e2 * C + c0) * H + by2 * 16 + rl;
        }
        if (u != tok) {  // (the previous item's readers of as are past the barrier that ends it)
            const float4* at = reinterpret_cast<const float4*>(act + (size_t)u * k * Il);
            for (int q = tid; q < k * Il / 4; q += MOE_THREADS) reinterpret_cast<float4*>(as)[q] = __ldcg(at + q);
            __syncthreads();
            tok = u;
        }
        float acc = 0.f;
        if (on) {
            const float* a = as + j * Il + c0 * 32;
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                acc += chunk_math<FMT>(ch[c], a + c * 32);
                if (in < items) ch[c] = chunk_load<FMT>(W, S, nb + (size_t)c * H);
            }
            acc *= (FMT == 0 ? f[e] * 4194304.f : 256.f) * __ldcg(wts + u * k + j);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (half == 0) red[j][rl] = acc;
        __syncthreads();
        if (tid < 32) {
            float sm = 0.f;
            if (tid < 16) {
#pragma unroll
                for (int q = 0; q < 8; ++q) sm += red[q][tid];
                out[(size_t)u * H + by * 16 + tid] = sm;
            }
            if (llo != nullptr) {  // the 16 sums straight into the other GPU's inbox, four per store
                const float s1 = __shfl_down_sync(0xffffffffu, sm, 1), s2 = __shfl_down_sync(0xffffffffu, sm, 2);
                const float s3 = __shfl_down_sync(0xffffffffu, sm, 3);
                if (tid < 16 && (tid & 3) == 0) {
                    const unsigned tag = ll_next(llseq);
                    st_ll4(ll_slot(llo, tag) + (size_t)u * FH + by * 16 + tid, sm, s1, s2, s3, tag);
                }
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------ loop messages
// out[q][t] = attn_res(stack_norm([v0[t], v1[t]]), Q[q]); grid (nq, nt); out layout [nq][NTM][FH]
__global__ void __launch_bounds__(256) msgs_n_kernel(const float* __restrict__ v0, const float* __restrict__ v1,
                                                     const float* __restrict__ Q, float* __restrict__ out) {
    __shared__ float red[33 * 4];
    const int q = blockIdx.x, t = blockIdx.y;
    const float* a0 = v0 + (size_t)t * FH;
    const float* a1 = v1 + (size_t)t * FH;
    const float* Qq = Q + (size_t)q * FH;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < FH; i += 256) {
        const float a = a0[i], b = a1[i], qq = Qq[i];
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
    float* o = out + ((size_t)q * NTM + t) * FH;
    for (int i = threadIdx.x; i < FH; i += 256) o[i] = c0 * a0[i] + c1 * a1[i];
}

// ==================================================================================================== pre / post
// The single-block-per-token kernels around the all-reduces (pre3, post3) and the message gates (gates3): see
// "pre3 / post3 / gates3" below. LLIn: this GPU's inbox and the all-reduce counter.
struct LLIn { unsigned* in; int64_t* seq; };

// ---- timing probe (Round 15): with c_probe set (tprobe_set) and a launch slot ts >= 0, the latency-bound kernels
// record %globaltimer (ns, one clock for the whole GPU) and clock64() at phase boundaries: c_probe[ts * 32 + 2 ph] /
// [+ 1]. One predicated branch per stamp when off.
__constant__ long long* c_probe = nullptr;
__device__ __forceinline__ long long gtimer() {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#define PRB_DECL(ts, cond) long long* _pb = ((ts) >= 0 && (cond)) ? c_probe : nullptr; \
    if (_pb != nullptr) _pb += (size_t)(ts) * 32
#define PRB(ph) do { if (_pb != nullptr) { _pb[2 * (ph)] = gtimer(); _pb[2 * (ph) + 1] = clock64(); } } while (0)

// Sums V values (a power of two <= 32) over the 32 lanes of a warp; afterwards lane l holds the total of value l % V.
// Fixed pairing, so identical on both ranks. About V + 5 - log2 V shuffles.
template <int V>
__device__ __forceinline__ float warp_sum_multi(float (&v)[V], int lane) {
#pragma unroll
    for (int h = V / 2; h >= 1; h >>= 1) {
        const bool up = (lane & h) != 0;
#pragma unroll
        for (int k = 0; k < h; ++k) {
            const float send = up ? v[k] : v[k + h];
            const float keep = up ? v[k + h] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, h);
        }
    }
    float s = v[0];
#pragma unroll
    for (int o = V; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// ------------------------------------------------------------------------------------------------ router, fused
// The router GEMV (fp16, 128 rows; one row per warp) and the top-k run as extra blocks of the kernel that produces the
// router's input (post3, or the mlp gate in gates3): router_rows3 below.
struct RouterArgs { const __half* W; const float* bias; float* logits; int64_t* ids; float* wts; int* cnt; int* flag;
                    int topk; float route_scale; int lstr; };

static RouterArgs parse_router(const std::vector<int64_t>& P, size_t o, int64_t topk, int64_t lstr, double scale) {
    RouterArgs r;
    r.W = PT<const __half*>(P[o]); r.bias = PT<const float*>(P[o + 1]); r.logits = PT<float*>(P[o + 2]);
    r.ids = PT<int64_t*>(P[o + 3]); r.wts = PT<float*>(P[o + 4]); r.cnt = PT<int*>(P[o + 5]);
    r.flag = PT<int*>(P[o + 6]); r.topk = (int)topk; r.lstr = (int)lstr; r.route_scale = (float)scale;
    return r;
}

// ------------------------------------------------------------------------------------------------ message gates, fused
// gate1 -> gate2 -> norm16 in one launch (gates3 below).
struct GatesArgs { Gate1Args g1; Gate2Args g2; NormArgs nm; float* part; int* cnt; };

// ================================================================================================ pre3 / post3 / gates3
// Round 15. pre3/post3 run one block per token (nt blocks of PT3 = 576 threads, thread i owning elements 4i .. 4i + 3,
// all accesses float4): every load that does not need the all-reduce is issued at the start; the inbox is read with
// 16-byte loads that are all in flight before any is checked (round 12 waited for each word in turn); the block
// states' statistics are summed while the peer's words travel; after the all-reduce: the conv, one reduction for the
// attention-residual coefficients (one warp computes them, lane-parallel, with the same arithmetic per coefficient as
// before), one for the norm. The block states are loaded again after the all-reduce (they arrive during the reductions)
// instead of being kept in registers across the wait. Every block reads the all-reduce's counter (the inbox sequence);
// the last block to finish advances it (arrival count arr[0]). Other summation trees than round 12, same formulas.
#define PT3 576
#define PW3 (PT3 / 32)

__device__ __forceinline__ uint4 ld_vol_u4(const unsigned* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void st4(float* p, const float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ float4 f4z() { return make_float4(0.f, 0.f, 0.f, 0.f); }
__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w;
}
__device__ __forceinline__ float4 fma4(const float s, const float4 v, const float4 acc) {
    return make_float4(acc.x + s * v.x, acc.y + s * v.y, acc.z + s * v.z, acc.w + s * v.w);
}
__device__ __forceinline__ float4 mul4s(const float4 v, const float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}
__device__ __forceinline__ float4 mul4(const float4 a, const float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 r16x4(const float4 v) { return make_float4(r16(v.x), r16(v.y), r16(v.z), r16(v.w)); }

// sconv_r per element: inputs of positions p - 3, p - 2, p - 1, p in H[0..3], taps W[c] of element c
__device__ __forceinline__ float4 conv4(const float4 (&H)[4], const float4 (&W)[4]) {
    const float c = 0.4472135954999579f;
    float4 y;
    y.x = ((((H[0].x * W[0].x + H[1].x * W[0].y) + H[2].x * W[0].z) + H[3].x * W[0].w) + H[3].x) * c;
    y.y = ((((H[0].y * W[1].x + H[1].y * W[1].y) + H[2].y * W[1].z) + H[3].y * W[1].w) + H[3].y) * c;
    y.z = ((((H[0].z * W[2].x + H[1].z * W[2].y) + H[2].z * W[2].z) + H[3].z * W[2].w) + H[3].z) * c;
    y.w = ((((H[0].w * W[3].x + H[1].w * W[3].y) + H[2].w * W[3].z) + H[3].w * W[3].w) + H[3].w) * c;
    return y;
}

// Conv inputs H[0..3] of this thread's 4 elements at positions pos0 + u - 3 .. pos0 + u: the ring for positions before
// the step; position pos0 + u: local partial + the peer's value from this GPU's inbox (one 16-byte load of 4 LL4 words,
// issued before work(), the caller's computation that needs no all-reduce, then checked). That sum goes
// to its ring slot; with several tokens it is published (rdy[u] = tag) and the earlier tokens' sums of this step are
// read from the ring once their blocks have published them (round 15's first version read every earlier token's words
// in each block: registers spilled, and a host-memory inbox would carry them over PCIe up to four times).
template <bool NT1, typename F>
__device__ __forceinline__ void ar_inputs(float4 (&H)[4], const float* part, float* ring, long long pos0, int u,
                                          int e, const LLIn& ll, unsigned tag, int* rdy, F&& work) {
    const int j0 = u - 3;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int j = j0 + k;
        if (NT1 || j < 0) H[k] = ld4(ring + (size_t)cslot(pos0 + j) * FH + e);
    }
    const float4 PL = ld4(part + (size_t)u * FH + e);
    unsigned* ib = ll.in + (size_t)(tag & 1u) * LLN + (size_t)u * FH + e;
    uint4 A = ld_vol_u4(ib);
    work();
    const unsigned t4 = tag & 0xFu;
    while ((((A.x ^ t4) | (A.y ^ t4) | (A.z ^ t4) | (A.w ^ t4)) & 0xFu) != 0u) A = ld_vol_u4(ib);
    // consumed: flip the parity bit of the four words (see LL4); a 16-byte store, posted
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ib), "r"(A.x ^ 1u), "r"(A.y ^ 1u),
                 "r"(A.z ^ 1u), "r"(A.w ^ 1u));
    H[3] = make_float4(rnd4(PL.x) + __uint_as_float(A.x & ~0xFu), rnd4(PL.y) + __uint_as_float(A.y & ~0xFu),
                       rnd4(PL.z) + __uint_as_float(A.z & ~0xFu), rnd4(PL.w) + __uint_as_float(A.w & ~0xFu));
    st4(ring + (size_t)cslot(pos0 + u) * FH + e, H[3]);
    if (!NT1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            *reinterpret_cast<volatile int*>(rdy + u) = (int)tag;
            for (int j = j0 < 0 ? 0 : j0; j < u; ++j)
                while (*reinterpret_cast<volatile int*>(rdy + j) != (int)tag) {
                }
            __threadfence();
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int j = j0 + k;
            if (j >= 0) H[k] = __ldcg(reinterpret_cast<const float4*>(ring + (size_t)cslot(pos0 + j) * FH + e));
        }
    }
}

// The extra blocks of pre3/post3 (router rows, prefetch) start their bulk loads once main block 0 has its own data
// (gate arr[1], set by aux_go after its early statistics): issued at once, they queue ahead of the main block's loads.
__device__ __forceinline__ void aux_wait(int* gate) {
    if (gate != nullptr) {
        if (threadIdx.x == 0) {
            while (*reinterpret_cast<volatile int*>(gate) == 0) __nanosleep(64);
        }
        __syncthreads();
    }
}
__device__ __forceinline__ void aux_go(int* arr, int u, int nt) {
    if (threadIdx.x == 0 && u == 0 && (int)gridDim.x > nt) *reinterpret_cast<volatile int*>(arr + 1) = 1;
}

// prefetch blocks: wait for the gate, spread the lines over their threads; the last one (counted in arr[2]) clears the
// gate and the count
struct PFList { const char* p[12]; unsigned n[12]; int cnt; };
__device__ __forceinline__ void prefetch_l2(const PFList& pf, int b, int nb, int* arr) {
    aux_wait(arr + 1);
    const unsigned gt = (unsigned)(b * blockDim.x + threadIdx.x), gs = (unsigned)(nb * blockDim.x);
    for (int a = 0; a < pf.cnt; ++a) {
        const unsigned lines = (pf.n[a] + 127u) / 128u;
        for (unsigned l = gt; l < lines; l += gs)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf.p[a] + (size_t)l * 128));
    }
    if (threadIdx.x == 0 && atomicAdd(arr + 2, 1) == nb - 1) {
        arr[1] = 0;
        arr[2] = 0;
    }
}

// the all-reduce's counter: every block read it at its start; the last block to finish advances it
template <bool NT1>
__device__ __forceinline__ void ar_advance(const LLIn& ll, long long s0, int* arr, int nt) {
    __syncthreads();  // (every thread of this block has read the counter)
    if (threadIdx.x == 0 && (NT1 || atomicAdd(arr, 1) == nt - 1)) {
        ll.seq[0] = s0 + 1;
        if (!NT1) *arr = 0;
    }
}

// Attention-residual coefficients of one token in warp 0 (call with the whole warp), as pre_n/post_n compute them
// per query: lane q * 8 + v handles query q and vector v (v < ng: block state v, v == ng: the current vector).
// G(v) = |V_v|^2 and D(v) = <V_v, Q_q> come from the early (block-state) and late (current vector) totals held by
// lanes: early total of value i at lane i (Et), late at lane i (Lt). Writes cf[q * 8 + v].
template <int NQ>
__device__ __forceinline__ void attn_coef(float Et, float Lt, int ng, int nq, int stride, float* cf) {
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31, q = lane >> 3, v = lane & 7, qq = q < NQ ? q : 0;
    const int ie = (v < 5 ? v : 0) * stride;
    const float ge = __shfl_sync(FULL, Et, ie), de = __shfl_sync(FULL, Et, ie + 1 + qq);
    const float gl = __shfl_sync(FULL, Lt, 0), dl = __shfl_sync(FULL, Lt, 1 + qq);
    const bool on = q < nq && v <= ng;
    const float G = v < ng ? ge : gl, Dq = v < ng ? de : dl;
    const float rv = on ? rsqrtf(G / FH + 1e-6f) : 0.f;
    const float lg = on ? Dq * rv * (1.f / 48.f) : -INFINITY;  // H ** -0.5 = 1/48
    float mx = lg;
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 4));
    const float ex = on ? __expf(lg - mx) : 0.f;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 6; ++w) s += __shfl_sync(FULL, ex, (lane & ~7) + w);  // v = 0 .. 5 in order, as before
    if (q < NQ) cf[q * 8 + v] = on ? ex / s * rv : 0.f;
}

// sum over the PW3 warps' partials (fixed order); lane i < V gets total i
template <int V>
__device__ __forceinline__ float warps_total(const float* red, int lane) {
    float t = 0.f;
    if (lane < V) {
#pragma unroll
        for (int w = 0; w < PW3; ++w) t += red[w * V + lane];
    }
    return t;
}

// block sum of one value per thread, every thread gets the total (two barriers; the first-layer path only)
__device__ __forceinline__ float block_total3(float v, float* buf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) buf[warp] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < PW3; ++w) t += buf[w];
    __syncthreads();
    return t;
}

// ------------------------------------------------------------------------------------------------ pre3
// Blocks [0, nt): one token each. NT1: nt == 1; NQ: queries (1, or 3 at full-attention layers);
// MODE 0: xn[q] = fp16(rms(a_q) norm_q); MODE 1: message-gate inputs gin[g] = fp16([rms(h_g), rms(m_g)]), hbuf[g] = h_g,
// and blocks [nt, grid) prefetch the gates' weights into L2. Early sums: per block state v at v (1 + NQ): |V_v|^2,
// <V_v, Q_q>; at 5 (1 + NQ) + g: |m_g|^2. Late: |x|^2, <x, Q_q>.
template <bool NT1, int NQ, int MODE>
__global__ void __launch_bounds__(PT3, 1) pre3_kernel(const PreNArgs p, const LLIn ll, int* arr, int ts,
                                                      const PFList pf) {
    constexpr int SE = 1 + NQ, EV = NQ == 1 ? 16 : 32, LV = NQ == 1 ? 2 : 4, MO = 5 * SE;
    __shared__ float red_e[PW3 * EV], red_l[PW3 * LV], red_n[PW3 * 4];
    __shared__ __align__(16) float cf[40];  // coefficients [q * 8 + v]; |m_g|^2 totals at 32 + g
    const int nt = p.nt;
    if ((int)blockIdx.x >= nt) {
        prefetch_l2(pf, blockIdx.x - nt, gridDim.x - nt, arr);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, e = 4 * tid;
    const int u = NT1 ? 0 : (int)blockIdx.x, ng = p.ng, nq = p.nq;
    PRB_DECL(ts, tid == 0 && u == 0);
    PRB(0);
    const long long pos0 = p.pos[0];
    const bool fin = p.fin_part != nullptr, ares = !p.fin_only && !p.first;
    const size_t ro = (size_t)u * FH + e;
    long long s0 = 0;
    if (fin) s0 = ll.seq[0];
    float4 Q[NQ], M[3], V[5];
#pragma unroll
    for (int v = 0; v < 5; ++v) V[v] = (ares && v < ng) ? ld4(p.vecs[v] + ro) : f4z();
#pragma unroll
    for (int q = 0; q < NQ; ++q) Q[q] = (ares && q < nq) ? ld4(p.Q + (size_t)q * FH + e) : f4z();
#pragma unroll
    for (int g = 0; g < 3; ++g) M[g] = (MODE == 1 && ares && g < p.ngate) ? ld4(p.mvec[g] + ro) : f4z();
    auto early = [&]() {  // the block states' statistics (and the messages' norms)
        if (!ares) return;
        PRB(10);
        float E[EV];
#pragma unroll
        for (int k = 0; k < EV; ++k) E[k] = 0.f;
#pragma unroll
        for (int v = 0; v < 5; ++v) {
            if (v < ng) {
                E[v * SE] = dot4(V[v], V[v]);
#pragma unroll
                for (int q = 0; q < NQ; ++q) E[v * SE + 1 + q] = q < nq ? dot4(V[v], Q[q]) : 0.f;
            }
        }
        if (MODE == 1) {
#pragma unroll
            for (int g = 0; g < 3; ++g) E[MO + g] = dot4(M[g], M[g]);
        }
        PRB(11);
        const float s = warp_sum_multi<EV>(E, lane);
        if (lane < EV) red_e[warp * EV + lane] = s;
        aux_go(arr, u, nt);
        PRB(1);
    };
    // ---- the layer input x of this token
    float4 x;
    if (fin) {
        float4 CW[4], H[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) CW[c] = ld4(p.fin_conv_w + (size_t)(e + c) * 4);
        const float4 R = ld4(p.fin_resid + ro);
        ar_inputs<NT1>(H, p.fin_part, p.fin_ring, pos0, u, e, ll, (unsigned)(s0 + 1), arr + 4, early);
        PRB(2);
        x = add4(R, conv4(H, CW));
    } else if (p.embed != nullptr) {  // layer 0: x = rms(embedding) * embed_norm
        __shared__ float buf[PW3];
        const long long tk = p.tok[u];
        const uint2 eh = *reinterpret_cast<const uint2*>(p.embed + tk * FH + e);
        const float2 e01 = __half22float2(*reinterpret_cast<const __half2*>(&eh.x));
        const float2 e23 = __half22float2(*reinterpret_cast<const __half2*>(&eh.y));
        const float4 ev = make_float4(e01.x, e01.y, e23.x, e23.y);
        const float4 en = ld4(p.embed_norm + e);
        const float r = rsqrtf(block_total3(dot4(ev, ev), buf) / FH + p.eps);
        x = mul4(mul4s(ev, r), en);
    } else {
        x = ld4(p.src_x + ro);
        early();
    }
    st4(p.x + ro, x);
    if (p.save0 != nullptr) st4(p.save0 + ro, x);
    if (p.save1 != nullptr) st4(p.save1 + ro, x);
    PRB(3);
    if (p.fin_only) {
        if (fin) ar_advance<NT1>(ll, s0, arr, nt);
        PRB(7);
        return;
    }
    if (p.first) {  // layer 0: a = x, xn = fp16(rms(x) norm) (MODE 0, one query)
        __shared__ float buf2[PW3];
        const float4 nw = ld4(p.norm[0] + e);
        const float r = rsqrtf(block_total3(dot4(x, x), buf2) / FH + p.eps);
        st4(p.xn[0] + ro, r16x4(mul4(mul4s(x, r), nw)));
        if (fin) ar_advance<NT1>(ll, s0, arr, nt);
        PRB(7);
        return;
    }
    // ---- x's statistics; the block states again (in flight during the reductions); norm weights
    {
        float L[LV];
#pragma unroll
        for (int k = 0; k < LV; ++k) L[k] = 0.f;
        L[0] = dot4(x, x);
#pragma unroll
        for (int q = 0; q < NQ; ++q) L[1 + q] = q < nq ? dot4(x, Q[q]) : 0.f;
        const float s = warp_sum_multi<LV>(L, lane);
        if (lane < LV) red_l[warp * LV + lane] = s;
    }
    float4 N[NQ];
#pragma unroll
    for (int v = 0; v < 5; ++v) V[v] = v < ng ? ld4(p.vecs[v] + ro) : f4z();
#pragma unroll
    for (int q = 0; q < NQ; ++q) N[q] = (MODE == 0 && q < nq) ? ld4(p.norm[q] + e) : f4z();
    __syncthreads();
    PRB(4);
    if (warp == 0) {
        const float Et = warps_total<EV>(red_e, lane), Lt = warps_total<LV>(red_l, lane);
        attn_coef<NQ>(Et, Lt, ng, nq, SE, cf);
        if (MODE == 1) {
            const float mt = __shfl_sync(0xffffffffu, Et, MO + (lane < 3 ? lane : 0));
            if (lane < 3) cf[32 + lane] = mt;
        }
    }
    __syncthreads();
    PRB(5);
    // ---- a_q = sum_v c[q][v] V_v (+ c[q][ng] x); their norms
    float4 A[NQ];
    float S[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        A[q] = f4z();
        if (q < nq) {
#pragma unroll
            for (int v = 0; v < 6; ++v)
                if (v <= ng) A[q] = fma4(cf[q * 8 + v], v < ng ? V[v < 5 ? v : 0] : x, A[q]);
            S[q] = dot4(A[q], A[q]);
        }
    }
    {
        const float s = warp_sum_multi<4>(S, lane);
        if (lane < 4) red_n[warp * 4 + lane] = s;
    }
    __syncthreads();
    PRB(6);
    // lanes 0 .. 3: rsqrt of |a_q|^2 / H + eps; lanes 4 .. 6 (MODE 1): of the message norms
    const float tn = warps_total<4>(red_n, lane);
    const float rl = rsqrtf((lane < 4 ? tn : (lane < 7 ? cf[32 + lane - 4] : 0.f)) / FH + p.eps);
    if (MODE == 0) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float r = __shfl_sync(0xffffffffu, rl, q);
            if (q < nq) st4(p.xn[q] + ro, r16x4(mul4(mul4s(A[q], r), N[q])));
        }
    } else {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int qg = (g < NQ && g < nq) ? g : 0;
            const float rh = __shfl_sync(0xffffffffu, rl, qg), rm = __shfl_sync(0xffffffffu, rl, 4 + g);
            if (g < p.ngate) {
                const float4 h = (g < NQ && g < nq) ? A[g < NQ ? g : 0] : A[0];
                st4(p.gin[g] + (size_t)u * 2 * FH + e, r16x4(mul4s(h, rh)));
                st4(p.gin[g] + (size_t)u * 2 * FH + FH + e, r16x4(mul4s(M[g], rm)));
                st4(p.hbuf[g] + ro, h);
            }
        }
    }
    if (fin) ar_advance<NT1>(ll, s0, arr, nt);
    PRB(7);
}

// ------------------------------------------------------------------------------------------------ router, 576 threads
// router_rows for blocks of BT threads whose first NW warps take one row each; waits for `need` producer signals
// (atomicAdd on ra.flag). x16 is staged with all its loads in flight at once.
// gate (post3): the rows are requested only once the main block has its own data (aux_wait), so that 590 KB of router
// weights do not queue ahead of the main block's loads; the last block clears it.
template <int NW, int BT>
__device__ void router_rows3(const RouterArgs& ra, const float* x16, int nt, int rb, int nrb, int need, float4* xs4,
                             int* s_last, int* gate = nullptr) {
    constexpr int KC = FH / 256, NS = (NTM * (FH / 4) + BT - 1) / BT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = rb * NW + warp;
    aux_wait(gate);
    uint4 w[KC];
    if (warp < NW) load_row<KC>(w, ra.W, r, lane);
    if (threadIdx.x == 0) {
        while (*reinterpret_cast<volatile int*>(ra.flag) < need) __nanosleep(32);
    }
    __syncthreads();
    __threadfence();
    const int n4 = nt * (FH / 4);
    float4 v[NS];
#pragma unroll
    for (int c = 0; c < NS; ++c) {
        const int i = threadIdx.x + c * BT;
        v[c] = i < n4 ? __ldcg(reinterpret_cast<const float4*>(x16) + i) : f4z();
    }
#pragma unroll
    for (int c = 0; c < NS; ++c) {
        const int i = threadIdx.x + c * BT;
        if (i < n4) {
            const int uu = i / (FH / 4), q = i - uu * (FH / 4);
            xs4[uu * (FH / 4) + (q & 1) * (FH / 8) + (q >> 1)] = r16x4(v[c]);
        }
    }
    __syncthreads();
    if (warp < NW) gemv_n_row<KC>(w, xs4, nt, lane, r, 128, ra.logits, ra.lstr, 0, 0.f);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *s_last = atomicAdd(ra.cnt, 1) == nrb - 1;
    __syncthreads();
    if (*s_last) {
        __threadfence();
        if (warp < nt)
            topk128(ra.logits + (size_t)warp * ra.lstr, ra.bias, ra.topk, ra.route_scale,
                    ra.ids + (size_t)warp * ra.topk, ra.wts + (size_t)warp * ra.topk);
        if (threadIdx.x == 0) {
            *ra.cnt = 0;
            *ra.flag = 0;
            if (gate != nullptr) *gate = 0;
        }
    }
}

// ------------------------------------------------------------------------------------------------ post3
// Blocks [0, nt): one token each; then (MODE 0, with the router) 8 blocks of the router GEMV, 16 rows each, and the
// top-k, or (MODE 1) blocks that prefetch the mlp gate's weights into L2. Early sums: [2 v] |V_v|^2, [2 v + 1]
// <V_v, Q> (v < 5), [10] |m|^2 (MODE 1); late: |r|^2, <r, Q>.
template <bool NT1, int MODE>
__global__ void __launch_bounds__(PT3, 1) post3_kernel(const PostNArgs p, const LLIn ll, const RouterArgs ra, int* arr,
                                                       int ts, const PFList pf) {
    constexpr int EV = 16, LV = 2;
    __shared__ __align__(16) float rs[NTM * FH];  // the router's staged inputs
    __shared__ float red_e[PW3 * EV], red_l[PW3 * LV], red_n[PW3 * 2];
    __shared__ __align__(16) float cf[40];
    __shared__ int s_last;
    const int nt = p.nt;
    if ((int)blockIdx.x >= nt) {
        if (pf.cnt > 0) {
            prefetch_l2(pf, blockIdx.x - nt, gridDim.x - nt, arr);
            return;
        }
        PRB_DECL(ts, threadIdx.x == 0 && (int)blockIdx.x == nt);
        PRB(8);
        router_rows3<16, PT3>(ra, p.x16, nt, blockIdx.x - nt, gridDim.x - nt, nt, reinterpret_cast<float4*>(rs),
                              &s_last, arr + 1);
        PRB(9);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, e = 4 * tid;
    const int u = NT1 ? 0 : (int)blockIdx.x, ng = p.ng;
    PRB_DECL(ts, tid == 0 && u == 0);
    PRB(0);
    const long long pos0 = p.pos[0];
    const size_t ro = (size_t)u * FH + e;
    const long long s0 = ll.seq[0];
    float4 V[5];
#pragma unroll
    for (int v = 0; v < 5; ++v) V[v] = v < ng ? ld4(p.vecs[v] + ro) : f4z();
    const float4 Qv = ld4(p.Q + e);
    const float4 Mv = MODE == 1 ? ld4(p.mvec + ro) : f4z();
    float4 CW[4], H[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) CW[c] = ld4(p.conv_w + (size_t)(e + c) * 4);
    const float4 X = p.boundary ? f4z() : ld4(p.x + ro);
    auto early = [&]() {
        PRB(10);
        float E[EV];
#pragma unroll
        for (int k = 0; k < EV; ++k) E[k] = 0.f;
#pragma unroll
        for (int v = 0; v < 5; ++v) {
            if (v < ng) {
                E[2 * v] = dot4(V[v], V[v]);
                E[2 * v + 1] = dot4(V[v], Qv);
            }
        }
        if (MODE == 1) E[10] = dot4(Mv, Mv);
        PRB(11);
        const float s = warp_sum_multi<EV>(E, lane);
        if (lane < EV) red_e[warp * EV + lane] = s;
        aux_go(arr, u, nt);
        PRB(1);
    };
    ar_inputs<NT1>(H, p.part, p.ring, pos0, u, e, ll, (unsigned)(s0 + 1), arr + 4, early);
    PRB(2);
    const float4 rv = add4(X, conv4(H, CW));  // (at a block boundary: 0 + conv, as before)
    st4(p.resid + ro, rv);
    PRB(3);
    {
        float L[LV] = {dot4(rv, rv), dot4(rv, Qv)};
        const float s = warp_sum_multi<LV>(L, lane);
        if (lane < LV) red_l[warp * LV + lane] = s;
    }
#pragma unroll
    for (int v = 0; v < 5; ++v) V[v] = v < ng ? ld4(p.vecs[v] + ro) : f4z();
    const float4 Nw = MODE == 0 ? ld4(p.norm + e) : f4z();
    __syncthreads();
    PRB(4);
    if (warp == 0) {
        const float Et = warps_total<EV>(red_e, lane), Lt = warps_total<LV>(red_l, lane);
        attn_coef<1>(Et, Lt, ng, 1, 2, cf);
        if (MODE == 1) {
            const float mt = __shfl_sync(0xffffffffu, Et, 10);
            if (lane == 0) cf[32] = mt;
        }
    }
    __syncthreads();
    PRB(5);
    float4 m = f4z();
#pragma unroll
    for (int v = 0; v < 6; ++v)
        if (v <= ng) m = fma4(cf[v], v < ng ? V[v < 5 ? v : 0] : rv, m);
    {
        float S[2] = {dot4(m, m), 0.f};
        const float s = warp_sum_multi<2>(S, lane);
        if (lane < 2) red_n[warp * 2 + lane] = s;
    }
    __syncthreads();
    PRB(6);
    const float tn = warps_total<2>(red_n, lane);
    const float rl = rsqrtf((lane == 0 ? tn : (lane == 1 && MODE == 1 ? cf[32] : 0.f)) / FH + p.eps);
    const float rh = __shfl_sync(0xffffffffu, rl, 0), rm = __shfl_sync(0xffffffffu, rl, 1);
    if (MODE == 0) {
        st4(p.x16 + ro, r16x4(mul4(mul4s(m, rh), Nw)));
        if (ra.flag != nullptr) {  // this token's router input is complete
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicAdd(ra.flag, 1);
        }
    } else {
        st4(p.gin + (size_t)u * 2 * FH + e, r16x4(mul4s(m, rh)));
        st4(p.gin + (size_t)u * 2 * FH + FH + e, r16x4(mul4s(Mv, rm)));
        st4(p.hbuf + ro, m);
    }
    ar_advance<NT1>(ll, s0, arr, nt);
    PRB(7);
}

// ------------------------------------------------------------------------------------------------ gates3
// gate1 -> gate2 -> norm in one launch (ng gates, nt tokens). Blocks [0, 8 ng): gate1 (8 of a gate's 64 rows each);
// blocks [8 ng, 17 ng): gate2 (256 channels of a gate each), which load their weights and inputs, wait for their gate's
// 8 gate1 blocks, then normalize their own channels after a counter barrier of the gate's 9 gate2 blocks (round 12:
// the gate's last block alone, element by element); every load of a phase is in flight at once (gate1's inputs, gate2's
// state). The same arithmetic as the round-12 kernel, so the same outputs. cnt: 9 ints, zero between
// launches: [g] gate1 blocks done, [3 + g] gate2 partial sums written, [6 + g] gate2 blocks past the barrier (the
// last of those resets the gate's three). With the router: its 16 blocks wait for the 9 gate2 blocks' signals.
// Progress: gate1 blocks wait for nothing; a gate's 9 gate2 blocks fit on the GPU at once (<= 2 blocks per SM).
template <int NTT>  // 1, or NTM (nt = 2 .. 4)
__global__ void __launch_bounds__(256, 2) gates3_kernel(const GatesArgs p, int ng, int nt, const RouterArgs ra,
                                                        int ts) {
    extern __shared__ __align__(16) unsigned char dsm[];
    __shared__ float red[8 * NTM];
    __shared__ float rr[NTM];
    __shared__ int s_flag;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
    if (b >= 17 * ng) {  // ---- router blocks (the mlp gate's output is the router's input)
        PRB_DECL(ts, tid == 0 && b == 17 * ng);
        PRB(8);
        router_rows3<8, 256>(ra, p.nm.out[0], nt, b - 17 * ng, 16, 9, reinterpret_cast<float4*>(dsm), &s_flag);
        PRB(9);
        return;
    }
    if (b < 8 * ng) {  // ---- gate1: gd[g][t] = fp16(down_g @ gin_g[t])
        PRB_DECL(ts, tid == 0 && b == 0);
        PRB(0);
        constexpr int K = 2 * FH, KC = K / 256;
        constexpr int NC = (NTT * (K / 4) + 255) / 256, NH = NC > 9 ? 2 : 1, NC2 = (NC + NH - 1) / NH;
        const int g = b >> 3, r = (b & 7) * 8 + warp;
        __half* xs = reinterpret_cast<__half*>(dsm);
        const uint4* Wr = reinterpret_cast<const uint4*>(p.g1.W[g] + (size_t)r * K);
        uint4 w[KC];
#pragma unroll
        for (int i = 0; i < KC; ++i) w[i] = __ldg(Wr + lane + 32 * i);
        const float4* gin4 = reinterpret_cast<const float4*>(p.g1.gin[g]);
        const int n4 = nt * (K / 4);
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float4 gv[NC2];
#pragma unroll
            for (int c = 0; c < NC2; ++c) {
                const int i = tid + (hh * NC2 + c) * 256;
                gv[c] = i < n4 ? gin4[i] : f4z();
            }
#pragma unroll
            for (int c = 0; c < NC2; ++c) {
                const int i = tid + (hh * NC2 + c) * 256;
                if (i < n4) {
                    const __half2 h0 = __floats2half2_rn(gv[c].x, gv[c].y), h1 = __floats2half2_rn(gv[c].z, gv[c].w);
                    uint2 hv;
                    hv.x = *reinterpret_cast<const unsigned*>(&h0);
                    hv.y = *reinterpret_cast<const unsigned*>(&h1);
                    *reinterpret_cast<uint2*>(xs + 4 * i) = hv;
                }
            }
        }
        __syncthreads();
        PRB(1);
        float acc[NTM];
#pragma unroll
        for (int u = 0; u < NTM; ++u) acc[u] = 0.f;
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w[i].w));
#pragma unroll
            for (int u = 0; u < NTT; ++u) {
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
        for (int u = 0; u < NTT; ++u) {
            if (u < nt) {
                const float v = warp_sum(acc[u]);
                if (lane == 0) p.g1.out[g][u * 64 + r] = r16(v);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(p.cnt + g, 1);
        PRB(2);
        return;
    }
    // ---- gate2 for channels cb * 256 + tid of gate g: out_g[t] = (1 - tanh(F gd)) h + tanh(G gd) m; then the norm
    const int b2 = b - 8 * ng, g = b2 / 9, cb = b2 - 9 * (b2 / 9), c = cb * 256 + tid;
    PRB_DECL(ts, tid == 0 && b2 == 0);
    PRB(3);
    const uint4* fr = reinterpret_cast<const uint4*>(p.g2.F[g] + (size_t)c * 64);
    const uint4* gr = reinterpret_cast<const uint4*>(p.g2.G[g] + (size_t)c * 64);
    uint4 wf[8], wg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wf[i] = __ldg(fr + i);
        wg[i] = __ldg(gr + i);
    }
    float hv[NTT], mv[NTT];
#pragma unroll
    for (int u = 0; u < NTT; ++u) {
        hv[u] = u < nt ? p.g2.h[g][(size_t)u * FH + c] : 0.f;
        mv[u] = u < nt ? p.g2.m[g][(size_t)u * FH + c] : 0.f;
    }
    const float nw = p.nm.w[g][c];
    if (tid == 0) {
        while (*reinterpret_cast<volatile int*>(p.cnt + g) < 8) __nanosleep(32);
    }
    __syncthreads();
    __threadfence();
    PRB(4);
    float* gd = reinterpret_cast<float*>(dsm);
    if (tid < nt * 64) gd[tid] = __ldcg(p.g2.gd[g] + tid);
    __syncthreads();
    float o[NTT], sq[NTT];
#pragma unroll
    for (int u = 0; u < NTT; ++u) {
        sq[u] = 0.f;
        o[u] = 0.f;
        if (u < nt) {
            float a = 0.f, bb = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a += dot8h(wf[i], gd + u * 64 + 8 * i);
                bb += dot8h(wg[i], gd + u * 64 + 8 * i);
            }
            o[u] = (1.f - tanhf(a)) * hv[u] + tanhf(bb) * mv[u];
            p.g2.out[g][(size_t)u * FH + c] = o[u];
            sq[u] = o[u] * o[u];
        }
    }
#pragma unroll
    for (int u = 0; u < NTT; ++u) sq[u] = warp_sum(sq[u]);
    if (lane == 0) {
#pragma unroll
        for (int u = 0; u < NTT; ++u) red[warp * NTM + u] = sq[u];
    }
    __syncthreads();
    if (tid < nt) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w * NTM + tid];
        p.part[(g * NTM + tid) * 9 + cb] = s;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {  // barrier of the gate's 9 gate2 blocks: every partial sum written
        atomicAdd(p.cnt + 3 + g, 1);
        while (*reinterpret_cast<volatile int*>(p.cnt + 3 + g) < 9) __nanosleep(32);
    }
    __syncthreads();
    __threadfence();
    PRB(5);
    // ---- xn = fp16(out * rsqrt(mean(out^2) + eps) * w) for this block's channels (partials in a fixed order)
    if (tid < nt) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 9; ++k) s += __ldcg(p.part + (g * NTM + tid) * 9 + k);
        rr[tid] = rsqrtf(s / FH + p.nm.eps);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NTT; ++u)
        if (u < nt) p.nm.out[g][(size_t)u * FH + c] = r16(o[u] * rr[u] * nw);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (ra.flag != nullptr) atomicAdd(ra.flag, 1);  // (the router waits for all 9)
        if (atomicAdd(p.cnt + 6 + g, 1) == 8) {
            p.cnt[g] = 0;
            p.cnt[3 + g] = 0;
            p.cnt[6 + g] = 0;
        }
    }
    PRB(6);
}

// ================================================================================================ host wrappers
static void parse_pre(PreNArgs& a, const std::vector<int64_t>& P, const std::vector<int64_t>& I,
                      const std::vector<double>& D) {
    a.fin_part = PT<const float*>(P[0]); a.fin_conv_w = PT<const float*>(P[1]); a.fin_ring = PT<float*>(P[2]);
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
    a.pos = PT<const int64_t*>(P[32]);
    a.ar = make_ar(P[33], P[34], P[35], I[7], I[8]);
    a.ng = (int)I[0]; a.first = (int)I[1]; a.fin_only = (int)I[2]; a.nq = (int)I[3]; a.mode = (int)I[4];
    a.ngate = (int)I[5]; a.nt = (int)I[6]; a.eps = (float)D[0];
    TORCH_CHECK(a.ng <= 5 && a.nq <= 3 && a.ngate <= 3 && a.nt >= 1 && a.nt <= NTM, "v_pre3: bad sizes");
}

static void parse_post(PostNArgs& a, const std::vector<int64_t>& P, const std::vector<int64_t>& I,
                       const std::vector<double>& D) {
    a.part = PT<const float*>(P[0]); a.conv_w = PT<const float*>(P[1]); a.ring = PT<float*>(P[2]);
    a.x = PT<const float*>(P[3]); a.resid = PT<float*>(P[4]);
    for (int i = 0; i < 5; ++i) a.vecs[i] = PT<const float*>(P[5 + i]);
    a.Q = PT<const float*>(P[10]); a.norm = PT<const float*>(P[11]); a.x16 = PT<float*>(P[12]);
    a.mvec = PT<const float*>(P[13]); a.gin = PT<float*>(P[14]); a.hbuf = PT<float*>(P[15]);
    a.pos = PT<const int64_t*>(P[16]);
    a.ar = make_ar(P[17], P[18], P[19], I[4], I[5]);
    a.boundary = (int)I[0]; a.ng = (int)I[1]; a.mode = (int)I[2]; a.nt = (int)I[3]; a.eps = (float)D[0];
    TORCH_CHECK(a.ng <= 5 && a.nt >= 1 && a.nt <= NTM, "v_post3: bad sizes");
}

// P2P inbox (CUDA IPC): this GPU's zeroed buffer of nbytes; returns its IPC handle (64 bytes) + its address (8 bytes)
torch::Tensor p2p_alloc(int64_t nbytes) {
    void* p = nullptr;
    TORCH_CHECK(cudaMalloc(&p, (size_t)nbytes) == cudaSuccess, "p2p_alloc: cudaMalloc");
    TORCH_CHECK(cudaMemset(p, 0, (size_t)nbytes) == cudaSuccess, "p2p_alloc: cudaMemset");
    // LL4: no word may match a tag before it is written: buffer 0 (even tags) starts with odd words, buffer 1 even
    TORCH_CHECK((size_t)nbytes >= 2 * LLN * sizeof(unsigned), "p2p_alloc: inbox too small");
    TORCH_CHECK(cudaMemset(p, 0x01, LLN * sizeof(unsigned)) == cudaSuccess, "p2p_alloc: cudaMemset");
    TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess, "p2p_alloc: cudaDeviceSynchronize");
    cudaIpcMemHandle_t h;
    const cudaError_t e = cudaIpcGetMemHandle(&h, p);
    TORCH_CHECK(e == cudaSuccess, "p2p_alloc: cudaIpcGetMemHandle: ", cudaGetErrorString(e));
    auto out = torch::empty({72}, torch::TensorOptions().dtype(torch::kUInt8));
    std::memcpy(out.data_ptr<uint8_t>(), &h, 64);
    const int64_t pv = reinterpret_cast<int64_t>(p);
    std::memcpy(out.data_ptr<uint8_t>() + 64, &pv, 8);
    return out;
}

// the other GPU's inbox, opened from its IPC handle (peer access enabled on the way)
int64_t p2p_open(torch::Tensor handle) {
    TORCH_CHECK(handle.numel() == 64 && handle.scalar_type() == torch::kUInt8, "p2p_open: bad handle");
    cudaIpcMemHandle_t h;
    std::memcpy(&h, handle.data_ptr<uint8_t>(), 64);
    void* p = nullptr;
    const cudaError_t e = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(e == cudaSuccess, "p2p_open: cudaIpcOpenMemHandle: ", cudaGetErrorString(e));
    return reinterpret_cast<int64_t>(p);
}

static GatesArgs parse_gates(const std::vector<int64_t>& P) {
    GatesArgs a;
    for (int i = 0; i < 3; ++i) {
        a.g1.gin[i] = PT<const float*>(P[i]);
        a.g1.W[i] = PT<const __half*>(P[3 + i]);
        a.g1.out[i] = PT<float*>(P[6 + i]);
        a.g2.gd[i] = PT<const float*>(P[6 + i]);
        a.g2.F[i] = PT<const __half*>(P[9 + i]);
        a.g2.G[i] = PT<const __half*>(P[12 + i]);
        a.g2.h[i] = PT<const float*>(P[15 + i]);
        a.g2.m[i] = PT<const float*>(P[18 + i]);
        a.g2.out[i] = PT<float*>(P[21 + i]);
        a.nm.in[i] = PT<const float*>(P[21 + i]);
        a.nm.w[i] = PT<const float*>(P[24 + i]);
        a.nm.out[i] = PT<float*>(P[27 + i]);
    }
    a.part = PT<float*>(P[30]);
    a.cnt = PT<int*>(P[31]);
    return a;
}

// P: W[3] x[3] y[3] bias ids wts counter [SC[3]] [llo llseq] (13, 16 with int8 weights; + 2 when segment 0's outputs
// also go to the other GPU's inbox)   I: nseg rows[3] K round_out topk ystr[3] nt [tiled [out16]]   D: softcap route_scale
void v_gemv(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 13 || P.size() == 16 || P.size() == 15 || P.size() == 18) &&
                (I.size() >= 11 && I.size() <= 13) && D.size() == 2, "v_gemv: bad arguments");
    const bool tiled = I.size() >= 12 && I[11] != 0;  // int8 weights in engine.tile8's layout
    const bool out16 = I.size() == 13 && I[12] != 0;  // fp16 outputs before the softcap (tiled, one segment)
    TORCH_CHECK(!out16 || (tiled && I[0] == 1 && P.size() == 16), "v_gemv: fp16 outputs need one tiled segment");
    GemvNArgs a;
    const bool w8 = P.size() == 16 || P.size() == 18, ll = P.size() == 15 || P.size() == 18;
    a.llo = ll ? PT<unsigned*>(P[P.size() - 2]) : nullptr;
    a.llseq = ll ? PT<const int64_t*>(P[P.size() - 1]) : nullptr;
    for (int i = 0; i < 3; ++i) a.SC[i] = w8 ? PT<const __half*>(P[13 + i]) : nullptr;
    const int nseg = (int)I[0], K = (int)I[4];
    int maxrows = 0;
    for (int i = 0; i < nseg; ++i) maxrows = std::max(maxrows, (int)I[1 + i]);
    const int RB = maxrows >= 2048 ? 64 : 16;  // small matrices (router): more blocks, shorter chains
    int nblk = 0;
    for (int i = 0; i < 3; ++i) {
        a.W[i] = PT<const __half*>(P[i]);
        a.x[i] = PT<const float*>(P[3 + i]);
        a.y[i] = PT<float*>(P[6 + i]);
        a.rows[i] = i < nseg ? (int)I[1 + i] : 0;
        a.blk0[i] = i < nseg ? nblk : 1 << 30;
        a.ystr[i] = (int)I[7 + i];
        nblk += (a.rows[i] + RB - 1) / RB;
    }
    a.round_out = (int)I[5];
    a.topk = (int)I[6];
    a.nt = (int)I[10];
    a.softcap = (float)D[0];
    a.route_scale = (float)D[1];
    a.bias = PT<const float*>(P[9]);
    a.ids = PT<int64_t*>(P[10]);
    a.wts = PT<float*>(P[11]);
    a.counter = PT<int*>(P[12]);
    TORCH_CHECK(a.nt >= 1 && a.nt <= NTM, "v_gemv: bad token count");
    TORCH_CHECK(a.counter == nullptr || (nseg == 1 && a.rows[0] == 128), "v_gemv: top-k needs the 128-row router");
    const size_t smem = (size_t)a.nt * K * sizeof(float);
    TORCH_CHECK(!ll || (nseg == 1 && a.rows[0] == FH && a.counter == nullptr && !(w8 && K == 2304)),
                "v_gemv: inbox outputs only for the out-projection");
    if (tiled) {  // int8 weights in the tiled layout (engine.tile8): tensor cores
        TORCH_CHECK(w8 && a.counter == nullptr && K % 64 == 0 && K <= 2304 && (K == 2304 || nseg == 1),
                    "v_gemv: tiled weights need int8, no router, K <= 2304 (one segment unless K = 2304)");
        TcArgs t;
        for (int i = 0; i < 3; ++i) {
            t.W[i] = reinterpret_cast<const uint8_t*>(a.W[i]);
            t.SC[i] = a.SC[i];
            t.x[i] = a.x[i];
            t.y[i] = a.y[i];
            t.rows[i] = a.rows[i];
            t.ystr[i] = a.ystr[i];
            t.xstr[i] = K;
        }
        t.K = K; t.nt = a.nt; t.round_out = a.round_out; t.accumulate = 0; t.softcap = a.softcap;
        t.llo = a.llo; t.llseq = a.llseq; t.out16 = out16 ? 1 : 0;
        tc_run(t, nseg, K != 2304 && !out16);
        return;
    }
    if (w8 && K == 2304) {  // persistent: one block per SM, split among the segments by rows (largest remainder)
        TORCH_CHECK(a.counter == nullptr, "v_gemv: the router stays fp16");
        static int nsm = 0;
        if (nsm == 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        }
        int nb[3] = {0, 0, 0}, used = 0, total = 0;
        for (int i = 0; i < nseg; ++i) total += a.rows[i];
        for (int i = 0; i < nseg; ++i) {
            nb[i] = std::max(1, (int)((long long)nsm * a.rows[i] / std::max(total, 1)));
            used += nb[i];
        }
        while (used < nsm) {  // the next block to the segment with the most rows per block
            int best = 0;
            for (int i = 1; i < nseg; ++i)
                if ((long long)a.rows[i] * nb[best] > (long long)a.rows[best] * nb[i]) best = i;
            ++nb[best];
            ++used;
        }
        int off = 0;
        for (int i = 0; i < 3; ++i) {
            a.blk0[i] = i < nseg ? off : 1 << 30;
            off += i < nseg ? nb[i] : 0;
        }
        gemv_n_w8p_kernel<9><<<off, 256, smem, cur()>>>(a, nseg);
        return;
    }
    if (w8) {
        TORCH_CHECK(a.counter == nullptr, "v_gemv: the router stays fp16");
        if (K == 1536 && RB == 64) gemv_n_w8_kernel<6, 64><<<nblk, 256, smem, cur()>>>(a);
        else if (K == 1536) gemv_n_w8_kernel<6, 16><<<nblk, 256, smem, cur()>>>(a);
        else TORCH_CHECK(false, "v_gemv: unsupported K ", K);
        return;
    }
    if (K == 2304 && RB == 64) gemv_n_kernel<9, 64><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 2304) gemv_n_kernel<9, 16><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 1536 && RB == 64) gemv_n_kernel<6, 64><<<nblk, 256, smem, cur()>>>(a);
    else if (K == 1536) gemv_n_kernel<6, 16><<<nblk, 256, smem, cur()>>>(a);
    else TORCH_CHECK(false, "v_gemv: unsupported K ", K);
}

// P: qkv q_scale rel_scale rel_proj kconv vconv kstatic vstatic kring vring kc vc pos q_out rel_out [ksc vsc] (15/17)
// I: off_r off_k off_v full ring nh nkv E qstr nt [kv8]   D: qk_clip rel_clip eps log_alpha log_floor
void v_qkv_post(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 15 || P.size() == 17) && (I.size() == 10 || I.size() == 11) && D.size() == 5,
                "v_qkv_post: bad arguments");
    QkvNArgs a;
    a.qkv = PT<const float*>(P[0]); a.q_scale = PT<const float*>(P[1]); a.rel_scale = PT<const float*>(P[2]);
    a.rel_proj = PT<const float*>(P[3]); a.kconv = PT<const float*>(P[4]); a.vconv = PT<const float*>(P[5]);
    a.kstatic = PT<const float*>(P[6]); a.vstatic = PT<const float*>(P[7]); a.kring = PT<float*>(P[8]);
    a.vring = PT<float*>(P[9]); a.kc = PT<__half*>(P[10]); a.vc = PT<__half*>(P[11]);
    a.pos = PT<const int64_t*>(P[12]); a.q_out = PT<float*>(P[13]); a.rel_out = PT<float*>(P[14]);
    a.off_r = (int)I[0]; a.off_k = (int)I[1]; a.off_v = (int)I[2]; a.full = (int)I[3]; a.ring = (int)I[4];
    a.nh = (int)I[5]; a.nkv = (int)I[6]; a.E = (int)I[7]; a.qstr = (int)I[8]; a.nt = (int)I[9];
    a.kv8 = I.size() > 10 ? (int)I[10] : 0;
    a.ksc = P.size() > 15 ? PT<__half*>(P[15]) : nullptr; a.vsc = P.size() > 16 ? PT<__half*>(P[16]) : nullptr;
    TORCH_CHECK(!a.kv8 || (a.ksc && a.vsc), "v_qkv_post: int8 caches need the scales");
    a.qk_clip = (float)D[0]; a.rel_clip = (float)D[1]; a.eps = (float)D[2]; a.log_alpha = (float)D[3];
    a.log_floor = (float)D[4];
    TORCH_CHECK(a.nt >= 1 && a.nt <= NTM, "v_qkv_post: bad token count");
    qkv_post_n_kernel<<<2 * a.nh + 2 * a.nkv, 128, 0, cur()>>>(a);
}

// P: q kc vc rel pos pm pl pacc qkv og [ksc vsc] (10 or 12)
// I: full window n nkv G E S NS nt qstr off_s off_g [kv8]
void v_attn(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK((P.size() == 10 || P.size() == 12) && (I.size() == 12 || I.size() == 13), "v_attn: bad arguments");
    const int full = (int)I[0], window = (int)I[1], n = (int)I[2], nkv = (int)I[3], G = (int)I[4], E = (int)I[5];
    const int S = (int)I[6], NS = (int)I[7], nt = (int)I[8], qstr = (int)I[9], off_s = (int)I[10], off_g = (int)I[11];
    const int kv8 = I.size() > 12 ? (int)I[12] : 0;
    TORCH_CHECK(G <= GMAX && nt >= 1 && nt <= NTM && nt * G <= 16, "v_attn: unsupported shape");
    TORCH_CHECK(!kv8 || P.size() == 12, "v_attn: int8 caches need the scales");
    attn_launch(cur(), kv8, PT<const float*>(P[0]), PT<const void*>(P[1]), PT<const void*>(P[2]),
                kv8 ? PT<const __half*>(P[10]) : nullptr, kv8 ? PT<const __half*>(P[11]) : nullptr,
                PT<const float*>(P[3]), PT<const int64_t*>(P[4]), full, window, n, nkv, G, E, S, NS, nt,
                PT<float*>(P[5]), PT<float*>(P[6]), PT<float*>(P[7]));
    attn_n_combine_kernel<<<nt * nkv * G, HD, 0, cur()>>>(PT<const float*>(P[5]), PT<const float*>(P[6]),
        PT<const float*>(P[7]), PT<const float*>(P[8]), qstr, off_s, off_g, NS, nkv * G, PT<float*>(P[9]));
}

// P: x16 W13 S13 f13 W2 S2 f2 act ids wts out [llo llseq] (11, or 13: the down sums also go to the other GPU's inbox)
// I: fmt R H k nt [down_blocks [which [dd]]] (5 .. 8): down_blocks > 0 runs the down projection on that many
// persistent blocks (moe_down_p_kernel); which (tools): 1 gate/up only, 2 down only; dd bit 3: gate/up on tensor
// cores over the distinct experts (moe_gu_t_kernel, NVFP4 layers), bit 4 with it: the down projection too
// (moe_down_t_kernel; P then ends with ahl, [nt * k][576] words)   D: gcap ucap
void v_moe(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() >= 11 && P.size() <= 14 && I.size() >= 5 && I.size() <= 8 && D.size() == 2,
                "v_moe: bad arguments");
    const bool inbox = P.size() >= 13;
    unsigned* llo = inbox ? PT<unsigned*>(P[11]) : nullptr;
    const int64_t* llseq = inbox ? PT<const int64_t*>(P[12]) : nullptr;
    unsigned* ahl = P.size() == 12 || P.size() == 14 ? PT<unsigned*>(P[P.size() - 1]) : nullptr;
    const int fmt = (int)I[0], R = (int)I[1], H = (int)I[2], k = (int)I[3], nt = (int)I[4];
    const int dp = I.size() >= 6 ? (int)I[5] : 0, which = I.size() >= 7 ? (int)I[6] : 3;
    const int dd = I.size() == 8 ? (int)I[7] : 0;
    TORCH_CHECK(H == FH && R == 1152 && k <= 8 && nt >= 1 && nt <= NTM && nt * k <= 32 && dp >= 0,
                "v_moe: unsupported shape");
    const float gcap = (float)D[0], ucap = (float)D[1];
    const dim3 g1(nt * k, R / 32), g2(nt, H / 16);
    const bool tcd = (dd & 16) && (dd & 8) && fmt == 0 && ahl != nullptr;  // the TC down reads the TC gate/up's ahl
    if ((which & 1) && (dd & 8) && fmt == 0) {
        moe_gu_t_kernel<NTM><<<g1, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[8]),
            PT<const uint8_t*>(P[1]), PT<const uint8_t*>(P[2]), PT<const float*>(P[3]), PT<float*>(P[7]), R, k, nt * k,
            gcap, ucap, tcd ? ahl : nullptr);
    } else if (which & 1) {
        if (fmt == 0)
            moe_gu_n_kernel<0, 9><<<g1, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[8]),
                PT<const uint8_t*>(P[1]), PT<const uint8_t*>(P[2]), PT<const float*>(P[3]), PT<float*>(P[7]), R, k,
                gcap, ucap);
        else
            moe_gu_n_kernel<1, 9><<<g1, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[0]), PT<const int64_t*>(P[8]),
                PT<const uint8_t*>(P[1]), PT<const uint8_t*>(P[2]), nullptr, PT<float*>(P[7]), R, k, gcap, ucap);
    }
    if ((which & 2) && tcd) {
        moe_down_t_kernel<NTM><<<H / 16, MOE_THREADS, 0, cur()>>>(ahl, PT<const int64_t*>(P[8]),
            PT<const float*>(P[9]), PT<const uint8_t*>(P[4]), PT<const uint8_t*>(P[5]), PT<const float*>(P[6]),
            PT<float*>(P[10]), H, k, nt, llo, llseq);
    } else if (which & 2) {
        if (dp > 0) {
            if (fmt == 0)
                moe_down_p_kernel<0, 9><<<dp, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]),
                    PT<const int64_t*>(P[8]), PT<const float*>(P[9]), PT<const uint8_t*>(P[4]),
                    PT<const uint8_t*>(P[5]), PT<const float*>(P[6]), PT<float*>(P[10]), H, k, nt, llo, llseq);
            else
                moe_down_p_kernel<1, 9><<<dp, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]),
                    PT<const int64_t*>(P[8]), PT<const float*>(P[9]), PT<const uint8_t*>(P[4]),
                    PT<const uint8_t*>(P[5]), nullptr, PT<float*>(P[10]), H, k, nt, llo, llseq);
        } else if (fmt == 0) {
            moe_down_n_kernel<0, 9><<<g2, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]), PT<const int64_t*>(P[8]),
                PT<const float*>(P[9]), PT<const uint8_t*>(P[4]), PT<const uint8_t*>(P[5]), PT<const float*>(P[6]),
                PT<float*>(P[10]), H, k, llo, llseq);
        } else {
            moe_down_n_kernel<1, 9><<<g2, MOE_THREADS, 0, cur()>>>(PT<const float*>(P[7]), PT<const int64_t*>(P[8]),
                PT<const float*>(P[9]), PT<const uint8_t*>(P[4]), PT<const uint8_t*>(P[5]), nullptr,
                PT<float*>(P[10]), H, k, llo, llseq);
        }
    }
}


// (tools) registers per thread and resident blocks per SM of the NVFP4 expert kernels: per-item gate/up, down;
// persistent down
std::vector<int64_t> moe_info() {
    std::vector<int64_t> r;
    auto add = [&](const void* fn) {
        cudaFuncAttributes at;
        int occ = 0;
        cudaFuncGetAttributes(&at, fn);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, MOE_THREADS, 0);
        r.push_back(at.numRegs);
        r.push_back(occ);
    };
    add((const void*)moe_gu_n_kernel<0, 9>);
    add((const void*)moe_down_n_kernel<0, 9>);
    add((const void*)moe_down_p_kernel<0, 9>);
    return r;
}

// P: v0 v1 Q out   I: nq nt
void v_msgs(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 4 && I.size() == 2, "v_msgs: bad arguments");
    msgs_n_kernel<<<dim3((unsigned)I[0], (unsigned)I[1]), 256, 0, cur()>>>(PT<const float*>(P[0]),
        PT<const float*>(P[1]), PT<const float*>(P[2]), PT<float*>(P[3]));
}

// ---------------------------------------------------------------------------------------------------- Round 15
// the timing probe's buffer (0: off); see PRB
void tprobe_set(int64_t ptr) {
    long long* p = reinterpret_cast<long long*>(ptr);
    TORCH_CHECK(cudaMemcpyToSymbol(c_probe, &p, sizeof(p)) == cudaSuccess, "tprobe_set: cudaMemcpyToSymbol");
}

// the prefetch list: P[o .. o + 11] pointers, I[oi .. oi + 11] byte counts (0: unused)
static PFList parse_pf(const std::vector<int64_t>& P, size_t o, const std::vector<int64_t>& I, size_t oi) {
    PFList pf{};
    pf.cnt = 0;
    for (int i = 0; i < 12; ++i) {
        if (P[o + i] != 0 && I[oi + i] > 0) {
            pf.p[pf.cnt] = PT<const char*>(P[o + i]);
            pf.n[pf.cnt] = (unsigned)I[oi + i];
            ++pf.cnt;
        }
    }
    return pf;
}

// P: fin_part fin_conv_w fin_ring fin_resid src_x embed tok embed_norm x save0 save1 vecs[5] Q norm[3] xn[3] mvec[3]
//    gin[3] hbuf[3] pos ar_flags ar_data ar_counter (36; the host all-reduce's fields are not used) inbox counter (38)
//    arr (39: 8 ints, zero between launches: arrival count, prefetch gate and count, ready tags at 4) + prefetch
//    pointers x 12 (51)
// I: ng first fin_only nq mode ngate nt ar_cap ar_rank (9) probe-slot prefetch-blocks (11) + prefetch bytes x 12 (23)
// D: eps
void v_pre3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 51 && I.size() == 23 && D.size() == 1, "v_pre3: bad arguments");
    PreNArgs a;
    parse_pre(a, P, I, D);
    LLIn ll;
    ll.in = PT<unsigned*>(P[36]);
    ll.seq = PT<int64_t*>(P[37]);
    int* arr = PT<int*>(P[38]);
    const int ts = (int)I[9], npf = (int)I[10];
    const PFList pf = parse_pf(P, 39, I, 11);
    TORCH_CHECK(a.fin_part == nullptr || (ll.in != nullptr && ll.seq != nullptr),
                "v_pre3: the all-reduce needs an inbox (cuda_ops.P2PInbox or HostInbox)");
    TORCH_CHECK(arr != nullptr, "v_pre3: the arrival counters are needed");
    TORCH_CHECK(a.mode == 0 || (a.ngate >= 1 && a.ngate <= 3), "v_pre3: bad gate count");
    TORCH_CHECK(!a.first || (a.embed != nullptr && a.mode == 0 && a.nq == 1), "v_pre3: layer 0 needs the embedding");
    TORCH_CHECK(npf == 0 || (a.mode == 1 && pf.cnt > 0), "v_pre3: prefetch blocks only before the message gates");
    const bool q3 = a.nq > 1, gt = a.mode == 1;
    const dim3 grid((unsigned)(a.nt + npf));
#define PRE3_LAUNCH(NT1)                                                                       \
    if (q3) {                                                                                  \
        if (gt) pre3_kernel<NT1, 3, 1><<<grid, PT3, 0, cur()>>>(a, ll, arr, ts, pf);           \
        else pre3_kernel<NT1, 3, 0><<<grid, PT3, 0, cur()>>>(a, ll, arr, ts, pf);              \
    } else {                                                                                   \
        if (gt) pre3_kernel<NT1, 1, 1><<<grid, PT3, 0, cur()>>>(a, ll, arr, ts, pf);           \
        else pre3_kernel<NT1, 1, 0><<<grid, PT3, 0, cur()>>>(a, ll, arr, ts, pf);              \
    }
    if (a.nt == 1) {
        PRE3_LAUNCH(true)
    } else {
        PRE3_LAUNCH(false)
    }
#undef PRE3_LAUNCH
}

// P: part conv_w ring x resid vecs[5] Q norm x16 mvec gin hbuf pos ar_flags ar_data ar_counter (20) inbox counter (22)
//    [router W bias logits ids wts cnt flag (29)] arr (8 ints) + prefetch pointers x 12 (35 / 42)
// I: boundary ng mode nt ar_cap ar_rank (6) [topk lstr (8)] probe-slot prefetch-blocks + prefetch bytes x 12 (20 / 22)
// D: eps [route_scale]
void v_post3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    const bool rt = P.size() == 42;
    TORCH_CHECK((P.size() == 35 && I.size() == 20 && D.size() == 1) || (rt && I.size() == 22 && D.size() == 2),
                "v_post3: bad arguments");
    PostNArgs a;
    parse_post(a, P, I, D);
    LLIn ll;
    ll.in = PT<unsigned*>(P[20]);
    ll.seq = PT<int64_t*>(P[21]);
    TORCH_CHECK(ll.in != nullptr && ll.seq != nullptr, "v_post3: the all-reduce needs an inbox (P2PInbox or HostInbox)");
    RouterArgs ra{};
    const size_t po = rt ? 29 : 22, io = rt ? 8 : 6;
    if (rt) {
        TORCH_CHECK(a.mode == 0, "v_post3: the router follows the mlp input only in mode 0");
        ra = parse_router(P, 22, I[6], I[7], D[1]);
    }
    int* arr = PT<int*>(P[po]);
    const int ts = (int)I[io], npf = (int)I[io + 1];
    const PFList pf = parse_pf(P, po + 1, I, io + 2);
    TORCH_CHECK(arr != nullptr, "v_post3: the arrival counters are needed");
    TORCH_CHECK(npf == 0 || (!rt && a.mode == 1 && pf.cnt > 0), "v_post3: prefetch blocks only before the mlp gate");
    const dim3 grid((unsigned)(a.nt + (rt ? 8 : npf)));
    if (a.nt == 1) {
        if (a.mode) post3_kernel<true, 1><<<grid, PT3, 0, cur()>>>(a, ll, ra, arr, ts, pf);
        else post3_kernel<true, 0><<<grid, PT3, 0, cur()>>>(a, ll, ra, arr, ts, pf);
    } else {
        if (a.mode) post3_kernel<false, 1><<<grid, PT3, 0, cur()>>>(a, ll, ra, arr, ts, pf);
        else post3_kernel<false, 0><<<grid, PT3, 0, cur()>>>(a, ll, ra, arr, ts, pf);
    }
}

// P: gin[3] W1[3] gd[3] F[3] G[3] h[3] m[3] out[3] w[3] xn[3] part cnt (32; cnt: 9 ints)
//    [router W bias logits ids wts cnt flag (39): the mlp gate's output is the router's input]
// I: ng nt [topk lstr] probe-slot (3 / 5)   D: eps [route_scale]
void v_gates3(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    const bool rt = P.size() == 39;
    TORCH_CHECK((P.size() == 32 && I.size() == 3 && D.size() == 1) || (rt && I.size() == 5 && D.size() == 2),
                "v_gates3: bad arguments");
    GatesArgs a = parse_gates(P);
    const int ng = (int)I[0], nt = (int)I[1], ts = (int)I.back();
    a.nm.n = ng;
    a.nm.eps = (float)D[0];
    TORCH_CHECK(ng >= 1 && ng <= 3 && nt >= 1 && nt <= NTM && FH / 256 == 9, "v_gates3: bad sizes");
    RouterArgs ra{};
    if (rt) {
        TORCH_CHECK(ng == 1, "v_gates3: the router follows the mlp gate only");
        ra = parse_router(P, 32, I[2], I[3], D[1]);
    }
    const size_t smem = (size_t)nt * 2 * FH * sizeof(__half);  // gate1's inputs; the router's (as floats) fit too
    const dim3 grid((unsigned)(17 * ng + (rt ? 16 : 0)));
    if (nt == 1) gates3_kernel<1><<<grid, 256, smem, cur()>>>(a, ng, nt, ra, ts);
    else gates3_kernel<NTM><<<grid, 256, smem, cur()>>>(a, ng, nt, ra, ts);
}

// ---------------------------------------------------------------------------------------------------- Round 17
// The cycle's decision on the GPU, alike on both ranks (integer arithmetic on the gathered logits and a counter-based
// random stream: no exchange): the accepted drafts and the next anchor go to tok[0] / pos, where the next cycle starts
// from, and to a record in pinned host memory. The host only reads outcomes; it never feeds a cycle.
//
// * greedy (prm[0] = 0): argmax per row (ties: the lowest index, as torch.argmax); keep the drafts equal to it.
// * sampling (prm[0] = 1): p = softmax(x / T) after top-k, then top-p (serve.sample's order); speculative sampling:
//   keep draft d_i with probability min(1, p_i(d_i) / q_i(d_i)), at the first rejection sample the residual
//   max(0, p_i - q_i) (renormalised), else sample the last row. q_i: the draft's own distribution over its DEC_NC
//   candidates when it sampled d_i (Round 22: cn[i] > 0, draft_cuda dhead_c), else the point mass on its argmax
//   (then: keep d_i with probability p_i(d_i), resample p_i without d_i, exactly as before). Masses are fixed point (the row maximum is 2^44), so every sum is exact
//   whatever the order; top-k / top-p cut on a 22-bit key of (max - x) / T found with two 11-bit histogram levels
//   (tokens closer than 2^-17 in x / T count as tied). Top-k keeps every tie at the k-th value, as torch; when the
//   top-p cut falls inside a group of tied tokens (common: the logits are fp16 values), the group keeps exactly the
//   share top-p allows, spread evenly over its tokens (top-p under a random order of ties).
//
// One launch per phase; phases that have nothing to do return at once: 0 argmax (and clears the histograms),
// 1 masses, chunk sums, level-1 histogram, 2 and 3 level-2 histograms, 4 chunk sums of the kept tokens, 5 the decision
// (one block). The last block of a row in phases 1-3 (arrival count) makes the selection the next phase reads.
#define DEC_CH 8          // chunks per vocabulary half (2 * DEC_CH per row)
#define DEC_TH 512        // threads per chunk block
#define DEC_NB 2048       // histogram bins per level
#define DEC_REC 16        // int64 words per outcome record
#define DEC_RING 8        // outcome records in the ring
#define DEC_NC 32         // candidates of a sampled draft (draft_cuda HC_C per rank)

struct DecArgs {
    const __half* G;                        // gathered logits [2][nt][Vq] before the softcap: rank 0's half, rank 1's
    int64_t* tok; int64_t* pos;             // VerifyDecoder.tok (anchor, drafts) and .pos
    const int64_t* prm;                     // mode, top_k, seed, temperature, top_p (the last two as double bits)
    int64_t* gidx; int64_t* rec;            // cycle counter (record stamp); records [DEC_RING][DEC_REC], host memory
    unsigned long long* maxk;               // [NTM] argmax keys (zero between cycles)
    unsigned* h1c; unsigned long long* h1m; // level-1 histograms [NTM][DEC_NB]: counts, masses
    unsigned* h2c; unsigned long long* h2m; // level-2 histograms [2][NTM][DEC_NB]
    unsigned long long* c1;                 // chunk sums of all masses [NTM][2 * DEC_CH]
    unsigned long long* c4;                 // chunk sums of the kept masses [NTM][2 * DEC_CH]
    unsigned* sel; unsigned long long* zz;  // per row [NTM][8]: selections (bins, cut key, flag, the cut group's
                                            // kept share num / den); masses and counts
    unsigned* cnt;                          // arrival counts [4][NTM] (zero between launches)
    const int* cn; const long long* ctok;   // the drafts' candidates (draft_cuda dhead_c, Round 22): per draft row the
    const double* cq;                       // count (0: an argmax draft), tokens and q [NTM - 1][DEC_NC]; or null
    int nt, Vl, Vq;
    float cap;                              // the logits' softcap (dec_cap: as the unembedding's epilogue, tc_out)
};

struct DecMode { int mode; unsigned topk; unsigned long long seed; float invT; double top_p; bool fk, fp, filt; };

__device__ __forceinline__ DecMode dec_mode(const int64_t* prm) {
    DecMode d;
    d.mode = (int)prm[0];
    d.topk = (unsigned)prm[1];
    d.seed = (unsigned long long)prm[2];
    d.invT = (float)(1.0 / __longlong_as_double((long long)prm[3]));
    d.top_p = __longlong_as_double((long long)prm[4]);
    d.fk = d.mode == 1 && d.topk > 0u;
    d.fp = d.mode == 1 && d.top_p < 1.0;
    d.filt = d.fk || d.fp;
    return d;
}

// order-preserving 32-bit key of a float, and back
__device__ __forceinline__ unsigned f2key(float x) {
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key2f(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}
// s = (max - x) / T >= 0: the 22-bit key (units of 2^-17, clamped) and the fixed-point mass exp(-s) * 2^44
__device__ __forceinline__ unsigned dec_key(float s) { return (unsigned)fminf(s * 131072.f, 4194303.f); }
__device__ __forceinline__ unsigned long long dec_E(float s) {
    return (unsigned long long)(expf(-s) * 17592186044416.f);
}
__device__ __forceinline__ float dec_max(const DecArgs& a, int r) {
    return key2f((unsigned)(__ldcg(a.maxk + r) >> 32));
}
// a token's mass under the cut: below the cut key all of it, at the cut key num / den of it, above none
__device__ __forceinline__ unsigned long long dec_kept(unsigned key, unsigned long long E, unsigned kappa,
                                                       unsigned num, unsigned den) {
    return key < kappa ? E : (key == kappa ? E * num / den : 0ull);
}
// how many of a cut group's cnt tied tokens (total mass M, the mass before them `before`) top-p keeps: the first n
// with before + (n - 1) * M / cnt < Tp
__device__ __forceinline__ unsigned dec_share(unsigned long long Tp, unsigned long long before, unsigned long long M,
                                              unsigned cnt) {
    if (cnt <= 1u || M == 0ull) return cnt;
    const double n = ceil((double)(Tp - before) * (double)cnt / (double)M);
    return n < 1.0 ? 1u : (n > (double)cnt ? cnt : (unsigned)n);
}
// the target mass of top-p: ceil(top_p * Z) in [1, Z]
__device__ __forceinline__ unsigned long long dec_target(unsigned long long Z, double top_p) {
    const unsigned long long t = (unsigned long long)ceil((double)Z * (top_p > 0.0 ? top_p : 0.0));
    return t < 1ull ? 1ull : (t > Z ? Z : t);
}
// counter-based random 64-bit words (splitmix64): one per (cycle position, row, use)
__device__ __forceinline__ unsigned long long smix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ unsigned long long dec_rand(unsigned long long seed, long long P, int row, int use) {
    return smix64(smix64(seed) ^ smix64((unsigned long long)P * 8ull + (unsigned long long)(row * 2 + use)));
}

// a logit from its fp16 value before the softcap: the same float operations as tc_out (bit-identical)
__device__ __forceinline__ float dec_cap(float v, float cap) { return cap > 0.f ? tanhf(v / cap) * cap : v; }

// chunk c of a row: vocabulary half h, columns [j0, j1) of that half (tokens h * Vl + j); j0 a multiple of 8
__device__ __forceinline__ int dec_cs(int Vl) { return ((Vl + DEC_CH - 1) / DEC_CH + 7) & ~7; }
__device__ __forceinline__ void dec_chunk(int c, int Vl, int& h, int& j0, int& j1) {
    h = c / DEC_CH;
    j0 = (c - h * DEC_CH) * dec_cs(Vl);
    j1 = min(j0 + dec_cs(Vl), Vl);
}
__device__ __forceinline__ int dec_chunk_of(long long t, int Vl) {
    const int h = t >= Vl;
    return h * DEC_CH + (int)(t - (long long)h * Vl) / dec_cs(Vl);
}
__device__ __forceinline__ float dec_logit(const DecArgs& a, int r, long long t) {
    const int h = t >= a.Vl;
    return dec_cap(__half2float(a.G[((size_t)h * a.nt + r) * a.Vq + (size_t)(t - (long long)h * a.Vl)]), a.cap);
}
// f(token, logit) over this block's chunk (c, row r)
template <typename F>
__device__ __forceinline__ void dec_each(const DecArgs& a, int r, int c, F f) {
    int h, j0, j1;
    dec_chunk(c, a.Vl, h, j0, j1);
    const __half* row = a.G + ((size_t)h * a.nt + r) * a.Vq;
    const int base = h * a.Vl;
    for (int j = j0 + 8 * (int)threadIdx.x; j < j1; j += 8 * (int)blockDim.x) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + j);
        const __half2* hv = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 x = __half22float2(hv[q]);
            if (j + 2 * q < j1) f(base + j + 2 * q, dec_cap(x.x, a.cap));
            if (j + 2 * q + 1 < j1) f(base + j + 2 * q + 1, dec_cap(x.y, a.cap));
        }
    }
}

// block-wide max / sum of a 64-bit value (every thread gets it); red: 32 words
template <bool MAX>
__device__ __forceinline__ unsigned long long dec_block(unsigned long long v, unsigned long long* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
        v = MAX ? (w > v ? w : v) : v + w;
    }
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    unsigned long long t = lane < nw ? red[lane] : 0ull;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long w = __shfl_xor_sync(0xffffffffu, t, o);
        t = MAX ? (w > t ? w : t) : t + w;
    }
    return t;
}
// exclusive block-wide prefix sum (in thread order); sh: 32 words
__device__ __forceinline__ unsigned long long dec_exscan(unsigned long long v, unsigned long long* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    unsigned long long inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    __syncthreads();
    if (lane == 31) sh[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = lane < nw ? sh[lane] : 0ull;
        unsigned long long wi = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, wi, o);
            if (lane >= o) wi += y;
        }
        if (lane < nw) sh[lane] = wi - w;
    }
    __syncthreads();
    return sh[warp] + inc - v;
}
// true in the last of a row's 2 * DEC_CH blocks to get here (its writes and atomics done; the count is reset)
__device__ __forceinline__ bool dec_last(unsigned* cnt, unsigned* flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(cnt, 1u);
        *flag = prev == 2u * DEC_CH - 1u;
        if (*flag) *cnt = 0u;
    }
    __syncthreads();
    const bool last = *flag != 0u;
    if (last) __threadfence();
    return last;
}
// (a whole warp) the first bin of v[0 .. DEC_NB) at which the running sum reaches target, and the sum before it;
// DEC_NB (and the total) if it never does
template <typename T>
__device__ void dec_find(const T* v, T target, int& bin, T& before) {
    const int lane = threadIdx.x & 31;
    constexpr int PER = DEC_NB / 32;
    T loc = 0;
    for (int i = 0; i < PER; ++i) loc += __ldcg(v + lane * PER + i);
    T inc = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const T y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, inc >= target);
    if (hit == 0u) {
        bin = DEC_NB;
        before = __shfl_sync(0xffffffffu, inc, 31);
        return;
    }
    const int L = __ffs(hit) - 1;
    int b = 0;
    T bf = 0;
    if (lane == L) {
        T cum = inc - loc;
        for (int i = 0; i < PER; ++i) {
            const T x = __ldcg(v + L * PER + i);
            if (cum + x >= target) {
                b = L * PER + i;
                bf = cum;
                break;
            }
            cum += x;
        }
    }
    bin = __shfl_sync(0xffffffffu, b, L);
    before = __shfl_sync(0xffffffffu, bf, L);
}
// (a whole warp) sum of v[0 .. n)
template <typename T>
__device__ T dec_sum(const T* v, int n) {
    const int lane = threadIdx.x & 31;
    T s = 0;
    for (int i = lane; i < n; i += 32) s += __ldcg(v + i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}
// level-2 histogram of level-1 bin B over this block's chunk (row r) into gc / gm
__device__ __forceinline__ void dec_hist2(const DecArgs& a, const DecMode& d, int r, int c, unsigned B, unsigned* hc,
                                          unsigned long long* hm, unsigned* gc, unsigned long long* gm) {
    for (int i = threadIdx.x; i < DEC_NB; i += blockDim.x) {
        hc[i] = 0u;
        hm[i] = 0ull;
    }
    __syncthreads();
    const float mx = dec_max(a, r);
    dec_each(a, r, c, [&](int, float x) {
        const float s = (mx - x) * d.invT;
        const unsigned key = dec_key(s);
        if ((key >> 11) == B) {
            atomicAdd(hc + (key & 2047u), 1u);
            atomicAdd(hm + (key & 2047u), dec_E(s));
        }
    });
    __syncthreads();
    for (int i = threadIdx.x; i < DEC_NB; i += blockDim.x) {
        if (hc[i] != 0u) {
            atomicAdd(gc + i, hc[i]);
            atomicAdd(gm + i, hm[i]);
        }
    }
}

// phase 0: argmax keys (f2key(x) << 32 | ~token); clears the row's histograms when the cycle cuts
__global__ void __launch_bounds__(DEC_TH) dec0_kernel(DecArgs a) {
    __shared__ unsigned long long red[32];
    const int r = blockIdx.y, c = blockIdx.x;
    const DecMode d = dec_mode(a.prm);
    if (d.filt) {
        constexpr int per = DEC_NB / (2 * DEC_CH);
        for (int i = threadIdx.x; i < per; i += blockDim.x) {
            const int b = c * per + i;
            a.h1c[r * DEC_NB + b] = 0u;
            a.h1m[r * DEC_NB + b] = 0ull;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                a.h2c[(l * NTM + r) * DEC_NB + b] = 0u;
                a.h2m[(l * NTM + r) * DEC_NB + b] = 0ull;
            }
        }
    }
    unsigned long long best = 0ull;
    dec_each(a, r, c, [&](int t, float x) {
        const unsigned long long k = ((unsigned long long)f2key(x) << 32) | (unsigned long long)(~(unsigned)t);
        best = k > best ? k : best;
    });
    best = dec_block<true>(best, red);
    if (threadIdx.x == 0) atomicMax(a.maxk + r, best);
}

// phase 1 (sampling): masses; chunk sums; the level-1 histogram and its selection when the cycle cuts
__global__ void __launch_bounds__(DEC_TH) dec1_kernel(DecArgs a) {
    __shared__ unsigned hc[DEC_NB];
    __shared__ unsigned long long hm[DEC_NB];
    __shared__ unsigned long long red[32];
    __shared__ unsigned flag;
    const DecMode d = dec_mode(a.prm);
    if (d.mode != 1) return;
    const int r = blockIdx.y, c = blockIdx.x;
    if (d.filt) {
        for (int i = threadIdx.x; i < DEC_NB; i += blockDim.x) {
            hc[i] = 0u;
            hm[i] = 0ull;
        }
        __syncthreads();
    }
    const float mx = dec_max(a, r);
    unsigned long long sum = 0ull, tm = 0ull;
    unsigned tc = 0u;
    dec_each(a, r, c, [&](int, float x) {
        const float s = (mx - x) * d.invT;
        const unsigned long long E = dec_E(s);
        sum += E;
        if (d.filt) {
            const unsigned b = dec_key(s) >> 11;
            if (b == DEC_NB - 1) {  // Round 19: the clamped last bin (s >= 32, most of the vocabulary) is counted per
                ++tc;               // thread and merged once per warp: its shared-memory atomics, all on one word,
                tm += E;            // serialized and took ~85 of this kernel's ~90 us per row
            } else {
                atomicAdd(hc + b, 1u);
                atomicAdd(hm + b, E);
            }
        }
    });
    if (d.filt) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            tc += __shfl_xor_sync(0xffffffffu, tc, o);
            tm += __shfl_xor_sync(0xffffffffu, tm, o);
        }
        if ((threadIdx.x & 31) == 0 && tc != 0u) {
            atomicAdd(hc + DEC_NB - 1, tc);
            atomicAdd(hm + DEC_NB - 1, tm);
        }
    }
    sum = dec_block<false>(sum, red);
    if (threadIdx.x == 0) a.c1[r * 2 * DEC_CH + c] = sum;
    if (!d.filt) return;
    __syncthreads();
    for (int i = threadIdx.x; i < DEC_NB; i += blockDim.x) {
        if (hc[i] != 0u) {
            atomicAdd(a.h1c + r * DEC_NB + i, hc[i]);
            atomicAdd(a.h1m + r * DEC_NB + i, hm[i]);
        }
    }
    if (!dec_last(a.cnt + r, &flag) || threadIdx.x >= 32) return;
    unsigned* sel = a.sel + r * 8;
    unsigned long long* zz = a.zz + r * 8;
    const unsigned long long Z = dec_sum(a.c1 + r * 2 * DEC_CH, 2 * DEC_CH);
    int b;
    if (d.fk) {  // the bin of the k-th token
        unsigned before;
        dec_find<unsigned>(a.h1c + r * DEC_NB, d.topk, b, before);
        const unsigned long long Mb = dec_sum(a.h1m + r * DEC_NB, b);
        if (threadIdx.x == 0) {
            sel[0] = (unsigned)b;
            sel[1] = (unsigned)b;
            zz[3] = before;
            zz[4] = Mb;
        }
    } else {  // the bin where the mass reaches top_p
        const unsigned long long Tp = dec_target(Z, d.top_p);
        unsigned long long before;
        dec_find<unsigned long long>(a.h1m + r * DEC_NB, Tp, b, before);
        if (threadIdx.x == 0) {
            sel[0] = (unsigned)b;
            sel[2] = (unsigned)b;
            zz[1] = Tp;
            zz[2] = before;
        }
    }
    if (threadIdx.x == 0) zz[0] = Z;
}

// phase 2 (cuts): level-2 histogram of sel[0]; the top-k cut (then top-p's bin) or the top-p cut
__global__ void __launch_bounds__(DEC_TH) dec2_kernel(DecArgs a) {
    __shared__ unsigned hc[DEC_NB];
    __shared__ unsigned long long hm[DEC_NB];
    __shared__ unsigned flag;
    const DecMode d = dec_mode(a.prm);
    if (!d.filt) return;
    const int r = blockIdx.y, c = blockIdx.x;
    unsigned* sel = a.sel + r * 8;
    unsigned long long* zz = a.zz + r * 8;
    unsigned* h2c = a.h2c + r * DEC_NB;
    unsigned long long* h2m = a.h2m + r * DEC_NB;
    dec_hist2(a, d, r, c, __ldcg(sel), hc, hm, h2c, h2m);
    if (!dec_last(a.cnt + NTM + r, &flag) || threadIdx.x >= 32) return;
    unsigned kappa, need3 = 0u, num = 1u, den = 1u;
    if (d.fk) {
        const unsigned b1k = __ldcg(sel + 1);
        const unsigned A = (unsigned)__ldcg(zz + 3);
        const unsigned long long Mbk = __ldcg(zz + 4);
        int s2k;
        unsigned cb;
        dec_find<unsigned>(h2c, d.topk - A, s2k, cb);
        kappa = (b1k << 11) | (unsigned)s2k;
        if (d.fp) {  // top-p over the top-k tokens
            const unsigned long long Zk = Mbk + dec_sum(h2m, s2k + 1);
            const unsigned long long Tp = dec_target(Zk, d.top_p);
            int b;
            unsigned long long bf;
            dec_find<unsigned long long>(a.h1m + r * DEC_NB, Tp, b, bf);
            if ((unsigned)b < b1k) {  // in an earlier bin: phase 3 refines it
                need3 = 1u;
                if (threadIdx.x == 0) {
                    sel[2] = (unsigned)b;
                    zz[1] = Tp;
                    zz[2] = bf;
                }
            } else {  // inside the k-th token's bin, at or before the top-k cut
                int s2p;
                unsigned long long bf2;
                dec_find<unsigned long long>(h2m, Tp - Mbk, s2p, bf2);
                kappa = (b1k << 11) | (unsigned)s2p;
                den = __ldcg(h2c + s2p);
                num = dec_share(Tp, Mbk + bf2, __ldcg(h2m + s2p), den);
            }
        }
    } else {
        int s2p;
        unsigned long long bf2;
        const unsigned long long Tp = __ldcg(zz + 1), Mbp = __ldcg(zz + 2);
        dec_find<unsigned long long>(h2m, Tp - Mbp, s2p, bf2);
        kappa = (__ldcg(sel + 2) << 11) | (unsigned)s2p;
        den = __ldcg(h2c + s2p);
        num = dec_share(Tp, Mbp + bf2, __ldcg(h2m + s2p), den);
    }
    if (threadIdx.x == 0) {
        sel[3] = kappa;
        sel[4] = need3;
        sel[5] = num;
        sel[6] = den;
    }
}

// phase 3 (top-k and top-p, top-p's bin before the k-th token's): its level-2 histogram and the top-p cut
__global__ void __launch_bounds__(DEC_TH) dec3_kernel(DecArgs a) {
    __shared__ unsigned hc[DEC_NB];
    __shared__ unsigned long long hm[DEC_NB];
    __shared__ unsigned flag;
    const DecMode d = dec_mode(a.prm);
    if (!(d.fk && d.fp)) return;
    const int r = blockIdx.y, c = blockIdx.x;
    unsigned* sel = a.sel + r * 8;
    const unsigned long long* zz = a.zz + r * 8;
    if (__ldcg(sel + 4) == 0u) return;
    const unsigned B = __ldcg(sel + 2);
    unsigned long long* h2m = a.h2m + (NTM + r) * DEC_NB;
    dec_hist2(a, d, r, c, B, hc, hm, a.h2c + (NTM + r) * DEC_NB, h2m);
    if (!dec_last(a.cnt + 2 * NTM + r, &flag) || threadIdx.x >= 32) return;
    int s2p;
    unsigned long long bf;
    const unsigned long long Tp = __ldcg(zz + 1), Mbp = __ldcg(zz + 2);
    dec_find<unsigned long long>(h2m, Tp - Mbp, s2p, bf);
    const unsigned den = __ldcg(a.h2c + (NTM + r) * DEC_NB + s2p);
    const unsigned num = dec_share(Tp, Mbp + bf, __ldcg(h2m + s2p), den);
    if (threadIdx.x == 0) {
        sel[3] = (B << 11) | (unsigned)s2p;
        sel[5] = num;
        sel[6] = den;
    }
}

// phase 4 (cuts): chunk sums of the kept tokens (key <= sel[3])
__global__ void __launch_bounds__(DEC_TH) dec4_kernel(DecArgs a) {
    __shared__ unsigned long long red[32];
    const DecMode d = dec_mode(a.prm);
    if (!d.filt) return;
    const int r = blockIdx.y, c = blockIdx.x;
    const unsigned kappa = __ldcg(a.sel + r * 8 + 3), num = __ldcg(a.sel + r * 8 + 5), den = __ldcg(a.sel + r * 8 + 6);
    const float mx = dec_max(a, r);
    unsigned long long sum = 0ull;
    dec_each(a, r, c, [&](int, float x) {
        const float s = (mx - x) * d.invT;
        const unsigned key = dec_key(s);
        if (key <= kappa) sum += dec_kept(key, dec_E(s), kappa, num, den);
    });
    sum = dec_block<false>(sum, red);
    if (threadIdx.x == 0) a.c4[r * 2 * DEC_CH + c] = sum;
}

// phase 5 (one block): accept the drafts, pick the next anchor, update tok[0] / pos, write the record. Sampling: a
// draft row's candidates (the draft's tokens with q > 0, or its argmax alone with q = 1) get their kept masses E_c in
// parallel; d is kept when u Z q(d) < E(d) (u Z as the integer floor(u Z); with q = 1 the integer test of round 17);
// a rejection removes min(E_c, floor(q_c Z)) from each candidate and samples the rest: the other tokens in chunk order
// (the cycle's chunk sums less the candidates' masses), then the candidates' remainders E_c - min(E_c, q_c Z).
__global__ void __launch_bounds__(1024) dec5_kernel(DecArgs a) {
    __shared__ unsigned long long sh[32];
    __shared__ unsigned long long s_target;
    __shared__ unsigned long long cE[NTM - 1][DEC_NC];
    __shared__ long long s_xt[DEC_NC];
    __shared__ int s_acc, s_row, s_chunk, s_nx;
    __shared__ long long s_tok;
    __shared__ unsigned s_kappa, s_num, s_den;
    __shared__ float s_mx;
    const DecMode d = dec_mode(a.prm);
    const int nt = a.nt, k = nt - 1;
    const long long P = a.pos[0];
    auto ncand = [&](int i) { return a.cn != nullptr ? __ldcg(a.cn + i) : 0; };
    auto ctok = [&](int i, int c) -> long long {  // candidate c of draft row i (-1: none)
        const int n = ncand(i);
        return n > 0 ? (c < n ? __ldcg(a.ctok + i * DEC_NC + c) : -1ll) : (c == 0 ? (long long)a.tok[1 + i] : -1ll);
    };
    if (d.mode == 1) {
        for (int t = threadIdx.x; t < k * DEC_NC; t += blockDim.x) {
            const int i = t / DEC_NC, c = t - i * DEC_NC;
            const long long tk = ctok(i, c);
            unsigned long long E = 0ull;
            if (tk >= 0) {
                const float s = (dec_max(a, i) - dec_logit(a, i, tk)) * d.invT;
                E = d.filt ? dec_kept(dec_key(s), dec_E(s), __ldcg(a.sel + i * 8 + 3), __ldcg(a.sel + i * 8 + 5),
                                      __ldcg(a.sel + i * 8 + 6))
                           : dec_E(s);
            }
            cE[i][c] = E;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        long long dr[NTM];
        for (int i = 0; i < k; ++i) dr[i] = a.tok[1 + i];
        int acc = 0;
        long long nxt = -1;
        s_row = -1;
        s_nx = 0;
        if (d.mode != 1) {
            long long am[NTM];
            for (int i = 0; i < nt; ++i) am[i] = (long long)(~(unsigned)(__ldcg(a.maxk + i) & 0xFFFFFFFFull));
            while (acc < k && am[acc] == dr[acc]) ++acc;
            nxt = am[acc];
        } else {
            const unsigned long long* cs = d.filt ? a.c4 : a.c1;
            unsigned long long Zr[NTM];
            for (int i = 0; i < nt; ++i) {
                unsigned long long z = 0ull;
                for (int c = 0; c < 2 * DEC_CH; ++c) z += __ldcg(cs + i * 2 * DEC_CH + c);
                Zr[i] = z;
            }
            for (; acc < k; ++acc) {
                const unsigned long long uZ = __umul64hi(dec_rand(d.seed, P, acc, 0), Zr[acc]);
                const int n = ncand(acc);
                if (n == 0) {
                    if (!(uZ < cE[acc][0])) break;
                } else {
                    int cd = -1;
                    for (int c = 0; c < n; ++c)
                        if (__ldcg(a.ctok + acc * DEC_NC + c) == dr[acc]) cd = c;
                    const double qd = cd >= 0 ? __ldcg(a.cq + acc * DEC_NC + cd) : 1.0;
                    const unsigned long long Ed = cd >= 0 ? cE[acc][cd] : 0ull;
                    if (!((double)uZ * qd < (double)Ed)) break;
                }
            }
            const unsigned long long Z = Zr[acc];
            unsigned long long rem = 0ull, Esum = 0ull, mc[DEC_NC];
            int m = 0;
            if (acc < k) {  // the rejected draft's candidates: what q takes away from each, all their masses
                const int n = ncand(acc);
                m = n > 0 ? n : 1;
                for (int c = 0; c < m; ++c) {
                    const unsigned long long E = cE[acc][c];
                    unsigned long long t = E;
                    if (n > 0) {
                        const double qz = __ldcg(a.cq + acc * DEC_NC + c) * (double)Z;
                        t = qz < (double)E ? (unsigned long long)qz : E;
                    }
                    mc[c] = t;
                    rem += t;
                    Esum += E;
                    s_xt[c] = ctok(acc, c);
                }
            }
            const unsigned long long Zres = Z - rem;
            if (Zres == 0ull) {  // (acc < k) q covers p: the draft cannot really be rejected
                nxt = dr[acc];
            } else {
                unsigned long long tg = __umul64hi(dec_rand(d.seed, P, acc, 1), Zres);
                const unsigned long long other = Z - Esum;  // the tokens that are not candidates
                if (tg < other) {
                    int c = 0;
                    for (; c < 2 * DEC_CH - 1; ++c) {
                        unsigned long long Mc = __ldcg(cs + acc * 2 * DEC_CH + c);
                        for (int q = 0; q < m; ++q)
                            if (s_xt[q] >= 0 && dec_chunk_of(s_xt[q], a.Vl) == c) Mc -= cE[acc][q];
                        if (tg < Mc) break;
                        tg -= Mc;
                    }
                    s_row = acc;
                    s_chunk = c;
                    s_target = tg;
                    s_nx = m;
                    s_kappa = d.filt ? __ldcg(a.sel + acc * 8 + 3) : 0xFFFFFFFFu;
                    s_num = d.filt ? __ldcg(a.sel + acc * 8 + 5) : 1u;
                    s_den = d.filt ? __ldcg(a.sel + acc * 8 + 6) : 1u;
                    s_mx = dec_max(a, acc);
                } else {  // a candidate's remainder
                    tg -= other;
                    for (int c = 0; c < m; ++c) {
                        const unsigned long long R = cE[acc][c] - mc[c];
                        if (R > 0ull) nxt = s_xt[c];
                        if (tg < R) break;
                        tg -= R;
                    }
                }
            }
        }
        s_acc = acc;
        s_tok = nxt;
    }
    __syncthreads();
    if (s_row >= 0) {  // the token of chunk s_chunk at which the kept masses (in token order) pass s_target
        const int r = s_row;
        int h, j0, j1;
        dec_chunk(s_chunk, a.Vl, h, j0, j1);
        const __half* row = a.G + ((size_t)h * a.nt + r) * a.Vq;
        const int base = h * a.Vl;
        const int per = (j1 - j0 + (int)blockDim.x - 1) / (int)blockDim.x;
        const int lo = j0 + (int)threadIdx.x * per, hi = min(lo + per, j1);
        const float mx = s_mx;
        const unsigned kappa = s_kappa, num = s_num, den = s_den;
        const int nx = s_nx;
        auto mass = [&](int j) -> unsigned long long {
            for (int q = 0; q < nx; ++q)
                if ((long long)(base + j) == s_xt[q]) return 0ull;
            const float s = (mx - dec_cap(__half2float(row[j]), a.cap)) * d.invT;
            const unsigned key = dec_key(s);
            return key <= kappa ? dec_kept(key, dec_E(s), kappa, num, den) : 0ull;
        };
        unsigned long long mine = 0ull;
        for (int j = lo; j < hi; ++j) mine += mass(j);
        const unsigned long long before = dec_exscan(mine, sh);
        const unsigned long long tg = s_target;
        if (tg >= before && tg - before < mine) {
            unsigned long long cum = before;
            for (int j = lo; j < hi; ++j) {
                const unsigned long long e = mass(j);
                if (tg - cum < e) {
                    s_tok = base + j;
                    break;
                }
                cum += e;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int acc = s_acc;
        long long nxt = s_tok;
        if (nxt < 0) nxt = (long long)(~(unsigned)(__ldcg(a.maxk + acc) & 0xFFFFFFFFull));  // (cannot happen)
        const long long g = a.gidx[0];
        int64_t* rc = a.rec + (size_t)(g % DEC_RING) * DEC_REC;
        rc[1] = acc;
        rc[2] = nxt;
        rc[3] = P;
        rc[4] = k;
        for (int i = 0; i < acc; ++i) rc[8 + i] = a.tok[1 + i];
        rc[8 + acc] = nxt;
        __threadfence_system();
        rc[0] = g;
        a.gidx[0] = g + 1;
        a.tok[0] = nxt;
        a.pos[0] = P + acc + 1;
        for (int i = 0; i < nt; ++i) a.maxk[i] = 0ull;
    }
}

// The verify step's logits between the GPUs: the unembedding's fp16 outputs before the softcap (exact: the softcap
// maps them in dec_cap), half the bytes of fp32 logits, through the host all-reduce's pinned slots (HostAR's sequence
// counter and buffer parity) by LGX_NB blocks at once, each with its own flag pair (round 16 moved them with one
// block: 140 us at one token, 511 us at four on a P2P machine).
#define LGX_NB 32

__global__ void __launch_bounds__(256) lgx_kernel(const __half* __restrict__ loc, __half* out,
                                                   unsigned long long* flags, float* data, int64_t* counter,
                                                   int* arrive, int nt, int Vq, long long cap, int rank) {
    const unsigned long long sq = (unsigned long long)counter[0] + 1ull;  // (the last block to finish stores it)
    const int b = (int)(sq & 1ull), other = 1 - rank, j = blockIdx.x;
    float* mine = data + (long long)(b * 2 + rank) * cap;
    const float* theirs = data + (long long)(b * 2 + other) * cap;
    const int U = nt * Vq / 8;  // 16-byte units
    const int u0 = (int)((long long)U * j / gridDim.x), u1 = (int)((long long)U * (j + 1) / gridDim.x);
    const uint4* l4 = reinterpret_cast<const uint4*>(loc);
    uint4* o_mine = reinterpret_cast<uint4*>(out + (size_t)rank * nt * Vq);
    uint4* o_peer = reinterpret_cast<uint4*>(out + (size_t)other * nt * Vq);
    for (int u = u0 + (int)threadIdx.x; u < u1; u += blockDim.x) {
        const uint4 v = l4[u];
        st_vol4(mine + 4 * u, make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z),
                                          __uint_as_float(v.w)));
        o_mine[u] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned long long* f = flags;
        f[64 + (rank * 2 + b) * 64 + j] = sq;
        __threadfence_system();
        while (f[64 + (other * 2 + b) * 64 + j] < sq) {
        }
        __threadfence_system();
    }
    __syncthreads();
    auto put = [&](int u, const float4 t) {
        o_peer[u] = make_uint4(__float_as_uint(t.x), __float_as_uint(t.y), __float_as_uint(t.z), __float_as_uint(t.w));
    };
    const int st = blockDim.x;
    int u = u0 + (int)threadIdx.x;
    for (; u + 3 * st < u1; u += 4 * st) {  // four PCIe reads in flight per thread
        const float4 t0 = ld_vol4(theirs + 4 * u), t1 = ld_vol4(theirs + 4 * (u + st));
        const float4 t2 = ld_vol4(theirs + 4 * (u + 2 * st)), t3 = ld_vol4(theirs + 4 * (u + 3 * st));
        put(u, t0);
        put(u + st, t1);
        put(u + 2 * st, t2);
        put(u + 3 * st, t3);
    }
    for (; u < u1; u += st) put(u, ld_vol4(theirs + 4 * u));
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(arrive, 1) == (int)gridDim.x - 1) {
        *arrive = 0;
        counter[0] = (int64_t)sq;
    }
}

// P: local16 [nt][Vq] out16 [2][nt][Vq] flags data counter arrive   I: nt Vq slot-floats rank
void v_lgx(std::vector<int64_t> P, std::vector<int64_t> I) {
    TORCH_CHECK(P.size() == 6 && I.size() == 4, "v_lgx: bad arguments");
    const int nt = (int)I[0], Vq = (int)I[1];
    TORCH_CHECK(nt >= 1 && nt <= NTM && Vq % 8 == 0 && (long long)nt * Vq / 2 <= I[2], "v_lgx: bad sizes");
    lgx_kernel<<<LGX_NB, 256, 0, cur()>>>(PT<const __half*>(P[0]), PT<__half*>(P[1]), PT<unsigned long long*>(P[2]),
        PT<float*>(P[3]), PT<int64_t*>(P[4]), PT<int*>(P[5]), nt, Vq, (long long)I[2], (int)I[3]);
}

// [2][nt][Vq] fp16 values before the softcap -> full-vocabulary logits [nt][2 Vl] (dec_cap: bit-identical to the
// decision's and to the fp32 epilogue's)
__global__ void lgcap_kernel(const __half* __restrict__ g, float* out, int nt, int Vl, int Vq, float cap) {
    const int n = nt * 2 * Vl;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int r = i / (2 * Vl), t = i - r * 2 * Vl, h = t >= Vl;
        out[i] = dec_cap(__half2float(g[((size_t)h * nt + r) * Vq + (t - h * Vl)]), cap);
    }
}

// P: g out   I: nt Vl Vq   D: softcap
void v_lgcap(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK(P.size() == 2 && I.size() == 3 && D.size() == 1, "v_lgcap: bad arguments");
    lgcap_kernel<<<256, 256, 0, cur()>>>(PT<const __half*>(P[0]), PT<float*>(P[1]), (int)I[0], (int)I[1], (int)I[2],
                                         (float)D[0]);
}

// P: G tok pos prm gidx rec maxk h1c h1m h2c h2m c1 c4 sel zz cnt (16) [cn ctok cq (19): the drafts' candidates]
// I: nt Vl Vq phase   D: softcap
void v_decide(std::vector<int64_t> P, std::vector<int64_t> I, std::vector<double> D) {
    TORCH_CHECK((P.size() == 16 || P.size() == 19) && I.size() == 4 && D.size() == 1, "v_decide: bad arguments");
    DecArgs a;
    a.G = PT<const __half*>(P[0]);
    a.tok = PT<int64_t*>(P[1]);
    a.pos = PT<int64_t*>(P[2]);
    a.prm = PT<const int64_t*>(P[3]);
    a.gidx = PT<int64_t*>(P[4]);
    a.rec = PT<int64_t*>(P[5]);
    a.maxk = PT<unsigned long long*>(P[6]);
    a.h1c = PT<unsigned*>(P[7]);
    a.h1m = PT<unsigned long long*>(P[8]);
    a.h2c = PT<unsigned*>(P[9]);
    a.h2m = PT<unsigned long long*>(P[10]);
    a.c1 = PT<unsigned long long*>(P[11]);
    a.c4 = PT<unsigned long long*>(P[12]);
    a.sel = PT<unsigned*>(P[13]);
    a.zz = PT<unsigned long long*>(P[14]);
    a.cnt = PT<unsigned*>(P[15]);
    a.cn = P.size() == 19 ? PT<const int*>(P[16]) : nullptr;
    a.ctok = P.size() == 19 ? PT<const long long*>(P[17]) : nullptr;
    a.cq = P.size() == 19 ? PT<const double*>(P[18]) : nullptr;
    a.nt = (int)I[0];
    a.Vl = (int)I[1];
    a.Vq = (int)I[2];
    a.cap = (float)D[0];
    const int ph = (int)I[3];
    TORCH_CHECK(a.nt >= 1 && a.nt <= NTM && a.Vq % 8 == 0 && a.Vl <= a.Vq && a.Vl >= 8 * DEC_CH && ph >= 0 && ph <= 5,
                "v_decide: bad sizes");
    const dim3 grid(2 * DEC_CH, (unsigned)a.nt);
    switch (ph) {
        case 0: dec0_kernel<<<grid, DEC_TH, 0, cur()>>>(a); break;
        case 1: dec1_kernel<<<grid, DEC_TH, 0, cur()>>>(a); break;
        case 2: dec2_kernel<<<grid, DEC_TH, 0, cur()>>>(a); break;
        case 3: dec3_kernel<<<grid, DEC_TH, 0, cur()>>>(a); break;
        case 4: dec4_kernel<<<grid, DEC_TH, 0, cur()>>>(a); break;
        default: dec5_kernel<<<1, 1024, 0, cur()>>>(a); break;
    }
}
"""
