"""The decode MoE kernels on synthetic experts, one GPU: python -m inkling_tp.moe_probe

Synthetic NVFP4 experts of the real size (128 experts, gate/up 1152 x 2304 and down 2304 x 576 per GPU, chunk-major
as the engine stores them: [expert][32-input chunk][row], 16 bytes + 2 scale bytes per chunk and row). Microseconds
per launch in a CUDA graph (8 sets of picks rotated so that L2 holds none of them):
  1. registers and resident blocks per SM of the kernels (spec_cuda moe_info);
  2. the verify step's experts (per-item gate/up, persistent down) at nt = 1 / 2 / 4 tokens, random top-8 picks;
  3. Round 19: picks of nt tokens among exactly U distinct experts (U = 8: every token the same 8; random picks of 4
     tokens give ~29, real text ~19, nb.moe_overlap): gate/up per pair, the same loads alone (Round 18's load-only
     kernel below, SRC: the DRAM floor of those picks, a repeated pick read from L2) and the down projection, each
     alone, interleaved (median of ROUNDS). A pair whose expert an earlier token also picked reads its weights from
     L2, yet costs about half an expert in gate/up and a whole one in down (CHANGES.md, Round 19).
"""
from __future__ import annotations

import os
import time

import torch

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// gate/up access pattern: block (j, by): expert ids[j], rows by*32 + lane, warp w chunks w*9 .. w*9+8 (16 B + 2 B each)
template <int MINB>
__global__ void __launch_bounds__(256, MINB) gu_loads(const uint4* W, const unsigned short* S, const long long* ids,
                                                      int R, float* out) {
    const int j = blockIdx.x, by = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const long long e = ids[j];
    const size_t base = ((size_t)e * 72 + warp * 9) * R + by * 32 + lane;
    uint4 w[9];
    unsigned s[9];
#pragma unroll
    for (int c = 0; c < 9; ++c) {
        w[c] = __ldg(W + base + (size_t)c * R);
        s[c] = __ldg(S + base + (size_t)c * R);
    }
    unsigned acc = 0;
#pragma unroll
    for (int c = 0; c < 9; ++c) acc ^= w[c].x ^ w[c].y ^ w[c].z ^ w[c].w ^ s[c];
    if (acc == 0x12345678u) out[0] = 1.f;
}

// the same bytes per block as one contiguous stretch: block (j, by) reads 36 KB of weights + 4.5 KB of scales
template <int MINB>
__global__ void __launch_bounds__(256, MINB) contig_loads(const uint4* W, const unsigned short* S,
                                                           const long long* ids, int R, float* out) {
    const int j = blockIdx.x, by = blockIdx.y, t = threadIdx.x;
    const long long e = ids[j];
    const size_t blk = (size_t)e * (R / 32) + by;  // 72 * 32 chunks per block
    const uint4* wb = W + blk * 2304;
    const unsigned* sb = reinterpret_cast<const unsigned*>(S + blk * 2304);
    uint4 w[9];
    unsigned s[5];
#pragma unroll
    for (int c = 0; c < 9; ++c) w[c] = __ldg(wb + c * 256 + t);
#pragma unroll
    for (int c = 0; c < 5; ++c) s[c] = c * 256 + t < 1152 ? __ldg(sb + c * 256 + t) : 0u;
    unsigned acc = 0;
#pragma unroll
    for (int c = 0; c < 9; ++c) acc ^= w[c].x ^ w[c].y ^ w[c].z ^ w[c].w;
#pragma unroll
    for (int c = 0; c < 5; ++c) acc ^= s[c];
    if (acc == 0x12345678u) out[0] = 1.f;
}

void run(int64_t kind, int64_t minb, int64_t W, int64_t S, int64_t ids, int64_t nt, int64_t R, int64_t out) {
    const dim3 grid((unsigned)(nt * 8), (unsigned)(R / 32));
    auto st = at::cuda::getCurrentCUDAStream();
    auto w = reinterpret_cast<const uint4*>(W);
    auto s = reinterpret_cast<const unsigned short*>(S);
    auto i = reinterpret_cast<const long long*>(ids);
    auto o = reinterpret_cast<float*>(out);
    if (kind == 0) {
        if (minb == 1) gu_loads<1><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
        else if (minb == 2) gu_loads<2><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
        else gu_loads<4><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
    } else {
        if (minb == 1) contig_loads<1><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
        else if (minb == 2) contig_loads<2><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
        else contig_loads<4><<<grid, 256, 0, st>>>(w, s, i, (int)R, o);
    }
}
"""

CPP = "void run(int64_t kind, int64_t minb, int64_t W, int64_t S, int64_t ids, int64_t nt, int64_t R, int64_t out);"
ROUNDS = 7


def picks_u(nt, U, seed, E=128):
    """[4, 8] picks whose first nt rows use exactly U distinct experts (8 <= U <= 8 nt), each row 8 distinct."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(E, generator=g)[:U].tolist()
    rows = [[] for _ in range(nt)]
    for i, pi in enumerate(torch.randperm(U, generator=g).tolist()):  # every pool expert at least once
        rows[i % nt].append(pool[pi])
    for t in range(nt):
        while len(rows[t]) < 8:
            c = pool[int(torch.randint(U, (1,), generator=g))]
            if c not in rows[t]:
                rows[t].append(c)
        rows[t] = [rows[t][p] for p in torch.randperm(8, generator=g).tolist()]
    rest = [torch.randperm(E, generator=g)[:8].tolist() for _ in range(4 - nt)]
    return torch.tensor(rows + rest, dtype=torch.int64)


def main():
    from torch.utils.cpp_extension import load_inline
    from . import kernels
    build = os.environ.get("INKLING_BUILD", os.path.expanduser("~/.cache/inkling_tp_build")) + "_moeprobe"
    os.makedirs(build, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    pe = load_inline(name="inkling_tp_moeprobe", cpp_sources=CPP, cuda_sources=SRC, functions=["run"],
                     build_directory=build, extra_cuda_cflags=["-O3"], verbose=False)
    ext = kernels.load().ext
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(0)
    E, H, R, Il = 128, 2304, 1152, 576
    # gate/up [E][72 chunks][R] x 16 B (+ 2 B scales); down [E][18 chunks][H] x 16 B
    Wg = torch.randint(0, 256, (E * 72 * R * 16,), dtype=torch.uint8, device=dev, generator=g)
    Sg = torch.randint(0, 120, (E * 72 * R * 2,), dtype=torch.uint8, device=dev, generator=g)
    Wd = torch.randint(0, 256, (E * 18 * H * 16,), dtype=torch.uint8, device=dev, generator=g)
    Sd = torch.randint(0, 120, (E * 18 * H * 2,), dtype=torch.uint8, device=dev, generator=g)
    f = torch.full((E,), 1e-6, device=dev)
    x = (torch.randn(4, H, device=dev, generator=g) * 0.1).half().float()  # (x16 holds fp16 values)
    act = torch.zeros(4 * 8, R // 2, device=dev)
    out = torch.zeros(4, H, device=dev)
    sink = torch.zeros(1, device=dev)
    picks = [torch.stack([torch.randperm(E, generator=torch.Generator().manual_seed(100 * i + t))[:8]
                          for t in range(4)]).to(dev) for i in range(8)]  # 8 rotations of [4 tokens, 8 experts]
    wts = torch.full((4, 8), 0.125, device=dev)
    mb_gu, mb_dn = R * H * 18 / 32 / 1e6, H * Il * 18 / 32 / 1e6  # per expert: 16 B + 2 B per 32 inputs

    def timed(fns, n=32, reps=5):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for fn in fns:
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode="thread_local"):
            for i in range(n):
                fns[i % len(fns)]()
        gr.replay()
        torch.cuda.synchronize()
        best = []
        for _ in range(reps):
            t = time.perf_counter()
            gr.replay()
            torch.cuda.synchronize()
            best.append((time.perf_counter() - t) / n * 1e6)
        return sorted(best)[reps // 2]

    def moe_v(p, nt, dp=72, which=3):
        P = [x.data_ptr(), Wg.data_ptr(), Sg.data_ptr(), f.data_ptr(), Wd.data_ptr(), Sd.data_ptr(), f.data_ptr(),
             act.data_ptr(), p.data_ptr(), wts.data_ptr(), out.data_ptr()]
        return lambda: ext.v_moe(P, [0, R, H, 8, nt, dp, which], [20.0, 20.0])

    info = ext.moe_info()
    names = ["per-item gate/up", "per-item down", "persistent down"]
    print("registers / resident blocks per SM: " + "; ".join(f"{n} {info[2 * i]} / {info[2 * i + 1]}"
                                                              for i, n in enumerate(names)), flush=True)

    print("\n== the verify step's experts (per-item gate/up + persistent down, 72 blocks), random picks:", flush=True)
    for nt in (1, 2, 4):
        uniq = sum(len(set(p[:nt].flatten().tolist())) for p in picks) / len(picks)
        us = timed([moe_v(p, nt) for p in picks])
        print(f"  nt = {nt}: {us:7.1f} us ({uniq:.1f} distinct experts, {uniq * (mb_gu + mb_dn) / us * 1e3:5.0f} GB/s)",
              flush=True)

    for nt, Us in ((1, (8,)), (2, (8, 12, 16)), (4, (8, 12, 16, 20, 24, 32))):
        sets = {U: [picks_u(nt, U, 1000 * U + i).to(dev) for i in range(8)] for U in Us}
        print(f"\n== nt = {nt}, picks among exactly U distinct experts", flush=True)
        variants = [("gate/up per pair", dict(which=1)), ("gate/up loads only", None),
                    ("down persistent", dict(which=2, dp=72))]

        def fns(name, kw, U):
            if kw is None:
                return [lambda p=p: pe.run(0, 2, Wg.data_ptr(), Sg.data_ptr(), p.data_ptr(), nt, R, sink.data_ptr())
                        for p in sets[U]]
            return [moe_v(p, nt, **kw) for p in sets[U]]

        res = {}
        for rnd in range(ROUNDS):
            for U in (Us if rnd % 2 == 0 else Us[::-1]):
                for name, kw in (variants if rnd % 2 == 0 else variants[::-1]):
                    res.setdefault((U, name), []).append(timed(fns(name, kw, U)))
        print(f"  us per launch, median of {ROUNDS} (GB/s of the distinct experts' bytes):", flush=True)
        print("  " + " " * 6 + "".join(f"{name:>22s}" for name, _ in variants), flush=True)
        for U in Us:
            row = []
            for name, _ in variants:
                m = sorted(res[(U, name)])[ROUNDS // 2]
                mb = U * (mb_dn if name.startswith("down") else mb_gu)
                row.append(f"{m:7.1f} ({mb / m * 1e3:4.0f} GB/s)")
            print(f"  U={U:2d} " + "".join(f"{r:>22s}" for r in row), flush=True)

    print("\n== load-only gate/up kernel (Round 18), random picks:", flush=True)
    for nt in (1, 4):
        for minb in (2,):
            us = timed([lambda p=p, minb=minb: pe.run(0, minb, Wg.data_ptr(), Sg.data_ptr(), p.data_ptr(), nt, R,
                                                      sink.data_ptr()) for p in picks])
            print(f"  nt = {nt}: {us:7.1f} us ({nt * 8 * mb_gu / us * 1e3:5.0f} GB/s of {nt * 8} expert reads)",
                  flush=True)


if __name__ == "__main__":
    main()
