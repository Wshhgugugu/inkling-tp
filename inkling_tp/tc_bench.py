"""int8 GEMVs on tensor cores (spec_cuda gemv_tc_kernel / gemv_tc_o_kernel) against the CUDA-core kernels, one GPU:
python -m inkling_tp.tc_bench

The verify step's shapes (q/k/v as one matrix or three, the out-projection with its inbox outputs, the unembedding
with softcap) for nt = 1..4 through v_gemv: CUDA cores on the row-major int8 weights against tensor cores on the
tiled copies (engine.tile8): same outputs (largest difference relative to the largest output; inbox words compared
too), tiled against float64, and microseconds per launch in a CUDA graph, weight copies rotated so that L2 holds
none of them. Then the draft's 8-row GEMVs (d_gemv8tc, tiled int8) against float64, with their bandwidth.
"""
from __future__ import annotations

import time

import torch

from . import kernels
from .engine import tile8

NTM, FH = 4, 2304


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    ext = kernels.load().ext
    g = torch.Generator(device=dev).manual_seed(0)
    p = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731

    def w8(R, K):
        W = torch.randint(0, 256, (R, K), dtype=torch.uint8, device=dev, generator=g)
        SC = (torch.rand(R, K // 64, device=dev, generator=g) * 0.002 + 1e-4).half()
        return W, SC

    def deq(W, SC):
        return (W.double() - 128) * SC.double().repeat_interleave(64, dim=1)

    def timed(fns, n=24, reps=5):
        """us per call of fns (called round-robin) in a CUDA graph."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for f in fns:
                f()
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

    def gemv(segs, xs, ys, K, nt, round_out=1, softcap=0.0, ystr=None, ll=None, tiled=False):
        pad = lambda v: list(v) + [None] * (3 - len(v))  # noqa: E731
        P = [p(t) for t in pad([s[0] for s in segs]) + pad(xs) + pad(ys)] + [0, 0, 0, 0] + \
            [p(t) for t in pad([s[1] for s in segs])] + (ll or [])
        rows = [s[2] for s in segs] + [0] * (3 - len(segs))
        yst = [ystr or y.shape[-1] for y in ys] + [0] * (3 - len(segs))
        I = [len(segs)] + rows + [K, round_out, 0] + yst + [nt] + ([1] if tiled else [])
        return lambda: ext.v_gemv(P, I, [float(softcap), 1.0])

    print("== verify GEMVs (v_gemv), int8: us per launch, CUDA cores (row-major) / tensor cores (tiled, engine.tile8)",
          flush=True)
    cases = [("q/k/v one matrix 4300 x 2304", [4300], 2304, {}),
             ("q/k/v three matrices 3276 + 528 + 528 x 2304", [3276, 528, 528], 2304, {}),
             ("draft context K/V 3 x 1024 x 2304", [1024, 1024, 1024], 2304, dict(round_out=0)),
             ("out-projection 2304 x 1536", [2304], 1536, {}),
             ("out-projection 2304 x 1536 + inbox words", [2304], 1536, dict(ll=True)),
             ("unembedding 100001 x 2304, softcap 30", [100001], 2304, dict(softcap=30.0, pad=100352))]
    for title, rows, K, kw in cases:
        mb = sum(rows) * K / 1e6
        copies = max(1, int(12 / mb) + 1)  # > 12 MB of weights in rotation: none stays in L2
        mats = [[w8(R, K) for R in rows] for _ in range(copies)]
        tmats = [[tile8(W, SC) for W, SC in m] for m in mats]
        rmats = [[(W, SC, W.shape[0]) for W, SC in m] for m in mats]
        tmats = [[(Wt, St, R) for (Wt, St), R in zip(m, rows)] for m in tmats]
        xs = [torch.randn(NTM, K, device=dev, generator=g) for _ in rows]
        ystr = kw.get("pad")
        line, worst = [], 0.0
        for nt in (1, 2, 3, 4):
            res = []
            for tiled in (False, True):
                ys = [torch.full((NTM, ystr or R), float("nan"), device=dev) for R in rows]
                ll = None
                if kw.get("ll"):
                    box = torch.zeros(2 * NTM * FH * 2, dtype=torch.int32, device=dev)
                    seq = torch.zeros(1, dtype=torch.int64, device=dev)
                    ll = [box.data_ptr(), seq.data_ptr()]
                src = tmats if tiled else rmats
                fns = [gemv(src[c], xs, ys, K, nt, round_out=kw.get("round_out", 1), softcap=kw.get("softcap", 0.0),
                            ystr=ystr, ll=ll, tiled=tiled) for c in range(copies)]
                fns[0]()
                torch.cuda.synchronize()
                out = [y[:nt, :R].clone() for y, R in zip(ys, rows)]
                if ll is not None:
                    out.append(box.clone())
                res.append((timed(fns), out))
            (u0, o0), (u1, o1) = res
            for a_, b_ in zip(o0[:len(rows)], o1[:len(rows)]):
                worst = max(worst, float((a_ - b_).abs().max() / a_.abs().max()))
            if kw.get("ll"):
                bx0, bx1 = o0[-1].view(-1, 2), o1[-1].view(-1, 2)
                if not bool((bx0[:, 1] == bx1[:, 1]).all()):
                    line.append("TAGS DIFFER")
                v0, v1 = bx0[:, 0].view(torch.float32), bx1[:, 0].view(torch.float32)
                worst = max(worst, float((v0 - v1).abs().max() / v0.abs().max().clamp(min=1e-30)))
            line.append(f"nt={nt} {u0:6.1f} -> {u1:6.1f}")
        # float64 check of the tiled result (first copy, nt = 4, every segment, up to 2048 rows each)
        ys = [torch.zeros(NTM, ystr or R, device=dev) for R in rows]
        gemv(tmats[0], xs, ys, K, 4, round_out=0, softcap=0.0, ystr=ystr, tiled=True)()
        torch.cuda.synchronize()
        e64 = 0.0
        for (W, SC), x, y, R in zip(mats[0], xs, ys, rows):
            n = min(R, 2048)
            ref = x[:4].half().double() @ deq(W[:n], SC[:n]).T
            e64 = max(e64, float((y[:4, :n].double() - ref).abs().max() / ref.abs().max()))
        print(f"  {title} ({mb:.1f} MB): " + " | ".join(line) + f"  [rel diff {worst:.1e} (fp16 rounding of the "
              f"outputs: ~5e-4), tiled vs float64 {e64:.1e}]", flush=True)
        del mats, tmats, rmats

    print("== draft GEMVs, 8 rows, int8 on tensor cores (d_gemv8tc)", flush=True)
    for title, R, K in (("q/k/v 2560 x 2304", 2560, 2304), ("out 2304 x 1536", 2304, 1536),
                        ("gate/up 9216 x 2304", 9216, 2304), ("down half 2304 x 2304", 2304, 2304)):
        mb = R * K / 1e6
        copies = max(1, int(12 / mb) + 1)
        mats = [w8(R, K) for _ in range(copies)]
        tm = [tile8(W, SC) for W, SC in mats]
        x = torch.randn(8, K + 64, device=dev, generator=g)  # row stride K + 64 (a strided view, as the draft's)
        y = torch.zeros(8, R + 32, device=dev)
        fns = [lambda W=W, SC=SC: ext.d_gemv8tc([W.data_ptr(), SC.data_ptr(), x.data_ptr(), y.data_ptr()],
                                                  [R, K, K + 64, R + 32, 8, 0]) for W, SC in tm]
        fns[0]()
        torch.cuda.synchronize()
        W, SC = mats[0]
        Wt, St = tm[0]
        ref = x[:, :K].half().double() @ deq(W, SC).T
        e64 = float((y[:, :R].double() - ref).abs().max() / ref.abs().max())
        acc_ok = True
        y0 = y[:, :R].clone()
        ext.d_gemv8tc([Wt.data_ptr(), St.data_ptr(), x.data_ptr(), y.data_ptr()], [R, K, K + 64, R + 32, 8, 1])
        torch.cuda.synchronize()
        acc_ok = bool(torch.allclose(y[:, :R], 2 * y0, rtol=1e-6, atol=1e-6))
        us = timed(fns)
        print(f"  {title}: {us:6.1f} us ({mb / us * 1e3:4.0f} GB/s); rel diff vs float64 {e64:.1e}; accumulate "
              f"{'ok' if acc_ok else 'WRONG'}", flush=True)


if __name__ == "__main__":
    main()
