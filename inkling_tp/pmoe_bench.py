"""Ablations of the prompt MoE kernels on one layer's real NVFP4 expert weights (GPU 0, rank 0's half):
python -m inkling_tp.pmoe_bench MODEL_DIR [T]

Times the gate/up and down kernels as used (VAR 0) and without their tensor work (1), without the dequantization
arithmetic (2), without both (3), and with non-volatile mma asm (4), for uniform and skewed routing; prints the
registers / spills of every kernel (cuobjdump).
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys

import torch

from . import kernels
from .engine import TP, Checkpoint, Cfg, Layer, Model
from .pmoe_cuda import PMOE_BENCH_CPP, PMOE_BENCH_CUDA


def resources(so):
    try:
        out = subprocess.run(["cuobjdump", "--dump-resource-usage", so], capture_output=True, text=True).stdout
    except OSError as e:
        return f"cuobjdump unavailable: {e!r}"
    lines, name = [], None
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("Function"):
            name = ln.split()[1].rstrip(":")
        elif ln.startswith("REG") and name and "pmoe" in name:
            short = name.replace("_Z14pmoe_mm_kernelIL", "mm<").replace("_Z17pmoe_route_kernel", "route")
            lines.append(f"  {short[:40]:40s} {ln[:60]}")
    return "\n".join(lines)


def main():
    d = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    cfg = Cfg.load(d)
    m = Model.__new__(Model)
    m.cfg, m.tp, m.device, m.wdtype = cfg, TP(0, 2), dev, torch.float16
    m.kern = kernels.load()
    ck = Checkpoint(d)
    lw = None
    for L in (6, 7, 0, 1):
        lw = Layer()
        m._load_experts(ck, f"model.llm.layers.{L}.mlp.experts.", lw)
        if lw.efmt == "nvfp4":
            print(f"layer {L}: NVFP4, W13 {tuple(lw.W13.shape)}, W2 {tuple(lw.W2.shape)}", flush=True)
            break
    from torch.utils.cpp_extension import load_inline
    build = os.path.expanduser("~/.cache/inkling_tp_build_pmoebench")
    os.makedirs(build, exist_ok=True)
    ext = load_inline(name="inkling_pmoe_bench", cpp_sources=PMOE_BENCH_CPP, cuda_sources=PMOE_BENCH_CUDA,
                      functions=["pmoe_bench"], build_directory=build,
                      extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=False)
    for so in glob.glob(os.path.join(build, "*.so")):
        print(resources(so), flush=True)
    E, k, H, Il = cfg.E, cfg.topk, cfg.H, lw.W2.shape[1] * 32
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(T, H, device=dev, generator=g).half()
    gum = -torch.log(-torch.log(torch.rand(T, E, device=dev, generator=g)))
    pop = torch.randn(E, device=dev, generator=g) * 0.8
    from .pmoe_cuda import PMOE_BENCH_VARS
    names = {0: "current", 8: "pipe2", 16: "fast dequant", 24: "pipe2 + fast", 9: "pipe2, no mma",
             10: "pipe2, no dequant", 11: "pipe2, neither"}
    nv = len(PMOE_BENCH_VARS)
    for label, idx in (("uniform", gum.topk(k, dim=-1).indices), ("skewed", (gum + pop).topk(k, dim=-1).indices)):
        cnt = torch.bincount(idx.flatten(), minlength=E)
        times, act, y, act2, y2, rows, act3, y3 = ext.pmoe_bench(x, idx.contiguous(), lw.W13, lw.S13, lw.f13, lw.W2,
                                                                 lw.S2, lw.f2, 10)
        r = times.tolist()
        tiles = int(r[-1])
        valid = rows[:tiles * 64] >= 0
        a, a2, yy, yy2 = act[:tiles * 64][valid].float(), act2[:tiles * 64][valid].float(), \
            y[:tiles * 64][valid].float(), y2[:tiles * 64][valid].float()
        fgu, fdn = T * k * 2 * Il * H * 2, T * k * H * Il * 2
        print(f"{label} routing, T {T}: pairs per expert min {cnt.min().item()} max {cnt.max().item()}, "
              f"{tiles} tiles of 64 ({T * k / (tiles * 64) * 100:.0f}% filled); fast dequant vs exact: act rel "
              f"{((a2 - a).norm() / a.norm()).item():.2e}, down rel {((yy2 - yy).norm() / yy.norm()).item():.2e}",
              flush=True)
        a3, yy3 = act3[:tiles * 64][valid].float(), y3[:tiles * 64][valid].float()
        print(f"  v2 vs v1: act max |diff| {(a3 - a).abs().max().item():.3g}, down max |diff| "
              f"{(yy3 - yy).abs().max().item():.3g}", flush=True)
        o = 2 * 2 * nv
        for j, (lab, nw) in enumerate((("v2, 6 warps", 6), ("v2, 12 warps", 12))):
            gu = [r[o + p * 4 + 2 * j] for p in range(2)]
            dn = [r[o + p * 4 + 2 * j + 1] for p in range(2)]
            print(f"  {lab:18s} gate/up {gu[0]:6.3f} / {gu[1]:6.3f} ms ({fgu / min(gu) / 1e9:5.1f} TFLOPS)  "
                  f"down {dn[0]:6.3f} / {dn[1]:6.3f} ms ({fdn / min(dn) / 1e9:5.1f} TFLOPS)", flush=True)
        for v, var in enumerate(PMOE_BENCH_VARS):
            gu = [r[p * 2 * nv + 2 * v] for p in range(2)]
            dn = [r[p * 2 * nv + 2 * v + 1] for p in range(2)]
            print(f"  {names[var]:18s} gate/up {gu[0]:6.3f} / {gu[1]:6.3f} ms ({fgu / min(gu) / 1e9:5.1f} TFLOPS)  "
                  f"down {dn[0]:6.3f} / {dn[1]:6.3f} ms ({fdn / min(dn) / 1e9:5.1f} TFLOPS)", flush=True)


if __name__ == "__main__":
    main()
