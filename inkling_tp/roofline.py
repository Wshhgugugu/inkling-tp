"""Decode against the T4's limits, in the server's configuration (int8 decode weights, int8 KV caches), both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.roofline MODEL_DIR [DEPTH]

1. Whether the GPUs reach each other directly (P2P), the PCIe topology and clocks; a plain read (torch.sum) as the
   bandwidth reference; the host-memory all-reduce alone: microseconds per call by size (a CUDA graph of 200 calls,
   both ranks), the 4-float case being the handshake alone.
2. The fused single-token step and the verify step for 1-4 tokens, as CUDA graphs after DEPTH (default 2048) cached
   positions: time per step, kernel time by kernel (torch profiler over 5 steps), the idle time between kernels (step
   time minus kernel time), and for the kernels that stream weights or caches the bytes they must read per step and
   the GB/s that means.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .fused import FusedDecoder
from .verify import NTM, VerifyDecoder


def timed(fn, n=50, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def graph_of(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fn()
    torch.cuda.synchronize()
    return g


def kernel_table(replay, n=5):
    """Per kernel name: (ms per step, launches per step) over n replays, largest first."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    dist.barrier()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            replay()
        torch.cuda.synchronize()
    rows = defaultdict(lambda: [0.0, 0])
    for e in prof.key_averages():
        if e.device_type.name != "CUDA" or e.device_time_total <= 0:
            continue
        name = e.key.split("(")[0].replace("void ", "")
        rows[name][0] += e.device_time_total / n / 1e3
        rows[name][1] += e.count / n
    return sorted(rows.items(), key=lambda kv: -kv[1][0])


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    dev = torch.device(f"cuda:{rank}")

    # ---- 1. links, clocks, reference read
    p2p = torch.cuda.can_device_access_peer(rank, 1 - rank)
    say(f"P2P between the GPUs: {p2p}")
    if rank == 0:
        for cmd in (["nvidia-smi", "topo", "-m"],
                    ["nvidia-smi", "--query-gpu=index,name,pcie.link.gen.current,pcie.link.width.current,"
                     "clocks.max.sm,clocks.sm,clocks.mem,power.limit,power.draw,temperature.gpu", "--format=csv"]):
            try:
                print(subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout, flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"{cmd[0]}: {ex}", flush=True)
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=max(8192, depth + 256))
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_roof", gcap=NTM * ((Vl + 255) // 256 * 256))
    from .cuda_ops import attach_p2p
    say(attach_p2p(m, kernels.load(), rank, world))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.empty(256 << 20, dtype=torch.float16, device=dev).normal_(generator=g)
    t = timed(lambda: x.sum(dtype=torch.float32), n=20)
    peak = x.numel() * 2 / t / 1e6
    say(f"plain read (torch.sum of 512 MB fp16): {peak:.0f} GB/s")
    del x

    # ---- all-reduce alone
    for n in (4, 1152, 2304, 4608, 9216):
        v = torch.randn(n, device=dev, generator=g)
        ar = lambda v=v: [m.tp.ar.all_reduce(v) for _ in range(200)]  # noqa: E731
        gr = graph_of(ar)
        ms = timed(gr.replay, n=5, warm=1)
        say(f"host all-reduce of {n:5d} floats: {ms / 200 * 1e3:6.1f} us per call")
        del gr

    # ---- 2. decode steps after `depth` positions
    cfg = m.cfg
    fd = FusedDecoder(m)
    vd = VerifyDecoder(m)
    ids = torch.randint(1000, 150000, (depth,), generator=torch.Generator().manual_seed(1)).tolist()
    m.reset()
    m.prefill(ids, 0, chunk=1024)
    snap = m.snapshot()
    tok_t = torch.full((1,), 1234, dtype=torch.long, device=dev)
    pos_t = torch.full((1,), depth, dtype=torch.long, device=dev)
    g1 = graph_of(lambda: fd.decode(tok_t, pos_t))
    t1 = timed(g1.replay)

    # bytes each kind of kernel must read per step (this rank)
    visits = [m.app_layer(a) for a in range(cfg.n_apps)]  # the layer of each of the 48 layer visits
    q8 = 1 + 2 / 64  # int8 weights with an fp16 scale per 64 inputs
    rows_qkv = 2 * m.nhl * cfg.hd + m.nhl * cfg.d_rel + m.nhl + 2 * m.nkvl * cfg.hd
    b_qkv = len(visits) * rows_qkv * cfg.H * q8
    b_wo = len(visits) * cfg.H * m.nhl * cfg.hd * q8
    b_logits = Vl * cfg.H * q8
    b_router = len(visits) * cfg.E * cfg.H * 2

    def ebytes(lw, which):
        W, S = (lw.W13, lw.S13) if which == 13 else (lw.W2, lw.S2)
        return W[0].numel() * W.element_size() + (S[0].numel() * S.element_size() if S is not None else 0)
    b_gu = sum(cfg.topk * ebytes(m.layers[L], 13) for L in visits)
    b_dn = sum(cfg.topk * ebytes(m.layers[L], 2) for L in visits)
    ring = min(depth + 1, cfg.window + 64)
    kvb_full = (depth + 1) * m.nkvl * (2 * cfg.hd + 4)  # int8 codes + fp16 scales, K and V
    kvb_slide = ring * m.nkvl * 2 * cfg.hd * 2
    b_attn = sum(kvb_full if m.layers[L].full else kvb_slide for L in visits)
    expect = {"gemv8p_kernel": b_qkv + b_logits, "gemv_w8_kernel": b_wo, "gemv_kernel": b_router,
              "moe_gu2_kernel": b_gu, "moe_down2_kernel": b_dn, "attn_decode_kernel": b_attn}
    total = sum(expect.values())
    say(f"\n== bytes per single-token step per GPU: {total / 1e9:.3f} GB (q/k/v+gate+rel+sink {b_qkv / 1e6:.0f} MB, "
        f"wo {b_wo / 1e6:.0f}, logits {b_logits / 1e6:.0f}, router {b_router / 1e6:.0f}, experts gate/up "
        f"{b_gu / 1e6:.0f} + down {b_dn / 1e6:.0f}, attention caches {b_attn / 1e6:.0f}) -> floor at {peak:.0f} GB/s: "
        f"{total / peak / 1e6:.2f} ms")
    rows = kernel_table(g1.replay)
    ksum = sum(r[0] for _, r in rows)
    say(f"== single-token step at depth {depth}: {t1:.2f} ms ({1e3 / t1:.1f} tok/s); kernels {ksum:.2f} ms, idle between "
        f"kernels {t1 - ksum:.2f} ms; {sum(r[1] for _, r in rows):.0f} launches")
    for name, (ms, cnt) in rows[:24]:
        key = next((k for k in expect if name.startswith(k)), None)
        bw = f"  {expect[key] / ms / 1e6:5.0f} GB/s ({expect[key] / ms / 1e6 / peak * 100:3.0f}%)" if key else ""
        say(f"  {ms:7.3f} ms {cnt:5.0f}x {ms / cnt * 1e3:7.1f} us  {name[:58]:58s}{bw}")
    del g1

    # ---- verify steps
    m.restore(snap)
    vd.import_states(depth)
    vd.tok[:NTM].copy_(torch.tensor([1234, 2345, 3456, 4567][:NTM], device=dev))
    vd.pos.fill_(depth)
    for nt in range(1, NTM + 1):
        gv = graph_of(lambda nt=nt: (vd.step(nt), vd.gather(nt)))
        tv = timed(gv.replay)
        uniq = len(set(vd.ids[:nt].flatten().tolist()))
        rows = kernel_table(gv.replay)
        ksum = sum(r[0] for _, r in rows)
        say(f"\n== verify step, {nt} token(s): {tv:.2f} ms ({nt * 1e3 / tv:.1f} tok/s if all kept); kernels {ksum:.2f} ms, "
            f"idle {tv - ksum:.2f} ms; last layer used {uniq} distinct experts of {nt * cfg.topk}")
        for name, (ms, cnt) in rows[:14]:
            say(f"  {ms:7.3f} ms {cnt:5.0f}x {ms / cnt * 1e3:7.1f} us  {name[:70]}")
        del gv
    if rank == 0:
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                              "clocks_throttle_reasons.active", "--format=csv"], capture_output=True, text=True).stdout,
              flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
