"""PCIe transfers of a prompt partial sum (2048 tokens, 9.4 MB fp16) between the two T4s, in one process: copy-engine
copies device -> pinned host and back, peer-to-peer copies, one or both directions at once, an exchange through host
memory (whole or in pieces), and the same beside a matmul loop (CUDA events on each stream, so it shows whether the
matmuls or the copies slow down). python -m inkling_tp.pcie_bench
"""
from __future__ import annotations

import time

import torch


def main():
    dev = [torch.device("cuda", 0), torch.device("cuda", 1)]
    n = 2048 * 2304
    mb = n * 2 / 1e6
    g = [torch.randn(n, device=d).half() for d in dev]
    r = [torch.empty(n, device=d, dtype=torch.float16) for d in dev]
    h = [torch.empty(n, dtype=torch.float16).pin_memory() for _ in dev]
    cs = [torch.cuda.Stream(device=d) for d in dev]  # copy streams
    rs = [torch.cuda.Stream(device=d) for d in dev]  # receiving side of peer copies (torch syncs both devices' current
    #                                                  streams around a cross-device copy: keep them off the others)
    print("peer access:", torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0), flush=True)

    def sync():
        for d in dev:
            torch.cuda.synchronize(d)

    def timed(fn, reps=20):
        fn()
        sync()
        t = time.time()
        for _ in range(reps):
            fn()
        sync()
        return (time.time() - t) / reps

    def d2h(which):
        for i in which:
            with torch.cuda.stream(cs[i]):
                h[i].copy_(g[i], non_blocking=True)

    def h2d(which):
        for i in which:
            with torch.cuda.stream(cs[i]):
                r[i].copy_(h[1 - i], non_blocking=True)

    def p2p(which):  # i -> 1 - i on i's copy stream
        for i in which:
            with torch.cuda.stream(cs[i]), torch.cuda.stream(rs[1 - i]):
                r[1 - i].copy_(g[i], non_blocking=True)

    def staged(pieces=1):  # both partials through host memory: each GPU writes its own, then reads the other's
        step = n // pieces
        evs = [[torch.cuda.Event() for _ in range(pieces)] for _ in dev]
        for p in range(pieces):
            sl = slice(p * step, n if p == pieces - 1 else (p + 1) * step)
            for i in (0, 1):
                with torch.cuda.stream(cs[i]):
                    h[i][sl].copy_(g[i][sl], non_blocking=True)
                    evs[i][p].record(cs[i])
        hs = [torch.cuda.Stream(device=d) for d in dev]  # host -> device on a second stream (pipelined)
        for p in range(pieces):
            sl = slice(p * step, n if p == pieces - 1 else (p + 1) * step)
            for i in (0, 1):
                hs[i].wait_event(evs[1 - i][p])
                with torch.cuda.stream(hs[i]):
                    r[i][sl].copy_(h[1 - i][sl], non_blocking=True)
        for i in (0, 1):
            cs[i].wait_stream(hs[i])

    rows = [("device -> host, GPU 0", lambda: d2h([0])), ("device -> host, both GPUs", lambda: d2h([0, 1])),
            ("host -> device, GPU 0", lambda: h2d([0])), ("host -> device, both GPUs", lambda: h2d([0, 1])),
            ("peer to peer 0 -> 1", lambda: p2p([0])), ("peer to peer 1 -> 0", lambda: p2p([1])),
            ("peer to peer, both directions", lambda: p2p([0, 1])),
            ("exchange through host", lambda: staged(1)), ("exchange through host, 4 pieces", lambda: staged(4)),
            ("exchange through host, 8 pieces", lambda: staged(8))]
    for name, fn in rows:
        t = timed(fn)
        print(f"  {name:34s} {t * 1e3:6.2f} ms ({mb / t / 1e3:5.1f} GB/s per copy)", flush=True)

    # beside matmuls on GPU 0 (and GPU 1, the same loop, as both ranks would run)
    a = [torch.randn(4096, 2304, device=d).half() for d in dev]
    w = [torch.randn(2304, 4 * 2304, device=d).half() for d in dev]

    def mm_events(copy_fn):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in dev]
        cev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in dev]
        for i in (0, 1):
            torch.cuda.set_device(dev[i])
            ev[i][0].record()
            cev[i][0].record(cs[i])
        if copy_fn is not None:
            copy_fn()
        for i in (0, 1):
            torch.cuda.set_device(dev[i])
            cev[i][1].record(cs[i])
            for _ in range(4):
                torch.matmul(a[i], w[i])
            ev[i][1].record()
        sync()
        torch.cuda.set_device(dev[0])
        return ev[0][0].elapsed_time(ev[0][1]), cev[0][0].elapsed_time(cev[0][1])

    for name, fn in (("none", None), ("device -> host", lambda: d2h([0, 1])), ("host -> device", lambda: h2d([0, 1])),
                     ("peer to peer", lambda: p2p([0, 1])), ("exchange through host", lambda: staged(1))):
        mm_events(fn)
        res = [mm_events(fn) for _ in range(5)]
        mm_t = sorted(x[0] for x in res)[2]
        cp_t = sorted(x[1] for x in res)[2]
        print(f"  4 matmuls with copies '{name}' in flight: matmuls {mm_t:6.2f} ms, copies {cp_t:6.2f} ms", flush=True)


if __name__ == "__main__":
    main()
