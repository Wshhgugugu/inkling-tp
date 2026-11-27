"""The verify step's latency-bound kernels (spec_cuda pre3 / post3 / gates3) in the server's configuration (int8
weights and KV caches, draft model, CUDA graphs), both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.pp_bench MODEL_DIR [DEPTH]

With peer access the peer-to-peer inbox and the host-memory inbox are compared (outputs identical expected); without
it the host-memory inbox runs alone.
1. outputs of the k = 0 and k = 3 cycles on the same states through each inbox;
2. the cycles k = 0..3 replayed alone (inboxes interleaved);
3. kernel timelines (torch.profiler) of the k = 0 and k = 3 cycles (decode_profile.analyse);
4. probe: %globaltimer stamps at phase boundaries inside the latency-bound kernels of the k = 0 and k = 3 cycles
   (spec_cuda PRB), medians per launch kind, microseconds after the kernel's first stamp;
5. the server loop (serve.Runner.run) per token: drafts off, 3 drafts, adaptive drafts (greedy and sampled).
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR, HostInbox, attach_p2p
from .engine import TP, Model
from .verify import NTM

# phase names per kernel family (stamp index -> label)
PHASES = {
    "pre": {10: "stats start", 11: "stats summed", 1: "stats reduced", 2: "all-reduce in", 3: "x written",
            4: "late partials", 5: "coefficients", 6: "norm partials", 7: "end"},
    "post": {10: "stats start", 11: "stats summed", 1: "stats reduced", 2: "all-reduce in", 3: "resid written",
             4: "late partials", 5: "coefficients", 6: "norm partials", 7: "end", 8: "router block in",
             9: "router block end"},
    "gates": {1: "g1 staged", 2: "g1 done", 3: "g2 in", 4: "g2 saw g1", 5: "g2 partials/barrier", 6: "g2 end / norm in",
              7: "last block end", 8: "router block in", 9: "router block end"},
}


def family(kind):
    return "pre" if kind.startswith("pre") else ("post" if kind.startswith("post") else "gates")


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    from . import serve
    from .decode_profile import analyse, timeline
    from .kv_check import text_ids
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096 + 64)
    m.model_dir = d
    Vl = m.unembed.shape[0]
    ops = kernels.load()
    ext = ops.ext
    m.tp.ar = HostAR(ops, rank, world, "/dev/shm/inkling_ar_ppb2", gcap=NTM * ((Vl + 255) // 256 * 256))
    say(attach_p2p(m, ops, rank, world, tag="ppb"))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(max(16384, depth + 4096))
    runner = serve.Runner(m, rank, world, use_graph=True, chunk=2048, spec_k=NTM - 1, model_dir=d)
    spec = runner.spec
    vd = spec.vd
    p2p = m.tp.p2p
    probe = torch.zeros(4 * 512 * 32, dtype=torch.int64, device=dev)
    ext.tprobe_set(probe.data_ptr())

    # variants: (name, inbox, probe)
    main_v = ["peer to peer" if not p2p.host else "host inbox"]
    variants = [(main_v[0], p2p, False)]
    if not p2p.host:
        main_v.append("host inbox")
        variants.append(("host inbox", HostInbox(ops, rank, world, "/dev/shm/inkling_ll_ppb2"), False))
    variants += [(f"{n} + probe", ib, True) for n, ib, _ in list(variants)]
    saved = {}
    for name, inbox, prb in variants:  # (before the prompt: the capture warm-up writes positions 0..3)
        vd.probe = probe if prb else None
        vd.set_p2p(inbox)  # (clears the plans)
        spec.capture()
        saved[name] = (spec.state(), dict(vd.probe_meta) if prb else None)
        say(f"{name}: cycle costs " + ", ".join(f"k={k} {v:.2f}" for k, v in sorted(spec.cost.items())) + " ms")
    vd.probe = None

    def use(name):
        spec.use(saved[name][0])

    base = text_ids(d, depth + 64)
    ids = base[:depth - 1]

    def job(**kw):
        ids.append(base[len(ids)])
        return dict(ids=list(ids), max_tokens=129, seed=1, **kw)

    use(main_v[0])
    runner.run(job(temperature=0.0, draft_k=0))  # prefill + warm-up

    # ---- 1. outputs on the same states
    pos = len(ids) + 300
    if len(main_v) > 1:
        say("\n== logits of the cycles on the same states, peer to peer against the host inbox (identical expected):")
        for k in (0, 3):
            for anchor in (base[5], base[77], base[300]):
                got = []
                for name in main_v:
                    use(name)
                    vd.tok[0] = anchor
                    vd.pos.fill_(pos)
                    spec.graphs[k].replay()
                    torch.cuda.synchronize()
                    got.append((spec.outs[k].float().clone(), vd.tok[:k + 1].tolist()))
                (a_, ta), (b_, tb) = got
                say(f"  k={k} anchor {anchor}: identical {torch.equal(a_, b_) and ta == tb}")

    # ---- 2. cycles alone
    vd.pos.fill_(pos)

    def replay_ms(fn, n=30):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n * 1e3

    res = defaultdict(list)
    for rep in range(4):
        for name in (main_v if rep % 2 == 0 else main_v[::-1]):
            for k in range(spec.kmax + 1):
                res[(name, k)].append(replay_ms(saved[name][0]["graphs"][k].replay))
    say("\n== cycles replayed alone (median of 4, kernel sets interleaved), ms for k = 0 / 1 / 2 / 3 drafts:")
    for name in main_v:
        say(f"  {name:22s} " + " / ".join(f"{sorted(res[(name, k)])[2]:6.2f}" for k in range(spec.kmax + 1)))

    # ---- 3. kernel timelines
    for name in main_v:
        for k in (0, 3):
            vd.pos.fill_(pos)
            runs = timeline(saved[name][0]["graphs"][k].replay)
            both = [None, None]
            dist.all_gather_object(both, runs)
            say(f"\n== {name}, k = {k} cycle: kernel timeline (3 replays)")
            analyse(f"{name} k={k}", both, say)

    # ---- 4. probe stamps
    for name in [f"{n} + probe" for n in main_v]:
        meta = saved[name][1]
        for k in (0, 3):
            nt = k + 1
            per = defaultdict(lambda: defaultdict(list))  # kind -> phase -> [us after the first stamp]
            clk = defaultdict(list)
            for rep in range(6):
                vd.pos.fill_(pos)
                probe.zero_()
                saved[name][0]["graphs"][k].replay()
                torch.cuda.synchronize()
                if rep < 2:
                    continue  # (warm-up)
                st = probe.view(-1, 32).cpu()
                for ts, kind, L, app in meta[nt]:
                    row = st[ts]
                    g = row[0::2]
                    c = row[1::2]
                    t0 = int(g[0]) if family(kind) != "gates" else int(g[0] or g[3])
                    if t0 == 0:
                        continue
                    for ph in range(1, 16):
                        if int(g[ph]) != 0:
                            per[kind][ph].append((int(g[ph]) - t0) / 1e3)
                    if family(kind) != "gates" and int(g[7]) and int(c[7]) and int(g[7]) > int(g[0]):
                        clk[kind].append((int(c[7]) - int(c[0])) / (int(g[7]) - int(g[0])) * 1e3)
            say(f"\n== probe: {name}, k = {k} (nt = {nt}): us after the kernel's first stamp, median over launches "
                f"and 4 replays (rank {rank})")
            for kind in sorted(per):
                fam = PHASES[family(kind)]
                n = len(per[kind].get(min(per[kind]), [])) // 4 if per[kind] else 0
                cells = []
                for ph in sorted(per[kind]):
                    v = sorted(per[kind][ph])
                    cells.append(f"{fam.get(ph, ph)} {v[len(v) // 2]:6.1f}")
                mhz = sorted(clk[kind])[len(clk[kind]) // 2] if clk[kind] else 0.0
                say(f"  {kind:10s} {n:3d}x: " + " | ".join(cells) + (f"  [SM {mhz:.0f} MHz]" if mhz else ""))

    # ---- 5. the server loop
    configs = [("drafts off, greedy", dict(temperature=0.0, draft_k=0)),
               ("3 drafts every cycle, greedy", dict(temperature=0.0, draft_k=3)),
               ("adaptive drafts, greedy", dict(temperature=0.0)),
               ("adaptive drafts, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95)),
               ("drafts off, T=1.0", dict(temperature=1.0, draft_k=0))]
    loop = defaultdict(list)
    use(main_v[0])
    for rep in range(3):
        for cname, kw in configs:
            r = runner.run(job(**kw))
            dr = r.get("draft") or {}
            loop[cname].append((r["predicted_ms"] / max(r["predicted_n"] - 1, 1), dr.get("accepted", 0),
                                dr.get("drafted", 0)))
    say(f"\n== server loop ({main_v[0]}; Runner.run, 128 tokens of a real-text continuation; median of 3), ms per "
        "token (tok/s):")
    for cname, _ in configs:
        v, acc, dra = sorted(loop[cname])[1]
        say(f"  {cname:36s} {v:6.2f} ({1e3 / v:5.1f} tok/s)" + (f", {acc}/{dra} drafts kept" if dra else ""))
    ext.tprobe_set(0)
    if rank == 0:
        import subprocess
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                              "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
