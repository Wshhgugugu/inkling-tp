"""Where the server's decode time goes, in its configuration (int8 weights and KV caches, draft model, CUDA graphs),
both GPUs: torchrun --nproc_per_node 2 -m inkling_tp.decode_profile MODEL_DIR [DEPTH [CTX]]
(CTX, default 65536 KV positions: over 32768 the draft's full-attention layer is a ring, as in the server)

1. the server loop itself (serve.Runner.run on both ranks, as serve.main runs it) on a real-text prompt: wall time per
   generated token with the draft length fixed to 0 (greedy and sampled), the plain single-token path, a fixed 3 and
   the adaptive draft length;
2. the speculative cycles (k = 0..3 drafts) and the plain single-token graph, replayed alone (so 1. minus 2. is the
   host's share);
3. kernel timelines of the k = 0 cycle (every server step that does not draft) and the k = 3 cycle on both ranks:
   time per kernel kind, the idle gap before each kind, and for the kernels with an exchange between the GPUs inside
   (pre/post, the draft's post and select, the logits gather) how long one rank waits for the other (per launch,
   the longer of the two ranks' durations minus the shorter);
4. the cycles again with the verify's int8 GEMVs on CUDA cores and on tensor cores (plans recaptured, alternating).
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .verify import NTM

XCHG = ("pre3_kernel", "post3_kernel", "pre_kernel", "post_kernel", "dpost_kernel", "dhead_b_kernel", "ar_kernel")


def short(name):
    n = name.split("(")[0].replace("void ", "")
    return n.split("<")[0]


def timeline(fn, n=3, warm=12):
    """n replays of fn under the profiler: [[(name, start_us, dur_us), ...] per replay] (NCCL excluded). The first
    `warm` replays in the trace are dropped: the GPUs idle (and clock down) while the profiler starts."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(warm + n):
            dist.barrier()
            time.sleep(0.01)  # a clear gap between replays in the trace
            fn()
            torch.cuda.synchronize()
    evs = []
    for e in prof.events():
        if e.device_type.name != "CUDA":
            continue
        nm = short(e.name)
        if nm.startswith("nccl") or "Nccl" in nm:
            continue
        evs.append((nm, float(e.time_range.start), float(e.time_range.end - e.time_range.start)))
    evs.sort(key=lambda x: x[1])
    runs, cur = [], []
    for ev in evs:  # replays are 10 ms apart; kernels within one follow each other within microseconds
        if cur and ev[1] - (cur[-1][1] + cur[-1][2]) > 5000:
            runs.append(cur)
            cur = []
        cur.append(ev)
    if cur:
        runs.append(cur)
    return runs[-n:]


def analyse(title, both, say):
    """both: [runs of rank 0, runs of rank 1]."""
    for r, runs in enumerate(both):
        if not runs:
            say(f"  rank {r}: no kernels traced")
            continue
        nrun = len(runs)
        tot = defaultdict(lambda: [0.0, 0, 0.0])  # name -> [kernel us, launches, gap-before us]
        span = 0.0
        for run in runs:
            span += run[-1][1] + run[-1][2] - run[0][1]
            prev_end = None
            for nm, st, du in run:
                t = tot[nm]
                t[0] += du
                t[1] += 1
                if prev_end is not None:
                    t[2] += max(0.0, st - prev_end)
                prev_end = st + du
        busy = sum(v[0] for v in tot.values()) / nrun
        gaps = sum(v[2] for v in tot.values()) / nrun
        say(f"  rank {r}: span {span / nrun / 1e3:.2f} ms = kernels {busy / 1e3:.2f} ms + gaps {gaps / 1e3:.2f} ms; "
            f"{sum(v[1] for v in tot.values()) / nrun:.0f} kernels")
        rows = sorted(tot.items(), key=lambda kv: -(kv[1][0] + kv[1][2]))
        for nm, (us, cnt, gap) in rows[:22]:
            say(f"    {us / nrun / 1e3:7.3f} ms {cnt / nrun:5.0f}x {us / cnt:7.1f} us   gaps before {gap / nrun / 1e3:6.3f} ms"
                f"  {nm[:60]}")
    # pair launches across ranks (identical graphs): waiting inside the exchange kernels
    r0, r1 = both
    if not r0 or not r1 or len(r0) != len(r1) or any(len(a) != len(b) for a, b in zip(r0, r1)):
        say("  (the two ranks' timelines do not pair up; no wait analysis)")
        return
    wait = defaultdict(lambda: [0.0, 0.0, 0])  # name -> [sum |d0 - d1|, sum min(d0, d1), launches]
    for a, b in zip(r0, r1):
        for (n0, _, d0), (n1, _, d1) in zip(a, b):
            if n0 != n1:
                say("  (kernel order differs between ranks; no wait analysis)")
                return
            if any(n0.startswith(x) for x in XCHG):
                w = wait[n0]
                w[0] += abs(d0 - d1)
                w[1] += min(d0, d1)
                w[2] += 1
    nrun = len(r0)
    for nm, (dw, mn, cnt) in sorted(wait.items(), key=lambda kv: -kv[1][0]):
        say(f"  {nm[:28]:28s} {cnt / nrun:4.0f}x: waiting for the other GPU {dw / nrun / 1e3:6.3f} ms "
            f"({dw / cnt:5.1f} us per launch); the faster rank's own time {mn / nrun / 1e3:6.3f} ms ({mn / cnt:5.1f} us)")


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 65536  # KV positions (> 32768: the draft's full layer in a ring)
    from . import serve
    from .kv_check import text_ids
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096 + 64)
    m.model_dir = d
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_dprof", gcap=NTM * ((Vl + 255) // 256 * 256))
    from .cuda_ops import attach_p2p
    say(attach_p2p(m, kernels.load(), rank, world))  # as the server
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(max(ctx, depth + 4096))
    t0 = time.time()
    runner = serve.Runner(m, rank, world, use_graph=True, chunk=2048, spec_k=NTM - 1, model_dir=d)
    spec = runner.spec
    assert spec is not None, "the draft model is needed (mtp.safetensors)"
    say(f"runner ready in {time.time() - t0:.0f} s; measured cycle costs (ms): "
        + ", ".join(f"k={k} {v:.2f}" for k, v in sorted(spec.cost.items())))

    # ---- 1. the server loop
    base = text_ids(d, depth + 64)
    ids = base[:depth - 1]

    def job(**kw):  # each job extends the prompt by the next text token, so the last prompt's snapshot is reused
        ids.append(base[len(ids)])
        return dict(ids=list(ids), max_tokens=129, seed=1, **kw)

    runner.run(job(temperature=0.0, draft_k=0))  # prefill + warm-up
    configs = [("drafts off (k = 0 cycles), greedy", dict(temperature=0.0, draft_k=0)),
               ("drafts off (k = 0 cycles), T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95, draft_k=0)),
               ("plain single-token path, greedy", dict(temperature=0.0, speculative=False)),
               ("plain single-token path, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95, speculative=False)),
               ("3 drafts every cycle, greedy", dict(temperature=0.0, draft_k=3)),
               ("adaptive drafts, greedy", dict(temperature=0.0)),
               ("adaptive drafts, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95))]
    res = defaultdict(list)
    for rep in range(3):
        for name, kw in configs:
            r = runner.run(job(**kw))
            per = r["predicted_ms"] / max(r["predicted_n"] - 1, 1)
            dr = r.get("draft")
            res[name].append((per, dr))
    say(f"\n== server loop (Runner.run, 128 tokens after a {depth}-token real-text prompt; median of 3):")
    for name, _ in configs:
        v = sorted(res[name], key=lambda x: x[0])[1]
        extra_s = ""
        if v[1]:
            c = v[1]
            extra_s = f"; {c['steps']} cycles, {c['accepted']}/{c['drafted']} drafts kept"
        say(f"  {name:44s} {v[0]:6.2f} ms per token ({1e3 / v[0]:5.1f} tok/s){extra_s}")

    # ---- 2. graphs alone
    pos = len(ids) + 200
    spec.vd.pos.fill_(pos)
    runner.pos_t.fill_(pos)

    def replay_ms(fn, n=40):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n * 1e3

    say("\n== graphs replayed alone, back to back:")
    for rep in range(2):
        row = [f"k={k} {replay_ms(spec.graphs[k].replay):6.2f}" for k in range(spec.kmax + 1)]
        row.append(f"plain step {replay_ms(runner.graph.replay):6.2f}")
        say("  " + ", ".join(row) + " ms")

    # ---- 3. kernel timelines on both ranks
    for title, fn in (("k = 0 cycle", spec.graphs[0].replay), ("k = 3 cycle", spec.graphs[3].replay),
                      ("plain single-token step", runner.graph.replay)):
        runs = timeline(fn)
        both = [None, None]
        dist.all_gather_object(both, runs)
        say(f"\n== {title}: kernel timeline (3 replays)")
        analyse(title, both, say)

    # ---- 4. A/B in this process: the verify's int8 GEMVs on CUDA cores (as before Round 14) vs on tensor cores
    say("\n== cycles replayed alone, int8 GEMVs of the verify step on CUDA cores vs tensor cores (plans recaptured):")
    for rep in range(2):
        for tc, label in ((False, "CUDA cores  "), (True, "tensor cores")):
            spec.vd.tc = tc
            spec.vd.plans, spec.dr.plans = {}, {}
            spec.capture()
            spec.vd.pos.fill_(pos)
            row = [f"k={k} {replay_ms(spec.graphs[k].replay):6.2f}" for k in range(spec.kmax + 1)]
            say(f"  {label}: " + ", ".join(row) + " ms")
    if rank == 0:
        import subprocess
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                              "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
