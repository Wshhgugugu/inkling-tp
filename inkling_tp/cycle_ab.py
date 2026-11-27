"""Variants of the verify step's plans side by side in the server's configuration (int8 weights and KV caches, draft
model, CUDA graphs), both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.cycle_ab MODEL_DIR [ROUNDS]

A variant is a set of VerifyDecoder attributes, or the draft model's ("dr." names): VARIANT_SETS, picked by
$INKLING_AB_SET (default moe_tc: the experts on tensor cores by token count, VerifyDecoder.moe_ddn). $INKLING_AB_CTX
(default 16384; nb.cycle_ab passes 65536) sizes the KV caches: over 32768 the draft's full-attention layer is a ring,
as in the server. During 2., rank 0 samples both GPUs' board power and SM clock (nvidia-smi every 50 ms): the T4s decode at their power cap, so
less work per cycle shows up as a higher clock. Each variant's cycle graphs (k = 0..3) are captured once.
1. outputs: the k = 0 and k = 3 cycles on the same states, every variant against the first (identical where the
   variants compute the same arithmetic, else the largest logit difference and whether the decisions agree);
2. the cycles replayed alone, variants interleaved (ROUNDS rounds, default 7; median), ms for k = 0 / 1 / 2 / 3;
3. the server loop (serve.Runner.run, 128 tokens of a real-text continuation after a full prompt pass, the same prompt
   for both variants in a round; median of 3), the first variant against the one with the best k = 0 + k = 3 sum.
The replays of 1-2 write cache slots past the prompt that alias positions inside the sliding windows (rings of
window + 64 positions), so every server-loop run starts from a full prompt pass.
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR, attach_p2p
from .engine import TP, Model
from .verify import NTM

VARIANT_SETS = {  # $INKLING_AB_SET picks one (nb.cycle_ab(vset=...)); the first variant of a set is the reference
    "moe_tc": [("CUDA-core experts", dict(moe_ddn=[0, 0, 0, 0])),
               ("tensor-core experts from 2 tokens", dict(moe_ddn=[0, 24, 24, 24])),
               ("tensor-core experts from 3 tokens", dict(moe_ddn=[0, 0, 24, 24]))],
    "draft_sample": [("argmax drafts", {"dr.sample": 0}),
                     ("sampled drafts", {"dr.sample": 1})],
    "draft_f4": [("draft logits from int8 weights", {"dr.f4": 0}),
                 ("draft logits from NVFP4 weights", {"dr.f4": 1}),
                 ("NVFP4, best 16 rescored from int8", {"dr.f4": 2})],
    "attn_ns": [("attention splits 10 / 10", dict(attn_ns={True: 10, False: 10})),
                ("attention splits 20 / 17", dict(attn_ns={True: 20, False: 17}))],
    "ring_skip": [("draft scans every ring chunk", {"dr.ring_skip": 0}),
                  ("draft skips dead ring chunks", {"dr.ring_skip": 1})],
}
VARIANTS = VARIANT_SETS[os.environ.get("INKLING_AB_SET", "moe_tc")]
CTX = int(os.environ.get("INKLING_AB_CTX", "16384"))  # KV cache positions; > 32768 puts the draft's full layer in a ring


class PowerLog:
    """nvidia-smi samples of every GPU's board power and SM clock every period_ms, stamped on arrival: mean(windows)
    averages the samples inside the given (t0, t1) windows -> [(W, MHz) per GPU], or None without samples."""

    def __init__(self, period_ms=50):
        import subprocess
        import threading
        self.rows = []
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,power.draw,clocks.sm",
                                       "--format=csv,noheader,nounits", "-lms", str(period_ms)],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            self.p = None
            return
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def _read(self):
        for line in self.p.stdout:
            t = time.time()
            try:
                i, w, c = (float(x) for x in line.split(","))
            except ValueError:
                continue
            self.rows.append((t, int(i), w, c))

    def mean(self, windows):
        acc = defaultdict(list)
        for t, i, w, c in list(self.rows):
            if any(t0 <= t <= t1 for t0, t1 in windows):
                acc[i].append((w, c))
        if not acc:
            return None
        return [(sum(w for w, _ in acc[i]) / len(acc[i]), sum(c for _, c in acc[i]) / len(acc[i])) for i in sorted(acc)]

    def close(self):
        if self.p is not None:
            self.p.terminate()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    depth = int(os.environ.get("INKLING_AB_DEPTH", "2048"))  # prompt tokens before the cycles
    loop = os.environ.get("INKLING_AB_LOOP", "1") != "0"  # 0: skip the server loop (long prompts)
    from . import serve
    from .kv_check import text_ids
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=depth + 4096 + 64)
    m.model_dir = d
    Vl = m.unembed.shape[0]
    ops = kernels.load()
    m.tp.ar = HostAR(ops, rank, world, "/dev/shm/inkling_ar_cyab", gcap=NTM * ((Vl + 255) // 256 * 256))
    say(attach_p2p(m, ops, rank, world, tag="cyab"))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(max(CTX, depth + 4096))
    runner = serve.Runner(m, rank, world, use_graph=True, chunk=2048, spec_k=NTM - 1, model_dir=d)
    spec = runner.spec
    vd = spec.vd

    saved = {}
    for name, attrs in VARIANTS:  # (before the prompt: the capture warm-up writes positions 0..3)
        for a, v in attrs.items():  # "dr.x": the draft model's attribute x, else the verify decoder's
            setattr(spec.dr, a[3:], v) if a.startswith("dr.") else setattr(vd, a, v)
        vd.plans, spec.dr.plans = {}, {}
        spec.capture()
        saved[name] = spec.state()
        say(f"{name:34s} cycle costs " + ", ".join(f"k={k} {v:.2f}" for k, v in sorted(spec.cost.items())) + " ms")

    def use(name):
        spec.use(saved[name])

    base = text_ids(d, depth + 64)
    ids = base[:depth - 1]

    def job(grow=True, **kw):
        if grow:
            ids.append(base[len(ids)])
        runner.processed, runner.proc_keys, runner.snap, runner.rings_live = [], [], None, False  # full prompt pass
        return dict(ids=list(ids), max_tokens=int(os.environ.get("INKLING_AB_TOKENS", "129")), seed=1, **kw)

    first = VARIANTS[0][0]
    use(first)
    runner.run(job(temperature=0.0, draft_k=0))  # prefill + warm-up

    # ---- 1. outputs on the same states
    pos = len(ids) + 300
    say(f"\n== logits and decisions of the cycles on the same states, every variant against '{first}':")
    bad = 0
    for k in (0, 3):
        for anchor in (base[5], base[77], base[300]):
            ref = None
            for name, _ in VARIANTS:
                use(name)
                vd.tok[0] = anchor
                vd.pos.fill_(pos)
                spec.graphs[k].replay()
                torch.cuda.synchronize()
                got = (spec.outs[k].float().clone(), vd.tok[:k + 1].tolist(), int(vd.pos[0]))
                if ref is None:
                    ref = got
                elif not (torch.equal(got[0], ref[0]) and got[1:] == ref[1:]):
                    bad += 1
                    say(f"  k={k} anchor {anchor}: {name} differs (max |d| "
                        f"{float((got[0] - ref[0]).abs().max()):.3g}, tokens {got[1]} vs {ref[1]})")
    say(f"  {'all identical' if bad == 0 else f'{bad} differences'}")

    # ---- 2. cycles alone (rank 0 samples both GPUs' board power and SM clock meanwhile)
    plog = PowerLog() if rank == 0 else None
    windows = defaultdict(list)

    def replay_ms(fn, n=40):
        vd.pos.fill_(pos)
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        t1 = time.time()
        return (t1 - t) / n * 1e3, (t, t1)

    res = defaultdict(list)
    names = [v[0] for v in VARIANTS]
    for rep in range(rounds):
        for name in (names if rep % 2 == 0 else names[::-1]):
            use(name)
            for k in range(spec.kmax + 1):
                ms, w = replay_ms(saved[name]["graphs"][k].replay)
                res[(name, k)].append(ms)
                windows[(name, k)].append(w)
    say(f"\n== cycles replayed alone (median of {rounds}, variants interleaved), ms for k = 0 / 1 / 2 / 3 drafts:")
    med = {key: sorted(v)[len(v) // 2] for key, v in res.items()}
    for name in names:
        row = " / ".join(f"{med[(name, k)]:6.2f}" for k in range(spec.kmax + 1))
        dd = " / ".join(f"{med[(name, k)] - med[(first, k)]:+5.2f}" for k in range(spec.kmax + 1))
        say(f"  {name:34s} {row}   ({dd})")
    best = min(names[1:], key=lambda n: med[(n, 0)] + med[(n, 3)])
    say(f"  best by k=0 + k=3: {best}")
    if plog is not None:
        say("  board power (W) and SM clock (MHz) during those replays, GPU 0 | GPU 1 (nvidia-smi every 50 ms):")
        for name in names:
            row = []
            for k in range(spec.kmax + 1):
                st = plog.mean(windows[(name, k)])
                row.append(f"k={k} " + " | ".join(f"{w:4.1f} W {c:5.0f}" for w, c in st) if st else f"k={k} -")
            say(f"  {name:34s} " + "; ".join(row))
        plog.close()

    if not loop:
        dist.barrier()
        return
    # ---- 3. the server loop: the first variant against the best
    configs = [("drafts off, greedy", dict(temperature=0.0, draft_k=0)),
               ("3 drafts every cycle, greedy", dict(temperature=0.0, draft_k=3)),
               ("adaptive drafts, greedy", dict(temperature=0.0)),
               ("adaptive drafts, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95))]
    if os.environ.get("INKLING_AB_SET") == "draft_sample":  # (sampling: where the drafts' kind matters)
        configs = [("drafts off, T=1.0", dict(temperature=1.0, draft_k=0)),
                   ("1 draft every cycle, T=1.0", dict(temperature=1.0, draft_k=1)),
                   ("adaptive drafts, T=1.0", dict(temperature=1.0)),
                   ("3 drafts every cycle, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95, draft_k=3)),
                   ("adaptive drafts, T=0.7 top_p=0.95", dict(temperature=0.7, top_p=0.95)),
                   ("adaptive drafts, T=0.6 top_p=0.95", dict(temperature=0.6, top_p=0.95))]
    loop = defaultdict(list)
    nloop = int(os.environ.get("INKLING_AB_LOOPN", "3"))  # server-loop rounds (median)
    for rep in range(nloop):
        ids.append(base[len(ids)])  # (one prompt per round, the same for both variants: the same text)
        for name in ((first, best) if rep % 2 == 0 else (best, first)):
            use(name)
            for cname, kw in configs:
                r = runner.run(job(grow=False, **kw))
                dr = r.get("draft") or {}
                loop[(name, cname)].append((r["predicted_ms"] / max(r["predicted_n"] - 1, 1), dr.get("accepted", 0),
                                            dr.get("drafted", 0)))
    ntok = int(os.environ.get("INKLING_AB_TOKENS", "129")) - 1
    say(f"\n== server loop (Runner.run, {ntok} tokens after a full prompt pass; median of {nloop}, variants interleaved), "
        "ms per token (tok/s; drafts kept):")
    for cname, _ in configs:
        (a, ka, da), (b, kb, db) = sorted(loop[(first, cname)])[nloop // 2], sorted(loop[(best, cname)])[nloop // 2]
        say(f"  {cname:36s} {first}: {a:6.2f} ({1e3 / a:5.1f}; {ka}/{da})   {best}: {b:6.2f} ({1e3 / b:5.1f}; "
            f"{kb}/{db})")
    use(first)
    if rank == 0:
        import subprocess
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                              "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
