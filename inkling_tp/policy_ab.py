"""Draft-length policies side by side in the server's decode loop (serve.Runner, server configuration, one process),
both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.policy_ab MODEL_DIR [N_TOKENS] [SEEDS]

Chat prompts of different kinds (sampled at their usual temperatures, math greedy), each generated once per seed with
every variant in turn (the order alternating): the server's policy (specdec.ConfPolicy, one object for the whole run as
in a server: it keeps its tables across requests), variants of it, and fixed draft lengths; tok/s over all of a
prompt's runs and the drafts kept. Server restarts between variants moved the same configuration by 3-6% (round 23),
more than the policies differ: hence one process. Sampled runs give the same distribution for every variant, not the
same tokens (the draft length changes how the random numbers are used), so their rows carry text-to-text noise that
more seeds average out.

Round 23 (6 seeds x 300 tokens, two runs, geometric mean against round 22's KPolicy, which chose the draft length
before the draft ran): ConfPolicy +1.9% / +3.4%, drafting in every cycle +2.2% / +3.5% (zh essay -3.0% / +0.7%),
a switch on the confidences' estimated gain instead of the realized one +4.1% (json -4.5%).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR, attach_p2p
from .engine import TP, Model
from .verify import NTM

PROMPTS = [("zh essay T=1.0", "写一篇大约400字的短文介绍杭州的历史和风景。", 1.0, 1.0),
           ("story T=0.8", "Tell me a short story about a lighthouse keeper who finds a message in a bottle.", 0.8, 0.95),
           ("code T=0.6", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 0.6,
            0.95),
           ("en explain T=0.6", "Explain how a refrigerator works, in about 250 words.", 0.6, 0.95),
           ("math greedy", "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed in m/s? "
            "Show your steps.", 0.0, 1.0),
           ("json T=0.7", "Return only a JSON array of 12 objects with keys id, name, email, city and signup_date for "
            "fictional users.", 0.7, 0.95)]


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    n_tok = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    from . import serve
    from .specdec import ConfPolicy
    from .textio import Tok, render
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    m.model_dir = d
    Vl = m.unembed.shape[0]
    ops = kernels.load()
    m.tp.ar = HostAR(ops, rank, world, "/dev/shm/inkling_ar_pab", gcap=NTM * ((Vl + 255) // 256 * 256))
    say(attach_p2p(m, ops, rank, world, tag="pab"))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(8192)
    runner = serve.Runner(m, rank, world, use_graph=True, chunk=2048, spec_k=NTM - 1, model_dir=d)
    spec = runner.spec
    K = spec.kmax
    say("costs (ms): draft " + f"{spec.dcost:.2f}, verify " + ", ".join(f"{nt}: {v:.2f}" for nt, v in
                                                                         sorted(spec.vcost.items())))
    variants = [("ConfPolicy (the server's)", lambda: ConfPolicy(K, spec.vcost, spec.dcost), {}),
                ("ConfPolicy, drafting every cycle", lambda: ConfPolicy(K, spec.vcost, spec.dcost, probe=1), {}),
                ("3 drafts every cycle", None, {"draft_k": 3}),
                ("drafts off", None, {"draft_k": 0})]
    pols = [mk() if mk is not None else None for _, mk, _ in variants]
    tok = Tok(d)
    res = {}  # (prompt, variant) -> [tokens, ms, kept, drafted]
    for s in range(seeds):
        for pi, (name, text, temp, top_p) in enumerate(PROMPTS):
            ids = tok.encode(render([{"role": "user", "content": text}], "none"))
            order = list(range(len(variants)))
            if (s + pi) % 2:
                order = order[::-1]
            for vi in order:
                if pols[vi] is not None:
                    spec.policy = pols[vi]
                r = runner.run(dict(ids=list(ids), max_tokens=n_tok, temperature=temp, top_p=top_p, seed=1 + s,
                                    **variants[vi][2]))
                dr = r.get("draft") or {}
                acc = res.setdefault((pi, vi), [0, 0.0, 0, 0])
                acc[0] += r["predicted_n"] - 1
                acc[1] += r["predicted_ms"]
                acc[2] += dr.get("accepted", 0)
                acc[3] += dr.get("drafted", 0)
        say(f"seed {s + 1} done")
    if rank != 0:  # (rank 1 does not time its runs)
        dist.barrier()
        return
    say(f"\n== tok/s over {seeds} seeds x {n_tok} tokens per prompt (drafts kept / drafted):")
    say(" " * 18 + "".join(f"{v[0][:32]:>34s}" for v in variants))
    logs = [[] for _ in variants]
    for pi, (name, *_rest) in enumerate(PROMPTS):
        row = f"{name:18s}"
        base = None
        for vi in range(len(variants)):
            t, ms, kept, drafted = res[(pi, vi)]
            ts = t / ms * 1e3
            base = ts if base is None else base
            logs[vi].append(math.log(ts / base))
            row += f"{ts:9.1f} ({kept:5d}/{drafted:5d}) {100 * (ts / base - 1):+5.1f}%"
        say(row)
    say("geometric mean against the first: " + ", ".join(
        f"{variants[vi][0]} {100 * (math.exp(sum(l) / len(l)) - 1):+.2f}%" for vi, l in enumerate(logs)))
    dist.barrier()


if __name__ == "__main__":
    main()
