"""How many experts do nt consecutive tokens share? Both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.moe_overlap MODEL_DIR [N_GEN]

The verify step runs every (token, expert) pair of its nt <= 4 tokens; a pair whose expert an earlier token of the same
step also picked reads the same weights again (from L2, if they are still there). This counts the distinct experts
among the 8 * nt picks of every window of nt consecutive tokens, on the model's own greedy continuations of chat
prompts (PROMPTS, N_GEN tokens each, default 256) and on real source code (kv_check.text_ids): the routing of
the whole sequence is recomputed by a prompt pass (Model.moe_part's top-8 picks, every layer visit).
Random picks of 8 of 128 would give 15.5 / 22.3 / 29.1 distinct experts for nt = 2 / 3 / 4.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR, attach_p2p
from .engine import TP, Model
from .verify import NTM

PROMPTS = [("zh essay T=1.0", "写一篇大约400字的短文介绍杭州的历史和风景。", 1.0),
           ("code T=0.6", "Write a Python function that merges two sorted lists, with a docstring and three tests.", 0.6),
           ("math greedy", "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed in m/s? "
            "Show your steps.", 0.0),
           ("en explain T=0.6", "Explain how a refrigerator works, in about 250 words.", 0.6),
           ("json T=0.7", "Return only a JSON array of 12 objects with keys id, name, email, city and signup_date for "
            "fictional users.", 0.7)]


def window_stats(picks, lo, hi):
    """picks: [visits][T, 8] (CPU int64); windows of nt tokens starting in [lo, hi - nt]: mean distinct count per nt,
    per-visit means (min, max), and the share of pairs whose expert an earlier token of the window had."""
    out = {}
    for nt in (2, 3, 4):
        per_visit = []
        for p in picks:
            p = p[lo:hi]
            if p.shape[0] < nt:
                continue
            w = p.unfold(0, nt, 1)  # [n_windows, 8, nt]
            w = w.permute(0, 2, 1).reshape(w.shape[0], -1)  # [n_windows, nt * 8]
            s = torch.sort(w, dim=1).values
            distinct = 1 + (s[:, 1:] != s[:, :-1]).sum(1)
            per_visit.append(distinct.float().mean().item())
        if per_visit:
            mean = sum(per_visit) / len(per_visit)
            out[nt] = (mean, min(per_visit), max(per_visit), 1 - mean / (8 * nt))
    return out


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    from . import serve
    from .kv_check import text_ids
    from .textio import Tok, render
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    m.model_dir = d
    Vl = m.unembed.shape[0]
    ops = kernels.load()
    m.tp.ar = HostAR(ops, rank, world, "/dev/shm/inkling_ar_movl", gcap=NTM * ((Vl + 255) // 256 * 256))
    say(attach_p2p(m, ops, rank, world, tag="movl"))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(8192)
    runner = serve.Runner(m, rank, world, use_graph=True, chunk=2048, spec_k=NTM - 1, model_dir=d)
    tok = Tok(d)

    log = []
    orig = m.moe_part

    def hooked(lw, x, idx, wts):
        log.append(idx.detach().to("cpu", torch.int64))
        return orig(lw, x, idx, wts)

    def routing(ids):
        """[visits][T, 8] top-8 picks of every layer visit for the sequence ids (one prompt pass from position 0)."""
        log.clear()
        m.moe_part = hooked
        try:
            m.reset()
            m.prefill(list(ids), 0, chunk=len(ids))
        finally:
            m.moe_part = orig
            runner.processed, runner.proc_keys, runner.snap, runner.rings_live = [], [], None, False
        n = m.cfg.n_apps
        assert len(log) == n, f"{len(log)} expert calls for {n} layer visits"
        return [t.clone() for t in log]

    cases = []
    for title, text, temp in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}]))
        got = []
        runner.run(dict(ids=list(ids), max_tokens=n_gen, seed=1, temperature=0.0, draft_k=0), emit=got.append)
        box = [got]  # (only rank 0 emits: both ranks must run the same sequence)
        dist.broadcast_object_list(box, 0)
        got = box[0]
        cases.append((f"{title.split(' T=')[0].split(' greedy')[0]} (greedy continuation)", list(ids) + got,
                      len(ids), len(ids) + len(got)))
    code = text_ids(d, 2048)
    cases.append(("Python source (torch)", code, 64, len(code)))

    say(f"\n== distinct experts among the 8 x nt picks of nt consecutive tokens (mean over windows and the "
        f"{m.cfg.n_apps} layer visits; per-visit min-max; share of repeated picks)")
    say("   random picks: nt=2 15.5 (3%), nt=3 22.3 (7%), nt=4 29.1 (9%)")
    tot = defaultdict(list)
    for title, ids, lo, hi in cases:
        st = window_stats(routing(ids), lo, hi)
        row = []
        for nt in (2, 3, 4):
            mean, mn, mx, rep = st[nt]
            tot[nt].append(mean)
            row.append(f"nt={nt} {mean:5.1f} ({mn:4.1f}-{mx:4.1f}; {rep * 100:3.0f}%)")
        say(f"  {title:40s} {hi - lo:5d} tokens: " + "   ".join(row))
    say("  mean of the cases: " + ", ".join(f"nt={nt} {sum(v) / len(v):5.1f}" for nt, v in sorted(tot.items())))
    dist.barrier()


if __name__ == "__main__":
    main()
