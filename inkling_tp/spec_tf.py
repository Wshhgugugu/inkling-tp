"""Teacher-forced comparison of the multi-token verify step with the single-token fused step over a long sequence:
torchrun --nproc_per_node 2 -m inkling_tp.spec_tf MODEL_DIR [N] [NT]

Both run the same tokens (the single-token step's greedy continuation) from the same prompt state; the verify step
takes them NT at a time. Per position: max |logit difference| and whether the argmax agrees, and for disagreeing
positions the single-token step's top-2 margin; also the routed experts of every layer visit at the first position
whose logits differ by more than 0.1 (single-token trace vs verify buffers), to tell expert-selection flips (router
near-ties) from bugs.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .fused import FusedDecoder
from .textio import Tok, render
from .verify import NTM, VerifyDecoder


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    NT = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_tf", gcap=NTM * ((Vl + 255) // 256 * 256))
    from .cuda_ops import attach_p2p
    say(attach_p2p(m, kernels.load(), rank, world))
    if os.environ.get("INKLING_CHECK_W8", "0") == "1":  # as the server runs: int8 decode weights, fp16 freed
        m.enable_w8(drop_fp16=True)
    if os.environ.get("INKLING_CHECK_KV8", "0") == "1":  # int8 KV caches
        m.set_kv8(True)
    vd = VerifyDecoder(m)
    fd = FusedDecoder(m)
    tok = Tok(d)
    text = ("Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. "
            "Include a few test cases.")
    ids = tok.encode(render([{"role": "user", "content": text}], "none"))
    P0 = len(ids)
    m.reset()
    lg = m.prefill(ids, 0)
    snap = m.snapshot()
    tok_t = torch.zeros(1, dtype=torch.long, device="cuda")
    pos_t = torch.zeros(1, dtype=torch.long, device="cuda")
    seq, ref = [int(lg.argmax())], []
    for i in range(N):  # single-token fused greedy, logits of every step
        tok_t.fill_(seq[-1])
        pos_t.fill_(P0 + i)
        out = fd.decode(tok_t, pos_t).float()
        ref.append(out.clone())
        seq.append(int(out.argmax()))
    m.restore(snap)
    vd.import_states(P0)
    got = []
    for a in range(0, N, NT):
        nt = min(NT, N - a)
        vd.tok[:nt] = torch.tensor(seq[a:a + nt], device="cuda")
        vd.pos.fill_(P0 + a)
        vd.step(nt)
        g = vd.gather(nt).float()
        got += [g[u].clone() for u in range(nt)]
    diffs = torch.stack([(x - y).abs().max() for x, y in zip(got, ref)]).cpu()
    agree = [int(x.argmax()) == int(y.argmax()) for x, y in zip(got, ref)]
    q = torch.quantile(diffs, torch.tensor([0.5, 0.9, 0.99]))
    say(f"{N} positions, verify in steps of {NT}: max |dlogit| median {q[0]:.4f}, p90 {q[1]:.4f}, p99 {q[2]:.4f}, "
        f"max {diffs.max():.4f}; argmax agrees at {sum(agree)}/{N}")
    big = [i for i in range(N) if diffs[i] > 0.1]
    say(f"positions with max |dlogit| > 0.1: {big[:30]}")
    for i in [j for j in range(N) if not agree[j]][:8]:
        v, ix = ref[i].topk(2)
        say(f"  argmax differs at {i}: single-token top-2 {ix.tolist()} {[round(float(x), 4) for x in v]}, "
            f"verify took {int(got[i].argmax())} (diff {diffs[i]:.3f})")
    if big:
        # routed experts at the first big position: single-token trace vs verify step run on that token alone
        i = big[0]
        m.restore(snap)
        vd.import_states(P0)
        for a in range(0, i, NT):  # verify state up to position i (as in the run above)
            nt = min(NT, i - a)
            vd.tok[:nt] = torch.tensor(seq[a:a + nt], device="cuda")
            vd.pos.fill_(P0 + a)
            vd.step(nt)
        m.restore(snap)
        for j in range(i):  # single-token state up to position i
            tok_t.fill_(seq[j])
            pos_t.fill_(P0 + j)
            fd.decode(tok_t, pos_t)
        tr = {}
        tok_t.fill_(seq[i])
        pos_t.fill_(P0 + i)
        fd.decode(tok_t, pos_t, trace=tr)
        ids_fd = {k[0]: v.sort().values.tolist() for k, v in tr.items() if k[-1] == "ids"}
        # verify: record ids after each moe op (nt = 1 at position i)
        vd.tok[:1] = torch.tensor([seq[i]], device="cuda")
        vd.pos.fill_(P0 + i)
        ids_vd, app = [], 0
        for name, fn, P, I, D in vd.plan(1):
            fn(P, I) if D is None else fn(P, I, D)
            if name == "moe":
                ids_vd.append(vd.ids[0].sort().values.tolist())
        c = m.cfg  # moe ops run in visit order: layers before the loop end, the loop passes, then the rest
        apps = list(range(c.loop_end)) + list(range(c.n_layers, c.n_apps)) + list(range(c.loop_end, c.n_layers))
        flips = [(a, ids_fd[a], ids_vd[n]) for n, a in enumerate(apps) if n < len(ids_vd) and ids_fd[a] != ids_vd[n]]
        say(f"position {i}: layer visits with different experts: {len(flips)} of {len(apps)}")
        for a, x, y in flips[:4]:
            say(f"  visit {a}: single-token {x} | verify {y}")
    dist.barrier()


if __name__ == "__main__":
    main()
