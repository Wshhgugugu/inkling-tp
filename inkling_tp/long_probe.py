"""How far could the drafts go? On the real model (both GPUs, server weight configuration):
torchrun --nproc_per_node 2 -m inkling_tp.long_probe MODEL_DIR [N_TOKENS]

The draft model drafts a block of 8 rows (the anchor and 7 masks); the server verifies at most 3 drafts (verify.NTM =
4 tokens). Here every greedy cycle on chat prompts drafts 7 tokens (draft_tp.draft_plan(7), the server's draft head)
and the verify step runs twice, the anchor with drafts 1-3, then drafts 4-7, so the target's verdict on all 7 is known
(the generation goes on from the first rejection, as a decision would). Recorded per position: the draft's confidence
(draft_cuda dhead_c) and whether the target keeps the draft. Then:
1. acceptance by position, given the drafts before it kept, and by confidence for positions 4-7;
2. tokens per second simulated with specdec.ConfPolicy: up to 3 drafts (the server), up to 7, and "draft 3, then 4
   more only when the policy would verify all 3". The verify step of 5-8 tokens does not exist: it is costed by
   extrapolating the measured graphs, V(nt) = V(4) + (nt - 4) (V(4) - V(3)).
Round 24 built that step (spec_cuda with 8 tokens; the experts, gates and attention in two launches past 4) and the
two-stage draft: 5-8 tokens cost 31.3 / 36.3 / 37.7 / 42.5 ms against 24.1 for 4 (the extrapolation: ~3 ms per token),
and in the server loop (policy_ab) the policy with up to 7 drafts came out 0.5% behind the one with up to 3, where
this simulation had promised +3.7% even at those costs. Removed again (CHANGES.md, round 24).
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .draft_tp import DraftTP
from .engine import TP, Model
from .specdec import ConfPolicy, SpecDecoder
from .textio import EOS, Tok, render
from .verify import NTM

PROMPTS = [("写一篇大约400字的短文介绍杭州的历史和风景。", "none"),
           ("Explain how a refrigerator works, in about 250 words.", "none"),
           ("Write a Python function that merges two sorted lists, with a docstring and three tests.", "none"),
           ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
           ("Tell me a short story about a lighthouse keeper who finds a message in a bottle.", "none"),
           ("Give me a JSON object describing three fictional employees with name, age, role and skills.", "none"),
           ("A train travels 120 km in 1.5 hours. What is its average speed in m/s? Show your steps.", "low"),
           ("Explain how a hash map handles collisions, with a short example in JSON of buckets.", "none")]
K = 7


def simulate(confs, bits, pids, V, D3, D7, say):
    """Greedy cycles: confs / bits [n][7], pids [n]; V {nt: ms} for nt = 1..8."""
    n_p = max(pids) + 1

    def lead(b, k):
        a = 0
        while a < k and b[a]:
            a += 1
        return a

    def run(mode):
        tok, ms, per, hist = 0.0, 0.0, [[0.0, 0.0] for _ in range(n_p)], [0] * 9
        kmax = 3 if mode == "3" else 7
        pol = ConfPolicy(kmax, {nt: V[nt] for nt in range(1, kmax + 2)}, D3 if mode == "3" else D7)
        for i in range(n_p):
            pol.reset(False)
            for c, (cf, b, pid) in enumerate(zip(confs, bits, pids)):
                if pid != i:
                    continue
                if pol.draft_now():
                    if mode == "3":
                        nt, cost = pol.choose(cf[:3]), None
                    elif mode == "7":
                        nt, cost = pol.choose(cf), None
                    else:  # draft 3; the other 4 only when the first three would all be verified
                        nt = pol.choose(cf[:3] + [0.0] * 4)
                        cost = D3 + V[nt]
                        if nt == 4:
                            nt, cost = pol.choose(cf), None
                    a = lead(b, nt - 1)
                    pol.observe(nt, a, cf[:kmax])
                    t = 1 + a
                    m = cost if cost is not None else (D3 if mode == "3" else D7) + V[nt]
                    hist[nt] += 1
                else:
                    pol.observe(1, 0, None)
                    t, m = 1.0, V[1]
                    hist[0] += 1
                tok += t
                ms += m
                per[i][0] += t
                per[i][1] += m
        return tok / ms * 1e3, [a / b * 1e3 for a, b in per], hist

    for name, mode in (("ConfPolicy, up to 3 drafts (the server)", "3"), ("ConfPolicy, up to 7 drafts", "7"),
                       ("draft 3, 4 more when all 3 would be verified", "3+4")):
        v, per, hist = run(mode)
        say(f"  {name:48s} {v:6.1f} tok/s   per prompt " + " ".join(f"{x:6.1f}" for x in per) +
            f"   cycles plain / nt 1..8: {hist}")


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    depth = 2048
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=depth + 4096)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_lgp", gcap=NTM * ((Vl + 255) // 256 * 256))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(depth + 4096)
    spec = SpecDecoder(m, d, k=3, use_graph=True)
    dr, vd = spec.dr, spec.vd
    vd.decide.set(0.0, 1.0, 0, 1)
    spec.capture()  # the server's graphs: the 3-token draft, the verify step for 1..4 tokens
    tok8 = torch.zeros(8, dtype=torch.int64, device=dev)  # (the 7 drafts: vd.tok has room for 3)
    dr.out, dr.plans = tok8, {}
    plan7 = dr.draft_plan(K)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        DraftTP.run(plan7)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g7 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g7, capture_error_mode="thread_local"):
        DraftTP.run(plan7)
    torch.cuda.synchronize()

    # ---- 1. greedy cycles of 7 drafts, every draft judged
    tok = Tok(d)
    confs, bits, pids = [], [], []
    for pi, (text, effort) in enumerate(PROMPTS):
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        P0 = len(ids)
        m.reset()
        m.tap_log, m.tap_visits = dr.inject_prompt, spec.visits
        lg = m.prefill(ids, 0)
        m.tap_log = None
        vd.import_states(P0)
        anchor, p, out, cyc = int(lg.argmax()), P0, [int(lg.argmax())], 0
        while len(out) < N and out[-1] != EOS:
            vd.tok[0] = anchor
            vd.pos.fill_(p)
            DraftTP.run(plan7)
            torch.cuda.synchronize()
            drafts, cf = tok8[1:K + 1].tolist(), dr.conf_h[:K].tolist()
            tgt = []
            for half in range(2):  # anchor + drafts 1-3 at p .. p + 3, then drafts 4-7 at p + 4 .. p + 7
                row = [anchor] + drafts[:3] if half == 0 else drafts[3:7]
                vd.tok[:4].copy_(torch.tensor(row, dtype=torch.int64, device=dev))
                vd.pos.fill_(p + 4 * half)
                vd.step(4)
                tgt += vd.gather(4).argmax(-1).tolist()
                DraftTP.run(dr.inject_plan(4))
            b = [int(tgt[j] == drafts[j]) for j in range(K)]
            a = 0
            while a < K and b[a]:
                a += 1
            out += drafts[:a] + [tgt[a]]
            anchor, p = tgt[a], p + a + 1
            confs.append(cf)
            bits.append(b)
            pids.append(pi)
            cyc += 1
        say(f"{text[:40]!r}: {len(out)} tokens, {cyc} cycles")

    # ---- 2. costs at ~2k depth: the server's graphs, and the 7-token draft
    from .kv_check import text_ids
    ids = text_ids(d, depth)
    m.reset()
    m.tap_log, m.tap_visits = dr.inject_prompt, spec.visits
    lg = m.prefill(ids, 0)
    m.tap_log = None
    vd.import_states(depth)

    def ms_of(fn, n=20):
        vd.tok[0] = int(lg.argmax())
        vd.pos.fill_(depth)
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n * 1e3

    cases = [("draft 3", spec.gd.replay), ("draft 7", g7.replay)] + \
        [(f"verify {nt}", spec.gv[nt].replay) for nt in range(1, NTM + 1)]
    res = {name: [] for name, _ in cases}
    for rep in range(5):
        for name, fn in (cases if rep % 2 == 0 else cases[::-1]):
            res[name].append(ms_of(fn))
    med = {name: sorted(v)[len(v) // 2] for name, v in res.items()}
    say(f"\n== costs at {depth} depth, ms (median of 5): " + ", ".join(f"{k} {v:.2f}" for k, v in med.items()))

    if rank == 0:
        n = len(pids)
        say(f"\n== {n} greedy cycles of {K} drafts: acceptance per position, given the drafts before it kept:")
        row = []
        for j in range(K):
            reach = [c for c in range(n) if all(bits[c][i] for i in range(j))]
            kept = sum(bits[c][j] for c in reach)
            row.append(f"{j + 1}: {kept / max(len(reach), 1):.3f} ({len(reach)})")
        say("  " + ", ".join(row))
        say("  positions 4-7 by their own confidence (given the drafts before kept):")
        for lo, hi in ((0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.98), (0.98, 1.01)):
            k = t = 0
            for c in range(n):
                for j in range(3, K):
                    if all(bits[c][i] for i in range(j)) and lo <= confs[c][j] < hi:
                        t += 1
                        k += bits[c][j]
            say(f"    [{lo:.2f}, {hi:.2f}): {k / max(t, 1):.3f} of {t}")
        slope = med["verify 4"] - med["verify 3"]
        V = {nt: med[f"verify {nt}"] for nt in range(1, 5)}
        V.update({nt: V[4] + (nt - 4) * slope for nt in range(5, 9)})
        say(f"\n== policies (greedy, these cycles); verify 5..8 extrapolated at +{slope:.2f} ms per token:")
        simulate(confs, bits, pids, V, med["draft 3"], med["draft 7"], say)
        torch.save({"confs": confs, "bits": bits, "pids": pids, "med": med},
                   "/kaggle/working/long_probe.pt" if os.path.isdir("/kaggle/working") else "long_probe.pt")
    dist.barrier()


if __name__ == "__main__":
    main()
