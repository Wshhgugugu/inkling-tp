"""Greedy acceptance of the draft model on recorded continuations (spec_probe output), one GPU:
python -m inkling_tp.draft_eval MODEL_DIR PROBE.pt [N_EXACT]

For every anchor position p of the generated text, draft 7 tokens from the context features below p and count how
many leading drafts equal the target's own greedy tokens (what greedy speculative decoding would accept)."""
from __future__ import annotations

import sys
import time

import torch

from .draft import DSparkRef


def main():
    d, probe = sys.argv[1], sys.argv[2]
    n_exact = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    t = time.time()
    ref = DSparkRef(d, "cuda:0")
    print(f"[eval] draft model loaded in {time.time() - t:.0f} s", flush=True)
    data = torch.load(probe)
    assert tuple(data["visits"]) == ref.tap_visits, (data["visits"], ref.tap_visits)
    hist = torch.zeros(8, dtype=torch.long)
    mism = n_cmp = 0
    for rec in data["recs"]:
        toks, feats, P0 = rec["tokens"], rec["feats"].float(), rec["P0"]
        kv, f_rnn = ref.context(feats, torch.arange(feats.shape[0]))
        acc = []
        t = time.time()
        for i, p in enumerate(range(P0, len(toks) - 7)):
            dr, _ = ref.draft(toks[p], p, kv, f_rnn, lowrank=True)
            if i < n_exact:  # the low-rank head (the fused kernels' form) against the direct one
                dx, _ = ref.draft(toks[p], p, kv, f_rnn, lowrank=False)
                mism += sum(a != b for a, b in zip(dr, dx))
                n_cmp += len(dr)
            a = 0
            while a < 7 and dr[a] == toks[p + 1 + a]:
                a += 1
            acc.append(a)
        h = torch.bincount(torch.tensor(acc), minlength=8)
        hist += h
        mean = sum(acc) / max(len(acc), 1)
        print(f"[eval] {rec['text'][:40]!r}: {len(acc)} anchors, mean accepted {mean:.2f} of 7, histogram "
              f"{h.tolist()} ({time.time() - t:.0f} s)", flush=True)
    n = int(hist.sum())
    a = torch.arange(8, dtype=torch.float64)
    p = hist.double() / max(n, 1)
    print(f"[eval] all: {n} anchors, mean accepted drafts {float((p * a).sum()):.3f}, histogram {hist.tolist()}")
    for k in range(1, 8):  # verifying k drafts per step: tokens per step = 1 + E[min(accepted, k)]
        print(f"[eval]   verify {k} drafts: {1 + float((p * a.clamp(max=k)).sum()):.3f} tokens per target step")
    print(f"[eval] low-rank vs direct head: {mism} of {n_cmp} draft tokens differ")


if __name__ == "__main__":
    main()
