"""The cycle's decision on the GPU (verify.Decider, spec_cuda dec*_kernel) against the host reference (specdec.accept,
probs_rows), on synthetic logits of the model's vocabulary size (fp16 values before a softcap of 30, as the verify step
gathers them; the reference sees them through the same softcap kernel, v_lgcap), both GPUs, no model needed:
torchrun --nproc_per_node 2 -m inkling_tp.decide_check [SAMPLES]

1. greedy: the next anchor and the kept drafts equal accept()'s (ties at the maximum, drafts right and wrong);
2. sampling, per (temperature, top-p, top-k) and draft count: over SAMPLES decisions, the first token a cycle emits (a
   kept draft or the resampled anchor) follows the target's p_0 (total variation, against that of as many exact
   samples, torch.multinomial), the first draft is kept at the rate p_0(d_0), and no emitted token lies outside the
   reference's support. The reference is probs_rows with the decision's rule for ties at the top-p cut: the tied
   group keeps the mass torch's cut gives it, spread evenly (top-p under a random order of ties);
2b. sampled drafts (Round 22): row 0's draft drawn per decision from a draft distribution q_0 over 32 candidates (the
   head of p_0 and some tokens outside its support, with q_0 unlike p_0); the first emitted token must still follow
   p_0, and the draft is kept at the rate sum_v min(p_0(v), q_0(v));
3. both GPUs decide identically (digest of every record);
4. GPU time of the six launches per kind of decision (CUDA events, median of 50).
"""
from __future__ import annotations

import hashlib
import math
import os
import sys

import torch
import torch.distributed as dist

from . import kernels
from .specdec import SpecDecoder, probs_rows
from .verify import DEC_NC, DEC_RING, NTM, Decider

VL = 100_019  # a vocabulary half of about the model's size, odd (the last 16-byte load of each half is partial)
CAP = 30.0


def even_ties(p, x, top_p):
    """probs_rows' p with the top-p cut's tied group (the tokens equal to the smallest kept logit) sharing its mass."""
    if top_p >= 1.0:
        return p
    p = p.clone()
    for i in range(p.shape[0]):
        kept = p[i] > 0
        tied = x[i] == x[i][kept].min()
        p[i][tied] = p[i][tied].sum() / tied.sum()
    return p


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    ext = kernels.load().ext
    Vl, Vq = VL, (VL + 7) // 8 * 8
    V = 2 * Vl
    tok = torch.zeros(NTM, dtype=torch.int64, device=dev)
    pos = torch.zeros(1, dtype=torch.int64, device=dev)
    D = Decider(ext, dev, Vl, Vq, CAP, tok, pos)
    digest = hashlib.sha256()

    def make(nt, seed, ties=False):
        """(gathered fp16 values [2, nt, Vq] on the GPU, the logits [nt, V] the decision sees, on the CPU): a bulk of
        unlikely tokens and a head of a few dozen, like the model's."""
        g = torch.Generator().manual_seed(seed)
        v = torch.randn(nt, V, generator=g) * 2.5
        head = torch.randint(0, V, (nt, 40), generator=g)
        v.scatter_(1, head, torch.rand(nt, 40, generator=g) * 7 + 9)
        v = v.half()
        if ties:  # three more tokens at each row's maximum: the lowest index wins
            mx = v.max(-1, keepdim=True).values
            v.scatter_(1, torch.randint(0, V, (nt, 3), generator=g), mx.expand(-1, 3).contiguous())
        r = torch.zeros(2, nt, Vq, dtype=torch.float16)
        r[0, :, :Vl], r[1, :, :Vl] = v[:, :Vl], v[:, Vl:]
        r = r.to(dev).contiguous()
        x = torch.empty(nt, V, device=dev)
        ext.v_lgcap([r.data_ptr(), x.data_ptr()], [nt, Vl, Vq], [CAP])
        return r, x.cpu()

    def decide(g, nt, drafts, temp, top_p, top_k, seed, n=1, P=1000):
        """n decisions in a row (each from the position the last one left); [(a, tokens)]."""
        D.set(temp, top_p, top_k, seed)
        if drafts:
            tok[1:1 + len(drafts)].copy_(torch.tensor(drafts, dtype=torch.int64))
        pos.fill_(P)
        out = []
        while len(out) < n:
            m = min(DEC_RING, n - len(out))
            for _ in range(m):
                D(g, nt)
            torch.cuda.synchronize()
            out += [D.outcome(i) for i in range(len(out), len(out) + m)]
        for a, t in out:
            digest.update(str((a, t)).encode())
        return out

    # ---- 1. greedy
    bad = 0
    for trial in range(48):
        nt = 1 + trial % NTM
        g, x = make(nt, 100 + trial, ties=trial % 3 == 0)
        am = x.argmax(-1).tolist()
        k = nt - 1
        right = trial % (k + 1) if k else 0  # drafts equal to the argmax up to here, then a wrong one
        drafts = [am[i] if i < right else (am[i] + 1) % V for i in range(k)]
        ra, rn = SpecDecoder.accept(x, drafts, 0.0, 1.0, 0, None)
        (a, toks), = decide(g, nt, drafts, 0.0, 1.0, 0, trial)
        if (a, toks[-1]) != (ra, rn) or toks[:a] != drafts[:a]:
            bad += 1
            say(f"  greedy trial {trial} (nt {nt}): GPU a={a} next={toks[-1]}, reference a={ra} next={rn}")
    say(f"== greedy: {48 - bad}/48 decisions identical to accept()")

    # ---- 2. sampling
    cases = [("T=1.0", 1.0, 1.0, 0), ("T=0.7", 0.7, 1.0, 0), ("T=0.7 top_p=0.9", 0.7, 0.9, 0),
             ("T=1.3 top_p=0.5", 1.3, 0.5, 0), ("T=1.0 top_k=20", 1.0, 1.0, 20), ("T=0.8 top_k=1", 0.8, 1.0, 1),
             ("T=0.6 top_p=0.95 top_k=50", 0.6, 0.95, 50), ("T=1.0 top_p=0.8 top_k=8", 1.0, 0.8, 8)]
    say(f"\n== sampling, {N} decisions per row: total variation of the first emitted token against p_0 "
        f"(exact: that of {N} torch.multinomial samples), first draft kept vs p_0(d_0), tokens outside the support")
    gen = torch.Generator().manual_seed(5)
    fails = 0
    for name, temp, top_p, top_k in cases:
        for nt in (1, 2, 4):
            g, x = make(nt, 7 * nt + len(name))
            p = even_ties(probs_rows(x, temp, top_p, top_k).double(), x, top_p)
            k = nt - 1
            # drafts: each row's second most likely token (kept about as often as not)
            drafts = [int(torch.argsort(p[i], descending=True)[1]) for i in range(k)]
            res = decide(g, nt, drafts, temp, top_p, top_k, 12345 + nt, n=N)
            first = torch.zeros(V, dtype=torch.float64)
            kept0, outside = 0, 0
            for a, toks in res:
                first[toks[0]] += 1
                kept0 += a > 0
                for i, t in enumerate(toks):  # token i of a cycle's output comes from row i
                    outside += bool(p[i, t] == 0)
            tv = 0.5 * float((first / N - p[0]).abs().sum())
            ex = torch.bincount(torch.multinomial(p[0], N, replacement=True, generator=gen), minlength=V)
            tv_ex = 0.5 * float((ex.double() / N - p[0]).abs().sum())
            line = f"  {name:28s} nt={nt}: TV {tv:.4f} (exact {tv_ex:.4f})"
            ok = tv < 1.5 * tv_ex + 0.01 and outside == 0
            if k:
                pd = float(p[0, drafts[0]])
                sd = math.sqrt(max(pd * (1 - pd), 1e-12) / N)
                line += f", draft kept {kept0 / N:.4f} vs {pd:.4f} (+-{sd:.4f})"
                ok = ok and abs(kept0 / N - pd) < 4 * sd + 0.003
            line += f", outside {outside}" + ("" if ok else "   <-- CHECK")
            fails += not ok
            say(line)
    say(f"  {'all within the noise' if fails == 0 else f'{fails} rows to check'}")

    # ---- 2b. sampled drafts
    say(f"\n== sampled drafts, {N} decisions per row: total variation of the first emitted token against p_0, draft 0 "
        "kept vs sum min(p_0, q_0)")
    fails2 = 0
    for name, temp, top_p, top_k in cases:
        for nt in (2, 4):
            g, x = make(nt, 11 * nt + len(name))
            p = even_ties(probs_rows(x, temp, top_p, top_k).double(), x, top_p)
            k = nt - 1
            head = torch.argsort(p[0], descending=True)[:24]
            rest = torch.randperm(V, generator=gen)
            rest = rest[~torch.isin(rest, head)][:DEC_NC - 24]
            cand = torch.cat([head, rest])
            w = p[0][cand].clamp_min(1e-4) ** 0.7 * (0.5 + torch.rand(DEC_NC, generator=gen, dtype=torch.float64))
            q = w / w.sum()
            D.set(temp, top_p, top_k, 777 + nt)
            pos.fill_(1000)
            D.cn.zero_()
            D.cn[0] = DEC_NC
            D.ctok[:DEC_NC].copy_(cand)
            D.cq[:DEC_NC].copy_(q)
            for i in range(1, k):  # later rows: argmax drafts of their second most likely token
                tok[1 + i] = int(torch.argsort(p[i], descending=True)[1])
            d0 = cand[torch.multinomial(q, N, replacement=True, generator=gen)].tolist()
            res = []
            for j in range(N):
                tok[1] = d0[j]
                D(g, nt)
                if len(res) + DEC_RING == j + 1 or j == N - 1:
                    torch.cuda.synchronize()
                    res += [D.outcome(i) for i in range(len(res), j + 1)]
            first = torch.zeros(V, dtype=torch.float64)
            kept0, outside = 0, 0
            for a, toks in res:
                digest.update(str((a, toks)).encode())
                first[toks[0]] += 1
                kept0 += a > 0
                for i, t in enumerate(toks):
                    outside += bool(p[i, t] == 0)
            tv = 0.5 * float((first / N - p[0]).abs().sum())
            ex = torch.bincount(torch.multinomial(p[0], N, replacement=True, generator=gen), minlength=V)
            tv_ex = 0.5 * float((ex.double() / N - p[0]).abs().sum())
            want = float(torch.minimum(p[0][cand], q).sum())
            sd = math.sqrt(max(want * (1 - want), 1e-12) / N)
            ok = tv < 1.5 * tv_ex + 0.01 and outside == 0 and abs(kept0 / N - want) < 4 * sd + 0.003
            fails2 += not ok
            say(f"  {name:28s} nt={nt}: TV {tv:.4f} (exact {tv_ex:.4f}), draft kept {kept0 / N:.4f} vs {want:.4f} "
                f"(+-{sd:.4f}; p_0(argmax q_0) {float(p[0][cand[q.argmax()]]):.4f}), outside {outside}"
                + ("" if ok else "   <-- CHECK"))
    D.cn.zero_()
    say(f"  {'all within the noise' if fails2 == 0 else f'{fails2} rows to check'}")
    fails += fails2

    # ---- 3. both GPUs alike
    both = [None, None]
    dist.all_gather_object(both, digest.hexdigest())
    same = both[0] == both[1]
    say(f"\n== both GPUs decided identically: {same}")

    # ---- 4. GPU time per launch
    say("\n== GPU time of the six launches (us, median of 50): phases 0 .. 5, total")
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    for name, temp, top_p, top_k in [("greedy", 0.0, 1.0, 0), ("T=0.7", 0.7, 1.0, 0), ("T=0.7 top_p=0.9", 0.7, 0.9, 0),
                                     ("T=0.6 top_p=0.95 top_k=50", 0.6, 0.95, 50)]:
        for nt in (1, 4):
            g, _ = make(nt, 99)
            D.set(temp, top_p, top_k, 1)
            pos.fill_(1000)
            P = D.args(g)
            per = [[] for _ in range(7)]
            for rep in range(60):
                evs[0].record()
                for ph in range(6):
                    ext.v_decide(P, [nt, Vl, Vq, ph], [CAP])
                    evs[ph + 1].record()
                torch.cuda.synchronize()
                if rep >= 10:
                    for ph in range(6):
                        per[ph].append(evs[ph].elapsed_time(evs[ph + 1]) * 1e3)
                    per[6].append(evs[0].elapsed_time(evs[6]) * 1e3)
            med = [sorted(v)[len(v) // 2] for v in per]
            say(f"  {name:28s} nt={nt}: " + " ".join(f"{v:5.1f}" for v in med[:6]) + f" | {med[6]:6.1f}")
    dist.barrier()
    ok = bad == 0 and fails == 0 and same
    say(f"\ndecide_check: {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
