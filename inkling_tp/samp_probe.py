"""How many drafts sampled decoding would keep with sampled drafts instead of argmax drafts, on the real model (both
GPUs, server weight configuration):
torchrun --nproc_per_node 2 -m inkling_tp.samp_probe MODEL_DIR [N_TOKENS]

The verify step's decisions take the draft model's argmax: under sampling (temperature T, top-p) a draft d is kept with
probability p(d). Speculative sampling proper draws d from the draft's own distribution q and keeps it with probability
min(1, p(d) / q(d)): sum_v min(p(v), q(v)) on average, never less than p(argmax q) when q follows p. Along greedy
3-draft cycles on chat prompts, per draft position (the first one conditioned on the verified text only, the later
ones on the argmax drafts before them), with p the target's tempered top-p distribution and q the draft head's
tempered softmax (its NVFP4 logits, draft_tp f4 = 1, as PyTorch computes them from the kernels' base logits and
latents):
* argmax drafts: p(argmax q);
* sampled drafts, q over the whole vocabulary, and q restricted to its 16 / 32 best tokens (renormalized: what a draft
  that keeps candidates can store for the verify step's rejection sampling).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .draft_tp import DraftTP, nvfp4_dequant
from .engine import TP, Model
from .specdec import SpecDecoder
from .textio import EOS, Tok, render
from .verify import NTM

PROMPTS = [("写一篇大约400字的短文介绍杭州的历史和风景。", "none"),
           ("Explain how a refrigerator works, in about 250 words.", "none"),
           ("Write a Python function that merges two sorted lists, with a docstring and three tests.", "none"),
           ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
           ("Tell me a short story about a lighthouse keeper who finds a message in a bottle.", "none"),
           ("Give me a JSON object describing three fictional employees with name, age, role and skills.", "none")]
SETTINGS = [(0.6, 0.95), (0.8, 0.95), (1.0, 1.0)]  # (temperature, top_p)
SHARP = (1.0, 0.7, 0.5)  # q's temperature relative to the target's
TAUS = (0.3, 0.5, 0.7, 0.9)  # hybrids: the argmax draft when the draft's top q (at T) reaches tau, else sampled


def tempered(logits, T, top_p):
    """[n, V] logits -> the sampling distribution (temperature, then top-p over the sorted probabilities)."""
    p = torch.softmax(logits / T, dim=-1)
    if top_p < 1.0:
        sp, si = p.sort(dim=-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        sp = sp * keep
        p = torch.zeros_like(p).scatter_(-1, si, sp)
        p = p / p.sum(-1, keepdim=True)
    return p


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    K = 3
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_smp", gcap=NTM * ((Vl + 255) // 256 * 256))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(8192)
    spec = SpecDecoder(m, d, k=K, use_graph=False)
    dr, vd = spec.dr, spec.vd
    dr.f4, dr.plans = 1, {}
    plan = dr.draft_plan(K)
    Mdq = nvfp4_dequant(dr.M4, dr.M4s, dr.M4f)
    tok = Tok(d)
    # per (setting, position): the expected kept rate of each scheme summed over cycles, and the count
    names = ["argmax drafts (now)"] + [f"sampled, q at {f} T" for f in SHARP] + \
        [f"hybrid tau {t}, q at {f} T" for f in SHARP[1:2] + SHARP[:1] for t in TAUS]
    acc = {(s, j): torch.zeros(len(names) + 1, dtype=torch.float64) for s in range(len(SETTINGS)) for j in range(K)}
    for text, effort in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        P0 = len(ids)
        m.reset()
        m.tap_log, m.tap_visits = dr.inject_prompt, spec.visits
        lg = m.prefill(ids, 0)
        m.tap_log = None
        vd.import_states(P0)
        vd.tok[0] = int(lg.argmax())
        vd.pos.fill_(P0)
        vd.decide.set(0.0, 1.0, 0, 1)
        out, i = [int(lg.argmax())], 0
        while len(out) < N and out[-1] != EOS:
            qlog, s = [], 0
            for name, fn, P, I, D in plan:
                fn(P, I) if D is None else fn(P, I, D)
                if name == "head_b":  # the draft head's logits of step s over both vocabulary halves
                    v = dr.base[s] + Mdq @ dr.latent + dr.Mb
                    v = torch.tanh(v / dr.cap) * dr.cap
                    both = [torch.empty_like(v) for _ in range(world)]
                    dist.all_gather(both, v)
                    qlog.append(torch.cat(both))
                    s += 1
            drafts = vd.tok[1:K + 1].tolist()
            vd.step(K + 1)
            tl = vd.gather(K + 1)  # [K + 1, V] softcapped target logits
            DraftTP.run(dr.inject_plan(K + 1))
            vd.decide(vd.gather_raw(K + 1), K + 1)
            torch.cuda.synchronize()
            a, toks = vd.decide.outcome(i)
            i += 1
            out += toks
            ql = torch.stack(qlog)  # [K, V]
            V = min(ql.shape[1], tl.shape[1])
            for si, (T, top_p) in enumerate(SETTINGS):
                p = tempered(tl[:K, :V], T, top_p)
                top = torch.softmax(ql[:, :V] / T, dim=-1).max(-1).values  # the draft's confidence at T
                samp = {}
                for f in SHARP:  # sum min(p, q) with q at f T over the draft's 32 best tokens (renormalized)
                    q = torch.softmax(ql[:, :V] / (f * T), dim=-1)
                    tv, ti = q.topk(32, dim=-1)
                    qc = torch.zeros_like(q).scatter_(-1, ti, tv / tv.sum(-1, keepdim=True))
                    samp[f] = torch.minimum(p, qc).sum(-1)
                for j in range(K):
                    dj = drafts[j]
                    am = float(p[j, dj]) if dj < V else 0.0
                    r = [am] + [float(samp[f][j]) for f in SHARP]
                    for f in SHARP[1:2] + SHARP[:1]:
                        r += [am if float(top[j]) >= t else float(samp[f][j]) for t in TAUS]
                    acc[(si, j)] += torch.tensor(r + [1.0], dtype=torch.float64)
        say(f"{text[:40]!r}: {len(out)} tokens, {i} cycles")
    say("\nexpected probability that a draft is kept (per draft position 1 / 2 / 3), by sampling setting:")
    for si, (T, top_p) in enumerate(SETTINGS):
        say(f"  T = {T}, top_p = {top_p}:")
        for c, name in enumerate(names):
            vals = " / ".join(f"{float(acc[(si, j)][c] / acc[(si, j)][-1]):.3f}" for j in range(K))
            say(f"    {name:30s} {vals}")
    dist.barrier()


if __name__ == "__main__":
    main()
