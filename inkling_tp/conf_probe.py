"""Does the draft's own confidence tell how many of its drafts the target will keep? On the real model (both GPUs,
server weight configuration):
torchrun --nproc_per_node 2 -m inkling_tp.conf_probe MODEL_DIR [N_TOKENS]

Every cycle drafts 3 tokens (greedy cycles on chat prompts, the model's own continuations) and the probe records, per
draft position, the draft's confidence and the target's verdict:
* confidence: the draft head's softmax over the 32 candidates it keeps (16 per GPU, draft_cuda dhead_c), its top
  probability at T = 1 and at the sampling settings' temperatures; also the full-vocabulary top probability and the
  top-2 logit margin (for comparison);
* verdict: greedy, whether the target's argmax equals the draft (the drafts before it kept); sampled settings, the
  probability of keeping it (p(d) for an argmax draft, sum min(p, q) for a sampled one, as samp_probe).
Then:
1. acceptance by confidence bin per position, and how well each confidence separates kept from rejected (AUC);
2. cycle costs (the server's CUDA graphs, at ~2k depth): the 3-token draft alone, the verify step alone for 1..4
   tokens, the draft and a verify step back to back, and with the host choosing in between (rank 0 telling rank 1);
3. policies on the recorded cycles, tokens per second: fixed k; the server's (specdec.ConfPolicy, cycle by cycle,
   its tables learning as it goes); "draft 3, verify as many as their confidences pay for" with the acceptance per
   confidence bin learned from the other prompts, with and without plain cycles when drafting has not paid; oracles.
Round 23 chose specdec.ConfPolicy from this (round 22's KPolicy, which chose the draft length before the draft ran from
running acceptance rates, simulated at 86.5 tok/s, the mean over greedy and T 0.6 / 0.8 / 1.0; ConfPolicy at 90.0).
"""
from __future__ import annotations

import os
import random
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .draft_tp import DraftTP
from .engine import TP, Model
from .specdec import ConfPolicy, LoopChannel, SpecDecoder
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
SETTINGS = [(0.6, 0.95), (0.8, 0.95), (1.0, 1.0)]  # (temperature, top_p)
FEATS = ["top q, 32 candidates, T=1", "top p, full vocabulary", "top-2 margin"] + \
    [f"top q, 32 candidates, T={t}" for t, _ in SETTINGS]
EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01]
K = 3


def tempered(logits, T, top_p):
    """[n, V] logits -> the sampling distribution (temperature, then top-p over the sorted probabilities)."""
    p = torch.softmax(logits / T, dim=-1)
    if top_p < 1.0:
        sp, si = p.sort(dim=-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        p = torch.zeros_like(p).scatter_(-1, si, sp * keep)
        p = p / p.sum(-1, keepdim=True)
    return p


def auc(x, y):
    """P(x of a kept draft > x of a rejected one), ties half."""
    pos, neg = x[y > 0.5], x[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = torch.cat([pos, neg])
    r = allv.argsort().argsort().double() + 1  # (ties: arbitrary order, fine for continuous features)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calib(x, y, w):
    """Acceptance per confidence bin (EDGES), smoothed toward the mean: x, y, w [n] (w: weight of reaching the
    position) -> [bins]."""
    b = torch.bucketize(x, torch.tensor(EDGES[1:-1], dtype=x.dtype))
    mean = float((y * w).sum() / w.sum().clamp(min=1e-9))
    out = []
    for i in range(len(EDGES) - 1):
        sel = b == i
        out.append(float(((y * w)[sel].sum() + 3.0 * mean) / (w[sel].sum() + 3.0)))
    return torch.tensor(out, dtype=torch.float64)


def gains(al):
    """[n, K] per-position acceptance -> [n, K + 1] expected tokens when verifying 1..K + 1 tokens."""
    pre = torch.cumprod(al, 1)
    return torch.cat([torch.ones(al.shape[0], 1, dtype=al.dtype), 1 + torch.cumsum(pre, 1)], 1)


def simulate(feat, acc, pid, C, P, V, D, say):
    """C: cycles of a fixed draft length {k: ms}; P: draft 3 then verify nt tokens {nt: ms} (host choosing in
    between); V: the verify step alone {nt: ms}; D: the draft alone (ms)."""
    n_p = int(pid.max()) + 1
    Pv = torch.tensor([P[nt] for nt in range(1, K + 2)], dtype=torch.float64)
    Cv = torch.tensor([C[k] for k in range(K + 1)], dtype=torch.float64)

    def report(name, tok, ms, per):
        say(f"    {name:58s} {tok.sum() / ms.sum() * 1e3:6.1f} tok/s ({tok.mean():.2f} tokens, {ms.mean():.2f} ms "
            f"per cycle)  per prompt " + " ".join(f"{t:5.1f}" for t in per))

    def per_prompt(tok, ms):
        return [float(tok[pid == i].sum() / ms[pid == i].sum() * 1e3) for i in range(n_p)]

    def conf_policy(al_hat, true_gain, r, plain=False):
        """Choose nt per cycle from the estimated acceptance; true_gain [n, K + 1] expected tokens for each nt.
        plain: drafting only where the estimated net gain beats a plain cycle (the oracle of the switch: per cycle)."""
        e = gains(al_hat)
        score = e - r * Pv
        nt = score.argmax(1)
        tok = true_gain.gather(1, nt[:, None])[:, 0]
        ms = Pv[nt]
        if plain:
            better = score.max(1).values < 1 - r * Cv[0]
            tok = torch.where(better, torch.ones_like(tok), tok)
            ms = torch.where(better, Cv[0].expand_as(ms), ms)
        return tok, ms, nt

    def switch_policy(al_hat, true_gain, r, probe=8, rate=0.15):
        """Cycle by cycle per prompt: plain cycles while the drafting cycles' recent net value (tokens - r ms, an
        average) is below a plain cycle's, a drafting cycle every `probe` plain ones; drafting cycles choose nt as
        conf_policy."""
        e = gains(al_hat)
        nt_all = (e - r * Pv).argmax(1)
        tok, ms = torch.zeros(len(pid), dtype=torch.float64), torch.zeros(len(pid), dtype=torch.float64)
        plain_val = 1 - r * C[0]
        for i in range(n_p):
            ew, n0 = None, 0
            for c in (pid == i).nonzero()[:, 0].tolist():
                if ew is None or ew > plain_val or n0 % probe == probe - 1:
                    nt = int(nt_all[c])
                    tok[c], ms[c] = float(true_gain[c, nt]), float(Pv[nt])
                    val = float(tok[c]) - r * float(ms[c])
                    ew = val if ew is None else ew + rate * (val - ew)
                    n0 = 0
                else:
                    tok[c], ms[c] = 1.0, C[0]
                    n0 += 1
        return tok, ms

    def fixed_point(fn):
        r = 1.0 / C[0]
        for _ in range(6):
            tok, ms, *rest = fn(r)
            r = float(tok.sum() / ms.sum())
        return fn(r)

    for setting in ["greedy"] + [f"T={t}, top_p={p}" for t, p in SETTINGS]:
        si = None if setting == "greedy" else [f"T={t}, top_p={p}" for t, p in SETTINGS].index(setting)
        if si is None:
            al = acc[:, :, 0]
            fi = 0
        else:
            al = acc[:, :, 2 + 2 * si]  # sampled drafts (the server's, round 22)
            fi = 3 + si
        g = gains(al)  # greedy: al is 0/1, so g is the realized token count for each nt
        say(f"\n  {setting} (sampled drafts: expected tokens):" if si is not None else f"\n  {setting}:")
        for k in range(K + 1):
            report(f"fixed k = {k}", g[:, k], Cv[k].expand(g.shape[0]), per_prompt(g[:, k], Cv[k].expand(g.shape[0])))
        # the server's policy, cycle by cycle (prompts in turn, its tables carried over as in the server; sampled:
        # Bernoulli draws of the expected acceptance, 5 seeds)
        toks, mss = [], []
        for seed in range(1 if si is None else 5):
            rng = random.Random(seed)
            tk, mk = torch.zeros(g.shape[0], dtype=torch.float64), torch.zeros(g.shape[0], dtype=torch.float64)
            pol = ConfPolicy(K, V, D)
            for i in range(n_p):
                pol.reset(si is not None)
                for c in (pid == i).nonzero()[:, 0].tolist():
                    conf = feat[c, :, fi].tolist() if pol.draft_now() else None
                    nt = 1 if conf is None else pol.choose(conf)
                    a = 0
                    while a < nt - 1 and (al[c, a] > 0.5 if si is None else rng.random() < float(al[c, a])):
                        a += 1
                    pol.observe(nt, a, conf)
                    tk[c], mk[c] = float(g[c, nt - 1]), (P[nt] if conf is not None else C[0])  # (expected tokens)
            toks.append(tk)
            mss.append(mk)
        tk, mk = sum(toks) / len(toks), sum(mss) / len(mss)
        report("the server's (specdec.ConfPolicy)", tk, mk, per_prompt(tk, mk))
        # calibrated confidence policies: acceptance per bin from the other prompts
        reach = torch.cat([torch.ones(al.shape[0], 1, dtype=al.dtype), torch.cumprod(al, 1)[:, :-1]], 1)
        al_hat = torch.zeros_like(al)
        for i in range(n_p):
            tr, te = pid != i, pid == i
            for j in range(K):
                tab = calib(feat[tr, j, fi], al[tr, j], reach[tr, j])
                b = torch.bucketize(feat[te, j, fi], torch.tensor(EDGES[1:-1], dtype=feat.dtype))
                al_hat[te, j] = tab[b]
        for name, ah in (("draft 3, verify by calibrated confidence", al_hat),
                         ("draft 3, verify by raw confidence", feat[:, :, fi].clamp(0, 1))):
            tok, ms, nt = fixed_point(lambda r, ah=ah: conf_policy(ah, g, r))
            hist = torch.bincount(nt, minlength=K + 1).tolist()
            report(name + f" (nt 1..4: {hist})", tok, ms, per_prompt(tok, ms))
        tok, ms = fixed_point(lambda r: switch_policy(al_hat, g, r))
        report("  + plain cycles while drafting has not paid lately", tok, ms, per_prompt(tok, ms))
        tok, ms, nt = fixed_point(lambda r: conf_policy(al_hat, g, r, plain=True))
        report("  + a plain cycle where the estimate says drafting loses (oracle switch)", tok, ms, per_prompt(tok, ms))
        tok, ms, nt = fixed_point(lambda r: conf_policy(al, g, r, plain=True))
        report("oracle: the true acceptance per cycle", tok, ms, per_prompt(tok, ms))


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    depth = 2048
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=depth + 4096)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_cfp", gcap=NTM * ((Vl + 255) // 256 * 256))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(depth + 4096)
    spec = SpecDecoder(m, d, k=K, use_graph=True)
    dr, vd = spec.dr, spec.vd
    vd.decide.set(0.0, 1.0, 0, 1)
    spec.capture()  # the server's graphs: the draft (dr.f4 = 2, the default), the verify step for 1..4 tokens
    g_d3, g_v = spec.gd, spec.gv

    # ---- 1. cycles with 3 drafts on chat prompts, the draft's logits reconstructed (int8 copies: the same drafts as
    # the default NVFP4 + int8 rescoring, round 21)
    dr.f4, dr.plans = 0, {}
    plan = dr.draft_plan(K)
    R = dr.M.shape[1]
    Mdq = ((dr.M.float() - 128.0).view(Vl, R // 64, 64) * dr.Msc.float().unsqueeze(-1)).view(Vl, R)
    tok = Tok(d)
    feats, accs, pids = [], [], []
    for pi, (text, effort) in enumerate(PROMPTS):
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
            for name, fn, Pp, I, D in plan:
                fn(Pp, I) if D is None else fn(Pp, I, D)
                if name == "head_b":  # the draft head's logits of step s (int8 copies), both vocabulary halves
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
            ql, tlk = ql[:, :V], tl[:K, :V]
            # the 32 candidates: each GPU's 16 best (dhead_c)
            c0v, c0i = ql[:, :Vl].topk(16, dim=-1)
            c1v, c1i = ql[:, Vl:].topk(16, dim=-1)
            cv, ci = torch.cat([c0v, c1v], 1), torch.cat([c0i, c1i + Vl], 1)
            pf = torch.softmax(ql, dim=-1)
            t2 = ql.topk(2, dim=-1).values
            f = [torch.softmax(cv, -1).max(-1).values, pf.max(-1).values, t2[:, 0] - t2[:, 1]]
            f += [torch.softmax(cv / t, -1).max(-1).values for t, _ in SETTINGS]
            dd = torch.tensor(drafts, device=ql.device)
            ac = [(tlk.argmax(-1) == dd).float()]
            for t, tp in SETTINGS:
                p = tempered(tlk, t, tp)
                q = torch.zeros_like(p).scatter_(-1, ci, torch.softmax(cv / t, -1))
                ac += [p.gather(1, dd[:, None])[:, 0], torch.minimum(p, q).sum(-1)]
            feats.append(torch.stack(f, -1).double().cpu())
            accs.append(torch.stack(ac, -1).double().cpu())
            pids.append(pi)
        say(f"{text[:40]!r}: {len(out)} tokens, {i} cycles")
    feat, acc, pid = torch.stack(feats), torch.stack(accs), torch.tensor(pids)

    # ---- 2. costs, at ~2k depth (a real-text prompt)
    from .kv_check import text_ids
    ids = text_ids(d, depth)
    m.reset()
    m.tap_log, m.tap_visits = dr.inject_prompt, spec.visits
    lg = m.prefill(ids, 0)
    m.tap_log = None
    vd.import_states(depth)
    pos0, anchor = depth, int(lg.argmax())
    ch = LoopChannel(rank, "/dev/shm/inkling_cfp_chan")
    ev = torch.cuda.Event()

    def reset():
        vd.tok[0] = anchor
        vd.pos.fill_(pos0)

    def split(nt):  # the draft, then the host learns its confidences, rank 0 tells rank 1 nt, the verify
        g_d3.replay()
        ev.record()
        while not ev.query():
            pass
        if rank == 0:
            ch.put(nt)
        else:
            ch.get()
        g_v[nt].replay()

    def ms_of(fn, n=20):
        reset()
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t) / n * 1e3

    cases = [("draft 3 alone", g_d3.replay)] + [(f"verify {nt} alone", g_v[nt].replay) for nt in range(1, K + 2)] + \
        [(f"draft 3 + verify {nt}, back to back", lambda nt=nt: (g_d3.replay(), g_v[nt].replay()))
         for nt in range(1, K + 2)] + \
        [(f"draft 3 | host | verify {nt}", lambda nt=nt: split(nt)) for nt in range(1, K + 2)]
    res = {name: [] for name, _ in cases}
    for rep in range(7):
        for name, fn in (cases if rep % 2 == 0 else cases[::-1]):
            res[name].append(ms_of(fn))
    med = {name: sorted(v)[len(v) // 2] for name, v in res.items()}
    say(f"\n== costs at {depth} depth, CUDA graphs, ms (median of 7, interleaved):")
    for name, _ in cases:
        say(f"  {name:36s} {med[name]:6.2f}")
    C = {k: med["verify 1 alone"] if k == 0 else med[f"draft 3 + verify {k + 1}, back to back"] for k in range(K + 1)}
    P = {nt: med[f"draft 3 | host | verify {nt}"] for nt in range(1, K + 2)}
    Vv = {nt: med[f"verify {nt} alone"] for nt in range(1, K + 2)}
    Dd = med["draft 3 alone"]

    # ---- 3. analysis (rank 0)
    if rank == 0:
        say(f"\n== {len(pid)} cycles of 3 drafts; acceptance by confidence (top q over the 32 candidates), given the "
            "drafts before it kept (greedy: the argmax test; sampled settings: expected, sampled drafts):")
        al_g = acc[:, :, 0]
        reach_g = torch.cat([torch.ones(len(pid), 1, dtype=torch.float64), torch.cumprod(al_g, 1)[:, :-1]], 1)
        say("  bin:            " + " ".join(f"{EDGES[i]:>5.2f}" for i in range(len(EDGES) - 1)))
        for setting, fi, ai in [("greedy", 0, 0)] + [(f"T={t}", 3 + si, 2 + 2 * si) for si, (t, _) in
                                                       enumerate(SETTINGS)]:
            al = acc[:, :, ai]
            reach = torch.cat([torch.ones(len(pid), 1, dtype=torch.float64), torch.cumprod(al, 1)[:, :-1]], 1)
            for j in range(K):
                x, y, w = feat[:, j, fi], al[:, j], reach[:, j]
                b = torch.bucketize(x, torch.tensor(EDGES[1:-1], dtype=x.dtype))
                cells = []
                for i in range(len(EDGES) - 1):
                    sel = b == i
                    ws = float(w[sel].sum())
                    cells.append(f"{float((y * w)[sel].sum()) / ws:5.2f}" if ws >= 3 else "    -")
                say(f"  {setting:7s} pos {j + 1}:  " + " ".join(cells) + f"   (weight {float(w.sum()):.0f}, "
                    f"mean {float((y * w).sum() / w.sum()):.3f})")
        say("  greedy, weight per bin, pos 1: " + " ".join(
            f"{int(((torch.bucketize(feat[:, 0, 0], torch.tensor(EDGES[1:-1], dtype=torch.float64)) == i)).sum())}"
            for i in range(len(EDGES) - 1)))
        say("\n  AUC (kept vs rejected, greedy, given the drafts before kept), per position 1 / 2 / 3:")
        for fi, name in enumerate(FEATS[:3]):
            vals = []
            for j in range(K):
                sel = reach_g[:, j] > 0.5
                vals.append(f"{auc(feat[sel, j, fi], al_g[sel, j]):.3f}")
            say(f"    {name:34s} " + " / ".join(vals))
        say("\n== policies on these cycles (costs above; sampled settings: expected tokens, the server's sampled drafts):")
        simulate(feat, acc, pid, C, P, Vv, Dd, say)
        torch.save({"feat": feat, "acc": acc, "pid": pid, "C": C, "P": P, "med": med}, "/kaggle/working/conf_probe.pt"
                   if os.path.isdir("/kaggle/working") else "conf_probe.pt")
    dist.barrier()


if __name__ == "__main__":
    main()
