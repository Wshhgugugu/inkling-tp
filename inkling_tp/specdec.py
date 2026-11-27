"""Speculative decoding with the official draft model (mtp.safetensors), TP=2.

One cycle: the draft proposes kmax tokens after the anchor (the last sampled token, at position pos; one CUDA graph),
the verify step runs the anchor and the first nt - 1 drafts through the target, the context of those nt positions is
injected into the draft caches, and both GPUs decide on the gathered full-vocabulary logits [nt, V] (verify.Decider,
alike on both ranks), writing the next anchor and position where the next cycle reads them (one CUDA graph per nt;
a plain cycle is the verify step alone with nt = 1):

* temperature 0: keep the longest prefix of drafts equal to the target's argmax; the next argmax is the new anchor;
* temperature > 0: speculative sampling (round 22: drafts drawn from the draft's distribution over its candidates;
  an argmax draft is the case q = 1 on it): keep draft d at row i with probability min(1, p_i(d) / q_i(d)) (p = the
  target's distribution after temperature / top-k / top-p, as serve.sample); on the first rejection sample the anchor
  from the residual max(0, p_i - q_i) (renormalised), else from the last row. The output distribution is exactly the
  target's. (accept() is the host reference for argmax drafts.)

So cycles can be queued back to back (serve.Runner.run_spec): the host only reads their outcomes, and after each
draft its confidences, from which it chooses nt (ConfPolicy) while the GPUs wait a few tens of microseconds.

States: KV caches are position-indexed (rejected rows are overwritten later), short-conv states are rings in the
verify decoder (import_states after a prompt, export_states before running Model on top of a generation).
"""
from __future__ import annotations

import bisect
import json
import mmap
import os
import time

import numpy as np
import torch

from .draft_tp import DraftTP
from .verify import NTM, VerifyDecoder


def probs_rows(logits, temp, top_p, top_k):
    """Row-wise sampling distribution of serve.sample (temp > 0): [n, V] -> [n, V] float32."""
    x = logits.float() / temp
    if top_k and top_k > 0:
        kth = torch.topk(x, min(top_k, x.shape[-1]), dim=-1).values[:, -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    p = torch.softmax(x, dim=-1)
    if top_p < 1.0:
        ps, idx = torch.sort(p, dim=-1, descending=True)
        keep = torch.cumsum(ps, -1) - ps < top_p
        p = torch.zeros_like(p).scatter_(-1, idx, ps * keep)
        p = p / p.sum(-1, keepdim=True)
    return p


DRAFT = 8  # LoopChannel record: queue the draft (1 .. kmax + 1: a verify step of that many tokens)


class ConfPolicy:
    """Round 23: how many drafts each cycle verifies, from the drafts' own confidences (round 17's KPolicy chose the
    draft length before the draft ran, from running acceptance rates). A drafting cycle runs the draft (kmax tokens)
    first; the host reads each draft's confidence c_j (draft_cuda dhead_c: the top candidate's probability, the softmax
    over both GPUs' 16 candidates at T = 1 in greedy cycles, at the sampling temperature else) and verifies the nt in
    1 .. kmax + 1 that maximises E[tokens] - r cost(nt): E = 1 + a_1 + a_1 a_2 + ..., a_j the acceptance of c_j's bin
    at position j (a table per kind of cycle, greedy or sampled, starting from conf_probe's measurements and following
    every outcome), cost(nt) the verify graph's time, r the recent tokens per ms (the draft's time is spent either
    way). Plain cycles (no draft) run while the drafting cycles' recent net value (tokens - r ms, a slow running
    average of the outcomes) is below a plain cycle's, with a drafting cycle every `probe` plain ones. The confidence
    separates kept from rejected drafts with AUC 0.86-0.90 (conf_probe, 1086 recorded 3-draft cycles of eight chat
    prompts, on which this policy simulates at 90.0 tok/s against KPolicy's 86.5); in the server loop (policy_ab, six
    chat prompts x six seeds) +1.9% / +3.4% against KPolicy in two runs."""

    EDGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)  # confidence bins (upper edges)
    # acceptance per bin (conf_probe, pooled over the positions and smoothed to be monotone): greedy, sampled
    PRIOR = {False: (0.02, 0.05, 0.14, 0.16, 0.23, 0.30, 0.38, 0.47, 0.60, 0.64, 0.80, 0.94),
             True: (0.05, 0.09, 0.17, 0.19, 0.26, 0.31, 0.34, 0.36, 0.45, 0.52, 0.62, 0.90)}

    def __init__(self, kmax, vcost, dcost, probe=6, rate=0.05, vrate=0.05):
        self.kmax, self.v, self.d = kmax, dict(vcost), float(dcost)
        self.tab = {s: [list(self.PRIOR[s]) for _ in range(kmax)] for s in (False, True)}
        self.probe, self.rate, self.vrate = probe, rate, vrate
        self.sampled = False
        self.tok, self.ms = 1.0, self.v[1]  # running tokens and (model) ms per cycle: r = tok / ms
        self.reset()

    def reset(self, sampled=None):
        """A new request (sampled or greedy): it starts drafting, its text may suit the drafts better or worse."""
        if sampled is not None:
            self.sampled = bool(sampled)
        self.dval, self.n0 = None, 0

    @property
    def r(self):
        return self.tok / self.ms

    def draft_now(self):
        """Before a cycle: True to draft, False for a plain cycle."""
        if self.dval is None or self.dval > 1.0 - self.r * self.v[1]:
            return True
        self.n0 += 1
        return self.probe > 0 and self.n0 % self.probe == 0

    def choose(self, conf):
        """After the draft: how many tokens to verify (1 .. kmax + 1), from the drafts' confidences."""
        tab, r = self.tab[self.sampled], self.r
        best_nt, best, e, pa = 1, 1.0 - r * self.v[1], 1.0, 1.0
        for nt in range(2, self.kmax + 2):
            pa *= tab[nt - 2][bisect.bisect_right(self.EDGES, conf[nt - 2])]
            e += pa
            if e - r * self.v[nt] > best:
                best_nt, best = nt, e - r * self.v[nt]
        return best_nt

    def observe(self, nt, a, conf=None, ms=None):
        """After a cycle that verified nt tokens and kept a drafts; conf: the drafts' confidences (None: a plain
        cycle); ms: its time if known (costs follow the context length: attention grows with it)."""
        cost = self.v[nt] + (self.d if conf is not None else 0.0)
        if conf is not None:
            tab = self.tab[self.sampled]
            for j in range(min(a + 1, nt - 1)):  # drafts 1 .. min(a + 1, nt - 1) were tried
                b = bisect.bisect_right(self.EDGES, conf[j])
                tab[j][b] += self.rate * (float(j < a) - tab[j][b])
            val = 1 + a - self.r * cost
            self.dval = val if self.dval is None else self.dval + self.vrate * (val - self.dval)
        self.tok += 0.05 * (1 + a - self.tok)
        self.ms += 0.05 * (cost - self.ms)
        if ms is not None and 0.0 < ms < 10 * cost:  # part of a change is common to every cycle: move them all
            dd = 0.1 * (ms - cost)
            for j in self.v:
                self.v[j] += dd if j == nt else 0.5 * dd


class LoopChannel:
    """Rank 0 -> rank 1 records through shared host memory: rank 0 publishes the draft length of every cycle before it
    queues it, and the end of a generation; rank 1 queues exactly the same cycles. Records are numbered across
    generations; slot n % SLOTS holds (n + 1, value), the tag written last (x86 keeps the two stores in order)."""
    SLOTS = 64

    def __init__(self, rank, path):
        import torch.distributed as dist
        nbytes = self.SLOTS * 16
        if rank == 0:
            with open(path, "wb") as f:
                f.write(b"\0" * nbytes)
        dist.barrier()
        self._f = open(path, "r+b")
        self._mm = mmap.mmap(self._f.fileno(), nbytes)
        self.w = np.ndarray((2 * self.SLOTS,), dtype=np.int64, buffer=self._mm)
        self.n = 0

    def put(self, v):
        s = 2 * (self.n % self.SLOTS)
        self.w[s + 1] = v
        self.w[s] = self.n + 1
        self.n += 1

    def get(self, timeout=300.0):
        s, want, spins, t0 = 2 * (self.n % self.SLOTS), self.n + 1, 0, None
        while int(self.w[s]) != want:
            spins += 1
            if spins > 2000:
                time.sleep(2e-5)
                if t0 is None:
                    t0 = time.time()
                elif time.time() - t0 > timeout:
                    raise RuntimeError(f"no record {self.n} from rank 0 in {timeout:.0f} s")
        v = int(self.w[s + 1])
        self.n += 1
        return v


def wait(ev, timeout=300.0):
    """Wait for a CUDA event, sleeping between queries (the GIL stays free for the server's threads)."""
    if ev.query():
        return
    t0 = time.time()
    while not ev.query():
        time.sleep(5e-5)
        if time.time() - t0 > timeout:
            raise RuntimeError(f"a queued cycle did not finish in {timeout:.0f} s")


def spin(ev, timeout=300.0):
    """Wait for a CUDA event without sleeping (the draft's end: the GPUs wait for the host's choice meanwhile)."""
    t0 = time.time()
    while not ev.query():
        if time.time() - t0 > timeout:
            raise RuntimeError(f"a queued draft did not finish in {timeout:.0f} s")


class _Pair:
    """A drafting cycle of a fixed length as one replayable object (tools): the draft graph, then a verify graph."""

    def __init__(self, *graphs):
        self.graphs = graphs

    def replay(self):
        for g in self.graphs:
            g.replay()


class SpecDecoder:
    def __init__(self, m, model_dir, k=3, use_graph=True):
        top = json.load(open(os.path.join(model_dir, "config.json")))
        self.visits = tuple(top["mtp_config"]["target_layer_ids"][:-1])
        self.m = m
        self.vd = VerifyDecoder(m, taps=self.visits)
        self.dr = DraftTP(m, self.vd, model_dir)
        self.kmax = min(k, NTM - 1)
        self.use_graph = use_graph
        self.gd, self.gv, self.vout, self._last = None, {}, {}, None
        self.graphs, self.outs = {}, {}
        self.dev = torch.cuda.Event()  # recorded after each draft: its confidences are on the host once it passed
        self.stats = {"cycles": 0, "accepted": 0, "drafted": 0}

    # ------------------------------------------------------------------------------------------- pieces
    def prompt_hook(self):
        """Model.tap_log callable for prefill: injects each prompt chunk's draft context."""
        return self.dr.inject_prompt

    def _draft_eager(self):
        DraftTP.run(self.dr.draft_plan(self.kmax))

    def _verify_eager(self, nt):
        self.vd.step(nt)
        DraftTP.run(self.dr.inject_plan(nt))
        g = self.vd.gather_raw(nt)
        self.vd.decide(g, nt)
        return g

    def capture(self):
        """Build the plans and the CUDA graphs (the draft of kmax tokens; the verify step of nt = 1 .. kmax + 1 tokens
        with the injection of their draft context and the decision), and time them for the policy. graphs / outs: the
        cycles of a fixed draft length k = 0 .. kmax (k > 0: the draft graph, then the verify graph of k + 1 tokens) and
        their gathered logits, for tools."""
        K = self.kmax
        self.dr.draft_plan(K)
        for nt in range(1, K + 2):
            self.vd.plan(nt), self.dr.inject_plan(nt)
        vcost, dcost = {nt: 14.0 + 4.0 * (nt - 1) for nt in range(1, K + 2)}, 2.5
        if not self.use_graph:
            self.vcost, self.dcost = vcost, dcost
            self.cost = {k: vcost[k + 1] + (dcost if k else 0.0) for k in range(K + 1)}
            self.policy = ConfPolicy(K, vcost, dcost)
            return
        # warm-up on a side stream (positions 0..: harmless, a prompt always follows)
        self.vd.pos.zero_()
        self.vd.tok.zero_()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._draft_eager()
            for nt in range(1, K + 2):
                self._verify_eager(nt)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.gd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.gd, capture_error_mode="thread_local"):
            self._draft_eager()
        self.gv = {}
        for nt in range(1, K + 2):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                self.vout[nt] = self._verify_eager(nt)
            self.gv[nt] = g
        torch.cuda.synchronize()
        self.graphs = {k: self.gv[1] if k == 0 else _Pair(self.gd, self.gv[k + 1]) for k in range(K + 1)}
        self.outs = {k: self.vout[k + 1] for k in range(K + 1)}

        def ms(fn):  # the same on both ranks (the graphs all-reduce in lock step)
            fn()
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(4):
                fn()
            torch.cuda.synchronize()
            return (time.time() - t) / 4 * 1e3
        dcost = ms(self.gd.replay)
        vcost = {nt: ms(self.gv[nt].replay) for nt in range(1, K + 2)}
        if self.m.tp.world > 1:  # identical policy decisions on both ranks
            c = torch.tensor([dcost] + [vcost[nt] for nt in range(1, K + 2)], device=self.m.device)
            torch.distributed.broadcast(c, 0)
            dcost, vcost = float(c[0]), {nt: float(c[nt]) for nt in range(1, K + 2)}
        self.vcost, self.dcost = vcost, dcost
        self.cost = {k: vcost[k + 1] + (dcost if k else 0.0) for k in range(K + 1)}
        self.policy = ConfPolicy(K, vcost, dcost)

    def state(self):
        """The captured graphs, outputs and costs (tools: variants captured one after another, swapped by use)."""
        return dict(gd=self.gd, gv=dict(self.gv), vout=dict(self.vout), graphs=dict(self.graphs),
                    outs=dict(self.outs), vcost=dict(self.vcost), dcost=self.dcost, cost=dict(self.cost))

    def use(self, st):
        """Make a state() current, with a fresh policy."""
        for k, v in st.items():
            setattr(self, k, dict(v) if isinstance(v, dict) else v)
        self.policy = ConfPolicy(self.kmax, self.vcost, self.dcost)

    def draft(self):
        """Queue the draft (kmax tokens after the anchor / position the last cycle left, or begin set)."""
        if self.gd is not None:
            self.gd.replay()
        else:
            self._draft_eager()
        self.dev.record()

    def confidences(self):
        """The last draft's confidences, kmax floats (draft_cuda dhead_c), once it has run (spin(self.dev))."""
        if self.dr.f4 != 2:  # (tools: the draft heads without candidates have none)
            return [1.0] * self.kmax
        return self.dr.conf_h[:self.kmax].tolist()

    def verify(self, nt):
        """Queue the verify step of the anchor and the first nt - 1 drafts, the injection and the decision."""
        if nt in self.gv:
            self.gv[nt].replay()
        else:
            self._last = self._verify_eager(nt)

    def launch(self, k):
        """Queue a cycle of k drafts (0: a plain cycle)."""
        if k > 0:
            self.draft()
        self.verify(k + 1)

    def cycle(self, anchor, pos, k):
        """(tools) Draft after `anchor` at position `pos` and verify k (0..kmax) drafts; returns (logits [k + 1, V],
        drafts [k]). The cycle's own decision (greedy unless begin() set sampling) moves vd.tok[0] / vd.pos on."""
        self.vd.tok[0] = anchor
        self.vd.pos.fill_(pos)
        self.launch(k)
        return self.vd.full(self.vout[k + 1] if k + 1 in self.gv else self._last), self.vd.tok[1:k + 1]

    def cycle_auto(self, anchor, pos):
        """(tools) One cycle as the server's policy runs it, synchronously: (logits [nt, V], drafts [nt - 1],
        confidences or None for a plain cycle)."""
        self.vd.tok[0] = anchor
        self.vd.pos.fill_(pos)
        conf = None
        if self.policy.draft_now():
            self.draft()
            spin(self.dev)
            conf = self.confidences()
        nt = 1 if conf is None else self.policy.choose(conf)
        self.verify(nt)
        return self.vd.full(self.vout[nt] if nt in self.gv else self._last), self.vd.tok[1:nt], conf

    def begin(self, anchor, pos, temp, top_p, top_k, seed):
        """A generation's cycles start from `anchor` at `pos`; their decisions use these parameters (Decider.set) and
        are numbered from 0 (outcome)."""
        self.vd.decide.set(temp, top_p, top_k, seed)
        self.vd.tok[0] = anchor
        self.vd.pos.fill_(pos)

    def outcome(self, i):
        """(accepted drafts a, the a drafts kept and the next anchor) of the generation's i-th cycle, once it ran."""
        return self.vd.decide.outcome(i)

    @staticmethod
    def accept(logits, drafts, temp, top_p, top_k, gen):
        """(number of accepted drafts a, next anchor token) on one rank. drafts: list of k ints."""
        k = len(drafts)
        if temp <= 0:
            t = logits.argmax(-1).tolist()
            a = 0
            while a < k and t[a] == drafts[a]:
                a += 1
            return a, int(t[a])
        p = probs_rows(logits, temp, top_p, top_k)
        if k == 0:
            return 0, int(torch.multinomial(p[0], 1, generator=gen))
        d = torch.tensor(drafts, device=logits.device, dtype=torch.long)
        pd = p[torch.arange(k, device=logits.device), d]
        u = torch.rand(k, device=logits.device, generator=gen)
        ok = (u < pd).tolist()
        a = 0
        while a < k and ok[a]:
            a += 1
        if a < k:
            r = p[a].clone()
            r[drafts[a]] = 0.0
            s = r.sum()
            if float(s) <= 0.0:  # the draft had all the mass (cannot really be rejected); keep it
                return a, drafts[a]
            nxt = int(torch.multinomial(r / s, 1, generator=gen))
        else:
            nxt = int(torch.multinomial(p[k], 1, generator=gen))
        return a, nxt
