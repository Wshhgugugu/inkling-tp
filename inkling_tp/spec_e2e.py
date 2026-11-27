"""Speculative decoding end to end on the real model, both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.spec_e2e MODEL_DIR [N_TOKENS] [K]

In the server's configuration (int8 weights and KV caches). Per prompt: (1) the fused TP draft for the first anchor
vs the PyTorch reference draft model (draft.DSparkRef, on the CPU of rank 0, same prompt features; the fused draft
reads int8 copies, so a near tie may differ); (2) greedy speculative generation vs plain greedy generation with the
single-token fused step (same tokens expected until a near-tied expert choice flips), with acceptance and speed (CUDA
graphs), and the server's adaptive policy (specdec.ConfPolicy).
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
from .fused import FusedDecoder
from .specdec import SpecDecoder
from .textio import EOS, Tok, render
from .verify import NTM

PROMPTS = [("Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. "
            "Include a few test cases.", "none"),
           ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
           ("A train travels 120 km in 1.5 hours. What is its average speed in m/s? Show your steps.", "low")]


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    t0 = time.time()
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_e2e", gcap=NTM * ((Vl + 255) // 256 * 256))
    m.enable_w8(drop_fp16=True)  # (the server's configuration: the draft head rescores from the int8 copies)
    m.set_kv8(True)
    m.alloc_cache(8192)
    spec = SpecDecoder(m, d, k=K, use_graph=True)
    spec.capture()
    fd = FusedDecoder(m)
    say(f"loaded + captured in {time.time() - t0:.0f} s; {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB peak; "
        f"cycle ms by draft length: " + ", ".join(f"k={k}: {v:.1f}" for k, v in spec.cost.items()))
    ref = None
    if rank == 0 and os.environ.get("INKLING_DRAFT_REF", "1") == "1":
        from .draft import DSparkRef
        ref = DSparkRef(d, "cpu", dtype=torch.float32, unembed_dtype=torch.float32)
    tok = Tok(d)
    tok_t = torch.zeros(1, dtype=torch.long, device="cuda")
    pos_t = torch.zeros(1, dtype=torch.long, device="cuda")
    g1 = None
    tot = {"spec_tok": 0, "spec_s": 0.0, "plain_tok": 0, "plain_s": 0.0, "acc": 0, "cyc": 0, "ad_tok": 0, "ad_s": 0.0}
    for text, effort in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        P0 = len(ids)
        m.reset()
        captured = []

        def hook(t, P):
            captured.append(t.cpu())
            spec.dr.inject_prompt(t, P)

        m.tap_log, m.tap_visits = hook, spec.visits
        lg = m.prefill(ids, 0)
        m.tap_log = None
        snap = m.snapshot()
        spec.vd.import_states(P0)
        anchor = int(lg.argmax())
        # (1) first-anchor draft vs the reference
        spec.vd.tok[0] = anchor
        spec.vd.pos.fill_(P0)
        DraftTP.run(spec.dr.draft_plan(K))
        fused_d = spec.vd.tok[1:K + 1].tolist()
        if ref is not None:
            feats = torch.cat(captured)
            kv, f_rnn = ref.context(feats, torch.arange(P0))
            ref_d, _ = ref.draft(anchor, P0, kv, f_rnn, n=K)
            say(f"draft at the first anchor: fused {fused_d} | reference {ref_d} "
                f"({'same' if fused_d == ref_d else 'DIFFERENT'})")
        # (2) greedy speculative generation
        torch.cuda.synchronize()
        t1 = time.time()
        out, p, acc, cyc = [anchor], P0, 0, 0
        while len(out) < N and out[-1] != EOS:
            logits, dr_t = spec.cycle(out[-1], p, K)
            drafts = dr_t.tolist()
            a, nxt = SpecDecoder.accept(logits, drafts, 0.0, 1.0, 0, None)
            out += drafts[:a] + [nxt]
            p += a + 1
            acc, cyc = acc + a, cyc + 1
        torch.cuda.synchronize()
        ts = time.time() - t1
        out = out[:N]
        # plain greedy with the single-token fused step (CUDA graph)
        m.restore(snap)
        if g1 is None:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                fd.decode(tok_t, pos_t)
            torch.cuda.current_stream().wait_stream(st)
            m.restore(snap)
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, capture_error_mode="thread_local"):
                g1_out = fd.decode(tok_t, pos_t)
            m.restore(snap)
        torch.cuda.synchronize()
        t1 = time.time()
        plain, q, top2 = [anchor], P0, [None]
        while len(plain) < len(out):
            tok_t.fill_(plain[-1])
            pos_t.fill_(q)
            g1.replay()
            v, i = g1_out.float().topk(2)
            top2.append((v.tolist(), i.tolist()))
            plain.append(int(i[0]))
            q += 1
        torch.cuda.synchronize()
        tp_ = time.time() - t1
        same = 0
        while same < len(out) and out[same] == plain[same]:
            same += 1
        say(f"{text[:36]!r}: {len(out)} tokens; speculative {len(out) / ts:.1f} tok/s ({cyc} cycles, "
            f"{acc / max(cyc, 1):.2f} drafts accepted per cycle of {K}) vs plain {len(plain) / tp_:.1f} tok/s; "
            f"identical for the first {same} tokens")
        if same < len(out):
            (v1, v2), (i1, i2) = top2[same]
            say(f"  plain top-2 at the split: {i1} {v1:.4f} | {i2} {v2:.4f} (margin {v1 - v2:.4f}); "
                f"speculative took {out[same]}")
            say(f"  speculative: {tok.decode(out[same:same + 12])!r}\n  plain:       {tok.decode(plain[same:same + 12])!r}")
        # adaptive draft length (the server's policy, specdec.ConfPolicy)
        m.restore(snap)
        spec.vd.import_states(P0)
        spec.policy.reset(False)
        torch.cuda.synchronize()
        t1 = time.time()
        ad, p, ks = [anchor], P0, []
        while len(ad) < N and ad[-1] != EOS:
            logits, dr_t, conf = spec.cycle_auto(ad[-1], p)
            drafts = dr_t.tolist()
            k = len(drafts)
            a, nxt = SpecDecoder.accept(logits, drafts, 0.0, 1.0, 0, None)
            spec.policy.observe(k + 1, a, conf)
            ad += drafts[:a] + [nxt]
            p += a + 1
            ks.append(k)
        torch.cuda.synchronize()
        ta = time.time() - t1
        ad = ad[:N]
        hist = [ks.count(k) for k in range(spec.kmax + 1)]
        say(f"  adaptive: {len(ad) / ta:.1f} tok/s, cycles by draft length {hist}, same tokens as the fixed run for "
            f"{next((i for i, (x, y) in enumerate(zip(ad, out)) if x != y), min(len(ad), len(out)))}")
        tot["ad_tok"] += len(ad)
        tot["ad_s"] += ta
        tot["spec_tok"] += len(out)
        tot["spec_s"] += ts
        tot["plain_tok"] += len(plain)
        tot["plain_s"] += tp_
        tot["acc"] += acc
        tot["cyc"] += cyc
    say(f"all: speculative k={K} {tot['spec_tok'] / tot['spec_s']:.1f} tok/s, adaptive {tot['ad_tok'] / tot['ad_s']:.1f}"
        f" tok/s vs plain {tot['plain_tok'] / tot['plain_s']:.1f} tok/s; {tot['acc'] / max(tot['cyc'], 1):.2f} drafts "
        f"accepted per cycle of {K}")
    # cycle cost breakdown (eager pieces, synchronized)
    def timed(fn, n=10):
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t1) / n * 1e3
    say(f"draft k={K}: {timed(lambda: DraftTP.run(spec.dr.draft_plan(K))):.2f} ms eager; "
        f"verify nt={K + 1}: {timed(lambda: spec.vd.step(K + 1)):.2f} ms eager; inject: "
        f"{timed(lambda: DraftTP.run(spec.dr.inject_plan(K + 1))):.2f} ms; gather {timed(lambda: spec.vd.gather(K + 1)):.2f} ms;"
        f" whole cycle (graph) {timed(lambda: spec.graphs[K].replay()):.2f} ms")
    dist.barrier()


if __name__ == "__main__":
    main()
