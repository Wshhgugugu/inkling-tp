"""Multi-token verify step (verify.VerifyDecoder) vs the reference prompt path (Model.prefill), real model, both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.spec_check MODEL_DIR

A: NTM tokens after a prompt -> logits and draft features vs Model.prefill(all_logits).
B: rejected tail: after A, the next step starts 2 positions later (as if 1 of the drafts was accepted) -> vs
   Model.prefill(X[:2]) + Model.prefill(Y).
C: nt = 1..NTM-1 prefixes of A. Logits: the largest error relative to the largest logit, KL(prompt path || step) and
   the largest error over the prompt path's top 20 tokens.
D: the experts' tensor-core kernels against the CUDA-core kernels on every layer's own inputs of an NTM-token step.
F: the step's routing against the same step with CUDA-core experts. The router's top-k is a hard choice: a different
   summation order flips near-ties, and a token whose experts differ then differs from the prompt path beyond rounding
   (round 24: one flip at a 2.2e-4 margin in layer 9 gave A an error of 0.229 in the server configuration, KL 3e-6,
   with every kernel right).
Then CUDA-graph timing of the step for nt = 1..NTM (and the single-token fused step).
$INKLING_SPEC_CHECK_W8=1: the server's weight configuration (int8 copies of the dense weights, tiled for the tensor
cores, int8 KV caches) on both paths; else fp16 weights (the verify step's GEMVs on CUDA cores).
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .fused import FusedDecoder
from .textio import Tok, render
from .verify import NTM, VerifyDecoder


def rel_err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-20)).item()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    t0 = time.time()
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_spec", gcap=NTM * ((Vl + 255) // 256 * 256))
    from .cuda_ops import attach_p2p
    say(attach_p2p(m, kernels.load(), rank, world))
    if os.environ.get("INKLING_SPEC_CHECK_W8", "0") == "1":
        m.enable_w8(drop_fp16=True)
        m.set_kv8(True)
        m.alloc_cache(4096)
        say("server weight configuration: int8 weights (tiled copies), int8 KV caches")
    visits = tuple(json.load(open(os.path.join(d, "config.json")))["mtp_config"]["target_layer_ids"][:-1])
    vd = VerifyDecoder(m, taps=visits)
    say(f"loaded in {time.time() - t0:.0f} s; verify plan nt={NTM}: {len(vd.plan(NTM))} ops, {vd.n_kernels(NTM)} "
        "kernels")
    tok = Tok(d)
    ids = tok.encode(render([{"role": "user", "content": "Explain in two sentences why the sky is blue."}], "none"))
    P0 = len(ids)
    m.reset()
    lg = m.prefill(ids, 0)
    snap = m.snapshot()
    toks, pos, t = [], P0, int(lg.argmax())
    for _ in range(NTM + 4):  # greedy continuation (reference path, one token at a time)
        toks.append(t)
        t = int(m.prefill([t], pos).argmax())
        pos += 1
    say("continuation:", repr(tok.decode(toks)))
    X, Y = toks[:NTM], toks[2:NTM + 2]

    def ref(parts):
        m.restore(snap)
        p, out, taps = P0, None, None
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            if last:
                m.tap_log, m.tap_visits = [], visits
            out = m.prefill(part, p, chunk=len(part), all_logits=last)
            if last:
                taps = torch.cat(m.tap_log)
                m.tap_log = None
            p += len(part)
        return out.float(), taps

    refA, tapA = ref([X])
    refB, tapB = ref([X[:2], Y])

    def fused(parts_pos):
        m.restore(snap)
        vd.import_states(P0)
        out = None
        for part, p in parts_pos:
            nt = len(part)
            vd.tok[:nt] = torch.tensor(part, device=vd.tok.device)
            vd.pos.fill_(p)
            vd.step(nt)
            out = vd.gather(nt).float()
        return out, vd.taps[:len(parts_pos[-1][0])].clone()

    def kl_top(f, r):
        """KL(softmax(r) || softmax(f)), the largest over the tokens, and the largest logit error over r's top 20."""
        kl, top = 0.0, 0.0
        for i in range(f.shape[0]):
            lp, lq = torch.log_softmax(r[i], -1), torch.log_softmax(f[i], -1)
            kl = max(kl, float((lp.exp() * (lp - lq)).sum()))
            t = r[i].topk(20).indices
            top = max(top, float((f[i, t] - r[i, t]).abs().max()))
        return f"KL {kl:.1e}, top-20 logits within {top:.2f}"

    fA, ftA = fused([(X, P0)])
    say(f"A ({NTM} tokens): logits rel err {rel_err(fA, refA):.2e} (per token "
        + " ".join(f"{rel_err(fA[i], refA[i]):.1e}" for i in range(NTM)) + f"), {kl_top(fA, refA)}; greedy "
        f"{fA.argmax(-1).tolist()} vs {refA.argmax(-1).tolist()}; features rel err {rel_err(ftA, tapA):.2e}")
    fB, ftB = fused([(X, P0), (Y, P0 + 2)])
    say(f"B (after a rejected tail): logits rel err {rel_err(fB, refB):.2e}, {kl_top(fB, refB)}; greedy "
        f"{fB.argmax(-1).tolist()} vs {refB.argmax(-1).tolist()}; features rel err {rel_err(ftB, tapB):.2e}")
    for nt in range(1, NTM):
        fC, _ = fused([(X[:nt], P0)])
        say(f"C nt={nt}: logits rel err {rel_err(fC, refA[:nt]):.2e}, {kl_top(fC, refA[:nt])}; greedy same: "
            f"{fC.argmax(-1).tolist() == refA[:nt].argmax(-1).tolist()}")

    def run(nt, hook):  # A's first nt tokens, op by op; hook(P, I, D) before each MoE op
        m.restore(snap)
        vd.import_states(P0)
        vd.tok[:nt] = torch.tensor(X[:nt], device=vd.tok.device)
        vd.pos.fill_(P0)
        for name, fn, P, I, D in vd.plan(nt):
            if name == "moe":
                hook(P, I, D)
            if D is None:
                fn(P, I)
            else:
                fn(P, I, D)
        torch.cuda.synchronize()

    # D: the experts on tensor cores (spec_cuda moe_gu_t + moe_down_t) vs the CUDA-core kernels on every NVFP4 layer's
    # own inputs of an NTM-token step (local sums into scratch buffers, no inbox)
    act, ahl, oc, ot = (torch.empty_like(t) for t in (vd.act, vd.act_hl, vd.mo, vd.mo))
    worst = []

    def kernels_vs(P, I, D):
        if I[0] != 0:
            return
        pc = list(P[:11])
        pc[7], pc[10] = act.data_ptr(), oc.data_ptr()
        vd.ext.v_moe(pc, list(I[:7]) + [0], D)
        pt = list(pc)
        pt[10] = ot.data_ptr()
        vd.ext.v_moe(pt + [ahl.data_ptr()], list(I[:7]) + [24], D)
        a, b = oc[:I[4]], ot[:I[4]]
        worst.append(((a - b).abs().amax(-1) / a.abs().amax(-1).clamp(min=1e-20)).max())

    run(NTM, kernels_vs)
    say(f"D: experts, tensor-core vs CUDA-core kernels on the step's own inputs ({NTM} tokens, {len(worst)} NVFP4 "
        f"layers): within {torch.stack(worst).max().item():.1e} of each token's largest output")
    del act, ahl, oc, ot

    # F: the step's routing against the same step with CUDA-core experts. Hard top-k choices flip at near-ties under
    # any change of summation order; where one flips, the logits part from the prompt path's (A) with no kernel wrong
    if any(vd.moe_ddn):
        cfg, ddn0 = vd.cfg, list(vd.moe_ddn)
        seq = list(range(cfg.loop_end))  # (the layer of each MoE op: the loop's passes repeat layers)
        for _ in range(1, cfg.passes):
            seq += list(range(cfg.loop_start, cfg.loop_end))
        seq += list(range(cfg.loop_end, cfg.n_layers))

        def route(ddn):
            vd.moe_ddn, vd.plans, rec = list(ddn), {}, []
            run(NTM, lambda P, I, D: rec.append((vd.ids[:NTM].clone(), vd.rlog[:NTM].clone())))
            return rec

        ra, rb = route([0] * NTM), route(ddn0)
        vd.moe_ddn, vd.plans = ddn0, {}
        flips = []
        for i, ((ia, la), (ib, _)) in enumerate(zip(ra, rb)):
            for u in range(NTM):
                if set(ia[u].tolist()) != set(ib[u].tolist()):
                    key = (torch.sigmoid(la[u].float()) + m.layers[seq[i]].router_bias.float()).topk(cfg.topk + 1)
                    flips.append((i, seq[i], u, float(key.values[-2] - key.values[-1])))
        if flips:
            i, L, u, mg = flips[0]
            say(f"F: routing vs the same step with CUDA-core experts: {len(flips)} (MoE op, token) choices differ, the "
                f"first at op {i} (layer {L}), token {u}, its 8th and 9th keys {mg:.1e} apart")
        else:
            say("F: routing vs the same step with CUDA-core experts: identical at every MoE op")

    # timing (CUDA graphs); positions continue after the prompt
    def timed(fn, n):
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t1) / n * 1e3

    m.restore(snap)
    vd.import_states(P0)
    vd.pos.fill_(P0)
    res = {}
    for nt in range(1, NTM + 1):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            vd.step(nt)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            vd.step(nt)
        res[nt] = timed(g.replay, 30)
        tg = timed(lambda: vd.gather(nt), 30)
        say(f"verify step nt={nt}: {res[nt]:.2f} ms ({vd.n_kernels(nt)} kernels); logits gather {tg:.2f} ms")
        del g
    fd = FusedDecoder(m)
    tok_t = torch.tensor([X[0]], device="cuda")
    pos_t = torch.tensor([P0], device="cuda")
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fd.decode(tok_t, pos_t)
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fd.decode(tok_t, pos_t)
    say(f"single-token fused step: {timed(g.replay, 30):.2f} ms")
    if os.environ.get("INKLING_PROFILE", "0") == "1":
        from torch.profiler import ProfilerActivity, profile
        for nt in (1, NTM):
            gp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gp):
                vd.step(nt)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    gp.replay()
                torch.cuda.synchronize()
            if rank == 0:
                rows = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)
                total = sum(e.device_time_total for e in rows) / 3 / 1e3
                print(f"nt={nt} GPU kernel time per step (sum): {total:.2f} ms", flush=True)
                for e in rows[:14]:
                    print(f"  {e.device_time_total / 3 / 1e3:7.3f} ms  {e.count // 3:4d}x "
                          f"{e.device_time_total / max(e.count, 1):8.1f} us  {e.key[:70]}", flush=True)
            del gp
    dist.barrier()


if __name__ == "__main__":
    main()
