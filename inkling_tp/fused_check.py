"""Fused decode vs Model.decode (the reference) on the real model, both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.fused_check MODEL_DIR [STEPS]

1. Prefill a chat prompt (reference path), then run STEPS greedy decode steps with the reference, recording every
   stage of every layer application in the first step.
2. Restore the prompt state and run the fused decode on the same tokens: compare the stages of the first step, and the
   logits and greedy tokens of all steps.
3. Time the fused step eagerly and as a CUDA graph.
Run with INKLING_COMPILE=0 so the reference does not spend a minute in torch.compile. INKLING_CHECK_W8=1 /
INKLING_CHECK_KV8=1: int8 decode weights / int8 KV caches, as the server runs.
"""
from __future__ import annotations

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


def rel_err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-20)).item()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    model_dir = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    t0 = time.time()
    m = Model(model_dir, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_check")
    if os.environ.get("INKLING_CHECK_W8", "0") == "1":  # as the server runs: int8 decode weights, fp16 freed
        m.enable_w8(drop_fp16=True)
    if os.environ.get("INKLING_CHECK_KV8", "0") == "1":  # int8 KV caches (the reference reads them too)
        m.set_kv8(True)
    fd = FusedDecoder(m)
    say(f"loaded in {time.time() - t0:.0f} s; fused plan: {len(fd.plan)} ops, about {fd.n_kernels()} kernels per step")
    tok = Tok(model_dir)
    ids = tok.encode(render([{"role": "user", "content": "用一句话介绍你自己。"}], "low"))
    tok_t = torch.zeros(1, dtype=torch.long, device="cuda")
    pos_t = torch.zeros(1, dtype=torch.long, device="cuda")

    m.reset()
    lg = m.prefill(ids, 0)
    torch.cuda.synchronize()
    snap = m.snapshot()
    ref_tok, ref_lg, ref_tr = [], [], {}
    t, pos = int(lg.argmax()), len(ids)
    for s in range(steps):
        tok_t.fill_(t)
        pos_t.fill_(pos)
        m.trace = ref_tr if s == 0 else None
        out = m.decode(tok_t, pos_t)
        m.trace = None
        ref_tok.append(t)
        ref_lg.append(out.float().clone())
        t, pos = int(out.argmax()), pos + 1
    torch.cuda.synchronize()
    say("reference greedy:", repr(tok.decode(ref_tok[1:] + [t])))

    m.restore(snap)
    fz_tr, worst, agree, fz_tok = {}, 0.0, 0, []
    pos = len(ids)
    for s in range(steps):
        tok_t.fill_(ref_tok[s])
        pos_t.fill_(pos)
        out = fd.decode(tok_t, pos_t, trace=fz_tr if s == 0 else None)
        worst = max(worst, rel_err(out, ref_lg[s]))
        agree += int(int(out.argmax()) == int(ref_lg[s].argmax()))
        fz_tok.append(int(out.argmax()))
        pos += 1
    torch.cuda.synchronize()
    say("fused greedy:    ", repr(tok.decode(fz_tok)))
    say(f"logits over {steps} steps: max rel err {worst:.2e}; same greedy token in {agree}/{steps}")

    # stage report (first step)
    bad, first_bad = 0, None
    keys = [k for k in ref_tr if k in fz_tr]
    for k in keys:
        a, b = fz_tr[k], ref_tr[k]
        if k[-1] == "ids":
            ok = torch.equal(a.sort().values, b.sort().values)
            e = 0.0 if ok else 1.0
        else:
            n = min(a.numel(), b.numel())
            e = rel_err(a.flatten()[:n], b.flatten()[:n])
            ok = e < 2e-2
        if not ok:
            bad += 1
            first_bad = first_bad or (k, e)
    missing = [k for k in ref_tr if k not in fz_tr]
    say(f"stages compared: {len(keys)}, over tolerance: {bad}, missing in fused trace: {len(missing)}")
    if first_bad:
        say(f"first mismatch: {first_bad[0]} rel err {first_bad[1]:.2e}")
        app = first_bad[0][0]
        for k in keys:
            if k[0] == app or (isinstance(app, int) and isinstance(k[0], int) and k[0] == app - 1):
                if k[-1] == "ids":
                    say(f"  {k}: fused {fz_tr[k].sort().values.tolist()} reference {ref_tr[k].sort().values.tolist()}")
                else:
                    say(f"  {k}: rel err {rel_err(fz_tr[k].flatten()[:ref_tr[k].numel()], ref_tr[k].flatten()):.2e}")
    errs = {}
    for k in keys:
        if k[-1] != "ids":
            errs.setdefault(k[-1], []).append(rel_err(fz_tr[k].flatten()[:ref_tr[k].numel()], ref_tr[k].flatten()))
    say("max rel err per stage: " + ", ".join(f"{n} {max(v):.1e}" for n, v in errs.items()))

    # timing
    tok_t.fill_(ref_tok[-1])
    pos_t.fill_(pos)

    def timed(fn, n):
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t1) / n * 1e3

    say(f"fused step, eager: {timed(lambda: fd.decode(tok_t, pos_t), 5):.2f} ms")
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fd.decode(tok_t, pos_t)
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fd.decode(tok_t, pos_t)
    ms = timed(g.replay, 50)
    say(f"fused step, CUDA graph: {ms:.2f} ms ({1e3 / ms:.1f} steps/s)")
    if os.environ.get("INKLING_CATEGORIES", "0") == "1":
        # time each kind of op alone (in plan order, one CUDA graph per kind) to see whether kernels slow down
        # inside the full step; also the GPU clocks
        import subprocess
        say(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                            "clocks_throttle_reasons.active", "--format=csv"], capture_output=True, text=True).stdout)
        kinds = {}
        for op in fd.plan:
            kinds.setdefault(op[0], []).append(op)
        tp_, tq_ = tok_t.data_ptr(), pos_t.data_ptr()

        def run_ops(ops):
            for name, fn, P, I, D, _ in ops:
                P = [tp_ if v == "<tok>" else tq_ if v == "<pos>" else v for v in P]
                fn(P, I) if D is None else fn(P, I, D)

        tot = 0.0
        for kind, ops in kinds.items():
            run_ops(ops)
            torch.cuda.synchronize()
            gk = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gk):
                run_ops(ops)
            t_ms = timed(gk.replay, 20)
            tot += t_ms
            say(f"  {kind:9s} {len(ops):4d} ops alone: {t_ms:7.3f} ms ({t_ms / len(ops) * 1e3:6.1f} us each)")
        say(f"  sum of kinds: {tot:.2f} ms (full step {ms:.2f} ms)")
        t_ms = timed(g.replay, 50)
        say(f"full step again: {t_ms:.2f} ms")
        say(subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                            "clocks_throttle_reasons.active", "--format=csv"], capture_output=True, text=True).stdout)
    if os.environ.get("INKLING_PROFILE", "0") == "1":
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
        if rank == 0:
            rows = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)
            total = sum(e.device_time_total for e in rows) / 3 / 1e3
            print(f"GPU kernel time per step (sum): {total:.2f} ms; {sum(e.count for e in rows) // 3} kernels", flush=True)
            for e in rows[:24]:
                us = e.device_time_total / max(e.count, 1)
                print(f"  {e.device_time_total / 3 / 1e3:7.3f} ms  {e.count // 3:4d}x {us:8.1f} us  {e.key[:90]}",
                      flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
