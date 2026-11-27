"""int8 decode weights (Model.enable_w8) vs fp16, real model, both GPUs:
torchrun --nproc_per_node 2 -m inkling_tp.w8_check MODEL_DIR [N]

Per prompt, the fp16 single-token step generates N greedy tokens; then both weight sets run those tokens teacher-forced
from the prompt state: KL(p_fp16 || p_int8) per position, top-1 agreement, max |logit difference|. Then CUDA-graph
step times: single-token fp16 / int8 and the verify step (nt = 1..4) with int8.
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
from .verify import NTM, VerifyDecoder

PROMPTS = [("Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. "
            "Include a few test cases.", "none"),
           ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
           ("Summarize the main causes of the French Revolution in about 150 words.", "none")]


def graph_ms(fn, n=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fn()
    g.replay()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_w8", gcap=NTM * ((Vl + 255) // 256 * 256))
    fd16 = FusedDecoder(m)
    t = time.time()
    m.enable_w8()
    torch.cuda.synchronize()
    say(f"int8 copies built in {time.time() - t:.1f} s; {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated")
    fd8 = FusedDecoder(m)
    vd8 = VerifyDecoder(m)
    tok = Tok(d)
    tok_t = torch.zeros(1, dtype=torch.long, device="cuda")
    pos_t = torch.zeros(1, dtype=torch.long, device="cuda")
    allkl, allagree, n_all = [], 0, 0
    for text, effort in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        P0 = len(ids)
        m.reset()
        lg = m.prefill(ids, 0)
        snap = m.snapshot()
        seq, l16 = [int(lg.argmax())], []
        for i in range(N):
            tok_t.fill_(seq[-1])
            pos_t.fill_(P0 + i)
            out = fd16.decode(tok_t, pos_t).float()
            l16.append(out.clone())
            seq.append(int(out.argmax()))
        m.restore(snap)
        l8 = []
        for i in range(N):
            tok_t.fill_(seq[i])
            pos_t.fill_(P0 + i)
            l8.append(fd8.decode(tok_t, pos_t).float().clone())
        a, b = torch.stack(l16), torch.stack(l8)
        kl = (torch.softmax(a, -1) * (torch.log_softmax(a, -1) - torch.log_softmax(b, -1))).sum(-1)
        agree = (a.argmax(-1) == b.argmax(-1)).sum().item()
        allkl.append(kl)
        allagree += agree
        n_all += N
        say(f"{text[:30]!r}: KL mean {kl.mean():.2e} max {kl.max():.2e}; top-1 agrees {agree}/{N}; "
            f"max |dlogit| {(a - b).abs().max():.3f}")
    kl = torch.cat(allkl)
    say(f"all: KL mean {kl.mean():.2e}, p99 {torch.quantile(kl, 0.99):.2e}; top-1 agrees {allagree}/{n_all}")
    tok_t.fill_(seq[0])
    pos_t.fill_(P0)
    say(f"single-token step: fp16 {graph_ms(lambda: fd16.decode(tok_t, pos_t)):.2f} ms, "
        f"int8 {graph_ms(lambda: fd8.decode(tok_t, pos_t)):.2f} ms")
    vd8.import_states(P0)
    vd8.pos.fill_(P0)
    say("verify step with int8: " + ", ".join(f"nt={nt} {graph_ms(lambda: vd8.step(nt)):.2f} ms" for nt in (1, 2, 3, 4)))
    dist.barrier()


if __name__ == "__main__":
    main()
