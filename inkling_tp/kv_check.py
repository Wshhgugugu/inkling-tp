"""Decode quality on real text, both GPUs: int8 vs fp16 KV caches.
torchrun --nproc_per_node 2 -m inkling_tp.kv_check MODEL_DIR [L ...]

The prompt is natural text (the Python sources of the installed torch package, tokenized), L tokens; then the next N
tokens of the same text go through the fused T = 1 step one by one (teacher forcing). Per cache type: the mean
negative log-likelihood of the true next tokens; int8 against fp16 (the reference): KL divergence and top-1 agreement
of the next-token distributions, and the KL of the prompt's last logits (the prompt path with int8 caches). Also the
4-token verify step against the T = 1 steps on the same tokens, per cache type.
"""
from __future__ import annotations

import glob
import os
import sys
import time

import torch
import torch.distributed as dist

from . import fused, kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .textio import Tok
from .verify import NTM

N = 48  # teacher-forced decode steps


def text_ids(model_dir, n):
    """About n tokens of natural text: torch's Python sources in a fixed order (the same on every rank)."""
    tok = Tok(model_dir)
    root = os.path.dirname(torch.__file__)
    ids = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        try:
            src = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        ids += tok.encode(f"# file: {os.path.relpath(f, root)}\n{src}\n")
        if len(ids) >= n:
            break
    return ids[:n]


def stats(a, b):
    """KL(softmax(a) || softmax(b)) per row: (mean, max), and top-1 agreement; a, b [n, V] logits."""
    la, lb = torch.log_softmax(a.float(), -1), torch.log_softmax(b.float(), -1)
    kl = (la.exp() * (la - lb)).sum(-1)
    return kl.mean().item(), kl.max().item(), (a.argmax(-1) == b.argmax(-1)).float().mean().item()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    Ls = [int(a) for a in sys.argv[2:]] or [16384, 65536]
    dev = torch.device(f"cuda:{rank}")
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    m.model_dir = d
    gcap = NTM * ((m.unembed.shape[0] + 255) // 256 * 256)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_kv", gcap=gcap)
    m.enable_w8(drop_fp16=True)
    ids = text_ids(d, max(Ls) + N + 8)
    say(f"text: {len(ids)} tokens of torch sources")
    from .verify import VerifyDecoder
    tok_t = torch.zeros(1, dtype=torch.long, device=dev)
    pos_t = torch.zeros(1, dtype=torch.long, device=dev)
    for L in Ls:
        res = {}
        for kv8 in (False, True):
            m.kv8 = kv8
            m.alloc_cache(L + N + 64)
            m.reset()
            torch.cuda.synchronize()
            t0 = time.time()
            last = m.prefill(ids[:L], 0, chunk=1024).float()
            torch.cuda.synchronize()
            say(f"L={L} {'int8' if kv8 else 'fp16'} KV: prefill {L / (time.time() - t0):.0f} tok/s, "
                f"KV {m.max_ctx * m.kv_bytes_per_position() / 2**30:.2f} GiB")
            snap = m.snapshot()
            fd = fused.FusedDecoder(m)
            m.restore(snap)
            rows = []
            for i in range(N):
                tok_t.fill_(ids[L + i])
                pos_t.fill_(L + i)
                rows.append(fd.decode(tok_t, pos_t).float().clone())
            res[kv8] = (last, torch.stack(rows))
            del fd
            vd = VerifyDecoder(m)
            m.restore(snap)
            vd.import_states(L)
            vd.tok[:4].copy_(torch.tensor(ids[L:L + 4], device=dev))
            vd.pos.fill_(L)
            vd.step(4)
            res[(kv8, "verify")] = vd.gather(4).float().clone()
            del vd
        tgt = torch.tensor(ids[L + 1:L + N + 1], device=dev)

        def nll(x):
            return -torch.log_softmax(x.float(), -1).gather(1, tgt[:, None]).mean().item()

        ref_last, ref = res[False]
        last, x = res[True]
        kl_m, kl_x, agree = stats(ref, x)
        say(f"  L={L} fp16 KV: NLL {nll(ref):.4f} over {N} tokens (reference)")
        say(f"  L={L} int8 KV: NLL {nll(x):.4f}; vs fp16 KL mean {kl_m:.2e} max {kl_x:.2e}, top-1 {agree * 100:.1f}%; "
            f"prompt-end KL {stats(ref_last[None], last[None])[0]:.2e}")
        for kv8 in (False, True):
            a, b, c = stats(res[kv8][1][:4], res[(kv8, "verify")])
            say(f"  L={L} {'int8' if kv8 else 'fp16'} KV: verify step (4 tokens) vs T=1 steps: KL mean {a:.2e} "
                f"max {b:.2e}, top-1 {c * 100:.0f}%")
    dist.barrier()


if __name__ == "__main__":
    main()
