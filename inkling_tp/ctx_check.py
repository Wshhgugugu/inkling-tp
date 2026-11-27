"""Long-context plumbing on the real model, both GPUs: torchrun --nproc_per_node 2 -m inkling_tp.ctx_check MODEL_DIR

1. Prompt attention: the fused long-context path (Model._attn_prefill_eff) vs the masked path, per layer type on
   random inputs and end to end (logits of a 6000-token prompt in chunks of 2048).
2. Prefill speed by chunk size (1024 / 2048 / 4096) on an 8192-token prompt, with int8 decode weights (fp16
   originals freed, as the server runs).
3. Memory: what the server's automatic context sizing would choose.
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


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=16384)
    m.model_dir = d
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_ctx")
    say(f"loaded: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated (embedding in host memory: "
        f"{m.embed_host is not None}, vision offloaded: {m.vision is not None and m.vision.store != m.vision.device})")
    cfg, dev = m.cfg, m.device
    g = torch.Generator(device=dev).manual_seed(0)
    # ---- 1a. per call, random inputs, long context
    for full in (True, False):
        app = next(a for a in range(cfg.n_apps) if cfg.full[m.app_layer(a)] == full)
        pos0, T = 5000, 1500
        h, kv, hd = m.nhl, m.nkvl, cfg.hd
        kfill = torch.randn(m.kc[app].shape, device=dev, generator=g)
        kfill = (kfill / kfill.norm(dim=-1, keepdim=True) * 20).half()
        m.kc[app].copy_(kfill)
        m.vc[app].copy_(torch.randn(m.vc[app].shape, device=dev, generator=g).half())
        q = torch.randn(T, h, hd, device=dev, generator=g) * 2
        k = torch.randn(T, kv, hd, device=dev, generator=g)
        k = k / k.norm(dim=-1, keepdim=True) * 20
        v = torch.randn(T, kv, hd, device=dev, generator=g)
        rel = torch.randn(T, h, cfg.rel_extent, device=dev, generator=g)
        sink = torch.randn(T, h, device=dev, generator=g)
        kc0, vc0 = m.kc[app].clone(), m.vc[app].clone()
        a = m._attn_prefill_masked(app, full, q, k, v, rel, sink, pos0)
        m.kc[app].copy_(kc0)
        m.vc[app].copy_(vc0)
        b = m._attn_prefill_eff(app, full, q, k, v, rel, sink, pos0)
        say(f"prompt attention ({'full' if full else 'sliding'}, {T} queries after {pos0}): max abs diff "
            f"{(a - b).abs().max().item():.2e} (output scale {a.abs().max().item():.2f})")
    # ---- 1b. end to end
    ids = torch.randint(1000, 150000, (6000,), generator=torch.Generator().manual_seed(1)).tolist()
    Model._eff_ok = False
    m.reset()
    la = m.prefill(ids, 0, chunk=2048).float()
    Model._eff_ok = None
    m.reset()
    lb = m.prefill(ids, 0, chunk=2048).float()
    say(f"6000-token prompt, last logits: masked vs fused attention max abs diff {(la - lb).abs().max().item():.3f}, "
        f"argmax {int(la.argmax())} vs {int(lb.argmax())}")
    # ---- 2. chunk sweep with int8 decode weights (fp16 freed); prompt logits fp16 vs int8 first
    m.enable_w8(drop_fp16=True)
    m.reset()
    lc = m.prefill(ids, 0, chunk=2048).float()
    p, q = torch.softmax(lb, -1), torch.log_softmax(lc, -1)
    kl = float((p * (torch.log_softmax(lb, -1) - q)).sum())
    say(f"6000-token prompt, last logits fp16 vs int8 weights (prompt path dequantizes per layer): max abs diff "
        f"{(lb - lc).abs().max().item():.3f}, KL {kl:.2e}, argmax {int(lb.argmax())} vs {int(lc.argmax())}")
    ids = torch.randint(1000, 150000, (8192,), generator=torch.Generator().manual_seed(2)).tolist()
    for chunk in (1024, 2048, 4096):
        m.reset()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t = time.time()
        m.prefill(ids, 0, chunk=chunk)
        torch.cuda.synchronize()
        dt = time.time() - t
        say(f"prefill 8192 tokens in chunks of {chunk}: {8192 / dt:.0f} tok/s; peak extra memory "
            f"{(torch.cuda.max_memory_allocated() - base) / 2**30:.2f} GiB")
    # ---- 3. memory
    from .serve import auto_ctx
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    say(f"after int8 (fp16 freed): {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, {free / 2**30:.2f} GiB "
        f"free; KV {m.kv_bytes_per_position()} bytes/position; auto context with the draft model: "
        f"chunk 1024 -> {auto_ctx(m, True, 1024, world)}, chunk 2048 -> {auto_ctx(m, True, 2048, world)}")
    dist.barrier()


if __name__ == "__main__":
    main()
