"""GPU check of the CUDA kernels against the PyTorch reference paths, on real expert weights.
python -m inkling_tp.selftest MODEL_DIR"""
from __future__ import annotations

import sys
import time

import torch

from . import kernels
from .engine import TP, Cfg, Checkpoint, Layer, Model, _chunk_bytes, unchunk


class _Experts(Model):
    """Just enough of Model to load a few layers' experts (rank 0 of 2)."""

    def __init__(self, model_dir, layers, device="cuda:0"):
        self.cfg, self.tp, self.device = Cfg.load(model_dir), TP(0, 2), torch.device(device)
        self.wdtype, self.max_ctx = torch.float16, 0
        self.kern = kernels.load()
        self.nhl, self.nkvl, self.Il = self.cfg.nh // 2, self.cfg.nkv // 2, self.cfg.I // 2
        self.e4m3, self.e2m1 = kernels.e4m3_table().to(self.device), kernels.E2M1.to(self.device)
        ck = Checkpoint(model_dir)
        self.lws = {}
        for L in layers:
            lw = Layer()
            self._load_experts(ck, f"model.llm.layers.{L}.mlp.experts.", lw)
            self.lws[L] = lw


def ref_moe(m, lw, x, idx, wts):
    cb, sb = _chunk_bytes(lw.efmt)
    W13, S13 = unchunk(lw.W13[idx], cb), unchunk(lw.S13[idx], sb)
    W2, S2 = unchunk(lw.W2[idx], cb), unchunk(lw.S2[idx], sb)
    if lw.efmt == "nvfp4":
        w13 = kernels.deq_nvfp4(W13, S13, lw.f13[idx], m.e2m1, m.e4m3)
        w2 = kernels.deq_nvfp4(W2, S2, lw.f2[idx], m.e2m1, m.e4m3)
    else:
        w13 = kernels.deq_mxfp8(W13, S13, m.e4m3)
        w2 = kernels.deq_mxfp8(W2, S2, m.e4m3)
    gu = torch.einsum("krh,h->kr", w13, x.float())
    act = m._act(gu)
    y = torch.einsum("khi,ki->kh", w2, act)
    return (wts[:, None] * y).sum(0), w13, w2


def check_moe(model_dir):
    m = _Experts(model_dir, [0, 20])
    cfg = m.cfg
    g = torch.Generator(device="cuda:0").manual_seed(1)
    for L, lw in m.lws.items():
        worst = 0.0
        for trial in range(4):
            x = torch.randn(cfg.H, device="cuda:0", generator=g)
            x = (x / x.square().mean().sqrt()).half()
            idx = torch.randperm(cfg.E, device="cuda:0", generator=g)[:cfg.topk]
            wts = torch.rand(cfg.topk, device="cuda:0", generator=g) + 0.1
            ref, w13, w2 = ref_moe(m, lw, x, idx, wts)
            out = m.kern.moe_decode(lw, x, idx, wts, cfg.gate_cap, cfg.up_cap)
            worst = max(worst, ((out - ref).abs().max() / ref.abs().max()).item())
        d13 = m.kern.deq_experts(lw, idx, 13).float()
        d2 = m.kern.deq_experts(lw, idx, 2).float()
        dq = max((d13 - w13).abs().max().item(), (d2 - w2).abs().max().item())
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(50):
            m.kern.moe_decode(lw, x, idx, wts, cfg.gate_cap, cfg.up_cap)
        torch.cuda.synchronize()
        us = (time.time() - t) / 50 * 1e6
        nbytes = sum(t.numel() * t.element_size() for t in (lw.W13[idx], lw.S13[idx], lw.W2[idx], lw.S2[idx]))
        print(f"moe layer {L} ({lw.efmt}): rel err {worst:.2e}; dequant max err {dq:.2e}; "
              f"{us:.0f} us/call = {nbytes / us / 1e3:.0f} GB/s", flush=True)


def check_attn(model_dir):
    cfg = Cfg.load(model_dir)
    m = _Experts.__new__(_Experts)
    m.cfg, m.kern = cfg, kernels.load()
    dev, nh, nkv, hd, E = "cuda:0", cfg.nh // 2, cfg.nkv // 2, cfg.hd, cfg.rel_extent
    g = torch.Generator(device=dev).manual_seed(2)
    for full, n in ((False, cfg.window + 64), (True, 4096)):
        worst = 0.0
        kc = torch.randn(n, nkv, hd, device=dev, generator=g)
        kc = (kc / kc.norm(dim=-1, keepdim=True) * 20).half()
        vc = torch.randn(n, nkv, hd, device=dev, generator=g).half()
        for pos in (0, 5, 700, 1023, 1024, 1500, 3000, 4095):
            if not full and pos > 3000:
                continue
            if full and pos >= n:
                continue
            q = torch.randn(1, nh, hd, device=dev, generator=g) * 2
            rel = torch.randn(1, nh, E, device=dev, generator=g)
            sink = torch.randn(1, nh, device=dev, generator=g)
            P = torch.tensor([pos], device=dev)
            out = m.kern.attn_decode(q, kc, vc, rel, sink, P, full, cfg.window)
            s = torch.arange(n, device=dev)
            Pk = s if full else P - torch.remainder(P - s, n)
            d = P.view(1, 1) - Pk.view(1, -1)
            allowed = (d >= 0) & (Pk.view(1, -1) >= 0)
            if not full:
                allowed = allowed & (d < cfg.window)
            ref = Model._attend(m, q, kc, vc, rel, sink, d, allowed)
            worst = max(worst, (out - ref).abs().max().item())
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(100):
            m.kern.attn_decode(q, kc, vc, rel, sink, P, full, cfg.window)
        torch.cuda.synchronize()
        print(f"attention {'full' if full else 'sliding'}: max abs err {worst:.2e}; "
              f"{(time.time() - t) / 100 * 1e6:.0f} us/call at pos {int(P)}", flush=True)


if __name__ == "__main__":
    check_moe(sys.argv[1])
    check_attn(sys.argv[1])
