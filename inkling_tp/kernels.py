"""Dequantization helpers (PyTorch) and the CUDA decode kernels (compiled on first use)."""
from __future__ import annotations

import os

import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def e4m3_table():
    """float8_e4m3fn bit pattern -> float32 (256 entries)."""
    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


def deq_nvfp4(Wq, S, f, e2m1, e4m3):
    """Wq [..., rows, cols/2] uint8 (even element in the low nibble), S [..., rows, cols/16] e4m3 bits,
    f [...] per-expert factor -> float32 [..., rows, cols]."""
    vals = torch.stack([e2m1[(Wq & 0xF).long()], e2m1[(Wq >> 4).long()]], dim=-1).flatten(-2)
    sc = e4m3[S.long()]
    vals = (vals.view(*sc.shape, 16) * sc[..., None]).flatten(-2)
    return vals * f[..., None, None]


def deq_mxfp8(Wq, S, e4m3):
    """Wq [..., rows, cols] e4m3 bits, S [..., rows, cols/32] power-of-two exponents -> float32."""
    vals = e4m3[Wq.long()].view(*S.shape, 32) * torch.exp2(S.float() - 127)[..., None]
    return vals.flatten(-2)


_EXT = None


def load():
    """Compile (once) and return the CUDA kernel wrapper."""
    global _EXT
    if _EXT is None:
        from .cuda_ops import CudaOps
        _EXT = CudaOps()
    return _EXT
