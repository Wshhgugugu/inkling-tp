"""Image input for Inkling 2: preprocessing (as transformers' Inkling2ImageProcessor) and the vision encoder (as
Inkling2VisionModel), reading the original checkpoint (`model.visual.*`).

Preprocessing: no resize. The image is padded on the right and bottom to a multiple of 40 px (value -1 on the 0..255
scale), normalized to (v - 127.5) / 127.5, and cut into 40x40 tiles; each tile becomes one language-model image token
(<|unused_200054|>). Transparent images are composited onto an 8 px grey checkerboard first.

Encoder: each tile is 2x2 patches of 20 px. Patch embedding + bilinearly interpolated 32x32 position table, a class
token in front, pre-LayerNorm, 23 pre-norm blocks (bidirectional attention with 2D axial RoPE, GELU MLP, layer scale),
then the four patch states of each tile are concatenated and projected (4096 -> GELU -> hidden size of the LLM).
On CUDA the matmuls run in fp16 with the residual stream, norms and RoPE in fp32.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_TOKEN = 200054  # <|unused_200054|>
CONTENT_IMAGE = "<|content_image|>"
PLACEHOLDER = "<|unused_200054|>"


@dataclass
class VCfg:
    hidden: int
    layers: int
    heads: int
    patch: int
    merge: int
    grid: int
    eps: float
    theta: float

    @property
    def tile(self):
        return self.patch * self.merge

    @staticmethod
    def load(model_dir: str) -> "VCfg | None":
        c = json.load(open(os.path.join(model_dir, "config.json")))
        v = c.get("vision_config")
        if not v:
            return None
        rope = v.get("rope_parameters") or {}
        return VCfg(hidden=v.get("hidden_size", 1024), layers=v.get("num_hidden_layers", 23),
                    heads=v.get("num_attention_heads", 16), patch=v.get("native_patch_size", v.get("patch_size", 20)),
                    merge=v.get("adapter_merge_size", v.get("spatial_merge_size", 2)),
                    grid=v.get("posemb_grid_size", 32), eps=v.get("layer_norm_eps", 1e-5),
                    theta=float(rope.get("rope_theta", 10000.0)))


# ----------------------------------------------------------------------------------------------- loading images

def image_bytes(src) -> bytes:
    """Raw bytes of an image given as bytes, a data URL, base64, an http(s) URL or a file path."""
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if isinstance(src, dict):  # OpenAI style {"url": ...}
        src = src.get("url") or src.get("image_url") or src.get("image")
    s = str(src).strip()
    if s.startswith("data:"):
        return base64.b64decode(s.split(",", 1)[1])
    if s.startswith(("http://", "https://")):
        import urllib.request
        req = urllib.request.Request(s, headers={"User-Agent": "inkling_tp"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    if os.path.exists(s):
        with open(s, "rb") as f:
            return f.read()
    try:
        return base64.b64decode(s, validate=True)
    except Exception:  # noqa: BLE001
        raise ValueError("image must be a data URL, base64, an http(s) URL or an existing file path") from None


def preprocess(data: bytes, tile: int = 40, max_tiles: int = 0):
    """Image bytes -> (pixels float32 [rows*cols, tile, tile, 3], rows, cols), as Inkling2ImageProcessor.
    max_tiles > 0 downscales (bicubic, aspect kept) images that would need more tiles; the official processor has no
    such limit."""
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    img.load()
    if max_tiles and math.ceil(img.height / tile) * math.ceil(img.width / tile) > max_tiles:
        s = math.sqrt(max_tiles / (math.ceil(img.height / tile) * math.ceil(img.width / tile)))
        while True:
            w, h = max(1, int(img.width * s)), max(1, int(img.height * s))
            if math.ceil(h / tile) * math.ceil(w / tile) <= max_tiles:
                break
            s *= 0.97
        img = img.resize((w, h), Image.BICUBIC)
    rgba = img.has_transparency_data
    a = np.asarray(img.convert("RGBA" if rgba else "RGB"), dtype=np.int32)  # [H, W, C]
    H, W = a.shape[:2]
    if rgba:  # composite onto a checkerboard of 8 px squares (204 / 153), integer math as the processor
        rows_i = np.arange(H)[:, None] // 8
        cols_i = np.arange(W)[None, :] // 8
        bg = np.where((rows_i + cols_i) % 2 == 0, 204, 153)[..., None]
        alpha = a[..., 3:4]
        a = (a[..., :3] * alpha + bg * (255 - alpha) + 127) // 255
    rows, cols = math.ceil(H / tile), math.ceil(W / tile)
    x = torch.full((rows * tile, cols * tile, 3), -1.0, dtype=torch.float32)
    x[:H, :W] = torch.from_numpy(a.astype(np.float32))
    x = (x - 127.5) / 127.5
    px = x.reshape(rows, tile, cols, tile, 3).permute(0, 2, 1, 3, 4).reshape(rows * cols, tile, tile, 3)
    return px.contiguous(), rows, cols


def digest(px: torch.Tensor) -> str:
    return hashlib.sha1(px.numpy().tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- encoder

def _ln(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps)


def _rotate_pairwise(x):
    x1, x2 = x.view(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class VisionTower:
    def __init__(self, ck, cfg: VCfg, device, dtype, offload=False):
        """offload: keep the weights in pinned host memory and copy them to `device` only while encoding (frees
        ~0.6 GB of GPU memory for the KV caches; costs ~0.1 s per request with images)."""
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.store = torch.device("cpu") if offload else self.device
        p = "model.visual."
        b = p + "backbone."
        pin = (lambda t: t.pin_memory()) if offload else (lambda t: t)  # noqa: E731
        f32 = lambda n: pin(ck.get(n).to(self.store, torch.float32).contiguous())  # noqa: E731
        w = lambda n: pin(ck.get(n).to(self.store, dtype).contiguous())  # noqa: E731
        e = b + "embeddings."
        self.patch_w = w(e + "patch_embedding.weight")
        self.pos = f32(e + "position_embedding")  # [grid*grid, hidden]
        self.cls = f32(e + "class_embedding") + f32(e + "cls_position_embedding")
        self.ln_pre = (f32(b + "ln_pre.weight"), f32(b + "ln_pre.bias"))
        self.layers = []
        for i in range(cfg.layers):
            q = f"{b}layers.{i}."
            a = q + "self_attn."
            self.layers.append({
                "ln1": (f32(q + "ln_1.weight"), f32(q + "ln_1.bias")),
                "ln2": (f32(q + "ln_2.weight"), f32(q + "ln_2.bias")),
                "ls1": f32(q + "ls_1.gamma"), "ls2": f32(q + "ls_2.gamma"),
                "qkv_w": torch.cat([w(a + "q_proj.weight"), w(a + "k_proj.weight"), w(a + "v_proj.weight")]),
                "qkv_b": torch.cat([w(a + "q_proj.bias"), w(a + "k_proj.bias"), w(a + "v_proj.bias")]),
                "o_w": w(a + "out_proj.weight"), "o_b": w(a + "out_proj.bias"),
                "fc1_w": w(q + "mlp.c_fc.weight"), "fc1_b": w(q + "mlp.c_fc.bias"),
                "fc2_w": w(q + "mlp.c_proj.weight"), "fc2_b": w(q + "mlp.c_proj.bias"),
            })
        self.proj_in, self.proj_out = w(p + "proj_in.weight"), w(p + "proj_out.weight")
        hd = cfg.hidden // cfg.heads
        sd = hd // 2
        self.inv_freq = (1.0 / (cfg.theta ** (torch.arange(0, sd, 2, dtype=torch.float32) / sd))).to(self.device)
        if offload:
            self.layers = [{k: (tuple(pin(t) for t in v) if isinstance(v, tuple) else v) for k, v in L.items()}
                           for L in self.layers]

    def _swap(self, fn):
        """Apply fn to every weight tensor attribute (incl. tuples and the layer dicts); returns the old values."""
        old = {}
        for k, v in list(vars(self).items()):
            if isinstance(v, torch.Tensor) and k != "inv_freq":
                old[k] = v
                setattr(self, k, fn(v))
            elif isinstance(v, tuple) and v and all(isinstance(t, torch.Tensor) for t in v):
                old[k] = v
                setattr(self, k, tuple(fn(t) for t in v))
        old["layers"] = self.layers
        self.layers = [{k: (tuple(fn(t) for t in v) if isinstance(v, tuple) else fn(v)) for k, v in L.items()}
                       for L in self.layers]
        return old

    def _lin(self, x, w, b=None):
        return F.linear(x.to(self.dtype), w, b)

    def _interp(self, gh, gw):
        """Bilinear (align_corners=False) taps into the grid x grid position table for a gh x gw patch grid, in
        2x2-merge-block order. Returns indices and weights [P, 4]."""
        g, m = self.cfg.grid, self.cfg.merge
        n = gh * gw
        k = torch.arange(n)
        bw = gw // m
        row = (k // (m * m * bw)) * m + (k // m) % m
        col = ((k // (m * m)) % bw) * m + k % m

        def taps(idx, size):
            src = (idx.float() + 0.5) * g / size - 0.5
            fl = torch.floor(src)
            off = torch.arange(2)
            t = (fl.long()[:, None] + off).clamp(0, g - 1)
            wt = (1 - (src[:, None] - fl[:, None] - off).abs()).clamp(min=0)
            return t, wt

        ht, hw = taps(row, gh)
        wt, ww = taps(col, gw)
        idx = (ht[:, :, None] * g + wt[:, None, :]).reshape(n, 4)
        wts = (hw[:, :, None] * ww[:, None, :]).reshape(n, 4)
        return idx.to(self.device), wts.to(self.device), row, col

    @torch.no_grad()
    def encode(self, px: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """px [rows*cols, tile, tile, 3] (preprocess output) -> one feature per tile [rows*cols, llm hidden] (fp32)."""
        if self.store == self.device:
            return self._encode(px, rows, cols)
        old = self._swap(lambda t: t.to(self.device, non_blocking=True))
        try:
            return self._encode(px, rows, cols)
        finally:
            for k, v in old.items():
                setattr(self, k, v)

    def _encode(self, px: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        cfg = self.cfg
        m, p, Hd, nh = cfg.merge, cfg.patch, cfg.hidden, cfg.heads
        hd = Hd // nh
        n_tiles = rows * cols
        x = px.to(self.device, torch.float32).reshape(n_tiles, m, p, m, p, 3).transpose(2, 3).reshape(-1, p * p * 3)
        h = self._lin(x, self.patch_w).float()  # [P, hidden], patches in merge-block order
        idx, wts, row, col = self._interp(rows * m, cols * m)
        h = h + (self.pos[idx] * wts[..., None]).sum(1)
        seq = torch.cat([self.cls[None], h])  # class token first
        seq = _ln(seq, *self.ln_pre, cfg.eps)
        # 2D axial RoPE: patches at (row + 1, col + 1), the class token at (0, 0); width angles first
        pos = torch.zeros(seq.shape[0], 2, dtype=torch.float32)
        pos[1:, 0], pos[1:, 1] = row.float() + 1, col.float() + 1
        fr = pos.to(self.device)[..., None] * self.inv_freq  # [L, 2, hd/4]
        ang = torch.cat([fr[:, 1], fr[:, 0]], dim=-1).repeat_interleave(2, dim=-1)  # [L, hd]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        L = seq.shape[0]
        for ly in self.layers:
            a = _ln(seq, *ly["ln1"], cfg.eps)
            qkv = self._lin(a, ly["qkv_w"], ly["qkv_b"]).float().view(L, 3, nh, hd)
            q, k, v = qkv.unbind(1)
            q = q * cos + _rotate_pairwise(q) * sin
            k = k * cos + _rotate_pairwise(k) * sin
            o = F.scaled_dot_product_attention(q.to(self.dtype).transpose(0, 1)[None], k.to(self.dtype).transpose(0, 1)[None],
                                               v.to(self.dtype).transpose(0, 1)[None])
            o = o[0].transpose(0, 1).reshape(L, Hd)
            seq = seq + ly["ls1"] * self._lin(o, ly["o_w"], ly["o_b"]).float()
            a = _ln(seq, *ly["ln2"], cfg.eps)
            hmid = F.gelu(self._lin(a, ly["fc1_w"], ly["fc1_b"]).float())
            seq = seq + ly["ls2"] * self._lin(hmid, ly["fc2_w"], ly["fc2_b"]).float()
        merged = seq[1:].reshape(n_tiles, m * m * Hd)
        return self._lin(F.gelu(self._lin(merged, self.proj_in).float()), self.proj_out).float()
