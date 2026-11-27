"""GPU check of the vision encoder on the real weights: fp16 matmuls (as served) vs an fp32 run, and timing.
python -m inkling_tp.vision_check MODEL_DIR [IMAGE ...]"""
from __future__ import annotations

import io
import sys
import time

import numpy as np
import torch

from .engine import Checkpoint
from .vision import VCfg, VisionTower, image_bytes, preprocess


def synthetic(w, h, seed=0):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    im = Image.fromarray((rng.random((h, w, 3)) * 60 + 150).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([w // 10, h // 5, w // 3, h * 4 // 5], fill=(220, 30, 30))
    d.ellipse([w // 2, h // 5, w * 4 // 5, h * 3 // 4], fill=(30, 60, 220))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main():
    d = sys.argv[1]
    cfg = VCfg.load(d)
    ck = Checkpoint(d)
    t = time.time()
    v16 = VisionTower(ck, cfg, "cuda:0", torch.float16)
    v32 = VisionTower(ck, cfg, "cuda:0", torch.float32)
    print(f"vision encoder loaded in {time.time() - t:.0f} s ({cfg.layers} layers, hidden {cfg.hidden})", flush=True)
    images = [(f"synthetic {w}x{h}", synthetic(w, h)) for w, h in ((480, 160), (640, 480), (1280, 960))]
    images += [(p, image_bytes(p)) for p in sys.argv[2:]]
    for name, data in images:
        px, r, c = preprocess(data)
        f32 = v32.encode(px, r, c)
        f16 = v16.encode(px, r, c)
        rel = ((f16 - f32).norm(dim=-1) / f32.norm(dim=-1)).max().item()
        cos = torch.nn.functional.cosine_similarity(f16, f32, dim=-1).min().item()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(3):
            v16.encode(px, r, c)
        torch.cuda.synchronize()
        ms = (time.time() - t) / 3 * 1e3
        print(f"{name}: {r}x{c} = {r * c} image tokens; fp16 vs fp32 max rel err {rel:.1e}, min cosine {cos:.6f}; "
              f"{ms:.0f} ms per image (fp16); feature rms {f32.square().mean().sqrt().item():.3f}", flush=True)


if __name__ == "__main__":
    main()
