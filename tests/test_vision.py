"""Image input vs transformers on the tiny multimodal checkpoint (CPU, fp32):
preprocessing vs Inkling2ImageProcessor (needs torchvision), vision features, and prompt logits with images
(whole and in chunks of 5) at TP 1 and 2. Usage: python tests/test_vision.py TINYV_DIR"""
import io
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp.engine import TP, Model  # noqa: E402
from inkling_tp.vision import preprocess  # noqa: E402


def check_preprocess(ref):
    from PIL import Image
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    proc = Inkling2ImageProcessor()
    rng = np.random.default_rng(1)
    cases = {"ref0": ref["pngs"][0], "ref1": ref["pngs"][1]}
    imgs = {"gray": Image.fromarray(rng.integers(0, 256, (33, 81), dtype=np.uint8), "L"),
            "exact80x120": Image.fromarray(rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)),
            "one_px": Image.fromarray(rng.integers(0, 256, (1, 1, 3), dtype=np.uint8)),
            "la": Image.fromarray(rng.integers(0, 256, (41, 39, 2), dtype=np.uint8), "LA")}
    pal = Image.fromarray(rng.integers(0, 256, (45, 50, 3), dtype=np.uint8)).convert("P")
    pal.info["transparency"] = 3
    imgs["palette_transparent"] = pal
    for name, im in imgs.items():
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        cases[name] = buf.getvalue()
    worst = 0.0
    for name, data in cases.items():
        mine, r, c = preprocess(data)
        out = proc(images=[Image.open(io.BytesIO(data))], return_tensors="pt")
        assert out["image_grid_thw"].tolist() == [[1, r, c]], (name, out["image_grid_thw"], r, c)
        d = (out["pixel_values"].float() - mine).abs().max().item()
        worst = max(worst, d)
        print(f"  preprocess {name:20s} grid {r}x{c}: max|diff| {d:.1e}", flush=True)
    return worst


def run(rank, world, path):
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29523")
        dist.init_process_group("gloo", rank=rank, world_size=world)
    ref = torch.load(os.path.join(path, "ref_vision.pt"))
    m = Model(path, TP(rank, world), "cpu")
    procs = [preprocess(p) for p in ref["pngs"]]
    feats = m.encode_images(procs)
    out = {"feats": (feats - ref["feats"]).abs().max().item() / ref["feats"].abs().max().item()}
    m.reset()
    lg = m.prefill(ref["ids"], 0, all_logits=True, img_feats=feats)
    out["prefill"] = (lg - ref["logits"]).abs().max().item()
    m.reset()
    lg = m.prefill(ref["ids"], 0, chunk=5, all_logits=True, img_feats=feats)
    out["chunk5"] = (lg - ref["logits"]).abs().max().item()
    # greedy continuation with the decode path
    m.reset()
    nxt = int(m.prefill(ref["ids"], 0, img_feats=feats).argmax())
    gen, pos = [nxt], len(ref["ids"])
    for _ in range(5):
        nxt = int(m.decode(torch.tensor([nxt]), torch.tensor([pos])).argmax())
        gen.append(nxt)
        pos += 1
    out["greedy"] = "match" if gen == ref["greedy"] else f"MISMATCH {gen} vs {ref['greedy']}"
    if rank == 0:
        print(f"TP={world}: " + ", ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in out.items()), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    path = sys.argv[1]
    torch.set_num_threads(2)
    ref = torch.load(os.path.join(path, "ref_vision.pt"))
    try:
        print(f"preprocessing vs Inkling2ImageProcessor: worst max|diff| {check_preprocess(ref):.1e}", flush=True)
    except ImportError as e:
        print("preprocessing check skipped:", e)
    run(0, 1, path)
    mp.spawn(run, args=(2, path), nprocs=2)
