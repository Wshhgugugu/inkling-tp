"""Compare the engine with transformers on the tiny random checkpoint (CPU, fp32), at TP 1 and 2.
Usage: python tests/test_tiny.py TINY_DIR"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp.engine import Model, TP  # noqa: E402


def check(model, ref, tag):
    ids, logits = ref["ids"], ref["logits"]
    n = ids.numel()
    out = {}
    model.reset()
    out["prefill"] = (model.prefill(ids, 0, all_logits=True) - logits).abs().max().item()
    model.reset()
    chunks = model.prefill(ids, 0, chunk=5, all_logits=True)
    out["chunk5"] = (chunks - logits).abs().max().item()
    model.reset()
    first = model.prefill(ids[:13], 0)
    worst = (first - logits[12]).abs().max().item()
    for t in range(13, n):
        lg = model.decode(ids[t:t + 1], torch.tensor([t]))
        worst = max(worst, (lg - logits[t]).abs().max().item())
    out["decode"] = worst
    return out


def run(rank, world, path):
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = Model(path, TP(rank, world), "cpu")
    ref = torch.load(os.path.join(path, "ref.pt"))
    res = check(model, ref, f"tp{world}")
    if rank == 0:
        print(f"TP={world}: " + ", ".join(f"{k} max|diff| {v:.2e}" for k, v in res.items()), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    path = sys.argv[1]
    torch.set_num_threads(2)
    run(0, 1, path)
    mp.spawn(run, args=(2, path), nprocs=2)
