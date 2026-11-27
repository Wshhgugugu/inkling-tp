"""Record greedy continuations with the draft model's target features (TP=2, fused decode), for draft_eval.
torchrun --nproc_per_node 2 -m inkling_tp.spec_probe MODEL_DIR OUT.pt [N_GEN]"""
from __future__ import annotations

import datetime
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .engine import TP, Model
from .fused import FusedDecoder
from .textio import EOS, Tok, render

PROMPTS = [
    ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
    ("Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. "
     "Include a few test cases.", "none"),
    ("A train travels 120 km in 1.5 hours. What is its average speed in m/s? Show your steps.", "low"),
    ("Summarize the main causes of the French Revolution in about 150 words.", "none"),
    ("用三句话介绍一下杭州。", "none"),
]


def main():
    d, out = sys.argv[1], sys.argv[2]
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=datetime.timedelta(hours=1))
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_probe")
    top = json.load(open(os.path.join(d, "config.json")))
    targets = top["mtp_config"]["target_layer_ids"]
    visits = tuple(targets[:-1])
    fd = FusedDecoder(m, taps=visits)
    tok = Tok(d)
    tok_t = torch.zeros(1, dtype=torch.long, device=m.device)
    pos_t = torch.zeros(1, dtype=torch.long, device=m.device)
    recs = []
    for text, effort in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        m.reset()
        m.tap_log, m.tap_visits = [], visits
        logits = m.prefill(ids, 0, chunk=1024)
        feats = [torch.cat(m.tap_log).cpu()]
        m.tap_log = None
        gen, pos = [], len(ids)
        torch.cuda.synchronize()
        t = time.time()
        while True:
            nxt = int(torch.argmax(logits))
            gen.append(nxt)
            if nxt == EOS or len(gen) >= n_gen:
                break
            tok_t.fill_(nxt)
            pos_t.fill_(pos)
            logits = fd.decode(tok_t, pos_t)
            feats.append(fd.taps.clone().cpu()[None])
            pos += 1
        dt = time.time() - t
        feats = torch.cat(feats)
        if rank == 0:
            print(f"[probe] {len(ids)} prompt + {len(gen)} generated tokens ({len(gen) / dt:.1f} tok/s eager); "
                  f"features {tuple(feats.shape)}: {tok.decode(gen)[:100]!r}", flush=True)
        recs.append({"tokens": ids + gen, "feats": feats, "P0": len(ids), "text": text})
    if rank == 0:
        torch.save({"visits": visits, "recs": recs}, out)
        print(f"[probe] saved {out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
