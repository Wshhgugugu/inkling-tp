"""The draft's NVFP4 vocabulary products (Round 21: draft_cuda dbase4, dhead_b<1>) on the real model, both GPUs, in the
server's weight configuration (int8 copies, fp16 originals dropped):
torchrun --nproc_per_node 2 -m inkling_tp.draft4_check MODEL_DIR [N_TOKENS]

Greedy 3-draft cycles on chat prompts (the model's own continuations). In every cycle the draft runs for the same anchor
from the int8 copies, from the NVFP4 ones, and from the NVFP4 ones with int8 rescoring (draft_tp.DraftTP.f4 0 / 1 / 2):
* dbase4 against PyTorch on the dequantized NVFP4 weights (first cycles), relative error;
* each head step's token against PyTorch (dequantized NVFP4 M, the kernel's base logits and latent, both ranks'
  first maximum), with the top-2 margin of any mismatch;
* NVFP4 drafts against int8 drafts (per position, and the whole 3-token proposal), the base logits' difference;
* the same for the NVFP4 candidates rescored from the int8 copies (dhead_c, the default: those drafts go on);
* drafts kept per cycle, every proposal verified on the same state, and the draft plans' time (eager, synchronized).
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

from . import kernels
from .cuda_ops import HostAR
from .draft_tp import DraftTP, nvfp4_dequant
from .engine import TP, Model
from .specdec import SpecDecoder
from .textio import EOS, Tok, render
from .verify import NTM

PROMPTS = [("Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. "
            "Include a few test cases.", "none"),
           ("请详细解释一下量子纠缠是什么，并举一个生活中的类比。", "low"),
           ("A train travels 120 km in 1.5 hours. What is its average speed in m/s? Show your steps.", "low"),
           ("Explain how a hash map handles collisions, with a short example in JSON of buckets.", "none")]


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    K = 3
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=8192)
    Vl = m.unembed.shape[0]
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_d4c", gcap=NTM * ((Vl + 255) // 256 * 256))
    m.enable_w8(drop_fp16=True)
    m.set_kv8(True)
    m.alloc_cache(8192)
    mem0 = torch.cuda.memory_allocated()
    spec = SpecDecoder(m, d, k=K, use_graph=False)
    dr, vd = spec.dr, spec.vd
    say(f"draft model + verify step: {(torch.cuda.memory_allocated() - mem0) / 2**20:.0f} MiB per GPU (NVFP4 copies "
        f"{sum(t.numel() * t.element_size() for t in (dr.U4, dr.U4s, dr.U4f, dr.M4, dr.M4s, dr.M4f)) / 2**20:.0f} MiB)")
    plans = {}
    for f4 in (0, 1, 2):
        dr.f4, dr.plans = f4, {}
        plans[f4] = dr.draft_plan(K)
    dr.plans = {}
    Mdq = nvfp4_dequant(dr.M4, dr.M4s, dr.M4f)  # [Vl, R]
    C = dr.H // 32

    def base_ref(h):  # h [k, H] -> [k, Vl] from the dequantized NVFP4 unembedding
        out = torch.empty(h.shape[0], Vl, device=h.device)
        for s in range(0, Vl, 16384):
            e = min(Vl, s + 16384)
            q = dr.U4[:, s:e].transpose(0, 1).reshape(e - s, C * 16)
            sc = dr.U4s[:, s:e].transpose(0, 1).reshape(e - s, C * 2)
            out[:, s:e] = h @ nvfp4_dequant(q, sc, dr.U4f[s:e]).T
        return out

    def first_max(v):  # local fp32 logits -> (the global first maximum (rank 0 holds the lower ids), top-2 margin)
        tv, ti = v.topk(2)
        loc = [(float(tv[0]), int((v == tv[0]).nonzero()[0]) + rank * Vl), (float(tv[1]), int(ti[1]) + rank * Vl)]
        both = [None] * world
        dist.all_gather_object(both, loc)
        cand = sorted([c for b in both for c in b], key=lambda c: (-c[0], c[1]))
        return cand[0][1], cand[0][0] - cand[1][0]

    tok = Tok(d)
    modes = {0: "int8", 1: "NVFP4", 2: "NVFP4 + int8 rescoring"}
    st = dict(cyc=0, head_bad=0, head_n=0, base_err=0.0, base_dev=[], top1_same=0, top1_n=0,
              acc={f: 0 for f in modes}, t={f: 0.0 for f in modes}, pos_same={f: [0] * K for f in (1, 2)},
              all_same={f: 0 for f in (1, 2)})

    def verdict(dr_toks):  # greedy drafts kept on the current state (the verify step overwrites the same slots)
        vd.step(K + 1)
        t8 = vd.gather(K + 1).argmax(-1).tolist()
        a = 0
        while a < K and t8[a] == dr_toks[a]:
            a += 1
        return a

    for text, effort in PROMPTS:
        ids = tok.encode(render([{"role": "user", "content": text}], effort))
        P0 = len(ids)
        m.reset()
        m.tap_log, m.tap_visits = dr.inject_prompt, spec.visits
        lg = m.prefill(ids, 0)
        m.tap_log = None
        vd.import_states(P0)
        vd.tok[0] = int(lg.argmax())
        vd.pos.fill_(P0)
        vd.decide.set(0.0, 1.0, 0, 1)
        out, i = [int(lg.argmax())], 0
        while len(out) < N and out[-1] != EOS:
            drafts, base = {}, {}
            for f4 in modes:
                torch.cuda.synchronize()
                t = time.time()
                DraftTP.run(plans[f4])
                torch.cuda.synchronize()
                st["t"][f4] += time.time() - t
                drafts[f4], base[f4] = vd.tok[1:K + 1].tolist(), dr.base[:K].clone()
                if f4 < 2:
                    st["acc"][f4] += verdict(drafts[f4])
            # the NVFP4 plan again, op by op, against PyTorch (the kernels are deterministic: the same drafts)
            s, base4 = 0, None
            for name, fn, P, I, D in plans[1]:
                fn(P, I) if D is None else fn(P, I, D)
                if name == "base4":
                    base4 = dr.base[:K].clone()
                    if st["cyc"] < 12:
                        ref = base_ref(dr.h16[1:K + 1])
                        st["base_err"] = max(st["base_err"], float((ref - base4).abs().max() / ref.abs().max()))
                    st["base_dev"].append(float((base4 - base[0]).abs().mean() / base[0].std()))
                    for r in range(K):
                        st["top1_n"] += 1
                        st["top1_same"] += int(int(base4[r].argmax()) == int(base[0][r].argmax()))
                elif name == "head_b":
                    v = base4[s] + Mdq @ dr.latent + dr.Mb
                    want, margin = first_max(torch.tanh(v / dr.cap) * dr.cap)
                    got = int(vd.tok[s + 1])
                    st["head_n"] += 1
                    if got != want:
                        st["head_bad"] += 1
                        say(f"  head step {s}: kernel {got} vs PyTorch {want} (top-2 margin {margin:.3g})")
                    s += 1
            assert vd.tok[1:K + 1].tolist() == drafts[1], "the NVFP4 draft plan is not deterministic"
            for f4 in (1, 2):
                for j in range(K):
                    st["pos_same"][f4][j] += int(drafts[f4][j] == drafts[0][j])
                st["all_same"][f4] += int(drafts[f4] == drafts[0])
            DraftTP.run(plans[2])  # (the cycle goes on with the default's drafts)
            vd.step(K + 1)
            DraftTP.run(dr.inject_plan(K + 1))
            vd.decide(vd.gather_raw(K + 1), K + 1)
            torch.cuda.synchronize()
            a, toks = vd.decide.outcome(i)
            i += 1
            out += toks
            st["cyc"] += 1
            st["acc"][2] += a
        say(f"{text[:40]!r}: {len(out)} tokens, {i} cycles")
    n = max(st["cyc"], 1)
    bd = sorted(st["base_dev"])
    say(f"\ndbase4 vs PyTorch (dequantized NVFP4, first 12 cycles): max relative error {st['base_err']:.3g}")
    say(f"NVFP4 head steps vs PyTorch: {st['head_n'] - st['head_bad']} / {st['head_n']} tokens identical")
    say(f"base logits NVFP4 vs int8: mean |d| / std {bd[len(bd) // 2]:.4f} (median), {bd[-1]:.4f} (max); argmax of "
        f"the base logits alone the same in {st['top1_same']} / {st['top1_n']}")
    for f4 in (1, 2):
        same = " / ".join(f"{100 * x / n:.1f}%" for x in st["pos_same"][f4])
        say(f"drafts {modes[f4]} vs int8, same token at position 1..{K}: {same}; whole proposal "
            f"{100 * st['all_same'][f4] / n:.1f}% of {n} cycles")
    say(f"greedy drafts kept per cycle on the same states, of {K}: " +
        ", ".join(f"{modes[f]} {st['acc'][f] / n:.3f}" for f in modes))
    say(f"draft plan k={K}, eager: " + ", ".join(f"{modes[f]} {st['t'][f] / n * 1e3:.2f} ms" for f in modes))
    dist.barrier()


if __name__ == "__main__":
    main()
