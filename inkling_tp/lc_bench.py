"""Long-context decode on the real model, both GPUs, without long prompts: the KV caches are filled with random values
and the steps run at chosen positions. torchrun --nproc_per_node 2 -m inkling_tp.lc_bench MODEL_DIR [quick] [fp16]
(default: int8 KV caches for the full-attention layers, as the server runs; fp16: fp16 caches)

1. The decode attention kernel (cuda_ops attn_decode_kernel) on one full-attention and one sliding layer against a
   float32 torch reference, for one token (f_attn) and four (v_attn); time per call and bandwidth by depth, next to
   what a plain streaming read (torch.sum) gets; the same kernel on synthetic fp16 and int8 caches of one layer.
2. Whole steps in CUDA graphs by depth: the fused T = 1 step, the verify step (1, 2, 4 tokens), the speculative cycles
   (k = 0..3 drafts).
Random caches push the model into states real text never reaches; use kv_check for output quality.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.distributed as dist

from . import fused, kernels
from .cuda_ops import HostAR
from .engine import TP, Model, dequant_kv, quant_kv
from .verify import NTM


def timed(fn, n=10, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        out = fn()
    torch.cuda.synchronize()
    return g, out


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    d = sys.argv[1]
    quick, kv8 = "quick" in sys.argv[2:], "fp16" not in sys.argv[2:]
    dev = torch.device(f"cuda:{rank}")
    # ---- as the server starts: int8 decode weights, automatic context
    m = Model(d, TP(rank, world), f"cuda:{rank}", max_ctx=4096)
    m.model_dir = d
    gcap = NTM * ((m.unembed.shape[0] + 255) // 256 * 256)
    m.tp.ar = HostAR(kernels.load(), rank, world, "/dev/shm/inkling_ar_lc", gcap=gcap)
    from .cuda_ops import attach_p2p
    say(attach_p2p(m, kernels.load(), rank, world))
    m.enable_w8(drop_fp16=True)
    if kv8:
        m.set_kv8(True)
    from .serve import auto_ctx, prompt_peak
    peak = prompt_peak(m, 1024)
    m.alloc_cache(auto_ctx(m, True, 1024, world, peak))
    cfg, ext = m.cfg, m.kern.ext
    n_full = m.max_ctx
    say(f"context {n_full} tokens ({'int8' if kv8 else 'fp16'} caches); {torch.cuda.memory_allocated() / 2**30:.2f} "
        f"GiB allocated, {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free")
    g = torch.Generator(device=dev).manual_seed(1 + rank)
    for app in range(cfg.n_apps):
        if m.ksc[app] is None:
            m.kc[app].normal_(generator=g)
            m.vc[app].normal_(generator=g)
            continue
        for a in range(0, m.kc[app].shape[0], 32768):  # int8 caches: quantized normal values
            for c, s in ((m.kc[app], m.ksc[app]), (m.vc[app], m.vsc[app])):
                x = torch.randn(c[a:a + 32768].shape, device=dev, generator=g)
                c[a:a + 32768], s[a:a + 32768] = quant_kv(x)
        del x
    nh, nkv, hd, E, W = m.nhl, m.nkvl, cfg.hd, cfg.rel_extent, cfg.window
    G = nh // nkv
    apps = {"full": next(a for a in range(cfg.n_apps) if cfg.full[m.app_layer(a)]),
            "sliding": next(a for a in range(cfg.n_apps) if not cfg.full[m.app_layer(a)])}
    MS, NT = fused.MAX_SPLITS, 4
    z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
    q = torch.randn(NT, nh, hd, device=dev, generator=g) * 2
    rel = torch.randn(NT, nh, E, device=dev, generator=g)
    qstr = nh + nh * hd  # v_attn reads the sink and gate from a qkv-like row: [sink (nh) | gate (nh * hd)]
    qkvb = torch.randn(NT, qstr, device=dev, generator=g)
    pos = torch.zeros(1, dtype=torch.long, device=dev)
    pm, pl, pacc = z(NT * nh, MS), z(NT * nh, MS), z(NT * nh, MS, hd)
    og = z(NT, nh * hd)
    scale = 1.0 / math.sqrt(hd)

    def launch(kc, vc, kvp, q8, n, full, P, nt, ns):
        S = (n + 63) // 64
        pos.fill_(P)
        if nt == 1:
            Pp = [q.data_ptr(), kc.data_ptr(), vc.data_ptr(), rel.data_ptr(), pos.data_ptr(), pm.data_ptr(),
                  pl.data_ptr(), pacc.data_ptr(), qkvb[0, :nh].data_ptr(), qkvb[0, nh:].data_ptr(), og.data_ptr()]
            I = [full, W, n, nkv, G, E, S, min(S, ns), q8]
            return lambda: ext.f_attn(Pp + kvp, I)
        Pp = [t.data_ptr() for t in (q, kc, vc, rel, pos, pm, pl, pacc, qkvb, og)]
        I = [full, W, n, nkv, G, E, S, min(S, ns), nt, qstr, 0, nh, q8]
        return lambda: ext.v_attn(Pp + kvp, I)

    def call(kind, P, nt, ns=10):
        app = apps[kind]
        kvp, q8 = fused.kv_args(m, app)
        return launch(m.kc[app], m.vc[app], kvp, q8, m.kc[app].shape[0], int(kind == "full"), P, nt, ns)

    def ref(kind, P, nt):
        app = apps[kind]
        kc, vc, ksc, vsc = m.kc[app], m.vc[app], m.ksc[app], m.vsc[app]
        n = kc.shape[0]
        full = kind == "full"
        slots = torch.arange(n, device=dev)
        plast = P + nt - 1
        kp = slots if full else plast - torch.remainder(plast - slots, n)
        out = torch.empty(nt, nh, hd, device=dev)
        for u in range(nt):
            dd = P + u - kp
            valid = (kp >= 0) & (dd >= 0)
            if not full:
                valid &= dd < W
            idx = valid.nonzero()[:, 0]
            ddv = dd[idx]
            for kh in range(nkv):
                K, V = kc[idx, kh], vc[idx, kh]
                if ksc is not None:  # what the kernel reads: the fp16 dequantized values
                    K, V = dequant_kv(K, ksc[idx, kh]), dequant_kv(V, vsc[idx, kh])
                K, V = K.float(), V.float()
                for gg in range(G):
                    h = kh * G + gg
                    s = K @ q[u, h] * scale
                    s = s + torch.where(ddv < E, rel[u, h][ddv.clamp(max=E - 1)], torch.zeros_like(s))
                    sk = qkvb[u, h]
                    M = torch.maximum(s.max(), sk)
                    e = torch.exp(s - M)
                    o = (e @ V) / (e.sum() + torch.exp(sk - M))
                    out[u, h] = o * torch.sigmoid(qkvb[u, nh + h * hd:nh + (h + 1) * hd])
        return out.view(nt, nh * hd)

    # ---- 1a. correctness
    say("== decode attention vs float32 reference (max abs diff / max |ref|), 10 and 256 split blocks")
    cases = {"full": [0, 1, 63, 64, 1000, 4097, 40000, 150000 if n_full > 150004 else n_full // 2, n_full - NT],
             "sliding": [0, 5, 1087, 1088, 5000, 150001]}
    worst = 0.0
    for kind, Ps in cases.items():
        for P in Ps:
            row = []
            for nt in (1, NT):
                r = ref(kind, P, nt)
                sc = r.abs().max().item()
                parts = []
                for ns in (10, 256):
                    call(kind, P, nt, ns)()
                    torch.cuda.synchronize()
                    e = (og[:nt] - r).abs().max().item() / sc
                    worst = max(worst, e)
                    parts.append(f"{ns}: {e:.1e}")
                row.append(f"nt={nt}: " + ", ".join(parts))
            say(f"  {kind:7s} pos {P:6d}: " + " | ".join(row))
    say(f"  worst error {worst:.2e}")
    # ---- 1b. time per call by depth
    x = torch.empty(256 << 20, dtype=torch.float16, device=dev).normal_(generator=g)
    t = timed(lambda: x.sum(dtype=torch.float32))
    say(f"== streaming read (torch.sum of 512 MB fp16): {x.numel() * 2 / t / 1e6:.0f} GB/s")
    del x
    depths = [1024, 8192, 32768, 65536, 131072] + [d_ for d_ in (150000, 262144) if n_full > d_ + NT] + [n_full - NT]
    if quick:
        depths = [8192, 131072, n_full - NT]
    say("== attention time per call (ms) by split blocks, and bandwidth of the best")
    for kind in ("sliding", "full"):
        for P in (depths if kind == "full" else [5000]):
            n = m.kc[apps[kind]].shape[0]
            rows = min(P + NT, n) if kind == "full" else n
            per = (hd + 2) * 2 if m.ksc[apps[kind]] is not None else hd * 4
            for nt in (1, NT):
                res = {ns: timed(call(kind, P, nt, ns)) for ns in ((10, 20, 40) if kind == "full" else (10, 17))}
                b = min(res, key=res.get)
                say(f"  {kind:7s} depth {P:6d} nt={nt}: " + ", ".join(f"{ns}: {t:.3f}" for ns, t in res.items()) +
                    f"; best {b} ({rows * nkv * per / res[b] / 1e6:.0f} GB/s)")
    # ---- 1c. the kernel on fp16 vs int8 caches (separate synthetic caches shaped like a full layer)
    D = min(131072 + 64, n_full)
    kf = torch.randn(D, nkv, hd, device=dev, generator=g).half()
    vf = torch.randn(D, nkv, hd, device=dev, generator=g).half()
    (k8, ks8), (v8, vs8) = quant_kv(kf), quant_kv(vf)
    say("== fp16 vs int8 caches (synthetic full layer, 10 splits): ms (GB/s of cache bytes); int8 vs fp16 output")
    for P in (8192, 32768, D - NT):
        for nt in (1, NT):
            launch(kf, vf, [], 0, D, 1, P, nt, 10)()
            torch.cuda.synchronize()
            o16 = og[:nt].clone()
            launch(k8, v8, [ks8.data_ptr(), vs8.data_ptr()], 1, D, 1, P, nt, 10)()
            torch.cuda.synchronize()
            dq = (og[:nt] - o16).abs().max().item() / o16.abs().max().item()
            t16 = timed(launch(kf, vf, [], 0, D, 1, P, nt, 10))
            t8 = timed(launch(k8, v8, [ks8.data_ptr(), vs8.data_ptr()], 1, D, 1, P, nt, 10))
            say(f"  depth {P:6d} nt={nt}: fp16 {t16:.3f} ({(P + nt) * nkv * hd * 4 / t16 / 1e6:.0f}), int8 {t8:.3f} "
                f"({(P + nt) * nkv * (hd + 2) * 2 / t8 / 1e6:.0f}), {t16 / t8:.2f}x; output {dq:.1e}")
    del kf, vf, k8, v8, ks8, vs8
    torch.cuda.empty_cache()
    dist.barrier()
    # ---- 2. whole steps
    tok_t = torch.full((1,), 1000, dtype=torch.long, device=dev)
    pos_t = torch.zeros(1, dtype=torch.long, device=dev)
    fd = fused.FusedDecoder(m)  # (kept alive: the graph uses its buffers)
    g1, _ = graph_of(lambda: fd.decode(tok_t, pos_t))
    from .specdec import SpecDecoder
    sd = SpecDecoder(m, d, k=3)
    sd.capture()
    vd = sd.vd
    vd.tok[:NT].copy_(torch.tensor([1000, 2000, 3000, 4000], device=dev))
    vg = {nt: graph_of(lambda nt=nt: (vd.step(nt), vd.gather(nt))[1])[0] for nt in (1, 2, 4)}
    say(f"graphs built; {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
        f"{torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free")
    say("== step times (ms) by depth: T=1 step, verify step (nt tokens), speculative cycles (k drafts)")
    for P in depths:
        pos_t.fill_(P)
        t1 = timed(g1.replay, n=8)
        vd.pos.fill_(P)
        tv = {nt: timed(vg[nt].replay, n=6) for nt in (1, 2, 4)}
        vd.pos.fill_(P)
        vd.tok[0] = 1000
        tc = {k: timed(sd.graphs[k].replay, n=6) for k in range(sd.kmax + 1)}
        est = []
        for a_ in (0.5, 0.7):
            best = max(((sum(a_ ** i for i in range(k + 1)) / tc[k] * 1e3), k) for k in tc)
            est.append(f"a={a_}: {best[0]:.1f} tok/s (k={best[1]})")
        say(f"  depth {P:6d}: T=1 {t1:.2f} ({1e3 / t1:.1f} tok/s); verify " +
            ", ".join(f"nt={nt} {tv[nt]:.2f}" for nt in (1, 2, 4)) + "; cycles " +
            " ".join(f"k={k} {tc[k]:.2f}" for k in tc) + "; with drafts " + ", ".join(est))
    dist.barrier()


if __name__ == "__main__":
    main()
