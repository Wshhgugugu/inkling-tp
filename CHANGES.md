# inkling_tp — optimization round 2 (2026-11-21)

Kaggle 2×T4, official checkpoint, TP=2. Same benchmark as before (`nb.bench()`: 400-token decode, 2184-token prompt).

| | before this round | after |
|---|---|---|
| decode | 36.0–37 tok/s | **46.9–48.2 tok/s** |
| prefill (2184 tokens) | 198–201 tok/s | **426 tok/s** |
| decode step on GPU (CUDA graph) | 26.1 ms, ~7,000 kernels | 19.9 ms, 631 kernels |
| server start | 48–124 s (torch.compile) | 18 s |

llama.cpp on the same machine: Q8_K_XL 19.8 / 232, Q4_K_XL 23.4 / 303 (decode / prefill tok/s).

## What changed

- **Chunk-major expert weights** (`engine.relayout_experts`): `[E, rows, bytes]` → `[E, chunk of 32 inputs, rows, bytes]`,
  so a warp reads one chunk of 32 consecutive rows as a single 512/1024-byte span. New MoE gate/up and down kernels and a
  new prefill dequant kernel use this layout (MoE down: 56 → 32 µs per layer).
- **Fused decode step** (`fused.py`, `fused_cuda.py`): `FusedDecoder` replaces `Model.decode` in the server (set
  `INKLING_FUSED=0` to get the old path). About 12 hand-written kernels per layer on static buffers:
  - `pre`: one block that finishes the previous layer (host all-reduce, mlp short conv, residual), then the block
    attention residual and the input norms (or the loop-message gate inputs);
  - `gemv` (q/k/v, wo, router; the router's last block also picks the top-8 experts);
  - `qkv_post` (clips, rel bias, tau, k/v short convs, KV cache write);
  - attention + combine with the sigmoid gate;
  - `post`: one block for the all-reduce, attn short conv, residual, block attention residual and mlp norm;
  - message gates (`gate1`, `gate2`, `norm16`) in loop passes 2–3;
  - MoE gate/up + down.
  All reductions are in a fixed order, so the replicated work stays identical on both ranks.
- **Prompt path**: attention via `scaled_dot_product_attention` with one additive mask (rel bias, causal/sliding mask,
  sink logit as an extra zero key); MoE dispatch sorts the (token, expert) pairs once (one host sync per layer instead
  of one per expert); dequant writes coalesced.

## How it was checked

- `nb.fused_check()` (torchrun, both GPUs): fused vs reference decode on the real model — all 337 traced stages of
  the first step within tolerance (max rel err 2.8e-3), greedy tokens identical over 6–12 steps.
- `nb.selftest()`: MoE kernels vs the PyTorch reference (rel err 5.8e-6 NVFP4, 4.9e-6 MXFP8), dequant, attention.
- CPU (`tests/test_tiny.py`, `tests/test_server.py`): tiny random models vs transformers at TP 1 and 2 —
  prefill, chunked prefill and decode within ~3e-5; server greedy output matches, prompt cache matches fresh.
- Real chats: correct, fluent answers.

## Tools added

- `nb.fused_check(steps, profile=False, categories=False)` — correctness + timing of the fused step; `categories=True`
  times each kind of kernel alone and prints GPU clocks (the T4s run at their 70 W power cap).
- `nb.prefill_profile(T)`, `nb.bench_kernels("gemv_bench")` — prompt profile and GEMV micro-benchmarks.
- `tools/build_cell.py SUFFIX > bundle_cell.txt` — packs the package into one notebook cell.

## Remaining ideas (decode step, ms per token)

- MoE 5.2 ms at ~178 GB/s (floor ~3.7): cheaper FP4 decode, more loads in flight.
- GEMV 8.1 ms (floor ~7.0).
- `pre`/`post` 3 ms, mostly waiting on the PCIe host all-reduce.
- Attention 1.2 ms for short contexts; the logits gather is one block (0.28 ms).
- Prompt: NCCL all-reduce of 9.4 MB per layer (~0.45 s per 2k tokens) and expert dequant (~0.5 s) dominate.

# Image input (2026-11-21, round 2b)

The TP server now accepts images, using the model's own vision encoder from the official checkpoint
(`model.visual.*`, 318M parameters, BF16 → fp16, replicated on both GPUs, +0.6 GB each).

- **API:** OpenAI-style content parts in `/v1/chat/completions` — `{"type": "image_url", "image_url": {"url": ...}}`,
  `{"type": "image", "image": ...}` or `{"type": "input_image", "image_url": ...}`; the image can be a data URL,
  base64, an http(s) URL or a file path on the server. `/v1/ids` takes `"images"` with one placeholder token per image.
  In the notebook: `nb.chat("question", image="/path/or/url")`, `nb.test_image()` makes a test picture.
- **Preprocessing** (`vision.preprocess`) is the official one: no resize; each 40×40-pixel tile is one image token
  (`<|unused_200054|>`), padding on the right/bottom, transparency over a grey checkerboard. Extra: images needing more
  than `--max-image-tokens` tiles (default 2048, about 1800×1800 px) are scaled down; `0` disables this.
- **Encoder** (`vision.VisionTower`): 23-layer ViT with 2D axial RoPE and layer scale, 2×2 merge → 4096 → 2304 MLP;
  matmuls in fp16, residual/norms/RoPE in fp32. Features replace the image tokens' embeddings during prefill.
- **Prompt cache** keys include the images, so a different image never reuses a cached prefix.

Checked: preprocessing bit-identical to transformers' `Inkling2ImageProcessor` (7 image kinds incl. RGBA, LA,
palette with transparency, grayscale, 1×1); tiny multimodal model vs transformers — features 2.7e-7, prompt logits
with two images ≤7.5e-5 (whole/chunked, TP 1 and 2), greedy continuation identical, server greedy identical, cache
reuse correct; template rendering identical to the official Jinja template. Real model on Kaggle: fp16 encoder vs
fp32 within 0.7–1.9% per token (cosine ≥ 0.99983); correct answers on the shapes test picture (Chinese and English)
and on a real photo fetched by URL (a Pallas's cat on snow). Encoder time: 23 ms (48 tokens), 52 ms (192),
246 ms (768). Text speed unchanged (decode 44–46 tok/s at the GPUs' 70 W power cap, prefill 406–420 tok/s).

# Round 3 (2026-11-22): speculative decoding with the draft model, int8 decode weights

## Draft model ("DSpark", `mtp.safetensors`)

The official repo ships a 636 MB draft model: 3 layers (24 heads, dense SwiGLU 9216) that read target features of
every committed token (the inputs of layer visits 5, 23, 41 and the final normed hidden state; separate context K/V
projections per layer, mixed by `fuse_weight`), draft a block of 8 rows at once (anchor + 7 masks, non-causal), and a
GRU-like "markov" head that chains the 7 draft tokens. Reference used: llama.cpp `graph_inkling2` (ggml-org PR 32218,
unslothai PR 390). `draft.py` is a plain PyTorch port (`DSparkRef`); `nb.spec_probe()` + `draft_eval` measured it on
real greedy continuations: 1.77 of 7 drafts accepted on average (code/math ~2.6, Chinese chat ~1); tokens per target
step 1.64 / 2.06 / 2.33 / 2.52 when verifying 1-4 drafts.

## Speculative decoding (`specdec.py`, `verify.py`, `draft_tp.py`, `spec_cuda.py`, `draft_cuda.py`)

- **Verify step** (`VerifyDecoder`): the fused decode step for nt <= 4 consecutive tokens (anchor + drafts). Token-major
  buffers; per-token work in one block with one thread group per token; GEMVs load each weight once for all tokens
  (double-buffered rows, dynamic shared memory); MoE runs every (token, expert) pair with shared experts read once via
  L2; attention per (kv head, 64-key chunk) with per-row causal/window masks. Short-conv states are rings indexed by
  position and sliding KV caches are rings of window + 64 slots (`engine.RING_PAD`), so a rejected draft needs no
  rollback: its slots are overwritten by the next step and never attended before.
- **Draft step** (`DraftTP`): the draft model split over both GPUs (half the heads, half the MLP, half the vocabulary;
  the head's correction in low-rank form `unembed @ hidden_out`), argmax exchanged across ranks; the context K/V of
  each verified token is injected right after the verify step (rejected rows are rewritten later).
- **Cycle**: one CUDA graph per draft length k = 0..3 (k = 0 is a plain step that still feeds the draft model). Rank 0
  accepts: greedy = longest prefix equal to the target argmax; sampling = speculative sampling with a deterministic
  draft (keep d with probability p(d), else sample from p without d), so the output distribution is the target's.
- **Adaptive draft length** (`KPolicy`): per cycle, maximise (1 + a + ... + a^k) / cost(k) with a = running per-draft
  acceptance and cost(k) measured at start-up.
- Server: on by default when `mtp.safetensors` is present (`--spec 0` / `nb.start(spec=0)` turns it off; per request
  `"speculative": false` or a fixed `"draft_k"`). `nb.download()` fetches the draft model too.

Checks: fused TP draft == reference draft (`spec_e2e`); verify step vs the prompt path (`spec_check`: logits and
features, a rejected-tail case, nt = 1..3); teacher-forced verify vs single-token step over 160 positions (`spec_tf`):
argmax agrees 160/160 (nt = 4) and 159/160 (nt = 1; the miss is a 0.04-logit near-tie). Greedy outputs of the two
paths can still part after a while: activations are rounded to fp16 before the router, so a different summation order
can flip a near-tied expert choice (the trace shows single expert swaps at the parting positions); both are valid
evaluations of the model, like any two engines.

Speed: verify step 19.8 / 25.2 / 30.8 / 36.2 ms for 1-4 tokens, draft ~5 ms. Through the server (`nb.bench_spec()`,
300 tokens, warm GPUs at the 70 W cap, tok/s):

| prompt | plain | speculative | plain, int8 | speculative, int8 * |
|---|---|---|---|---|
| code, T=0.6 | 45.2 | **56.5** | 52.4 | **59.4** |
| math, greedy | 45.2 | **54.5** | 53.5 | **60.2** |
| English explanation, T=0.6 | 45.6 | 45.7 | **53.5** | 53.0 |
| Chinese essay, T=1.0 | 46.0 | 44.5 | **53.4** | 49.3 |

\* measured with an earlier, looser draft-length policy (probe every 4 plain steps, no margin); the final policy
(probe every 8, drafts must promise +3%) trades a few points on code/math for smaller losses on prose, as in the
fp16 columns.

Drafts help where they are often right (code, math, structured text) and cost a little where they are not (free
prose at high temperature): there the policy falls back to plain steps, which carry ~1 ms of extra bookkeeping. On
this GPU the gain is bounded by the MoE: every extra token brings ~6 new experts per layer to read.

## int8 decode weights (`--w8`, `nb.start(w8=True)`, off by default)

`Model.enable_w8()` keeps int8 copies (one fp16 scale per 64 inputs, `engine.quant8`) of the attention projections and
the unembedding for the decode GEMVs (prompt path unchanged; experts stay in their official NVFP4/MXFP8). Single-token
step 20.7 -> 17.5 ms (+16-18% tok/s through the server, see the table); verify steps use them for nt <= 2 and the
draft for its base logits (wider int8 GEMVs are instruction-bound on a T4). Accuracy vs fp16 (`w8_check`, teacher-forced,
3 prompts x 128 positions): top-1 agrees 384/384, KL mean 2.0e-3 (p99 2.2e-2).

# Round 4 (2026-11-22): int8 by default, long contexts, tuning

- **int8 decode weights are the default** (`--no-w8` / `nb.start(w8=False)` for fp16). The fp16 originals of the
  attention projections and the unembedding are freed (~1 GB per GPU): the prompt path dequantizes one layer's
  weights at a time and computes the prompt's last logits with the int8 GEMV; the verify step and the draft's base
  logits use the int8 copies at every width.
- **Context length**: `--ctx 0` (the default) sizes the KV caches to the free GPU memory after everything else is
  loaded, up to the model's maximum (1,048,576). Each position costs 16 KB per GPU (K and V of the 8 full-attention
  layer visits); the sliding-window layers are fixed rings. To make room:
  - the token embedding (0.9 GB) lives in pinned host memory; kernels read the few rows they need through a mapped
    pointer (`gather_rows`, the fused first layer, the draft's anchor row);
  - the vision encoder's weights stay in pinned host memory and are copied to the GPU only while encoding images;
  - the draft model's full-attention layer looks back at most 32768 positions (a ring), a fixed 64 MB;
  - decode/verify/draft attention keeps one partial per split block (merged online) instead of one per 64-key
    chunk, so its scratch no longer grows with the context (and the combine reads 64 partials, not ctx / 64).
- **Long prompts** (`Model._attn_prefill_eff`): fp16 fused attention with log-sum-exp on blocks of 1024 queries,
  reading the cached keys in place. Keys at least 1023 positions behind a block need no mask ("far"); the rest get
  an additive mask with the relative bias and the causal / window limits ("near"); the two results and the sink
  merge through their log-sum-exps. The G query heads of a kv head are folded into the query length (GQA without
  copying keys). The old masked path (fp32 copies of the whole context) remains for CPU.
- **Draft length policy** follows measured cycle times (rank 0 times the cycles and broadcasts the next length), so
  at long contexts, where every step's attention costs more, it drafts more.

Measured (Kaggle 2xT4, int8 default, draft model on, `--chunk 1024`):

- **Context**: the server sizes the KV caches to **196,608 tokens** (3.0 GiB per GPU; 11.96 GiB peak per GPU after
  start-up, with the measured 0.91 GiB of prompt temporaries kept free). 1,048,576 would need 16 GiB of KV cache per
  GPU, more than a T4 has.
- **A 150,049-token prompt** (`nb.needle(150000)`, one fact hidden at 10% depth): prefill 350 s (429 tok/s on
  average over the whole depth), the answer "4827" is right, decoding at 24.6 tok/s at that depth (every step reads K
  and V of 150k positions in 8 layers).
- **Prefill, 8192-token prompt** (`nb.ctx_check()`): 524 / 597 / 634 tok/s with chunks of 1024 / 2048 / 4096
  (420 tok/s before this round); the extra memory per chunk is 0.9 / 1.8 / 3.6 GiB, so a larger chunk buys prompt
  speed with context: `nb.start(chunk=2048)` gives ~164k tokens of context and ~14% faster prompts.
- **Decoding** (`nb.bench_spec()`, 300 tokens, tok/s, final policy: reset per request, probe every 8 plain steps):

  | prompt | plain (int8) | with drafts |
  |---|---|---|
  | code, T=0.6 | 53.6 | **60.2** |
  | math, greedy | 53.2 | **55.7** |
  | English explanation, T=0.6 | **51.8** | 49.2 |
  | Chinese essay, T=1.0 | **54.5** | 52.1 |

  With int8 the plain step is fast (~18.5 ms), so drafts pay off only where they are often right; on prose they cost
  a few percent (`nb.start(spec=0)` turns them off). Across runs the numbers move by a few tok/s with GPU temperature.
- **NCCL** (`nb.nccl_sweep()`): the prompt all-reduces run at ~7 GB/s (PCIe through host memory) whatever the
  protocol/thread/SHM settings; `NCCL_BUFFSIZE=16MB` is ~5% faster and is now set by `nb.env()`.
- Fixed on the way: the first draft length of a request is now chosen by rank 0 and broadcast (rank 1 had a stale
  policy and could pick a different CUDA graph, which deadlocks the all-reduces).

# Round 5 (2026-11-22): long-context decoding

At long contexts every decode step reads K and V of all cached positions in the 8 full-attention layer visits (16 KB
per position per GPU in fp16: 2.4 GB per step at 150k). The earlier decode attention read them at ~150 GB/s, and the
verify step (anchor + 3 drafts = 12 query rows per kv head) at only ~50 GB/s: its CUDA-core arithmetic, not memory,
was the limit.

- **Tensor-core decode attention** (`cuda_ops.attn_tc_partial_kernel`, `fused.ATTN_IMPL = 2`, the default; used by
  the T = 1 step and the verify step). Grid (kv heads, 10 split blocks): one block per SM, each block walks every
  10th 64-key chunk. Per chunk: K and V go through shared memory; S = Q·Kᵀ and O = P·V run on the tensor cores (WMMA
  16×16×16, fp16 inputs, fp32 accumulation, like the prompt path's fused attention); the softmax with the relative
  bias, the causal / window mask and the online merge stay in fp32. The next two chunks' loads are in flight (in
  registers) while a chunk is computed. Up to 16 query rows per kv head (T = 1: 3; verify: 12) cost the same.
  Earlier kernels stay selectable: `INKLING_ATTN_IMPL=1` (same structure on CUDA cores, fp32 queries) or `0`.
- **int8 KV caches** (on by default; `--no-kv8` / `nb.start(kv8=False)` for fp16; full-attention layers only, the
  sliding-window rings stay fp16):
  uint8 codes round(x / s) + 128 with an fp16 scale s = max|x| / 127 per position and kv head (8.25 KB per position
  per GPU instead of 16). Written by the decode / verify kernels (`kv8_put`) and by the prompt path
  (`engine.quant_kv`); the attention kernel dequantizes each chunk to fp16 in shared memory ((1024 + c) − 1152 is
  exact in fp16, times s); the prompt path dequantizes far keys in 16k-position segments and merges their
  log-sum-exps.

- **Context default 262,144** (`nb.start()`; `ctx=0` still gives the largest that fits, 385,024 with int8 caches) and
  **automatic prompt chunk** (`--chunk 0`, the default): with a fixed context the server uses the largest chunk
  (1024 / 2048 / 4096) whose transient memory still fits beside the caches, i.e. 2048 at 262,144 (prompts ~14%
  faster than with 1024).
- Kernels tried and not kept as default: the same tensor-core structure with Q·Kᵀ on all eight warps and a one-pass
  softmax (`INKLING_ATTN_IMPL=3`, `attn_tc2_partial_kernel`: ~10% faster for the 4-token verify step on int8 caches,
  ~8% slower for one token); 32-key chunks with two blocks per SM (slower at long contexts, removed).

Measured on Kaggle 2×T4 (`nb.lc_bench()` / `nb.ab_bench()` on random caches; `nb.kv_check()` and `nb.needle()` on
real prompts). T4 clocks drop after long sustained load, so only numbers from the same run are compared.

**Decode step by context depth, before vs now, back to back** (`nb.ab_bench()`; T=1 step in ms (tok/s); speculative
cycles in ms for k = 0 / 1 / 2 / 3 drafts):

| depth | before: fp16 KV, earlier kernel | now: int8 KV, tensor cores | speed-up | cycles before | cycles now |
|---|---|---|---|---|---|
| 1,024 | 17.44 (57.4) | 17.07 (58.6) | 1.02× | 17.9 / 29.0 / 36.1 / 43.2 | 17.2 / 28.9 / 35.5 / 42.8 |
| 8,192 | 18.08 (55.3) | 17.35 (57.7) | 1.04× | 19.0 / 30.7 / 38.2 / 45.8 | 17.7 / 29.5 / 36.3 / 43.5 |
| 32,768 | 20.64 (48.5) | 18.50 (54.1) | 1.12× | 23.2 / 35.8 / 45.4 / 53.6 | 18.8 / 30.8 / 37.6 / 44.8 |
| 65,536 | 23.92 (41.8) | 20.04 (49.9) | 1.19× | 28.8 / 42.8 / 54.0 / 62.4 | 20.4 / 32.2 / 39.9 / 46.8 |
| 131,072 | 31.11 (32.1) | 23.26 (43.0) | 1.34× | 40.2 / 55.7 / 71.6 / 81.3 | 23.7 / 36.2 / 44.2 / 51.3 |
| 196,600 | 38.41 (26.0) | 26.44 (37.8) | 1.45× | 51.8 / 69.8 / 90.9 / 101.1 | 26.9 / 40.0 / 48.4 / 55.5 |
| 262,136 | (beyond fp16's 196,608) | 29.90 (33.4) | | | 30.5 / 43.3 / 52.5 / 59.8 |

The cycles with drafts gain the most (196k, 3 drafts: 101 → 56 ms), because the verify step's attention now costs
what one token's does.

- **Server** (`nb.start()`: 262,144 positions, int8 caches, chunk chosen 2048, 11.0 GiB peak per GPU before any
  prompt): `nb.bench()` decode 54.8 tok/s, prefill (2184 tokens) **518 tok/s** (451 with 1024-token chunks).

- **Attention alone** (one full layer, same run, fresh GPU): 131k positions, one token: earlier kernel ~1.85 ms →
  tensor cores 1.08 ms on fp16 caches (249 GB/s; a plain `torch.sum` read gets 275) → **0.72 ms on int8 caches**;
  4-token verify: ~5.2 ms → 1.10 ms (fp16) → 0.98 ms (int8). The int8 kernel moves ~185 GB/s of int8 bytes:
  per-chunk work, not memory, limits it.
- **Quality of int8 caches** (48 teacher-forced tokens after 16k / 65k tokens of real code): top-1 agreement 100%,
  KL vs fp16 ~1e-3, negative log-likelihood within noise (+0.3% / −1.6%); verify vs T=1 steps agree (KL ~1e-6).
- **259,059-token prompt** (`nb.needle(259000, copy=8, max_tokens=600)`, fact at 10% depth, int8 caches, 1024-token
  chunks): prefill 680 s (381 tok/s averaged over the depth); the password and the 8 requested records come back
  exactly; decoding at that depth **44.7 tok/s** over 600 tokens (with drafts, a copying task). Round 4: 150k prompt,
  24.6 tok/s.
- **Short prompts** (`nb.bench_spec()`, fresh GPU, tok/s plain / with drafts): Chinese essay T=1.0 59.0 / 55.3,
  code T=0.6 58.5 / **72.1**, math greedy 58.8 / **67.1**, English T=0.6 57.8 / 55.5 (round 4, warmer GPU: 54.5 /
  52.1, 53.6 / 60.2, 53.2 / 55.7, 51.8 / 49.2). `nb.bench()`: decode 55.7 tok/s, prefill (2184 tokens) 451 tok/s.

## Round 5b: digging further (profiles first)

Tools: `nb.attn_probe()` (the attention kernel with parts left out, plus ptxas register / spill counts),
`nb.kbench()` (the decode step's memory-bound kernels on the real shapes against variants, one GPU),
`nb.fused_check(w8=True, kv8=True, categories=True)` and `nb.spec_tf(w8=True, kv8=True)` (checks in the server's
configuration: int8 weights and int8 caches).

**Where a decode step goes** (short context, CUDA graph 16.4 ms; each kind of op timed alone): projection GEMVs
5.21 ms (145 ops: q/k/v and out-projection per layer visit, router, logits), MoE experts 5.15 ms (48 visits),
pre 1.54 ms and post 1.37 ms (norms with the host-memory all-reduce), attention 0.85 ms, gates / norms / q-k-v post
1.5 ms. The GEMVs and the MoE run at ~170-200 GB/s where a plain read gets 275.

- **Attention on int8 caches is compute-bound** (the probe: loads + dequantization + stores alone run at the memory
  floor, ~275 GB/s; the chunk softmax and the dequantization cost the most; no spills). `attn_tc4_partial_kernel`
  (now the default, `INKLING_ATTN_IMPL=4`): a half-warp per softmax row, all rows in one pass; dequantization reduced
  to codes − 128 (the int8 scales move to the scores and to P); four barriers per chunk. 4-token verify on int8
  caches at 131k: 0.93 → 0.71 ms per layer; whole steps 1-5% faster (131k T=1 22.16 → 21.96 ms, verify 40.2 → 38.9;
  385k verify 54.3 → 51.6).
- **Persistent int8 GEMV for K = 2304** (q/k/v and logits; fused step `gemv8p_kernel`, verify step
  `gemv_n_w8p_kernel`): one block per SM, every warp walks its rows with the next row's weights in flight, all
  segments in one launch (verify: blocks split among the segments by rows), so no partly filled last wave. Kernel
  benchmark: q/k/v 56 → 48 µs, logits 1020 → 904 µs. Fused step 16.79 → 16.39 ms at 8k (GEMV share 5.21 → 4.74 ms);
  the verify step's GEMV was already double-buffered and gains ~0.1 ms.
- Tried and dropped: 32-key attention chunks with two blocks per SM (slower at long contexts); persistent
  double-buffered MoE kernels (slower: two register sets push them to one block per SM, and the plain kernels already
  overlap loads and math across their 2-3 resident blocks); register caps for more MoE blocks per SM (spills; a T4 SM
  holds at most 4 blocks of 256 threads); more blocks for the router GEMV (no change).
- Checks: `fused_check` 12/12 greedy tokens, all 337 stages within tolerance; `spec_tf` argmax agreement 160/160
  (no expert flips at the largest differences).
- Final checks with everything in (`nb.kv_check()`, real code text, 48 teacher-forced tokens): fp16 caches with the
  tensor-core kernel vs the earlier kernel KL 7e-6 (16k) / 9e-5 (65k), top-1 100%; int8 caches KL 3e-4 / 2e-3,
  top-1 100%, negative log-likelihood +0.5% / +1.3%; verify vs T=1 steps KL ≤ 7e-7.
- Final back-to-back table (`nb.ab_bench()`, "now" with attn_tc and the persistent GEMVs, which are in both columns):
  1k 16.88 → 16.70 ms, 32k 20.40 → 18.31, 64k 23.84 → 19.90, 131k 31.22 → 23.28, 196k 38.74 → 26.77, 262k 30.12;
  3-draft cycles 196k 104.8 → 55.9 ms, 262k 61.9. (attn_tc4, the default, adds 1-5% on top, see above.)
- Server on a warm GPU (after ~25 min of load): `nb.bench()` decode 53.2 tok/s, prefill (2184 tokens) 513 tok/s;
  `nb.bench_spec()` plain / with drafts: Chinese essay 57.0 / 53.5, code 57.0 / 61.3, math 58.2 / 64.6, English
  58.0 / 54.5 (sampled prompts vary run to run; clocks drop as the T4s heat up).
- Remaining: the MoE (~5 ms per step, 155-205 GB/s on NVFP4) is now the largest part at every context; the
  all-reduces through host memory in pre/post (~2.9 ms); the router GEMV with top-k (~11 µs × 48 in the graph).

# Round 6 (2026-11-22): only the best version kept; OpenAI-compatible public API

## Trimmed to the fastest verified path

Removed everything that rounds 5 / 5b measured slower than what the server runs:

- decode attention: the original kernel (impl 0), the CUDA-core version (impl 1), tensor-core v1 and tc2 (impl 2, 3)
  and the verify step's separate attention kernel, with the `INKLING_ATTN_IMPL` switch. One kernel is left,
  `cuda_ops.attn_decode_kernel<KV8>` (was attn_tc4; fp16 or int8 caches), launched by `attn_launch` for the T = 1
  step, the verify step and the `attn_decode` op; `fused.attn_splits()` picks its 10 split blocks;
- GEMV: the non-persistent int8 instantiations for K = 2304 (the persistent `gemv8p_kernel` /
  `gemv_n_w8p_kernel` stay);
- tools that only compared variants: `probe.py`, `kbench.py`, `ab_bench.py`, `gemv_bench.py` and `nb.attn_probe`,
  `nb.kbench`, `nb.ab_bench`, `nb.bench_kernels`, `nb.compare`, `nb.llama_reference`. `lc_bench.py` now covers the one
  kernel: float32 reference check, time by depth, fp16 vs int8 caches, step times.

The notebook cell (`tools/build_cell.py`) now also deletes modules that are no longer in the package.

## OpenAI-compatible API for agents (`serve.py`, `textio.py`)

- `POST /v1/chat/completions`, streaming or not: `tools` / `tool_choice` (`"none"` drops them); the model's tool calls
  come back as OpenAI `tool_calls` (finish reason `tool_calls`) in both modes; assistant tool calls and tool results
  (`role: "tool"`, `tool_call_id`) in the history; `stop`; `max_tokens` / `max_completion_tokens`;
  `stream_options.include_usage`; `reasoning_effort` (top level or in `chat_template_kwargs`); thinking comes back as
  `reasoning_content`; `usage` in both modes. A client that disconnects cancels its generation.
- Prompts follow the official chat template exactly, tool declarations, calls and results included (checked byte for
  byte against transformers' rendering of the template).
- `GET /v1/models` (with `context_length`).
- **API key**: `--api-key` or `$INKLING_API_KEY`; then every endpoint but `/health` needs `Authorization: Bearer KEY`
  (or `x-api-key: KEY`), compared in constant time; errors in OpenAI's format.
- **Tunnels** close connections that stay silent for ~100 s. A stream sends a `: keep-alive` comment after 10 s
  without output (a long prompt, or a tool call being written); a non-streaming answer that takes over 10 s sends its
  headers early and then a space every 5 s (JSON allows leading whitespace).
- Requests still run one at a time, in order.

## Public endpoint (`nb.public()`)

- `nb.start()` gives the server a key (`api_key=True`, the default: `$INKLING_API_KEY`, else the one saved in
  `/kaggle/temp/inkling_tp/api_key`, else a new random one; `api_key="..."` sets one; `False` for none). The notebook's
  own helpers (`chat`, `bench`, `needle`, ...) send it.
- `nb.public()` starts a Cloudflare quick tunnel (`cloudflared tunnel --url http://127.0.0.1:8002`, no account) and
  prints `https://<random>.trycloudflare.com/v1` with the key. The address changes whenever the tunnel restarts.
- `nb.watch(hours=12)` (blocking) keeps the cell busy (Kaggle stops idle sessions), restarts the server or the tunnel
  if either stops (a new tunnel has a new address, printed again) and logs the request count. `nb.stop_public()`.

## How it was checked

- `tests/test_api.py` (HTTP layer with a scripted model, no GPU): auth, models, both modes, tool calls, stop strings,
  keep-alive while waiting and while a tool call is written, conversations with tool results; 24 checks pass.
- `tests/test_server.py` (TP = 2 on CPU, now started with an API key): 401 without a key and with a wrong one; greedy
  output identical to transformers; prompt-cache reuse identical to a fresh prefill.
- `tests/remote_check.py`: the same requests from outside through the public address (stdlib and the `openai` SDK).
- On Kaggle (fresh session, the trimmed build, int8 weights and int8 caches as the server runs):
  - `nb.fused_check(w8=True, kv8=True)`: all 337 stages within tolerance, 12/12 greedy tokens identical; CUDA-graph
    step 16.01 ms (62.4 steps/s, cool GPU).
  - `nb.spec_tf(w8=True, kv8=True)`: verify step vs single-token steps, argmax 157/160; the three differences are
    near-ties (top-2 gaps 0.03-0.09), no expert flips at the first deviating position; max |Δlogit| median 0.23,
    p90 0.90, p99 2.0. Not bit-identical to the round 5b run of the same check (0.10 / 0.69 / 1.57, 160/160); the
    cause was not pinned down, but the attention kernel matches float32 for 1 and 4 query tokens alike (below).
  - `nb.lc_bench(quick=True)`: attention vs float32, worst 1.4e-3 (full caches up to 385,020 positions, sliding rings,
    1 and 4 tokens, 10 and 256 splits); per layer at 131k on int8 caches 0.60 ms (one token) / 0.66 ms (four); decode
    steps 16.66 ms at 8k (60.0 tok/s), 22.22 ms at 131k (45.0), 34.47 ms at 385k (29.0), as in round 5b.
  - Server: ready in 26 s, 262,144 positions (KV 2.03 GiB), 11.01 GiB peak per GPU. `nb.bench()`: decode 54.1 tok/s,
    prefill (2184 tokens) 535 tok/s.
  - Tunnel up 11 s after the server. `tests/remote_check.py` from outside, through the public address: every check
    passes (stdlib and the `openai` SDK 1.99.9: models, both modes, tool call and the answer after its result);
    streamed chunks arrive one by one. Long prompts through the tunnel: 71,538 tokens non-streaming (answer after
    134 s, 21 keep-alive spaces before the JSON) and 66,538 tokens streaming (124 s), prefill ~540 tok/s.
- Known limit: the prompt cache keeps the state at the end of the last prompt, so a request reuses it only if its
  prompt is longer (agent turns are; an identical retry recomputes the whole prompt). For very long prompts give the
  client a long timeout (e.g. 1800 s) so it does not time out and retry.

# Round 7 (2026-11-23): where the rest of the time goes, and what moved it

## Measured against the hardware (`nb.roofline()`, `nb.opbench()`, `nb.prefill_profile()`)

- Bandwidth floor of a single-token step: 1.96 GB per GPU (q/k/v + gate + rel + sink 490 MB, out-projection
  175 MB, logits 238 MB, router 28 MB, experts 920 MB, attention caches ~106 MB at 2k depth) at the 275 GB/s a
  plain read reaches = 7.1 ms. The step takes 16.3 ms.
- Per kernel (one token, consistent profile): q/k/v + logits GEMV 3.19 ms at 229 GB/s (84%); MoE gate/up 2.63 ms at
  233 GB/s (85%); MoE down 1.68 ms at 183 GB/s (67%); out-projection 0.98 ms (~180 GB/s); pre + post (all-reduce,
  conv, residual, block attention residual, norms) 4.9 ms; router, message gates, q/k/v post, norms, attention
  ~3 ms. The bandwidth-bound kernels are mostly at 84-85%; the rest of the step is latency: 96 all-reduces and
  ~630 small kernels.
- All-reduce through host memory: 9.5-12.6 us for the handshake alone, 10.7-11.9 us for 2304 floats, 20-24 us for
  9216. The GPUs can reach each other directly (P2P through the PCIe host bridge), but an all-reduce through peer
  memory (CUDA IPC buffers, written by the sender, polled locally) measured the same (12.9 us for 2304 floats):
  the cost is the PCIe round trip, not the host memory. NCCL with P2P enabled is no faster for the prompt path's
  18.9 MB all-reduce either (4.45-5.41 ms, ~4 GB/s).
- Prompt chunk of 2048 tokens (650 tok/s): GPU time is mostly PyTorch elementwise glue in eager mode (~40%),
  the fp32 NCCL all-reduces (12%), expert dequantization (7%), expert gather/scatter/copies (~10%); the matmuls are
  9%, attention 3%; plus a host sync per MoE layer.

## Tried and not kept

- int8-activation dp4a MoE kernels (llama.cpp style: activations quantized per 32 values, E2M1 codes to int8
  through __byte_perm lookups): gate/up 13% faster, down slower, 0.75-0.85% max relative output error. Not worth
  the accuracy at one token, where these kernels are not instruction-bound.
- Persistent, pipelined MoE kernels (work split evenly over all warps, 4 chunks in flight per lane, deterministic
  partial sums): identical results but slower (150 vs 180 GB/s): too few bytes in flight per SM for the T4's
  memory latency under load, where the current kernels issue all 9 chunk loads per lane up front.
- The persistent int8 GEMV for the out-projection (K = 1536): no faster than the blocked kernel (7.2 rows per warp).
- Gate/up for the verify step over the distinct experts (an expert several tokens picked read once, one dot product
  per token): slower, 148 vs 90 us (2 tokens) and 244 vs 140 us (4 tokens) per call. Each block first finds the
  distinct experts before it can issue its weight loads, and staging up to 4 tokens' inputs in shared memory leaves
  one block per SM. A faster form needs the expert table computed once per step and leaner staging.

## Kept

- **Prompt all-reduce in fp16** (default; `INKLING_AR16=0` for fp32): the 192 all-reduces of 2 x 2048 prompt tokens
  0.92 -> 0.47 s; `nb.prefill_profile(2048)` 650 -> 680 tok/s. Effect on 512 tokens of real text, all positions,
  fp16 vs fp32: KL mean 1.75e-3 (max 0.13), top-1 agreement 97.7% (near-ties), the order of the int8 KV caches'
  KL (~1e-3); decode keeps its fp32 all-reduces. (Engines such as vLLM all-reduce in the activation dtype.)
- **`nb.start(compile_prompt=True)`** (`INKLING_COMPILE_PROMPT=1`): the prompt path's elementwise functions (block
  attention residual, norms, message gates, q/k/v post-processing, gate, post-attention/MoE glue) through
  `torch.compile(dynamic=True)`, so one compile serves every chunk length. Server `nb.bench()` (2184-token prompt):
  prefill 531 -> 603-614 tok/s; decode unchanged (53 tok/s); start 30 -> 114 s (the compile runs on the start-up
  dummy prompt; ~165 s with a cold compile cache, faster on later starts in the same session).
- Final checks of the shipped build on Kaggle: `fused_check(w8, kv8)` 337/337 stages, 12/12 greedy, step 16.32 ms;
  `spec_tf(w8, kv8)` 157/160 (near-ties; 157-160 across runs).
- Tools: `nb.roofline()` (bandwidth floor and per-kernel GB/s for the single-token and verify steps, all-reduce
  microbenchmarks, P2P check), `nb.opbench()` (candidate kernels in their own extension against the current ones),
  `nb.prefill_profile(T, compile=...)` (now also the fp16/fp32 all-reduce comparison), `nb.nccl_sweep(settings=...)`.

## Where the remaining time is

- Decode (16.3 ms vs a 7.1 ms bandwidth floor): the weight-streaming kernels are at 84-85% except MoE down (67%)
  and the out-projection (~69%); the rest is synchronization and latency: 96 all-reduces (~10-12 us of PCIe round
  trips each, plus waiting for the slower GPU), ~630 kernels per step, single-block pre/post kernels. Closing most of
  that gap needs a persistent "megakernel" step that streams the next weights while it waits.
- Prompts: the expert path (dequantization, gather/scatter, a host sync per layer, many small matmuls: ~1.2 s per
  4096 tokens) is the next target: one grouped matmul per projection with in-kernel dequantization and no host sync;
  then a prompt attention kernel with the relative bias computed in the kernel instead of a materialized mask.

# Round 8 (2026-11-23): prompt path on custom kernels

| (Kaggle 2×T4, int8 KV, `nb.start(compile_prompt=True)`) | round 7 | round 8 |
|---|---|---|
| server prefill, 2184-token prompt (`nb.bench()`) | 603–614 tok/s | **1326–1368 tok/s** |
| server prefill, 32k-token prompt (`nb.needle(32000)`) | ~600 tok/s | **1207–1216 tok/s** (answer correct) |
| `nb.prefill_profile(2048)` (2 × 2048 tokens; eager / compiled) | 680 / – tok/s | **1135 / 1475 tok/s** |
| prompt chunk beside 262,144 positions | 2048 (1.80 GiB transient) | **4096** (1.27 GiB transient) |
| decode | 53–55 tok/s | 53–56 tok/s (unchanged) |

## New: `pmoe_cuda.py` (its own extension, `inkling_tp_pmoe`, compiled on first use, ~65 s)

- **Experts of a prompt chunk** (`Model.moe_part` → `CudaOps.pmoe`), replacing dequantize-all-experts + 2 × 128
  cuBLAS matmuls + gather/scatter + a host sync per layer:
  - a single-block route kernel sorts the (token, expert) pairs by expert on the GPU, in 64-row tiles (no host sync:
    the matmuls launch an upper bound of tiles and the extra blocks return);
  - grouped tensor-core matmuls (`mma.sync.m16n8k8`, fp32 accumulators) read the NVFP4 / MXFP8 weights as stored and
    dequantize in the kernel to exactly the fp16 values the old path used; the gate/up epilogue applies the
    softcapped SwiGLU in registers (a thread's accumulator pair is a (gate, up) pair); NVFP4 uses `pmoe_mm2_kernel`
    (each warp builds its weight fragments in registers and covers all 64 rows; bit-identical to the shared-memory
    version, ~10% faster);
  - a combine kernel sums each token's 8 expert outputs in fp32 and writes fp16 straight into the fp16 all-reduce.
  - Per layer visit (2048 tokens, one rank): 29.8 → 10.5 ms. Error against an fp32 computation on the same weights:
    3.5e-4 relative (the old path: 3.9e-4).
- **`attn_mask`**: the near-key mask of the fused prompt attention (relative bias, causal / sliding-window limits) in
  one pass instead of gather + 2 masked fills + copy (identical output).
- **`attn_res`**: the block attention residual reading each block state once (instead of stack + norm + 2 einsums);
  1e-6 from PyTorch. Also used for the loop messages, now computed per loop layer (4 queries) when needed instead of
  all 48 at once ([T, 12, 4, H] fp32: 0.9 GB per 2048-token chunk): that is what lets 4096-token chunks fit.
- Switches: `INKLING_PMOE=0` (experts), `INKLING_PROMPT_KERNELS=0` (mask, residual, messages).

## Checks

- `nb.pmoe_check(2048)`: per layer visit fused vs PyTorch 3.2–4.7e-4 relative, fp16 output exact; mask 5/5
  identical; residual 1.1e-6; logits of 512 real-text positions, all kernels vs the PyTorch path: KL 1.1e-3, top-1
  98.8% (summation-order differences, the order of the int8 KV caches' effect).
- `nb.fused_check(w8, kv8)`: 337/337 stages, 12/12 greedy, step 16.55 ms; `nb.spec_tf(w8, kv8)`: 160/160.
- Server: `nb.bench()`, `nb.needle(32000)` (correct), `nb.bench_spec()` (math greedy 57.0 → 67.5 tok/s with drafts).

## Tried and not kept

- An all-reduce through mapped host memory for prompt-sized tensors (`nb.arbench()`): slower than NCCL (9 MB:
  3.1 vs 2.4 ms): the PCIe link (~4 GB/s per direction here) is the limit either way.
- In the expert kernels: loads two stages ahead (no gain), packed-fp16 NVFP4 dequantization (5% faster, twice the
  rounding error), 12 warps for gate/up in v2 (slower than 6). Ablations (`nb.pmoe_bench()`): without tensor work or
  without dequantization the kernels get faster only to the level the memory traffic allows; they reach 15–19
  TFLOPS where cuBLAS's own matmuls in the same profile reach ~21 on this power-capped T4.
- All-reduce overlap for prompts (`Model.hidden_pair`, `INKLING_OVERLAP=1`, off by default): a chunk runs as two halves
  in lockstep, each half's all-reduces on NCCL's stream while the other half computes (the layers became generators,
  `layer_steps` / `hidden_steps`, that yield their two partial sums). The results equal two chunks in turn
  bit for bit, but it does not pay here: 8192 tokens in chunks of 4096 (compiled), 1540 / 1499 tok/s without against
  1569 / 1502 with; with NCCL on a high-priority stream 1429 / 1375 against 1376 / 1417; in the server it lost 3-7%.
  NCCL's copy kernel slows as much as it hides when it shares the SMs with the matmuls.

## Where the prompt time is now (compiled, 2 × 2048 tokens, 3.24 s of GPU time)

- experts 0.86 s (tile padding: 81% of the 64-row tiles filled at 2048 tokens, ~89% at 4096), NCCL 0.46 s (PCIe),
  fused attention 0.27 s + its mask 0.08 s, dense matmuls ~0.35 s, compiled elementwise glue ~0.3 s, copies and
  conversions ~0.13 s, block residual 0.06 s.
- Next candidates: a prompt attention kernel with the relative bias computed inside (no mask, causal blocks skipped;
  the most for long contexts, where the full-attention layers' cost grows with depth), 32-row tiles for each expert's
  last rows (~5% of the expert time), an expert-down decode kernel nearer the bandwidth (67% now; ~2% of a step).

## Tools

`nb.pmoe_check(T)` (experts per layer visit, mask / residual units, logits, overlap equivalence, prefill A/B and
profile), `nb.pmoe_bench(T)` (expert-kernel ablations and registers), `nb.arbench()`, `nb.overlap_bench(hipri)`.

# Round 9 (2026-11-23): prompt attention kernel with the relative bias inside

Same Kaggle session, server as `nb.start(compile_prompt=True)` (int8 KV, int8 decode weights, drafts), old path =
`INKLING_PATTN=0` (round 8):

| | round 8 path | round 9 |
|---|---|---|
| server prefill, 2184-token prompt (`nb.bench()`) | 1299 tok/s | **1481 tok/s** (+14%) |
| server prefill, 32k-token prompt (`nb.needle(32000)`) | 27 s, 1193 tok/s | **22 s, 1457 tok/s** (+22%) |
| server prefill, 120k-token prompt (`nb.needle(120000)`) | 124 s, 969 tok/s | **89 s, 1349 tok/s** (+39%) |
| prompt chunk of 4096: transient memory | 1.27 GiB | 1.08 GiB |
| decode (`nb.bench()`, warm GPUs) | 51.5 tok/s | 51.8 tok/s (unchanged) |

All needle answers correct. One layer visit (this rank's 12 heads, 4096 tokens, `nb.pattn_check()`):

| | old (efficient attention + fp16 mask) | kernel |
|---|---|---|
| sliding window, position 0 / 8192 | 7.6 / 8.8 ms | **1.41 / 1.89 ms** (16.0 / 13.7 TFLOPS useful) |
| full attention, position 0 | 12.2 ms | **3.47 ms** |
| full attention, depth 16k / 64k / 127k | 52 / 170 / 319 ms (9–10 TFLOPS) | **19 / 70 / 137 ms (24 TFLOPS)** |
| full attention, 136 tokens at depth 70k | 14.0 ms | **3.7 ms** (key tiles split over blocks) |

24 TFLOPS is above what cuBLAS's own matmuls reach on this power-capped T4 (~21).

## New: `pattn_cuda.py` (its own extension, `inkling_tp_pattn`, compiled on first use, ~60 s)

`Model._attn_prefill_pk` → `CudaOps.pattn`: one launch per layer visit and prompt chunk, full or sliding window.
- FlashAttention-2 form on `mma.sync.m16n8k8` (fp16 inputs, fp32 sums): grid (blocks of 128 tokens, query heads),
  8 warps of 16 tokens; per 64-key tile K and V go to shared memory (XOR-swizzled rows, conflict-free `ldmatrix`;
  int8 caches decoded in the kernel to codes − 128, exact in fp16, the scales applied to the scores and to P as in the
  decode kernel); online softmax in fp32 with exp2 (log2 e folded into the scale, the bias and the sink); the sink
  logit starts every row; the next tile's loads are in flight in registers while a tile is computed.
- **Relative bias inside**: `rel = r · rel_proj[:, d]` with r only 16-dimensional, so `f_qkv_post` now hands over r
  (`rel_proj=None`) and the [T, heads, 1024] fp32 table (201 MB per layer visit at 4096 tokens) and the fp16 mask are
  never built. Per tile a warp multiplies its 16 rows of r by the 48 columns of rel_proj its keys can reach (two
  mma per 8 columns), and an exchange through shared memory, laid out so both the writes and the shifted reads
  (distance = row − key + const) are bank-conflict free, gives each thread its values.
- Tiles a warp cannot see are skipped (the old path computed the whole 1024 × 2047 rectangle of every block);
  tiles ≥ 1024 behind all of a warp's rows take no bias and no mask; only tiles on the diagonal, the window edge or
  the bias extent check limits per element.
- Few tokens deep in the context (follow-up turns, prompt tails): a block needs all of an SM's shared memory, so
  then the key tiles of every block are split over several blocks and merged by a small kernel (200 tokens at
  depth 60k: 5.1 → 3.2 ms; same results to 2e-4).
- Switch: `INKLING_PATTN=0` (the efficient-attention path of round 8). Falls back to it if the extension cannot be
  built.

## Checks (`nb.pattn_check(2048)`)

- Real-text inputs, all 48 layer visits of a chunk at position 2048, against fp32 on the same keys: worst relative
  error 2.8e-4 for the kernel, 5.4e-4 for the old path (it rounds dequantized keys and the bias to fp16).
- Random inputs up to depth 127k (int8 caches), sliding windows with ring keys, fp16 full caches: 4–7e-4 (old path
  5–15e-4).
- Logits of 512 real-text positions at depth 2048 vs the old path: KL 1.3e-3, top-1 98.6–99.0%; last-token logits
  after a 16k-token real-text prompt: KL 4e-6, same top-1.
- Prefill 2 × 2048 tokens (eager): 1063–1078 → 1207–1222 tok/s; a 16k-token prompt (eager) 15.3–15.6 → 13.7–13.8 s.
- CPU: `tests/test_tiny.py` unchanged at TP 1 and 2 (the kernel path is CUDA-only); the engine's kernel path with a
  Python stand-in for the kernel matches the reference path on the tiny checkpoint (2e-5).

## Where the prompt time is now

Attention is ~2–3% of a 2 × 2048-token prefill (sliding visits 60 ms, full visits under 45 ms, of 3.9 s GPU time,
eager). The rest:
experts (pmoe) ~0.65 s, NCCL all-reduces ~0.5 s (PCIe), dense matmuls ~0.3 s, elementwise glue (fused when
compiled). At long contexts the full-attention visits grow with depth at 24 TFLOPS (a 4096-token chunk at depth
127k: 8 × 137 ms).

## Tried and not kept

- 8192-token prompt chunks (`nb.start(chunk=8192)`, 2.12 GiB transient, 262,144 positions still fit): a 120k-token
  prompt 89 s either way, a 32k one ~2% faster once the cooler GPUs of that run are accounted for; not worth twice
  the memory, so the
  server still picks 4096. (An explicit `--chunk` above 4096 used to fail at start-up: the cache that measures a
  chunk's memory had 4160 rows. Fixed.)

## Next candidates

The prompt all-reduces through the GPUs' copy engines (peer-to-peer DMA does not occupy SMs, so it could overlap with
compute where NCCL's kernels could not; ~13% of the prompt GPU time), 32-row tiles for each expert's last rows.

## Tools

`nb.pattn_check(T)` (real and random inputs to depth 127k against fp32 and the old path, splits, logits, prefill
A/B, profile).

# Round 10 (2026-11-23): prompt all-reduces on the copy engines — tried, not kept

The question: NCCL's all-reduces are ~13% of the prompt GPU time, and overlapping them with compute did not pay in
round 8 because NCCL's kernels share the SMs. Copy engines (DMA) do not. Does a copy-engine all-reduce, alone or
overlapped with the other half of the chunk, make prompts faster?

Built (`tools/experiments/cear_cuda.py`, outside the package): each rank DMA-copies its fp16 partial into the peer's
receive slot (peer-to-peer `cudaMemcpyAsync` on a copy stream, buffers shared through CUDA IPC) and a small kernel
adds it in place; ordering between the two processes uses CUDA IPC events plus counters in shared host memory, so no
stream ever waits on an event record the peer has not issued. A second mode goes through shared pinned host memory
(two DMA hops). Model-checked by a random-interleaving simulation (6000 runs per mode, and the checker catches the
mutations it should); on the GPUs bit-identical to NCCL's fp16 sum (16/16 cases; logits of a 4096-token text
identical with and without the overlapped halves).

| (Kaggle 2×T4) | NCCL | copy engines, peer to peer | copy engines, via host memory |
|---|---|---|---|
| all-reduce of a 2048-token partial (9.4 MB) | 2.37 ms | **2.04 ms** | 3.14 ms |
| all-reduce of a 4096-token partial (18.9 MB) | 4.69 ms | **4.07 ms** | 6.25 ms |
| prefill 8192 tokens in chunks of 4096 (median of 8 interleaved runs) | 1615 tok/s | 1621 tok/s | same as NCCL (best of 3) |
| the same with the overlapped halves (median of 4) | 1621 tok/s | 1608 tok/s | same as NCCL (best of 3) |

PCIe on this machine (`nb.pcie_bench()`, 9.4 MB): device → host 11.7 GB/s for one GPU, 6.5 each when both copy;
host → device 11.1 / 6.2; peer to peer 9.7 one way, 4.9 each way when both copy. The two GPUs share the host bridge
(~10–13 GB/s in all), so exchanging a 2048-token partial cannot take less than ~1.9 ms, and through host memory it
crosses the bridge twice (2.1–3.0 ms). Copies running beside a matmul loop: matmuls 0–3% slower, copies at full speed,
so overlap itself works.

Why prompts do not get faster: power. During the prefill runs the GPUs draw 65–66 W of their 70 W cap at
850–930 MHz (boost 1590), up to 81 °C. With the overlapped halves the GPUs are busier, and the clock drops to match
(856–877 against 899–933 MHz) at the same throughput: a communication stall lets the GPU clock up afterwards, so hiding
it buys nothing. Prompt throughput on these T4s is set by energy per token. (An earlier test where overlap looked 30%
slower was boost-clock drift: the matmuls-alone timing ran on fresh clocks.)

NCCL settings with the overlapped halves: `NCCL_MAX_NCHANNELS=1`, no gain; `NCCL_P2P_LEVEL=SYS` +
`NCCL_P2P_USE_CUDA_MEMCPY=1`, the prefill stalled (over 7 minutes for a 2-minute job) and was interrupted.

Kept: `nb.pcie_bench()` and `nb.overlap_bench(nccl_env=...)`; the package is otherwise the round-9 one. What would move
prompts now is less energy per token: int8 tensor-core matmuls for the experts and dense layers (twice the T4's fp16
rate; the accuracy of int8 activations would have to be checked), fewer bytes moved per token.

# Round 11 (2026-11-23): int8 tensor cores for the prompt path's dense projections

The T4s are power-capped (round 10): prompt throughput is energy per token. The probe (`nb.int8_probe()`):

- tensor pipe alone (register operands): fp16 m16n8k8 58 TFLOPS at 68 W, int8 m8n8k16 122 TOPS at 69 W, both near
  1.5 GHz; in real GEMMs the clock falls to 470–620 MHz: moving data, not the math, takes the power. cuBLAS int8
  (weights in our [N, K] layout) is 1.5–1.8× its fp16 at the same power (4096×2304→4304: 3.89 → 2.56 ms).
- Not candidates: the experts (NVFP4 has a scale per 16 weights along K, so every 16-wide int8 step would need its own
  int-to-float conversion and scaling: more work than the int8 math saves); int8 queries in attention (mean KL 2e-4,
  but single scores off by up to 0.33 against the int8 key cache: a risk for sharp long-context retrieval).

## New: `i8gemm_cuda.py` (its own extension, `inkling_tp_i8gemm`, ~60 s compile)

`Model.lin` for prompt chunks (≥ 64 tokens, weights of ≥ 1024 rows: the q/k/v and out projections) multiplies int8
activations by the int8 weight copies the server already keeps for decoding (one fp16 scale per 64 inputs; the prompt
path used to dequantize them to fp16 every layer). So the weights are exactly the ones used before; the new rounding is
the activations', with one scale per token and 64 columns (`INKLING_I8_GROUP=0`: one per token, faster, 3× the error).

- Kernel: 128×128 tiles, 8 warps of 64×32 outputs; per 64-column group four `mma.sync.m8n8k16.s8` steps sum the
  products exactly in int32, then int32 → float by the magic-number trick (full-rate instead of a quarter-rate
  conversion) and the weight × activation group scales into fp32 accumulators. A and B tiles in shared memory as 64-byte
  rows with XOR-swizzled 16-byte chunks (bank-conflict free; the `ldmatrix` b16 view hands every thread exactly the 4
  int8 of its m8n8k16 fragment); weight codes become signed int8 (c ^ 0x80) when stored; the next group's loads are in
  flight in registers; blocks run in groups of 8 row tiles so a wave's tiles stay in L2. Verified first by emulating
  the fragment plumbing and the swizzle in NumPy (exact for all warps).
- Switch: `INKLING_I8=0` (fp16 activations × dequantized weights, as before).

| (same Kaggle session; server as `nb.start(compile_prompt=True)`; int8 measured second, on warmer GPUs) | fp16 activations | int8 |
|---|---|---|
| server prefill, 2184-token prompt (`nb.bench()`) | 1617 tok/s | **1673 tok/s** (+3.5%) |
| server prefill, 32k-token prompt (`nb.needle(32000)`) | 1605 tok/s | **1630 tok/s** (+1.6%) |
| server prefill, 120k-token prompt (`nb.needle(120000)`) | 87 s, 1375 tok/s | **84 s, 1428 tok/s** (+3.9%) |
| prefill 8192 tokens in chunks of 4096, median of 6 interleaved runs (`nb.i8_check()`) | 1570 tok/s | **1660 tok/s** (+5.7%; same power and clock) |
| q/k/v projection of 4096 tokens (2304 → 4300) | 6.82 ms (dequantize 1.5 + fp16 matmul 5.3) | 4.71 ms |
| decode (`nb.bench()`) | 52.8 tok/s | 51.5 tok/s (decode does not use this path) |

All needle answers correct. (Per-token activation scales: +7.0% in the same benchmark, but KL 3.3e-3.)

## Accuracy (`nb.i8_check()`, real-text inputs)

- Projections against fp64 with the same weights: 5–7e-3 relative (fp16 activations: 3e-4; per-token int8 scales:
  1.1–2.4e-2). For scale, the int8 weights themselves differ from the fp16 originals by 4e-3–1e-2 relative.
- Logits of 512 real-text positions at depth 2048 against the fp16-activation path: KL 2.1e-3 (max 0.053), top-1 97.7%
  (rounding-level changes in this model give KL ~1.2e-3 and 98.6–99%; the int8 decode weights adopted in round 4 gave
  KL 2e-3 against fp16). Last-token logits after a 16k-token real text: KL 1e-5, same top-1. Needles at 32k and 120k
  answered correctly.
- Kernel against its exact definition (int8 inputs, fp64 sums): within the rounding of activations sitting on a .5
  boundary (≤ 5e-4 of the largest output).

## Tools

`nb.int8_probe()` (tensor-core rates and power, cuBLAS int8 vs fp16, accuracy of int8 activations / queries),
`nb.i8_check()` (kernel exactness and accuracy on real inputs, time per shape, logits, prefill A/B with power).

# Round 12 (2026-11-23): decode — the latency-bound kernels around the all-reduces

Goal: decode speed. The server decodes through the verify step (`verify.py`, every step is a
speculative cycle, k = 0 when not drafting), so this round works there.

## Where a step went (profiles first)

- Server loop (`nb.decode_profile()`: `serve.Runner.run` on a 2k real-text prompt): drafts off 17.80 ms per token
  against 17.41 for the k = 0 cycle replayed alone, so the host's share is ~0.4–0.6 ms (not the lever). Gaps between
  kernels in the CUDA graph total ~0.4 ms per step; a minimal kernel costs 2.9 µs per launch in a graph.
- The single-block kernels around the 96 all-reduces of a step, timed alone (`nb.prepost_bench()`): pre ~49 µs, post
  ~28 µs per launch. Of pre's 49 µs, ~36 were the block attention residual and the norms: 24 sums reduced by 24
  separate warp reductions inside a helper that did not fit the 64 registers of a 1024-thread block (cuobjdump: stack
  frame 144–208 bytes per thread), and dependent rounds of global loads. The host-memory all-reduce itself: 10–13 µs.
- A two-GPU exchange inside a running kernel (`nb.ar_probe()`, both GPUs looping): 2304 floats through host memory
  with system fences (as HostAR) 12.6 µs; through the receiver's own memory (peer to peer) with one release 6.3 µs; a
  bare handshake without fences 1.3 µs peer / 2.2 µs host. The fences cost, not the link.
- Message gates (gate1 -> gate2 -> norm16, 48 sets per step): 26 µs per set of three gates.

## What changed

- **pre/post rewritten** (`spec_cuda` `pre_n_kernel` / `post_n_kernel`, same math): the block states' statistics are
  loaded and summed before the all-reduce is waited for; every reduction of V values is one multi-value warp
  transposition (`warp_sum_multi`: about V shuffles instead of 5 V) and one pass over the warps' partials
  (`group_reduce`); the conv phase issues all its loads before polling; coefficients via shared memory; one or two
  tokens on 512 threads (no register pressure), four on 1024. Fixed summation orders, so both ranks stay identical.
- **Peer-to-peer all-reduce** (`cuda_ops.P2PInbox`, CUDA IPC): the out-projection GEMV and the MoE down kernel write
  their partial sums straight into the other GPU's inbox while they run, as "LL" words (value and tag in one 8-byte
  store, two per 16-byte store so a warp sends whole 128-byte lines; single 8-byte writes cost ~5 ns each on PCIe);
  pre/post poll their own inbox: no fences, no flags, no host memory. Two buffers alternate by tag; the consumer
  counts. Set up at server start (`attach_p2p`; `INKLING_P2P=0` or no P2P: the host-memory all-reduce, same kernels).
- **Message gates in one launch** (`gates_n_kernel`): gate1 blocks, then gate2 blocks that wait for their gate's gate1
  blocks (only lower block ids are waited for, which the scheduler starts first), and the last gate2 block of a gate
  applies the norm. Bit-identical to the three kernels.
- The verify step: 634 → 538 kernels. The earlier pre/post and gate kernels are deleted. The single-token
  `FusedDecoder` (plain path: `"speculative": false`, logprobs) is unchanged.

## Results (Kaggle 2×T4, server configuration: int8 weights and KV, draft model)

| | before | after |
|---|---|---|
| pre / post with the out-projection GEMV before them, nt = 1 (µs, `nb.prepost_bench()`) | 51.9 / 43.3 | **29.8 / 28.9** |
| the same, nt = 4 | 104.6 / 89.0 | 69.5 / 68.0 |
| message gates, 3 gates / 1 gate, nt = 1 (µs) | 26.2 / 16.4 | **16.8 / 13.5** |
| speculative cycles k = 0 / 1 / 2 / 3, replayed alone (ms, `nb.step_ab()`) | 17.01 / 25.89 / 31.91 / 38.01 | **15.42 / 24.39 / 30.27 / 36.43** |
| server loop, drafts off (`Runner.run`, 128 tokens after a 2k prompt) | 55.5 tok/s | **62.2 tok/s** (+12%) |
| server loop, adaptive drafts, greedy | 60.2 tok/s | **66.3 tok/s** (+10%) |

(before = the earlier kernels with the host-memory all-reduce, measured in the same session; after = the new kernels
peer to peer. The new kernels with the host-memory all-reduce sit in between: k = 0 16.31 ms, 59.0 / 63.6 tok/s.)

Server (`nb.start(compile_prompt=True)`, same session): `nb.bench()` decode **57.9 tok/s** (Chinese essay at T = 1.0;
round 11 measured 51.5–52.8), prefill 1701 tok/s; `nb.bench_spec()` with drafts: code (T = 0.6) **67.6**, math
(greedy) **67.4**, Chinese essay (T = 1.0) 58.7, English (T = 0.6) 59.5 tok/s (drafts now break even on prose too);
`nb.needle(32000)`: answer correct, prefill 1684 tok/s, decode **58.3 tok/s at 32k**.

## Checks

- Peer to peer against the host-memory all-reduce: bit-identical outputs (every pre/post mode, 1/2/4 tokens) and
  bit-identical cycle logits (k = 0 and 3).
- New against the earlier kernels on the same inputs: ≤ 3e-6 relative for most outputs (one 2.4e-4: a gate input
  with 2 tokens), cycle logits 4.6e-4 / 5.1e-4 relative with the same argmax: different but fixed summation orders.
- `nb.spec_tf(w8=True, kv8=True)` (teacher-forced verify vs the single-token step, 160 positions): argmax 160/160
  (the larger logit differences sit at expert flips of near-tied routing, as before).
- `nb.spec_check()` (verify vs the prompt path): greedy tokens identical in every case; logits within the range of
  earlier builds (max-norm differences of a few percent where routing flips).
- CPU tests (tiny model TP 1/2, API) pass.

## Tools

`nb.ar_probe()` (exchange latency inside a running kernel: host vs peer memory, fences), `nb.prepost_bench()`
(the latency-bound kernels alone, host vs peer to peer, gates; equality checks), `nb.step_ab(depth)` (host vs peer
to peer in the whole step and the server loop), `nb.decode_profile(depth)` (server loop per token, cycles alone,
both ranks' kernel timelines with waiting inside the exchanges).

## Where a step goes now (`nb.decode_profile()`, k = 0 cycle at 2k depth, host-memory all-reduce variant: 16.2 ms)

Expert gate/up 3.12 ms (48 × 65 µs, ~74% of the plain-read bandwidth), q/k/v + logits GEMV 3.11 ms (~88%), expert
down 1.90 ms (~58%), pre 1.63 ms, post 1.42 ms (peer to peer takes ~10 µs off each launch: about 15.2 ms per step in
the server's configuration), message gates 1.41 ms (113 MB of gate weights per step, ~3.4× their read time),
out-projection 0.89 ms, attention 0.86 + combine 0.18 ms, router with top-k 0.69 ms (28 MB: mostly latency), q/k/v
post 0.34 ms, gaps between kernels 0.48 ms. The bandwidth floor of the step is ~7.1 ms.

Next levers, largest first: the experts' read efficiency (~1.5 ms); the remaining latency-bound chain per layer visit
(pre / gates / router / q/k/v post / attention combine: ~3-4 ms above their reads), which needs fusing across kernel
boundaries (each costs ≥ 2.9 µs plus its ramp; a persistent per-layer kernel that streams the next weights while it
waits would take most of it); the single-token `FusedDecoder` (plain path) could move to these kernels too.

# Round 13 (2026-11-24): fusing across kernel boundaries — mostly does not pay on this GPU

Goal: fuse each layer visit's remaining small kernels. Four candidates, each bit-identical to round 12
(cycle logits compared exactly), measured twice with the variants interleaved in one session (`nb.step_ab()` at the
time), cycles k = 0 / 1 / 2 / 3 in ms:

| | run 1 | run 2 |
|---|---|---|
| none (round 12) | 16.22 / 26.04 / 32.47 / 39.26 | 16.14 / 25.74 / 31.97 / 38.70 |
| **router GEMV + top-k inside post / the mlp gate** | **16.04 / 25.78 / 32.35 / 39.02** | **16.03 / 25.59 / 31.87 / 38.49** |
| expert gate/up + down in one launch | 16.98 / 26.83 / 33.52 / 40.46 | 16.93 / 26.63 / 33.02 / 40.09 (with backoff) |
| attention merge in the last split block | 16.20 / 25.90 / 32.28 / 39.21 | (with the router) 16.15 / 25.76 / 32.26 / 38.94 |
| L2 prefetch of the next q/k/v weights (3 MB) | in pre: 16.33 / 25.92 / 31.95 / 38.60 | side-stream kernel: 16.42 / 25.96 / 32.12 / 38.86 |

- **Kept: the router inside its producer.** `post_n_kernel` (visits without loop messages) and `gates_n_kernel` (the mlp
  gate of loop visits) get extra blocks, one router row per warp: they load their rows while the producer works,
  wait for its flag, compute the logits with the same row function as before, and the last one picks the experts
  (`router_rows`). 0.1–0.26 ms per cycle (~0.7–1%), the same logits. 48 fewer launches per step.
- Not kept: the experts in one launch (down blocks request their weights, then wait for the gate/up blocks) are
  0.8–1.2 ms slower per cycle, also with backoff in the wait; the attention merge in the last split block is neutral;
  prefetching the next q/k/v weights into L2 (`nb.l2_probe()`: `prefetch.global.L2` from one block works, discarded
  `ld.cg` loads from one block are too slow) helps the 3- and 4-token cycles by ~0.5 ms but costs the 1-token cycle
  ~0.1–0.3 ms, whether pre issues it or a kernel beside pre does.
- Why: a kernel boundary in the CUDA graph costs a few microseconds, and a fused wait (flag, counter, fences)
  costs about as much; the time of these visits is spent inside the kernels (rounds of dependent loads and
  reductions), which fusion alone does not remove.
- Progress guarantee of the kernels that wait inside: fewer blocks can wait than the GPU holds at once (router: 4–16,
  gates: ≤ 27 at 40 resident blocks), so the producing blocks always get SMs, whatever the dispatch order.

Final checks of the shipped build (Kaggle, same session): `nb.prepost_bench()` peer to peer bit-identical to host
memory for every pre/post mode, gate counters return to zero; `nb.spec_tf(w8, kv8)` 160/160 and `nb.spec_check()`
identical to round 12 (same numbers to the last digit); cycles peer to peer 15.51 / 24.38 / 30.23 / 36.26 ms (the
verify step is now 490 kernels at nt = 1, was 538); server: `nb.bench()` decode 56.8 tok/s and prefill 1635 tok/s
on GPUs at ~80 °C, `nb.bench_spec()` with drafts math 69.1, code 64.4, English 60.5, Chinese 57.3 tok/s,
`nb.needle(32000)` correct with decode 59.5 tok/s at 32k (all within run-to-run noise of round 12 across sessions;
the router's gain shows in the interleaved A/Bs above).

## Where a step goes now (`nb.decode_profile()`, k = 0 cycle at 2k depth, 15.3 ms of kernels and gaps)

Expert gate/up 3.11 ms, q/k/v + logits GEMV 3.12 ms, expert down 1.94 ms, message gates (with the router for the
mlp gate) 1.73 ms, post (with the router) 1.29 ms, pre 1.10 ms, out-projection 0.92 ms, attention 0.87 + merge
0.18 ms, q/k/v post 0.35 ms, logits gather 0.13 ms, gaps 0.41 ms. In a 3-draft cycle the draft model takes ~5 ms
of ~36 ms: 15 fp16 8-row GEMVs 2.2 ms (~110 GB/s), the full-vocabulary base logits ~1.5 ms, the recurrent head
0.7 ms. Next levers: the draft model (code / JSON-heavy output drafts most), the experts' read efficiency, the logits
gather peer to peer.

# Round 14 (2026-11-24): int8 GEMVs on tensor cores, an int8 draft model, cheaper FP4 decoding

Goal: the draft model, then decode speed. The profile at the start showed
that drafting is dear mainly on the verify side: the int8 q/k/v GEMV took 69 → 169 us from 1 to 4 tokens (its
dequantization is instruction-bound on CUDA cores), the logits 0.9 → 1.7 ms, the draft model itself ~3.3 ms of a
~34 ms 3-draft cycle.

- **int8 GEMVs on tensor cores** (`spec_cuda` `TcPipe`, `gemv_tc_kernel` persistent over up to three matrices,
  `gemv_tc_o_kernel` for the out-projection with its peer-to-peer inbox words): `mma.sync.m16n8k8` (fp16 in, fp32
  accumulate) covers 8 tokens for the price of one. int8 codes become fp16 with one `prmt` + one `sub.f16x2` per two
  weights (exact); each 64-input group's sum is scaled in fp32 as in the CUDA-core kernels (exact against float64
  to ~2e-7). The weights live in a **tiled layout** (`engine.tile8`: per 16-row tile and 64-input group 1 KB, each
  warp load 512 contiguous bytes, a tile one contiguous stream). On the row-major int8 weights the same kernel
  reached only ~150 GB/s at any prefetch depth (16 rows x 64 bytes per warp load: DRAM pages thrash); tiled it reaches
  250-260 GB/s, flat in the token count. `nb.tc_bench()`, us per launch, CUDA cores -> tensor cores:

  | | nt = 1 | nt = 2 | nt = 3 | nt = 4 |
  |---|---|---|---|---|
  | q/k/v (3276 + 528 + 528 rows) | 69.7 → 57.1 | 102.6 → 55.0 | 108.4 → 59.4 | 134.7 → 62.6 |
  | logits (100k rows, softcap) | 907 → 899 | 1170 → 907 | 1432 → 916 | 1741 → 925 |
  | out-projection + inbox words | 18.6 → 19.8 | 20.2 → 20.1 | 26.0 → 20.9 | 32.0 → 21.9 |

  The verify step takes the tiled copies from 2 tokens on, and at 1 token for the large K = 2304 matrices; 1-token
  out-projections and the draft's small context K/V projection keep the CUDA-core kernels (`VerifyDecoder._gemv`).
  The tiled copies are extra (+0.54 GiB per GPU; the prompt path's int8 GEMM and the plain single-token path keep the
  row-major ones): 11.43 GiB peak at 262,144 tokens of context.
- **int8 scales stay fp16 in registers until used** in every int8 GEMV (verify, draft, plain path): converting them
  right after the load made the warp wait for the load before computing the previous row.
- **The draft model in int8**: its 15 GEMVs per cycle on the tiled tensor-core kernel (`d_gemv8tc`, 1.08 → ~0.77 ms
  per cycle), the recurrent head's correction matrix M int8 (`dhead_b_kernel` 213 → 120 us per draft), the context
  K/V projection and the base logits through the verify step's GEMV. Drafts unchanged where it matters:
  `nb.spec_e2e()` fused draft == reference at the first anchor for every prompt, 1.23 drafts accepted per 3-draft
  cycle before and after.
- **FP4 experts decoded per word** (`cuda_ops` `dot16_fp4`): nibble n and n + 4 of a 32-bit word go into one half2
  with a shift and a masked merge (~3 integer ops per 2 values instead of ~11 per byte; exact). `nb.moe_probe()`:
  the experts of a 1-token step 126.4 → 120.3 us per layer visit, 4 tokens 341.5 → 315.7 us; the plain path gains
  the same.
- **Draft-length policy unchanged**: `nb.policy_ab()` (the server loop on chat prompts: Chinese essay, code, math,
  English, JSON; fixed 0 / 3 drafts and four KPolicy variants) puts the current policy within noise of the best
  variant on every prompt now that drafting cycles are cheaper (it had fallen behind fixed 3 drafts before).
- Not kept: the row-major tensor-core path (deleted); 8 groups in flight per warp (the same speed as 4); persistent
  1-token expert kernels (2 blocks per SM walking the items with the next item's weights in flight): gate/up 62 → 81
  us, down 37 → 39.5 us, the 1-token cycle 16.0 → 17.0 ms (`nb.moe_probe()` showed why the per-item kernels lose
  ~20 us per visit at one token: ~2.4 waves of blocks that each load, then compute; but 3 resident per-item blocks
  per SM keep more loads in flight than 2 double-buffered persistent ones). The expert weights' layout is not the
  limit: load-only kernels reach 240 GB/s on it, 247 GB/s on a contiguous one.
- Kaggle note: `nb._run` waits on the child's pipes; once a finished child left the notebook waiting forever (a
  zombie, no output). Long jobs can run with `subprocess.Popen(..., stdout=open(log, "w"))` and be polled instead.

## Results (Kaggle 2×T4, server configuration; this session's machine had no GPU peer-to-peer, so every all-reduce
went through host memory, which round 12 measured as ~1 ms per cycle slower)

In-process A/B (`nb.decode_profile()` section 4, cycles replayed alone, ms; same build otherwise):

| cycle | CUDA-core int8 GEMVs | tensor cores (tiled) |
|---|---|---|
| k = 0 | 15.78 / 15.96 | 15.97 / 15.87 |
| k = 1 | 23.07 / 22.91 | 22.55 / 23.00 |
| k = 2 | 28.95 / 28.31 | 26.47 / 26.86 |
| k = 3 | 34.82 / 34.24 | 30.54 / 31.30 |

The server loop on a 2048-token code prompt (`Runner.run`, ms per token), start of the round → shipped build: drafts
off 17.11 → 16.12 (62.0 tok/s), 3 drafts every cycle 14.26 → 11.10 (90.1 tok/s), adaptive greedy 15.80 → 11.39
(87.8 tok/s), adaptive T = 0.7 16.51 → 12.36 (80.9 tok/s).

Server (`nb.start(compile_prompt=True)`): `nb.bench()` decode 59.3 tok/s (Chinese essay, T = 1.0), prefill 1855
tok/s; `nb.bench_spec()` with drafts: code 72.4 (round 13: 64.4), math 72.4 (69.1), English 61.0 (60.5), Chinese
59.7 (57.3) tok/s; `nb.needle(32000)` correct, decode 60.7 tok/s at 32k (round 13: 59.5).

Checks of the shipped build: `nb.tc_bench()` tiled vs float64 ≤ 2.6e-7 for every shape, inbox words identical to the
CUDA-core kernel's; `nb.spec_tf(w8, kv8)` 160/160; `nb.spec_check()` greedy tokens identical in every case (A, the
rejected-tail case B, nt = 1..3); `nb.spec_e2e()` fused draft == reference at the first anchor.

## Where a step goes now (`nb.decode_profile()`, k = 0 cycle at 2k depth, 15.5 ms of kernels and gaps)

q/k/v + logits GEMVs 3.08 ms (tensor cores), expert gate/up 2.99 ms, expert down 1.77 ms, post 1.69 ms, message gates
1.70 ms, pre 1.54 ms, out-projection 0.86 ms, attention 0.84 + merge 0.17 ms, q/k/v post 0.34 ms. A 3-draft cycle
(~30 ms): experts 10.9 ms, GEMVs 6.3 ms, pre/post/gates 9.1 ms, the draft model ~2.8 ms (its base logits 0.9 ms the
largest piece). Next levers: the latency-bound pre/post/gates (~4.9 ms per 1-token step), the experts at one token
(~99 us per visit against ~75 us for their loads alone).

# Round 15 (2026-11-24): the latency-bound kernels again — pre / post / message gates rewritten

Goal: speed up pre, post and the message gates. At the start the k = 0 cycle spent ~4.9 ms of ~15.5 in pre, post and the
message gates (a 3-draft cycle ~9 ms of ~30), 30–50 µs per launch, two to three times what they took alone.

## What the time was (timing probe first)

A probe went into these kernels: with `tprobe_set(buffer)` and a launch slot, thread 0 records `%globaltimer` and
`clock64()` at phase boundaries (`spec_cuda` `PRB`, one predicated branch per stamp when off; `VerifyDecoder.probe`
gives the plans slots, `nb.pp_bench()` prints medians per launch kind). In the real cycles:

- **All-reduce.** Both Kaggle machines of rounds 14–15 had no GPU peer-to-peer link, so pre/post used the flag-based
  host-memory all-reduce: write the partial sums to host memory, fence, flag, poll the peer's flag, read its data
  over PCIe. About 10 µs per launch with 1 token, 15–20 µs with 4.
- **Work after the all-reduce.** It took far longer than its arithmetic. The round-12 kernels waited for each inbox
  word in turn (5 serial round trips per thread), ran two to three block-wide reductions, and reloaded the block
  states from global memory.
- **4 tokens in one block.** pre/post ran all tokens of a multi-token step in a single block, so with 4 tokens they
  took about twice as long as with 1.
- **Message gates.** The gate kernel's first phase waited ~13 µs for its weights from DRAM (1.8 MB for the q/k/v
  gates). Its last block normalized each gate alone, one dependent load round per element group (nine at 1 token,
  36 at 4).

## What changed

- **`pre3_kernel` / `post3_kernel`** (replacing `pre_n_kernel` / `post_n_kernel`, same formulas, other summation
  trees):
  - **One block per token**, 576 threads, each thread owning 4 consecutive elements; every access is a float4.
  - **Loads.** Everything that does not need the all-reduce is loaded at the start (block states, queries,
    messages, conv weights and inputs, residual). The block states' statistics are summed while the peer's words
    travel; the states are loaded again after the all-reduce and arrive during the reductions.
  - **Reductions.** After the all-reduce come one reduction for the attention-residual coefficients and one for
    the norm. One warp computes the coefficients lane-parallel, with the same arithmetic per coefficient as before.
  - **The conv's earlier tokens.** A token's conv also needs the earlier tokens' sums of the same step. Each block
    puts its own token's sum in the ring and publishes a ready tag; later tokens read the ring once the tag is
    there. Reading every earlier token's words in each block instead spilled registers.
  - **The all-reduce counter.** Every block reads it; the last block to finish advances it.
- **Inbox reads.** Each thread's 4 inbox words come in two 16-byte loads, both in flight before either is checked.
- **Host-memory inbox** (`cuda_ops.HostInbox`).
  - On GPUs without peer access, the same tagged-word all-reduce as round 12's peer-to-peer inbox, through pinned
    host memory both ranks map: the producers (out-projection GEMV, expert down) write the words while they run,
    pre3/post3 read them back. No fences, no flags.
  - It is bit-identical to the flag-based host all-reduce (checked on every cycle) and no slower at any draft
    length, so it replaces it.
  - `attach_p2p` attaches a P2P inbox when the GPUs reach each other, else a host inbox (`INKLING_P2P=0` forces the
    host inbox). `VerifyDecoder` attaches one itself if the caller did not.
- **Message gates** (`gates3_kernel`, same arithmetic and outputs as the round-12 kernel):
  - **Distributed norm.** All nine gate2 blocks of a gate normalize their own channels after a counter barrier;
    the last block past it resets the counters.
  - **Loads in flight.** Every load of a phase is in flight at once.
  - **L2 prefetch.** pre3 (before the q/k/v gates) and post3 (before the mlp gate) get a few extra blocks that
    prefetch gate1's weights into L2 while the main block works. The router rows and the prefetch start only after
    the main block has its own data (`aux_go` / `aux_wait`); issued at once, they queued ahead of its loads.
- **q/k/v post.** The relative-bias projection loads each `rel_proj` column once for all tokens, 4 columns in flight
  (it looped over tokens with dependent loads). Bit-identical; 17.1 → 10.8 µs per launch at 4 tokens.
- **Removed:** the round-12 kernels (`pre_n_kernel`, `post_n_kernel`, `gates_n_kernel`, `v_pre` / `v_post` /
  `v_gates`), the flag-based host all-reduce inside the verify step, and their tools (`prepost_bench`, `step_ab`).
  The plain single-token path (`FusedDecoder`) keeps its own kernels.

## Results (Kaggle 2×T4, server configuration; this session's machine had no GPU peer-to-peer either)

Per-kernel times in the real cycles (`nb.pp_bench()` timelines, µs per launch, rank 0). Round 12's kernels ran on
their flag-based host all-reduce, the shipped ones on the host-memory inbox:

| cycle | pre | post (+ router) | message gates | q/k/v post |
|---|---|---|---|---|
| 1 token (k = 0): round 12's → shipped | 31.1 → 13.9 | 36.6 → 25.7 | 35.8 → 20.4 | 8.4 → 8.5 |
| 4 tokens (k = 3): round 12's → shipped | 61.8 → 26.9 | 67.8 → 36.2 | 52.6 → 38.6 | 17.5 → 10.6 |

pre + post + gates per cycle: 1 token 5.1 → 2.9 ms, 3 drafts 8.9 → 5.0 ms.

The same session as build 2's A/B, cycles replayed alone (ms; round 12's kernels measured in the A/B runs, the shipped
build in the final run):

| | k = 0 | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| round 12's pre/post/gates | 16.14 | 22.93 | 27.07 | 30.68 |
| shipped (host-memory inbox) | **14.03** | **20.46** | **24.13** | **27.62** |

Server loop (`Runner.run`, 128 tokens after a 2k real-text prompt, ms per token): drafts off 16.85 → **14.56**
(59.3 → **68.7 tok/s**); 3 drafts every cycle 12.45 → **11.35** (80.4 → **88.1 tok/s**); adaptive greedy **11.17**
(89.5 tok/s), adaptive T = 0.7 **12.36** (80.9 tok/s) (the adaptive rows vary with the draft lengths the policy picks).

Server (`nb.start(compile_prompt=True)`): `nb.bench()` decode **62.8 tok/s** (round 14: 59.3), prefill 1622 tok/s;
`nb.bench_spec()` with drafts: code (T = 0.6) **88.9** (round 14: 72.4), math (greedy) **84.2** (72.4), English
(T = 0.6) **66.9** (61.0), Chinese essay (T = 1.0) **63.7** (59.7) tok/s; the plain single-token path (unchanged)
57–58 tok/s; `nb.needle(32000)`: answer correct, prefill 1677 tok/s, decode **77.2 tok/s** at 32k.

## Checks

- Logits of the k = 0 and k = 3 cycles on the same states, new against round 12's kernels: 5–9e-4 relative at one
  token (fp16 rounding level), up to 2e-2 at four (a routing flip), the same argmax everywhere. Host-memory inbox
  against the flag-based host all-reduce: bit-identical in every case (this also runs the peer-to-peer inbox's code
  path; both machines of these rounds lacked P2P, so the P2P inbox itself was last run in round 13).
- `nb.spec_tf(w8, kv8)`: argmax 160/160 (max |dlogit| median 0.17, p99 2.3; one expert flip at a near tie).
- `nb.spec_check()`: greedy tokens identical in every case (A, the rejected-tail case B, nt = 1..3), logits within
  ~1e-3 relative of the prompt path.

## Where a step goes now (k = 0 cycle, 13.7 ms of kernels and gaps)

q/k/v + logits GEMVs 3.09 ms, expert gate/up 3.02 ms, expert down 1.81 ms, post 1.23 ms, message gates 0.98 ms,
out-projection 0.88 ms, attention 0.82 + merge 0.17 ms, pre 0.71 ms, q/k/v post 0.41 ms. The probe still shows post's
first phase (its own loads, up to the block-state statistics) taking ~13 µs against pre's ~7 µs, unexplained (not the
router blocks' loads, not spills); the 3-query pre spills (NQ = 3 at the 96-register cap of 576-thread blocks); the
gates at 4 tokens spend ~6 µs staging their inputs (they could be stored as fp16). Next levers: those, and the experts
at one token.

# Round 16 (2026-11-24): post's slow phase, the experts — 4-byte all-reduce words

Goal: the slow post kernel and the experts. Same kind of Kaggle machine again (no GPU peer-to-peer: the verify step
all-reduces through the host-memory inbox).

## What post's time was

Finer probe stamps inside the block-state statistics (`spec_cuda` `PRB(10)` / `PRB(11)`) split round 15's
"early stats" phase. With one token, both pre and post spend ~4.5 µs before the statistics start. That is the time
their 16-byte inbox loads take to issue: they read host memory over PCIe, and the GPU keeps only a limited number of
such reads outstanding (~2–4 GB/s effective for these small requests).

Post was slower than pre because it then waited longer for the peer's words. The out-projection pushes them in the
last microseconds of its kernel; the experts push theirs as their blocks finish. With four tokens, post's data
arrived after ~43 µs: four blocks' reads competed for the same PCIe read capacity.

Two other suspects were ruled out:

- **Router blocks:** making them wait for the main block's own loads changed nothing.
- **Shared memory / L1:** post's 36 KB of static shared memory (the router's staged inputs) forced the small-L1
  configuration. Staging them as fp16 in dynamic shared memory (bit-identical logits) changed nothing either.

## What changed

- **4-byte all-reduce words (`LL4`).** Each word carries its value with the tag in the 4 lowest mantissa bits,
  instead of rounds 12–15's 8-byte {value, tag} words. Four elements go in one 16-byte store, and the consumer
  checks them with one 16-byte load.
  - **Rounding:** both GPUs round both partial sums to a multiple of 16 ulp before adding (`rnd4`, to nearest), so
    their sums stay identical. That is exact for the out-projection, whose fp16 outputs have 13 zero low bits, and
    within 2^-20 for the experts' sums.
  - **Stale words:** a 4-bit tag would match a word written 16, 32, … all-reduces earlier, for example in a token
    slot left unwritten while drafts were off. So the consumer flips the parity bit of every word it has read. Each
    of the two buffers only ever expects tags of one parity, so a consumed word can never match again; the buffers
    start out that way (`p2p_alloc`, `HostInbox`).
  - **Ordering:** for the host inbox, the flip and the consumer GPU's next producer writes are posted writes on the
    same link, so they land in order. For the peer-to-peer inbox, the flip is local and done before the kernel ends.
  - **Effect:** half the bytes cross PCIe in every all-reduce. Without peer access that halves the consumer's slow
    host reads; with it, it halves the producers' writes.
- **Finer probe stamps** in pre3/post3 (above); `nb.pp_bench()` prints them.

## Tried, not kept

- **Experts as streaming warps** (`moe_gu_s` / `moe_down_s`). Every warp owned its rows for the whole kernel,
  double-buffered batches, all warps in one wave, no barrier after the start. Outputs matched to 4e-7, but it was
  slower:
  - `nb.moe_probe()`, L2-cold: 1 token 133 → 198 µs, 4 tokens 390 → 432 µs.
  - Cycles replayed alone: k = 0 14.08 → 15.82 ms, k = 3 28.76 → 33.08 ms.
  - Why: a warp holds only one batch in flight while it computes, about a third of the bytes in flight of the
    per-block kernels (2 blocks × 256 threads × 9 chunks per SM). DRAM throughput fell with them.
  - Round 14's persistent double-buffered experts lost for the same reason. On Turing, loads go through registers
    (no cp.async), so in-flight bytes are bounded by the register file, and the per-block kernels already sit near
    that bound. Their remaining gap to the load-only rate (~20%) is the compute phase they cannot overlap.
- **fp16 router staging in post** (dynamic shared memory): bit-identical, no faster (cycles 14.08 vs 14.17 ms).
- Removed again: both, and their switches.

## Results (one Kaggle session, the same machine throughout; no GPU peer-to-peer)

Probe, µs after the kernel's first stamp, rank 0, rounds 12–15's 8-byte words → LL4:

| | all-reduce data in | kernel end |
|---|---|---|
| post, 1 token | 10.5 → 7.6 | 14.7 → 12.4 |
| post, 4 tokens | 42.9 → 21.6 | 47.1 → 25.6 |
| pre, 1 token | 7.4 → 5.1 | 12.4 → 7.6 |
| pre, 4 tokens | 32.4 → 28.3 | 33.7 → 31.6 |

Cycles replayed alone, ms for k = 0 / 1 / 2 / 3 drafts:

| build | k = 0 | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| round 15 | 14.08 | 20.94 | 24.69 | 28.76 |
| LL4 (truncating), first run | 13.59 | 19.93 | 23.26 | 26.49 |
| LL4 (rounding), shipped | 13.70 | 19.97 | 23.41 | 27.04 |

Server loop (`Runner.run`), shipped build: drafts off 69.0 tok/s, 3 drafts every cycle 93.4 tok/s (round 15 in the
previous session: 68.7 / 88.1); the adaptive rows vary with the draft lengths the policy picks (88.2 greedy, 76.3 at
T = 0.7 here; 92.5 / 81.8 in the truncating run).

Server (`nb.start(compile_prompt=True)`):

- `nb.bench()`: decode 63.8 tok/s (round 15: 62.8), prefill 1714 tok/s.
- `nb.bench_spec()` with drafts: code 90.3, math 83.2, English 67.0, Chinese essay 64.6 tok/s (round 15: 88.9 / 84.2 /
  66.9 / 63.7).
- `nb.needle(32000)`: answer correct, prefill 1643 tok/s.

## Checks

- `nb.spec_tf(w8, kv8)`: argmax 159/160, max |dlogit| median 0.26, p99 2.8 (round 15: 160/160, median 0.17). The one
  disagreement is a near tie; earlier rounds' runs ranged over medians 0.10–0.27, one of them also 159/160.
- `nb.spec_check()`: greedy tokens identical in every case (A, the rejected-tail case B, nt = 1..3), logits within
  4.9e-4 – 9.1e-4 relative of the prompt path.
- The parity-flip protocol ran through every capture warm-up, graph replay, A/B and server request of the session
  without a stall.

## Where a step goes now

On machines without peer access, the all-reduce's host-memory reads are still the largest latency in pre/post with
several tokens: pre's data arrives ~28 µs into the kernel at 4 tokens, as the expert-down words come in over a link
that serves GPU-initiated reads at a few GB/s.

The experts (~100 µs per layer visit at one token, ~230 at four) stay the largest block of time. The per-block
kernels are within ~20% of the load-only rate, and the in-flight bytes that rate needs are register-bound on this GPU.

# Round 17 (2026-11-25): the decode loop — decisions on the GPU, cycles queued back to back

Goal: decode speed. This session's Kaggle machine had GPU peer-to-peer (rounds 14–16's did not), so the verify
step's all-reduces ran through the P2P inbox; round 16's 4-byte words over P2P gave logits identical to the
host-memory inbox's.

## Where the time was

- **The host between cycles.** Round 16's server loop handed every cycle's decision to the host. Rank 0 read the
  logits (argmax, or for sampling a softmax, a sort and a multinomial over 200k tokens), wrote the outcome into a
  packet and broadcast it with NCCL. Both ranks synchronised, then queued the next cycle. The GPUs idled about 0.8 ms
  per greedy cycle (14.39 ms per token against 13.71 ms per cycle replayed alone), more with sampling and with the
  HTTP thread's streaming work in served requests.
- **The logits gather.** One block moved both ranks' fp32 logits through pinned host memory: 140 µs per cycle at one
  token, 511 µs at four.
- **The draft-length policy.** It averaged a / min(a + 1, k) per cycle into one per-draft acceptance rate. That is
  biased low (0.55 for a true 0.7), and the geometric model built on it misses that on predictable text acceptance is
  all or nothing. Adaptive drafting lost 2–13% to a fixed 3 drafts on code and math.

## What changed

- **The decision on the GPU** (`verify.Decider`, `spec_cuda` `dec0`–`dec5`, six launches at the end of every cycle
  graph). From the gathered logits, both GPUs decide alike, with no exchange:
  - Greedy: argmax per row (ties to the lowest index, as `torch.argmax`); keep the drafts that match.
  - Sampling: `serve.sample`'s temperature, then top-k, then top-p, and speculative sampling with the deterministic
    draft (`specdec.accept`'s rule): keep draft d_i with probability p_i(d_i); at the first rejection sample p_i
    without d_i, else the last row.
  - Masses are fixed point (the row maximum = 2^44), so every sum is exact whatever the order. Random numbers are
    counter-based (splitmix64 of seed, position, row, use).
  - Top-k / top-p cut on a 22-bit key of (max − x) / T, located with two 11-bit histogram levels. Top-k keeps every
    tie at the k-th value, as torch. When the top-p cut falls inside a group of exactly tied tokens (common: the
    logits are fp16 values), the group keeps the share top-p gives it, spread evenly (top-p under a random order of
    ties).
  - The decision writes the next anchor and position where the next cycle reads them, and a record in pinned host
    memory.
  - GPU time per greedy cycle ≈ 30 µs (the unused phases return at once).
- **The pipelined loop** (`serve.Runner.run_spec`, `specdec.LoopChannel`, `specdec.wait`). The host only reads
  outcomes: each cycle is queued while the one before it runs, its draft length chosen from the outcomes before that
  one, so the GPUs run cycles back to back.
  - Rank 0 alone picks draft lengths and when to stop (EOS, max_tokens, context room, cancellation). It publishes
    every queued cycle's draft length, and the end, through a ring in shared host memory; rank 1 queues exactly those
    cycles, with no NCCL per cycle.
  - A generation that ends leaves at most one cycle queued past its end. It writes caches past the last token, which
    are overwritten before anything reads them (the conv rings hold 8 positions, the sliding windows 64 more).
  - Errors: rank 0 publishes an abort; both ranks then drop the cached prefix, so the next request starts from a
    full prompt pass on both.
- **Plain requests** (`"speculative": false`) run the same loop with no drafts: about 71 tok/s, up from 57 on the old
  fused single-token path. Only `logprobs` requests still use that path.
- **The logits exchange** (`spec_cuda` `lgx_kernel`; `v_lgcap` turns the result into fp32 logits for tools). The
  unembedding writes its fp16-rounded outputs before the softcap. That is exact: the decision applies the softcap
  with the same float operations (`dec_cap`). It moves half the bytes, through HostAR's pinned slots, by 32 blocks
  with a flag pair each. 140 → 80 µs at one token, 511 → 280 µs at four. Four PCIe reads in flight per thread were
  no faster than one: the host-memory reads are not issue-bound.
- **Draft-length policy per draft position** (`specdec.KPolicy`). b_j, the rate at which draft j is kept once drafts
  1..j−1 were, is updated by every cycle that tried draft j: unbiased, and it catches all-or-nothing acceptance.
  Expected kept drafts = b_1 + b_1 b_2 + …; prior 0.62, drift 0.003 toward it on plain steps, a 1-draft probe every 8
  plain steps. In an offline simulation with all-or-nothing acceptance: 96.9 tok/s, against 83.1 for the old policy
  and 100.4 for the best fixed length.

## Tried, not kept

- **Sampled drafts** (d ~ q instead of argmax q, standard speculative sampling). First-draft acceptance on the
  model's own sampled text, measured by rebuilding q from the draft head:

  | text | top-token draft | sampled draft |
  |---|---|---|
  | zh essay, T = 1.0 | 0.402 | 0.480 |
  | English, T = 0.6 | 0.627 | 0.651 |
  | code, T = 0.6 | 0.843 | 0.865 |
  | story, T = 0.8, top_p 0.95 | 0.543 | 0.568 |

  Too little gain for an extra all-gather of the draft's logits per draft (≥ 100 µs each).
- **Probe back-off in the policy** (doubling the plain steps between probes): slightly better on the zh essay, much
  worse on code (10.9–12.4 ms per token against 10.0–11.1).
- **The old geometric policy with a lower prior** (0.55, slower drift): within the noise of the old one.
- Removed again: round 16's host loop, the tools that compared against it (`loop_ab`, `draft_accept`), and the
  policy's geometric mode.

## Results (one Kaggle session, the same machine throughout; GPU peer-to-peer)

Server loop from identical states (a full prompt pass before every run; 256 tokens after a 2048-token prompt, median
of 4, loops interleaved), ms per token:

| | round 16 (host loop, old policy) | round 17 |
|---|---|---|
| drafts off, greedy | 14.39 | 13.97 (tokens identical) |
| 3 drafts every cycle, greedy | 10.30 | 10.08 (tokens identical) |
| drafts off, T = 1.0 | 14.56 | 14.04 |
| adaptive drafts, greedy | 10.15 | 9.76 |
| adaptive drafts, T = 0.7, top_p 0.95 | 11.28 | 10.33 |

Removing the host's gaps saved less than their 0.8 ms per cycle. The T4s decode at their 70 W cap, at 1000–1250 MHz
SM clock against 1590 boost, and back-to-back cycles run a little slower; the GPU time per cycle went 14.34 →
13.93 ms at k = 0.

Draft-length policies (`nb.policy_ab()`, 256 tokens, mean of the middle two of four runs; the sampled rows carry
±3% text-to-text noise), ms per token:

| | zh essay T = 1.0 | code T = 0.6 | math greedy | English T = 0.6 | JSON T = 0.7 |
|---|---|---|---|---|---|
| fixed 3 drafts | 16.81 | 10.21 | 9.04 | 14.11 | 12.13 |
| round 16 (pooled rate) | 13.54 | 11.12 | 9.21 | 13.19 | 11.76 |
| per position (round 17) | 13.98 | 10.04 | 9.04 | 13.42 | 11.73 |

Server, final build 953fdc36f2d6 (round 16's figures from a machine without peer-to-peer):

- `nb.bench()`: decode 69.7 tok/s (63.8), prefill 1694 tok/s.
- `nb.bench_spec()`:

  | | plain | speculative |
  |---|---|---|
  | zh essay, T = 1.0 | 72.5 (57.6) | 70.0 (64.6) |
  | code, T = 0.6 | 72.0 (57.0) | 85.3 (90.3) |
  | math, greedy | 71.5 (57.9) | 90.5 (83.2) |
  | English, T = 0.6 | 71.2 (57.1) | 72.4 (67.0) |

  One sampled run per row: code gave 79.1–92.6 tok/s over this session's builds, with its text.
- `nb.needle(32000)`: answer correct; decode 73.8 tok/s (69.6), prefill 1632 tok/s.

## Checks

- `nb.decide_check()` (new; synthetic fp16 logits of the model's vocabulary size, both GPUs):
  - Greedy: 48 of 48 decisions identical to `specdec.accept`, ties at the maximum included.
  - Sampling, 6000 decisions per row: temperature 0.7–1.3, top-p 0.5–0.95, top-k 1–50 and their combinations, with
    0, 1 and 3 drafts. The first emitted token's total variation against p_0 matches as many exact multinomial
    samples; the first draft is kept at p_0(d_0) within 4σ; no token falls outside the support.
  - Both GPUs decided identically.
- `nb.spec_check()`: greedy tokens identical in every case (A, the rejected-tail case B, nt = 1..3), logits within
  4.9e-4 – 9.1e-4 relative of the prompt path.
- `nb.pp_bench()`: the cycles' logits through the P2P inbox and the host-memory inbox are identical.

## Where a step goes now (k = 0 cycle, 13.2 ms of kernels and gaps under the profiler)

Tensor-core GEMVs (q/k/v, logits) 3.08 ms, expert gate/up 3.01, expert down 1.80, message gates 0.99, post 0.88,
out-projection 0.88, attention 0.85 + merge 0.17, pre 0.60, q/k/v post 0.40, logits exchange 0.08, decision 0.03.
Nothing between cycles any more. The next levers are inside the step again (experts, gates), and on peer-to-peer
machines a P2P logits exchange (the host-memory reads take ~280 µs at four tokens).

# Round 18 (2026-11-25): the experts' read rate — three ideas that did not pay, one small one that did

Goal: decode speed. Two Kaggle sessions: the first machine had no GPU peer-to-peer (host-memory
inbox), the second had it. Every comparison below is an interleaved A/B inside one session; outputs were compared
before timing.

## Where the time was

At one token the bandwidth-bound kernels read well below the T4's practical rate (~245–255 GB/s for loads alone,
`nb.moe_probe()`): q/k/v ~228 GB/s, out-projection ~199, expert gate/up ~190, expert down ~155. Between them, the
latency-bound kernels leave DRAM idle for ~4 ms of a ~14 ms k = 0 cycle. Two questions followed: can that idle DRAM time
carry the next kernel's weights, and what keeps the experts from their load rate (gate/up 62 µs per layer visit
against 48 µs for the same loads alone)?

## What changed

- **The experts' down projection on persistent blocks** (`spec_cuda` `moe_down_p_kernel`, `VerifyDecoder.moe_down`:
  72 blocks on a T4's 40 SMs, 2 per SM; `INKLING_MOE_DOWN=0` restores the per-item kernel). The per-item kernel's
  blocks (92 registers, 2 per SM) load all their chunks, wait, compute and exit, in 1.8 waves of 144 blocks at one
  token and 7.2 at four. Here 72 blocks walk the same items, each thread loading the next item's chunks while it
  computes the current one. Same arithmetic in the same order: outputs identical (`nb.moe_probe()`, and
  `nb.spec_check()` gives round 17's logit errors to the last digit). 72 is a multiple of every token count, so a
  block keeps one token's activations. `nb.moe_probe()`, down kernel alone, µs per launch, per item → persistent:

  | machine | 1 token | 2 tokens | 4 tokens |
  |---|---|---|---|
  | first (no P2P) | 38.2 → 34.9 | 68.3 → 61.3 | 130.2 → 112.0 |
  | second (P2P) | 40.1 → 37.2 | 71.5 → 66.1 | 148.3 → 141.8 |

  In the cycles that is ~0.5% (the down projection is ~13% of a cycle): see Results.
- **`nb.cycle_ab()`** (new, `cycle_ab.py`): variants of the verify step's plans side by side — outputs on the same
  states, cycles replayed alone (interleaved), the server loop for the best variant against the first. Every server-
  loop run starts from a full prompt pass with the same prompt for both variants: the replays write cache slots past
  the prompt that alias in-window positions of the sliding-window rings (window + 64 slots), and an earlier version
  that reused the cached prefix measured 3-draft cycles at 49 tok/s instead of ~107 (drafts against corrupted keys).
- **`nb.moe_probe()`**: the persistent down kernel against the per-item one (identity, then interleaved timings of
  both kernels and the down kernel alone), and the kernels' registers and resident blocks per SM.

## Tried, not kept

- **The next weights into L2.** Extra blocks of a latency-bound kernel (or warps that had finished their own loads)
  issued `prefetch.global.L2` for the start of the next GEMV's weights: the q/k/v GEMV's first groups of every tile
  from pre3 and from the q/k/v gates' gate1 blocks, the out-projection's first rows from q/k/v post, the experts' down
  rows from the gate/up blocks as they finish, and part of the next wave of gate/up blocks. Outputs bit-identical.
  Cycles replayed alone (median of 5 and 9; no-P2P machine), ms against no prefetch, k = 0 / 1 / 2 / 3:

  | variant | difference |
  |---|---|
  | q/k/v, 8 KB of every tile, in pre | +0.04 / +0.04 / −0.03 / −0.16 |
  | q/k/v, in pre and in the gates | +0.10 / +0.13 / +0.01 / +0.16 |
  | out-projection, 48 KB of every 64-row block | +0.10 / +0.14 / +0.56 / +0.30 |
  | down, the first 768 rows | +0.23 / +0.49 / +0.57 / +0.72 |
  | all of them | +0.33 / +0.63 / +1.11 / +0.93 |
  | gate/up, 3 of 9 chunks of the next wave | −0.02 / +0.45 / +0.42 / +0.69 |

  With 2 MB of a GEMV's weights already in L2 the GEMV was no faster, and the prefetch requests slowed the kernels
  they overlapped. Removed.
- **Evict-first streams** (`ld.global.cs` on the weights and KV caches, so that prefetched lines would outlive them):
  −0.15 / −0.03 / +0.10 / −0.11 ms. Noise; removed.
- **Persistent gate/up blocks** (the same continuous refill as the down kernel): gate/up alone 62.1 → 62.2 µs at one
  token, slower at four. Waves of blocks loading in step are not what holds the gate/up kernel back.
- **Experts on tensor cores.** NVFP4 nibble pairs decoded straight into `mma.sync m16n8k8` A fragments: v·s·2⁻⁷ is
  exact in fp16 (E2M1 v has 2 significant bits, the e4m3 scale 4; fp16 subnormals included, and the tensor cores keep
  them). fp32 sums, ~3 instead of ~4.4 instructions per weight, and gate/up computed once per expert for all the
  tokens that share it. Gate/up within 2.5e-6 of the CUDA-core kernels, but slower: `nb.moe_probe()` 102 → 111 µs at
  one token, 332 → 384 at four; cycles +0.32 / +0.64 / +0.29 / +1.15 ms. Its multi-token path also gave 8e-2 logit
  errors in `nb.spec_check()` (unexplained, moot). Removed.

What the expert kernels' extra ~15 µs over their load-only time is stays open. It is not the instruction count (the
tensor-core version issues fewer), not the waves (continuous refill), not L2 residency (prefetch).

## Results

Final build e20e255a6a66, second machine (GPU peer-to-peer), `nb.cycle_ab()` (median of 9, interleaved; server loop
128 tokens after a full prompt pass, the same prompt for both variants):

| | per-item down | persistent down |
|---|---|---|
| cycles replayed alone, ms, k = 0 / 1 / 2 / 3 | 14.27 / 21.35 / 25.34 / 29.67 | 14.22 / 21.14 / 25.63 / 29.31 |
| server loop, drafts off, greedy | 14.36 ms per token | 14.37 |
| 3 drafts every cycle, greedy (same text: 90/120 drafts kept in both) | 9.70 (103.0 tok/s) | **9.35 (106.9 tok/s)** |
| adaptive drafts, greedy | 9.76 (102.5 tok/s) | **9.48 (105.5 tok/s)** |
| adaptive drafts, T = 0.7, top_p 0.95 | 10.91 (91.7 tok/s) | **10.34 (96.7 tok/s)** |

Cycles replayed alone move ±0.3 ms between interleaved runs of identical plans (the first session's variants that did
not touch a token count still moved its cycles by up to ±0.8 ms), so the server-loop rows, on identical text, are the
better measure: 3–5% faster with drafts, unchanged without.

Server (`nb.start(compile_prompt=True)`; this machine's GPUs at 76–79 °C ran plain decoding 2–4% below round 17's
machine, a path this round does not change):

- `nb.bench()`: decode 67.7 tok/s, prefill 1573 tok/s.
- `nb.bench_spec()`: zh essay T = 1.0 plain 70.2 / speculative 68.2; code T = 0.6 69.3 / 88.2; math greedy 68.9 /
  83.4; English T = 0.6 69.3 / 68.0 tok/s.
- `nb.needle(32000)`: answer correct; prefill 1559 tok/s, decode 70.9 tok/s.

## Checks

- `nb.moe_probe()`: the persistent down kernel's outputs identical to the per-item kernel's at 1, 2 and 4 tokens.
- `nb.spec_check()` with the persistent down kernel: logit errors against the prompt path 8.70e-4 / 9.09e-4 /
  4.86e-4 / 8.70e-4, round 17's to the last digit; greedy tokens identical in every case.
- `nb.cycle_ab()`: the cycles' logits and decisions identical with either down kernel.

## Where a step goes now

Unchanged in kind from round 17: the experts (~4.7 ms of a ~14 ms k = 0 cycle; ~10 ms of a 3-draft cycle) run at
~190 / ~160 GB/s against ~245 for their loads alone, for a reason this round did not find. Candidates: SM clock and
power inside those kernels (the T4s decode at the 70 W cap), the draft model's full-vocabulary base logits (238 MB per
drafting cycle), a peer-to-peer logits exchange on machines that have it, and attention at short contexts (one block
per SM, limited by shared memory).

# Round 19 (2026-11-25): the draft's attention — dead ring chunks skipped, tensor cores; expert deduplication measured and dropped

Goal: decode speed. Five Kaggle sessions; the first two machines had GPU peer-to-peer, the last three
did not (host-memory inbox). Every comparison below is an interleaved A/B inside one session, with the outputs compared
before the timing.

## Where the time was

`nb.decode_profile()` at 2k depth (P2P machine, under the profiler): the k = 0 cycle 15.5 ms, the 3-draft cycle 26.1 ms.
In the 3-draft cycle the experts took 11.5 ms (gate/up 150 us and down 89 us per layer visit at 4 tokens), the GEMVs
6.4 ms, the latency-bound kernels 5.8 ms, the draft model ~2 ms. The experts at 2-4 tokens came first. (That profile
ran with a 16k cache, where the draft's full layer is position-indexed: it did not show what the server's draft does,
below.)

## Real text repeats expert picks (`nb.moe_overlap()`, new)

Distinct experts among the 8 x nt top-8 picks of nt consecutive tokens (mean over the windows and the 48 layer visits),
on the model's own greedy continuations of the policy_ab chat prompts (256 tokens each) and on 2k tokens of Python
source:

| text | nt = 2 | nt = 3 | nt = 4 |
|---|---|---|---|
| zh essay | 12.5 | 16.2 | 19.3 |
| code | 12.6 | 16.4 | 19.7 |
| math | 12.3 | 15.6 | 18.3 |
| en explain | 12.4 | 15.8 | 18.7 |
| json | 12.6 | 16.2 | 19.3 |
| Python source | 12.8 | 16.6 | 19.9 |
| random picks | 15.5 | 22.3 | 29.1 |

A 4-token verify step repeats ~40% of its (token, expert) pairs (per layer visit 12-25 distinct of 32).

## Tried, not kept: the experts over the distinct experts

`nb.moe_probe()` now times picks of nt tokens among exactly U distinct experts. us per launch at 4 tokens (P2P
machine; ranges over three sessions), against the same loads alone (the DRAM floor of those picks; a repeated pair hits
L2 there):

| U distinct (of 32 pairs) | 8 | 12 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|
| gate/up per pair | 125-130 | 128-134 | 131-141 | 144-151 | 168-170 | 215 |
| gate/up loads alone | 62 | 75 | 98 | 122 | 146 | 195 |
| down (persistent) | 81-86 | 84-89 | 88-96 | 94-100 | 99-107 | 115-134 |

A repeated pair costs about half an expert in gate/up and a whole one in down although its loads hit L2: these kernels
are bound by their per-pair work, not by DRAM. Four ways to do each distinct expert once (outputs bit-identical on CUDA
cores, within 1.5e-6 of them on tensor cores), all slower at the real ~19 distinct experts:

- gate/up per distinct expert, its member tokens one after another, the weights loaded once: 152-238 us against
  126-215 (at first the compiler hoisted the FP4 decode out of the member loop into 255 registers; an empty
  `asm volatile` on the chunk words kept it inside);
- the same with each chunk decoded once for two members: equal at U = 8, 10-19% slower from U = 12;
- the down projection per distinct expert (act rows read through L1, a barrier per row group): 100-161 us against
  81-134;
- gate/up on tensor cores over the distinct experts: E2M1 pairs decoded straight into `mma.sync m16n8k8` A fragments
  and scaled in fp16 (exact), the member tokens as B columns, vectorised x staging and no empty chunk slots (round 18's
  version had both). Faster only with heavy repetition (U = 8: 111-114 us against 125-126; U = 12: 120-122 against
  128-134), slower at U = 20 (156-162 against 147-151) and without repetition (233-235 against 215), equal at one token.
  Three resident blocks per SM instead of two, and 128-bit B loads, changed little: fewer instructions per weight did
  not make these kernels faster.

All removed again; the probe's sweep and `nb.moe_overlap()` stay.

## What changed

- **The draft's attention skips ring chunks without a live position** (`draft_cuda` `ring_chunk_live`). The server
  (262k context) keeps the draft's full-attention layer in a ring of 32,832 slots (contexts over `DRAFT_CTX`), and the
  attention kernel scanned all 513 chunks of it in every drafting cycle whatever the depth (65 MB per GPU, ~1.8 ms),
  masking the dead ones to -inf. A chunk is now skipped when none of its slots holds one of the live positions
  [p - min(p, W), p); the online softmax ignored those chunks anyway, so the outputs are identical (`nb.cycle_ab()`:
  the k = 0 and k = 3 cycles' logits and decisions identical). At depth d < 32k the scan covers d positions.
- **The draft's attention on tensor cores** (`draft_cuda` `dattn_tc_kernel`, replacing the CUDA-core kernel):
  `cuda_ops` `attn_decode_kernel`'s scheme for 32 query rows (8 block rows x 3 heads): per 64-key chunk K and V in
  shared memory, S = Q K^T and O = P V on WMMA 16x16x16 (fp16 inputs, fp32 sums; Q and P in fp16 as in the target's
  attention), softmax in fp32 with 8 threads per row, the next live chunks' loads in flight. 57 KB of dynamic shared
  memory (`d_attn_init` raises the limit once, before any capture). The old kernel spent ~3.5 us per chunk and kv head
  (fp32 dot products, one row per warp at a time). On the states `nb.cycle_ab()` compares, the cycles' logits and
  decisions came out identical at 2k and at 34k tokens of context; `nb.spec_e2e()`: the fused draft equals the
  reference draft at the first anchor for every prompt.
- **Decision phase 1's clamped bin** (`spec_cuda` `dec1_kernel`): tokens 32 or more (in units of the temperature) below
  the row maximum all fall into the last level-1 bin, and their shared-memory atomics on one word serialized. They are
  now counted per thread and added once per warp (the same integer sums). Sampled cycles (`nb.decode_profile()`; greedy
  cycles skip the phase): 87 -> 25-28 us at one token, 173 -> 38-44 us at four. `nb.decide_check()`: PASS.

## Results

No-P2P machine, `nb.cycle_ab()` with a 65,536-position cache so that the draft's full layer is a ring as in the server
(median of 7 or 5, interleaved; server loop 128 tokens after a full prompt pass, the same prompt for both variants).

The ring skip (draft attention still on CUDA cores), 2k depth:

| | scans every ring chunk | skips dead chunks |
|---|---|---|
| cycles replayed alone, ms, k = 0 / 1 / 2 / 3 | 14.42 / 23.32 / 27.23 / 32.64 | 14.34 / 21.53 / 25.76 / 30.74 |
| server loop, drafts off, greedy | 14.40 ms per token | 14.51 |
| 3 drafts every cycle, greedy | 10.74 (93.1 tok/s) | **9.74 (102.7 tok/s)** |
| adaptive drafts, greedy (same text: 80/96 kept) | 10.71 (93.4 tok/s) | **9.72 (102.9 tok/s)** |
| adaptive drafts, T = 0.7, top_p 0.95 | 11.64 (85.9 tok/s) | **10.43 (95.9 tok/s)** |

Tensor cores against CUDA cores (both skipping dead chunks):

| | CUDA cores | tensor cores |
|---|---|---|
| 2k depth, cycles alone, ms, k = 0 / 1 / 2 / 3 | 14.72 / 22.17 / 26.75 / 32.54 | 14.89 / 22.20 / 26.95 / 33.29 |
| 2k depth, server loop, adaptive greedy | 10.05 (99.5 tok/s) | 9.85 (101.6 tok/s) |
| 2k depth, server loop, adaptive T = 0.7 | 10.95 (91.3 tok/s) | 10.69 (93.5 tok/s) |
| 34k depth (the ring all live), cycles alone | 16.19 / 24.25 / 27.73 / 31.54 | **16.07 / 22.57 / 26.10 / 29.76** |

At 2k the two are within the noise (the drafts-off rows moved by 1% too); at 34k the drafting cycles are 1.6-1.8 ms
(6-7%) faster. Together, at short contexts the drafting cycles lose the ~1.8 ms of the full scan, and at contexts over
32k the scan they still need costs ~1.7 ms less.

Server, final build 8f395cf69621 (`nb.start(compile_prompt=True)`, no-P2P machine; the first column the same machine
with the ring skip and the decision fix but the CUDA-core draft attention):

| | ring skip, CUDA-core attention | final |
|---|---|---|
| server start (compile_prompt) | 88 s (cached) | 174 s |
| `nb.bench()` decode / prefill | 68.4 / 1507 tok/s | 67.3 / 1492 tok/s |
| zh essay, T = 1.0, plain / speculative | 69.8 / 68.8 | 69.6 / 68.1 |
| code, T = 0.6 | 68.6 / 87.9 | 68.4 / 86.1 |
| math, greedy | 67.7 / 85.3 | 67.6 / 84.8 |
| English, T = 0.6 | 67.6 / 67.6 | 67.7 / 73.5 |
| `nb.needle(32000)`: decode at 32k (same text) | 70.2 tok/s | **74.0 tok/s** |

(`nb.bench_spec()` rows are single sampled runs with ±10% text-to-text noise; the interleaved A/Bs above are the
measure.) Needle answers correct in both; peak memory 11.43 GiB as before.

## Checks

- `nb.decide_check()`: PASS (sampling distributions within the noise, both GPUs identical).
- `nb.spec_check()`: logit errors 8.70e-4 / 9.09e-4 / 4.86e-4 / 8.70e-4, rounds 17-18's to the last digit; greedy
  tokens identical.
- `nb.cycle_ab()`: logits and decisions identical with and without the ring skip, and with either attention kernel
  (2k and 34k).
- `nb.spec_e2e()`: fused draft == reference draft at the first anchor.

## Tools

- `nb.moe_overlap()` (new): distinct experts among nt consecutive tokens' picks.
- `nb.moe_probe()`: the U sweep (per pair, loads alone, down).
- `nb.cycle_ab(ctx, depth, loop)`: variants may set the draft model's attributes ("dr." names); the KV cache size, the
  prompt depth and the server loop are parameters (over 32,768 positions the draft's full layer is a ring, as in the
  server). `nb.decode_profile(ctx=65536)` the same.

## Where a step goes now

The decode profiles before this round ran with 16k caches, where the draft's full layer is position-indexed, so they
never showed the server's 32k ring scan; `nb.decode_profile()` and `nb.cycle_ab()` now default to a 65,536-position
cache. At 2k depth (no-P2P machine) the k = 0 cycle is ~14.6 ms and the 3-draft cycle ~31 ms: experts 11.5-11.9 ms of
it, GEMVs ~6.3, the latency-bound chain (pre / post / gates / attention, with the host-memory all-reduce waits) ~6.5,
the draft ~1.5 (base logits ~0.9, head 0.36, attention 0.33). The experts' repeated pairs are left as they are (above).
Next candidates: the latency-bound chain, the draft's full-vocabulary base logits (238 MB per drafting cycle), a
peer-to-peer logits exchange, the message gates' fp32 inputs at 4 tokens (stage them as fp16).

# Round 20 (2026-11-26): the power cap decides — the experts on tensor cores from 3 tokens

Goal: more speed. Three Kaggle sessions, all on machines with GPU peer-to-peer.

## The T4s decode at their power cap

`nb.cycle_ab()` now samples both GPUs' board power and SM clock (nvidia-smi every 50 ms, rank 0) while it replays the
cycles. Every cycle type runs at the cap (~66-68 W of 70), and the clock falls with the work per cycle (boost: 1590):

| SM clock, GPU 0 / GPU 1 (MHz) | k = 0 | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| first session | 1289 / 1325 | 1211 / 1256 | 1112 / 1165 | 1054 / 1106 |
| third session (hotter GPUs) | 1204 / 1206 | 1104 / 1115 | 1017 / 1034 | 966 / 981 |

So a kernel that does less work frees power for every other kernel of the cycle. A probe of one kernel alone (round
19's `nb.moe_probe()`) cannot see that; a whole-cycle A/B can, and round 19 had judged the tensor-core experts by the
probe alone.

## What changed

- **Gate/up on tensor cores over the step's distinct experts** (`spec_cuda` `moe_gu_t_kernel`, round 19's third
  version brought back: E2M1 pairs decoded straight into `mma.sync m16n8k8` A fragments and scaled in fp16 (exact), the
  member tokens of a distinct expert as B columns). Alone it was no faster than the CUDA-core kernel at the real
  repetition (~19 distinct experts of 32 at 4 tokens); in the cycles it lowers the power and raises the clock.
- **The down projection on tensor cores over the distinct experts** (`moe_down_t_kernel`, new). Block = 16 output
  rows; warp w takes the distinct experts w, w + 8, ...; per expert one m16 tile x 576 inputs with the gate/up kernel's
  decode. B = the member picks' activations as two fp16 columns each, hi = fp16(a) and lo = fp16(a - hi) (~22 bits:
  the products stay exact, the sums are fp32), which the gate/up kernel's epilogue writes in the B-fragment order
  (`VerifyDecoder.act_hl`). Each pick's 16 partial rows (times its routing weight) go to shared memory, then each
  token's sum over its picks in slot order goes out and into the other GPU's inbox, as before.
- **From 3 tokens on** (`VerifyDecoder.moe_dd` = 24, `moe_dd_nt` = 3; `INKLING_MOE_DD=0` restores the CUDA-core
  kernels everywhere). One and two tokens keep the CUDA-core kernels: at one token the tensor cores gained nothing, at
  two (~22% of the pairs repeated) the 1-draft cycles came out 0.1-0.2 ms slower in four A/Bs. MXFP8 layers (4 of the
  48 visits) keep the CUDA-core kernels too.
- Not bit-identical to the CUDA-core kernels (the tensor cores sum in their own order): `nb.cycle_ab()` saw the 3-draft
  cycles' logits within 0.03 (a few fp16 ulps) and once 0.56-1.06 (a near-tied expert choice flipping in a later token
  of the step), every decision identical. `nb.spec_check()` (tensor cores from 2 tokens): logit errors against the
  prompt path 9.80e-4 / 1.14e-3 / 4.86e-4 / 9.67e-4 / 9.80e-4 (A, B, nt = 1 / 2 / 3; round 19: 8.70e-4 / 9.09e-4 /
  4.86e-4 / 8.70e-4 / 8.70e-4), greedy tokens identical in every case.

## Results

`nb.cycle_ab()`, third session, 2k depth, cycles replayed alone (median of 5, interleaved) and the server loop (128
tokens after a full prompt pass, median of 7, the same prompt for both variants):

| | CUDA-core experts | tensor-core gate/up | + tensor-core down |
|---|---|---|---|
| cycles alone, ms, k = 0 / 1 / 2 / 3 | 14.00 / 21.05 / 25.13 / 28.93 | 14.08 / 21.24 / 25.01 / 28.78 | 14.12 / 21.21 / 24.68 / **27.48** |
| SM clock in 3-draft cycles, GPU 0 | 966 MHz | 1010 | 1033 |
| server loop, drafts off, greedy | 71.4 tok/s | | 71.6 |
| 3 drafts every cycle, greedy (85 / 87 of 129 kept) | 103.7 tok/s | | **110.3** |
| adaptive drafts, greedy | 101.8 tok/s | | **109.5** |
| adaptive drafts, T = 0.7, top_p 0.95 | 100.6 tok/s | | **106.6** |

(These server-loop columns ran the tensor cores from 2 tokens; the shipped default starts at 3, which gives the 1-draft
cycles back their CUDA-core time.) Earlier A/Bs of the same kind in the first two sessions: tensor-core gate/up alone
-0.74 ms on 3-draft cycles (clock 1054 -> 1110 MHz), the down kernel on top of it another -0.76 ms.

Server, final build 91daa58996e8 (`nb.start(compile_prompt=True)`, third session's P2P machine; the first column the
same machine a few minutes earlier with the tensor cores from 2 tokens):

| | tensor cores from 2 tokens | final (from 3 tokens) |
|---|---|---|
| `nb.bench()` decode / prefill | 71.9 / 1634 tok/s | 71.9 / 1646 tok/s |
| zh essay, T = 1.0, plain / speculative | 72.1 / 71.2 | 72.5 / 71.1 |
| code, T = 0.6 | 71.1 / 86.7 | 71.6 / 83.2 |
| math, greedy (the same text: 180 / 297 drafts kept in 119 cycles) | 70.4 / 99.9 | 70.9 / 100.3 |
| English, T = 0.6 | 70.4 / 76.2 | 70.2 / 73.7 |
| `nb.needle(32000)` (same text), decode at 32k | 92.3 tok/s | 90.6 tok/s |

(`nb.bench_spec()`'s sampled rows are single runs with ±10% text-to-text noise; the interleaved A/Bs above are the
measure. Round 19's machine had no peer-to-peer: its math row was 85.3.) Needle answers correct; peak 11.43 GiB as
before.

## Tried, not kept

- **Decode attention with one K/V buffer and 2 blocks per SM** (V written over K once S is computed: ~30 KB of shared
  memory instead of ~47; 118 / 121 registers, 2 blocks per SM confirmed; 20 splits for full caches and 17 for the
  sliding rings so that a ring's chunks get one block each). Under the profiler the kernel went from ~20-23 to ~18-19
  us per launch, but merging the larger number of partials from ~5 to ~6 us, and an interleaved A/B of 10 / 10 against
  20 / 17 splits on the new kernel showed no difference in the cycles. Reverted to round 19's kernel.
- **Tensor-core gate/up at one token**: within 0.1% in the cycles and the server loop.
- (Not tried: exchanging only the local argmax instead of the logits in greedy cycles, 80-285 us per cycle: exact, but
  the tools read the gathered logits.)

## Tools

- `nb.cycle_ab(vset=..., loop_rounds=...)`: variant sets by name (`moe_tc`, `attn_ns`, `ring_skip`), more server-loop
  rounds, board power and SM clock per cycle type; `VerifyDecoder.attn_ns` (attention splits) for A/Bs.

## Where a step goes now

At 2k depth on a P2P machine the k = 0 cycle is ~13.5-14 ms (unchanged) and the 3-draft cycle ~27.5 ms. Since the
cycles run at the power cap, the next levers are the ones that do less work per cycle rather than overlap it: the
CUDA-core experts at one token (~5 ms of the k = 0 cycle; the tensor cores did not lower their power there), the
draft's full-vocabulary base logits (238 MB per drafting cycle), and the latency-bound chain (~5 ms).

# Round 21 (2026-11-26): the draft's vocabulary products from NVFP4 copies, rescored in int8

Kaggle sessions on a machine with GPU peer-to-peer. Every comparison below is an interleaved A/B inside one
session.

## The draft's largest reads

A drafting cycle read the target's int8 unembedding once for the draft rows' base logits (245 MB per GPU with its
scales) and the head's int8 correction M = U @ hidden_out once per draft step (27 MB): ~320 MB of a 3-draft cycle's
~3.5 GB, and only the proposals depend on them (the verify step decides).

## What changed

- **NVFP4 copies of U and M for the draft** (`draft_tp.nvfp4`: E2M1 values, e4m3 scales per 16, fp32 row scales):
  134 MB + 15 MB per GPU instead of 245 + 27, 138 MiB of extra memory per GPU.
  - `draft_cuda` `dbase4_kernel`: the base logits of the draft rows 1..k on tensor cores, U4 chunk-major like the
    experts so that `moe_gu_t_kernel`'s warp tile and exact fp16 decode apply; persistent blocks over 32-row tiles,
    each thread loading the next tile's group while it computes the current one.
  - `dhead_b_kernel<F4>`: the head's logits from the NVFP4 M.
- **The best candidates rescored from the int8 copies.** NVFP4 alone moves the draft's logits by ~8% of their spread:
  4.6% of the first drafts (and 20% of 3-token proposals) then differ from the int8 ones and 1.4% fewer drafts were
  kept. So `dhead_b_kernel<2>` leaves each block's 4 best rows (by base + M . latent + Mb, before the softcap, which
  keeps the order), and `dhead_c_kernel` takes the best 16 of those 3224, recomputes them from the int8 copies of U
  (the row-major quant8 copy that the prompt path keeps) and M, applies the softcap, and exchanges the local first
  maximum with the other rank as before. `DraftTP.f4` = 2 (default; `$INKLING_DRAFT_F4`: 0 the int8 copies, 1 NVFP4
  alone).
- `VerifyDecoder.moe_ddn`: the experts' kernels per token count (`$INKLING_MOE_DDN`, default 0,0,24,24 = round 20's).

## Results

`nb.draft4_check()` (new; greedy 3-draft cycles on four chat prompts, every proposal verified on the same state):

| | int8 (round 20) | NVFP4 | NVFP4 + int8 rescoring |
|---|---|---|---|
| same draft token as int8 at position 1 / 2 / 3 | | 95.4% / 91.8% / 82.6% | 100% / 100% / 100% (281 cycles) |
| greedy drafts kept per 3-draft cycle | 1.288 | 1.270 | 1.288 |
| draft plan, eager, ms | 2.82 | 2.36 | 2.49 |

`dbase4` against PyTorch on the dequantized weights: 6.7e-7 relative; the NVFP4 head steps against PyTorch: 843 / 843
tokens identical.

`nb.cycle_ab(vset="draft_f4")`, 2k depth, cycles replayed alone (median of 7) and the server loop (median of 5):

| | int8 | NVFP4 + int8 rescoring |
|---|---|---|
| cycles alone, ms, k = 0 / 1 / 2 / 3 | 13.89 / 20.79 / 24.05 / 27.07 | 13.82 / 20.31 / 23.56 / 25.87 |
| server loop, drafts off | 71.6 tok/s | 71.8 |
| 3 drafts every cycle, greedy | 110.5 tok/s | **111.1** |
| adaptive drafts, greedy | 109.6 tok/s | **111.1** |
| adaptive drafts, T = 0.7, top_p 0.95 | 109.3 tok/s | **112.5** |

(NVFP4 alone: -0.04 / -0.36 / -0.72 / -0.59 ms on the cycles.) The cycles' logits and decisions on the same states are
identical to the int8 drafts'.

## Tried, not kept

- **The experts on tensor cores at 1-2 tokens**, the down projection alone (fed by the CUDA-core gate/up, which then
  also wrote its B operand) or both kernels: cycles -0.05 / -0.16 ms (k = 0 / 1) and +0.02 / +0.07 ms, server loop
  71.7 vs 72.0 tok/s with drafts off, all within the noise. `spec_cuda` is round 20's again.
- **The logits exchange peer to peer** (each GPU writing its half of the logits straight into the other GPU's staging
  buffer with posted PCIe writes, flags per block, instead of pinned host memory read back over PCIe): written, but
  not measured. The session it ran in had a machine without GPU peer access, so both variants took the host-memory
  path (its A/B showed only noise, as it had to). Removed again; worth ~0.1-0.2 ms per multi-token cycle on P2P
  machines at best.

## Results, server

Final build 0a052046aef2 (`nb.start(compile_prompt=True)`, a machine without GPU peer-to-peer, like round 19's):
`nb.bench()` decode 69.3 tok/s, prefill 1559 tok/s; `nb.bench_spec()` plain / speculative: zh essay T = 1.0 70.0 /
70.2, code T = 0.6 69.5 / 79.9, math greedy 69.4 / **97.8** (171 / 278 drafts kept in 128 steps; round 19's no-P2P
machine: 85.3), English T = 0.6 69.0 / 72.7 tok/s; `nb.needle(32000)` answer correct, prefill 1458 tok/s, decode
85.9 tok/s. Peak 11.64 GiB per GPU (round 20: 11.43).

## Checks

- `nb.spec_check()`: logit errors 9.80e-4 / 1.14e-3 / 4.86e-4 / 8.70e-4 / 9.80e-4 (A, B, nt = 1 / 2 / 3: round 20's
  default, the tensor cores from 3 tokens), greedy tokens identical in every case.
- `nb.draft4_check()` and `nb.cycle_ab(vset="draft_f4")`: above.

## Tools

- `nb.draft4_check()` (new): the draft's NVFP4 kernels against PyTorch, the three draft modes' proposals and greedy
  acceptance on the same states.
- `nb.cycle_ab(vset=...)`: `draft_f4` (the draft modes, "dr.f4"); `moe_tc` now in `moe_ddn` form.

## Where a step goes now

The k = 0 cycle (drafts off, ~13.7-14.3 ms at 2k depth) is unchanged; the drafting cycles lost ~0.5-1 ms of the
draft's ~2.5 ms. What is left there are the draft's own 8-row GEMVs (124 MB int8 per cycle; in NVFP4 they would
change the proposals, which int8 rescoring cannot fix), its attention and the head's sequential steps. In the k = 0
cycle the experts (~4.8 ms, CUDA cores, the tensor cores gain nothing at one or two tokens) and the latency-bound
chain (~4 ms) remain.

# Round 22 (2026-11-26): sampled drafts — speculative sampling with the draft's own distribution

Goal: decode speed. Three Kaggle sessions.

## Where the drafts lose under sampling

Sampled requests (the API's usual case) took the draft model's argmax as the draft, which the decision keeps with
probability p(d). Speculative sampling proper draws d from the draft's distribution q and keeps it with probability
min(1, p(d) / q(d)): on average sum min(p, q). `nb.samp_probe()` (new) measures both expected rates along greedy
3-draft cycles on six chat prompts (essay, explanation, code, physics, story, JSON), per draft position, with p the
target's tempered top-p distribution and q the draft head's softmax at the same temperature over its 32 best tokens:

| expected kept rate, positions 1 / 2 / 3 | argmax drafts (round 21) | sampled drafts |
|---|---|---|
| T = 0.6, top_p 0.95 | 0.542 / 0.417 / 0.390 | 0.561 / 0.435 / 0.403 |
| T = 0.8, top_p 0.95 | 0.530 / 0.404 / 0.380 | 0.562 / 0.437 / 0.400 |
| T = 1.0 | 0.508 / 0.384 / 0.360 | 0.561 / 0.438 / 0.400 |

q over the whole vocabulary gives the same as over 32 candidates. A sharper q (0.7 T, 0.5 T) and hybrids (the argmax
when the draft's top q reaches tau) were no better: averaged over these prompts plain sampling is best at every
temperature, although a draft that is less sure than the target does lose as a sample (p = (0.9, 0.1), q = (0.6, 0.4):
0.9 kept as the argmax, 0.7 as a sample).

## What changed

- **The draft samples in sampling cycles** (`draft_cuda` `dhead_c_kernel`, the default draft head of round 21): both
  ranks exchange their 16 rescored candidates (int8 logits after the softcap), and the token is drawn from
  q = softmax(logit / T) over those 32 (rank 0's first, the same double arithmetic on both ranks) with a counter-based
  uniform of (seed, the token's position); the candidates and q go to the decision (`Decider.cn / ctok / cq`).
  Greedy cycles keep the argmax; `dsel` clears the candidate counts at the start of every draft, so the int8 / NVFP4
  draft heads without candidates (f4 0 / 1) stay argmax drafts. `DraftTP.sample` ($INKLING_DRAFT_SAMPLE=0: argmax
  drafts always).
- **The decision's speculative sampling with a draft distribution** (`spec_cuda` `dec5_kernel`): the candidates' kept
  masses E_c (fixed point, as round 17's) in parallel; draft d is kept when floor(u Z) q(d) < E(d); a rejection removes
  min(E_c, floor(q_c Z)) from every candidate and samples the rest: the other tokens in chunk order (the cycle's chunk
  sums less the candidates' masses), then the candidates' remainders. An argmax draft is the case q = 1 on d and runs
  round 17's integer test and exclusion bit for bit.

## Checks

- `nb.decide_check()` (new part 2b): row 0's draft drawn per decision from a draft distribution q_0 over 32 candidates
  unlike p_0 (its head plus tokens outside p_0's support), 16 settings of temperature / top-p / top-k and 2 or 4
  tokens, 6000 decisions each: the first emitted token follows p_0 (total variation within that of as many exact
  samples), draft 0 is kept at sum min(p_0, q_0) (e.g. 0.767 vs 0.760 +- 0.006, where the argmax draft would have been
  kept at 0.097), no token outside the support; both GPUs decided identically; the greedy and argmax-draft parts PASS
  as before.
- `nb.cycle_ab(vset="draft_sample")`: greedy cycles' logits and decisions identical.

## Results

Server, the same session, speculative decoding on four sampled prompts with three seeds each (`nb.spec_seeds()`, new;
300 tokens per run), argmax drafts before and after the sampled ones (drafts kept):

| | argmax drafts | sampled drafts | argmax drafts |
|---|---|---|---|
| zh essay, T = 1.0 | 75.1 tok/s (131/333) | 71.8 (155/365) | 70.4 (119/295) |
| story, T = 0.8 | 78.0 (201/422) | 72.2 (219/488) | 72.6 (237/504) |
| code, T = 0.6 | 96.3 (443/675) | **102.6** (553/762) | 94.2 (467/686) |
| English explanation, T = 0.6 | 77.5 (270/580) | 76.6 (300/608) | 76.4 (270/568) |

Drafts kept over all runs 52.6% -> **55.2%** (as the probe predicts), speed +0.9% on average: inside the run-to-run
noise (the same argmax configuration moved 7% between its two runs: the adaptive policy's state differs). On a highly
predictable continuation (`nb.cycle_ab()`'s text, ~80% kept either way) the two are the same.

Final build c20933de40a9 (`nb.start(compile_prompt=True)`): `nb.bench()` decode 71.5 tok/s, prefill 1631 tok/s;
`nb.bench_spec()` plain / speculative: zh essay T = 1.0 72.1 / 74.7, code T = 0.6 72.2 / **112.6**, math greedy
72.3 / 104.7, English T = 0.6 72.1 / 78.4 tok/s; `nb.needle(32000)` answer correct, prefill 1571 tok/s, decode 90.0 tok/s.

## Where a step goes now

Unchanged from round 21 in the cycles. The drafts now keep what the draft model's distribution allows under
sampling; better drafts would need a better draft model (its acceptance at the first position is ~0.56 on chat prose).

# Round 23 (2026-11-27): how many drafts to verify, from the draft's own confidence

Goal: decode speed. One Kaggle session (a machine with GPU peer-to-peer).

## Where a step goes (`nb.decode_profile()`, 2k depth, under the profiler)

The k = 0 cycle (15.6 ms under the profiler):

| kernel group | ms |
|---|---|
| expert gate/up | 3.34 |
| q/k/v + logits GEMVs | 3.25 |
| expert down | 1.95 |
| post | 1.29 |
| message gates | 1.26 |
| attention + merge | 1.08 + 0.25 |
| out-projection | 1.01 |
| pre | 0.83 |
| q/k/v post | 0.57 |
| gaps | 0.56 |

The 3-draft cycle (25.5 ms):

- experts 10.1 ms (tensor cores);
- GEMVs 4.3 + 1.2 ms;
- message gates 1.9 ms;
- the draft ~2.4 ms: `dbase4` 0.61, its six posts 0.28, head steps 3 x (82 + 71) us, attention 0.18.

Nothing new in the kernels. The lever was the cycle mix: drafting pays only where the drafts are kept, and the policy
(round 17's `KPolicy`) chose each cycle's draft length before the draft ran, from running acceptance rates.

## The draft knows when it is right (`nb.conf_probe()`, new)

1086 recorded 3-draft cycles on eight chat prompts (essay, explanation, code, physics, story, JSON, math, hash map;
greedy continuations, the probe's draft logits reconstructed from the int8 copies). The draft's confidence is the top
candidate's probability in its softmax over the 32 candidates the draft head keeps (16 per GPU). It separates kept
drafts from rejected ones (greedy, the drafts before it kept):

| feature | AUC, positions 1 / 2 / 3 |
|---|---|
| top q, 32 candidates, T = 1 (shipped) | 0.864 / 0.876 / 0.896 |
| top p, full vocabulary | 0.868 / 0.876 / 0.899 |
| top-2 logit margin | 0.838 / 0.866 / 0.889 |

Acceptance by confidence bin, greedy, position 1:

| confidence | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-0.95 | 0.95-0.98 | >= 0.98 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acceptance | 0.00 | 0.15 | 0.19 | 0.20 | 0.33 | 0.39 | 0.51 | 0.65 | 0.58 | 0.80 | 0.95 |

A third of the first drafts sit at >= 0.98 and are kept 95% of the time.

Splitting the draft from the verify step costs nothing measurable. CUDA graphs at 2k depth, ms:

| | draft alone | verify 1 | verify 2 | verify 3 | verify 4 |
|---|---|---|---|---|---|
| alone | 2.51 | 13.95 | 18.63 | 21.64 | 24.61 |
| draft + verify, back to back | | 16.44 | 20.59 | 23.62 | 26.65 |
| draft, host reads it, rank 0 tells rank 1, verify | | 16.45 | 20.57 | 23.50 | 26.71 |

## What changed

- **`specdec.ConfPolicy` replaces `KPolicy`.**
  - A drafting cycle runs the draft (3 tokens, its own graph). The host reads the three confidences and verifies the
    nt in 1..4 that maximises E[tokens] - r cost(nt). Here E = 1 + a_1 + a_1 a_2 + ..., with a_j the acceptance of
    c_j's bin at position j: tables per kind of cycle (greedy, sampled), started from the probe's numbers and updated
    from every outcome. cost(nt) is the verify graph's time and r the recent tokens per ms (the draft is spent either
    way).
  - Plain cycles (no draft) run while the drafting cycles' recent net value (tokens - r ms, a running average at rate
    0.05) is below a plain cycle's, with a drafting cycle every 6 plain ones.
- **The draft head reports its confidence** (`draft_cuda` `dhead_c_kernel`, written straight into host-mapped
  memory). Greedy cycles exchange each rank's candidate mass with the maximum (3 floats instead of 2; the same
  argmax). Sampling cycles report the top candidate's q.
- **The cycle's graphs are split**: one draft graph (3 tokens) and one verify graph per nt (the verify step, the
  draft context's injection, the decision), replacing the four combined graphs.
  - `serve.Runner.run_spec`: rank 0 queues the draft, spins on its event (the GPUs wait a few tens of microseconds),
    chooses nt and queues the verify step and the next cycle's draft. Plain cycles and fixed draft lengths are still
    queued back to back.
  - Rank 1 replays what rank 0 records (draft, verify nt, end).
  - `SpecDecoder.graphs[k]` / `outs[k]` stay for the tools: the draft then the verify of k + 1 tokens.
- `SpecDecoder.state()` / `use()` (tools swapping captured variants) and `cycle_auto()` (one policy cycle,
  synchronously).

## Results

`nb.policy_ab()` (new): one process, the policies swapped per request, interleaved. Six chat prompts, six seeds of 300
tokens each per prompt and variant, tok/s against `KPolicy`, two runs:

| | KPolicy | ConfPolicy, run 1 | ConfPolicy, run 2 |
|---|---|---|---|
| zh essay T = 1.0 | 74.0 / 73.7 | 75.3 (+1.7%) | 75.4 (+2.4%) |
| story T = 0.8 | 75.6 / 74.8 | 77.8 (+2.8%) | 77.1 (+3.1%) |
| code T = 0.6 | 107.3 / 104.9 | 109.2 (+1.7%) | 107.9 (+2.9%) |
| en explain T = 0.6 | 79.7 / 76.8 | 79.8 (+0.1%) | 81.0 (+5.4%) |
| math greedy | 105.2 / 106.8 | 112.7 (+7.2%) | 111.4 (+4.4%) |
| json T = 0.7 | 104.0 / 103.8 | 102.1 (-1.8%) | 106.0 (+2.1%) |
| geometric mean | | **+1.9%** | **+3.4%** |

ConfPolicy verifies fewer drafts and keeps more of them: run 2, en explain 612 of 1109 drafts kept against 542 of
1109; math 1110 of 1481 against 1138 of 1875.

A/Bs across server restarts (`nb.spec_seeds()`, `nb.bench_spec()`) were not usable at this size. The same `KPolicy`
build moved 3-6% between its own two runs (zh essay 76.4 / 73.9, story 78.3 / 73.9, code 105.9 / 100.8 tok/s), more
than the policies differ, hence `policy_ab`. Averaged over the four restart rounds, the first ConfPolicy version was
+1.8% to +3.5% and the tuned one +1.2% (multi-seed) and +5.0% (`bench_spec`).

Final build acd4db8b3bee (`nb.start(compile_prompt=True)`, this session's machine):

- `nb.bench()`: decode 74.0 tok/s, prefill 1664 tok/s.
- `nb.bench_spec()`, plain / speculative, tok/s:

  | prompt | plain | speculative | drafts kept |
  |---|---|---|---|
  | zh essay, T = 1.0 | 72.5 | 74.7 | 60 / 109 |
  | code, T = 0.6 | 71.9 | 107.0 | 186 / 245 |
  | math, greedy | 71.4 | **110.8** | 185 / 238 |
  | English, T = 0.6 | 71.4 | 77.4 | |

- `nb.spec_seeds()`: zh essay 74.0, story 78.6, code 111.8, English explanation **84.0** tok/s. Drafts kept 154 / 251,
  262 / 448, 537 / 651, 360 / 652; round 22's machine: 71.8 / 72.2 / 102.6 / 76.6 tok/s with about half its drafts
  kept.
- `nb.needle(32000)`: answer correct, prefill 1619 tok/s, decode 88.2 tok/s.

## Tried, not kept

- **ConfPolicy's first settings** (running average at rate 0.15, a drafting cycle every 8 plain ones):
  - +0.4% in `policy_ab`;
  - simulated on the probe's cycles at 87.7 tok/s, against 90.0 for the shipped settings;
  - its plain-cycle switch reacted to short runs of rejections.
- **Drafting in every cycle** (the confidences alone choosing nt): +2.2% / +3.5% in `policy_ab`, but zh essay -3.0% in
  run 1. There few drafts pay and the draft's 2.5 ms is spent anyway.
- **A switch on the estimated gain** (the confidences' expected value of having drafted, instead of the realized
  outcomes): +4.1% in `policy_ab`, but json -4.5%: the tables misjudge that text, and the realized outcomes see it.
- **Per-position and per-temperature prior tables, and a per-request calibration shift**: within 0.5% in the probe's
  simulation; one table per kind stays.
- **The draft's post kernel on one block per draft row** (its two all-reduces per layer through host memory, eight
  rows on eight SMs instead of one block). Outputs identical; cycles -0.07 / -0.45 / -0.01 ms (k = 1 / 2 / 3, the same
  draft in all three: noise). Removed.

## Checks

- The draft head's greedy exchange carries the candidate mass beside the maximum and its id; the argmax rule is
  unchanged. `nb.cycle_ab(vset="draft_post")`: logits and decisions of the cycles identical between its variants.
- `nb.spec_e2e()`. It now runs in the server's weight configuration; it had run without the int8 copies, which the
  default draft head needs since round 21.
  - The fused draft equals the reference draft at the first anchor of all three prompts.
  - Greedy speculative output equals the plain single-token path for 40 / 109 / 200 tokens, parting at near-tied
    logits (margins 0.19, 0.033).
  - The policy's own cycles (`cycle_auto`, synchronous) 94.8 tok/s against 87.9 for 3 drafts every cycle.

## Tools

- `nb.conf_probe()` (new): the draft's confidences against the target's verdicts, the costs of the split graphs, and
  draft-length policies simulated on the recorded cycles (fixed k, the server's policy, calibrated and oracle
  variants).
- `nb.policy_ab()` (back, rewritten): policies in the server loop in one process. Variants: the server's, drafting in
  every cycle, fixed 3 drafts, drafts off.

## Where a step goes now

The cycles are unchanged. Drafting cycles now verify what their confidences pay for, and 2.5 ms of draft is spent in
every one of them. The next levers are a cheaper draft (its host-memory exchanges, `dhead_c`'s 71 us per step) and,
as before, the experts and the latency-bound chain of the k = 0 cycle.

# Round 24 (2026-11-27): longer drafts — measured and dropped

Goal: decode speed. Three Kaggle sessions on machines without GPU peer-to-peer (host-memory inbox).

## How far the drafts reach (`nb.long_probe()`, new)

The draft model drafts a block of 8 rows (the anchor and 7 masks); the server verifies at most 3 drafts (4 tokens per
step). `long_probe` drafts 7 in every greedy cycle (992 cycles on eight chat prompts) and runs the verify step twice
(anchor + drafts 1-3, then drafts 4-7), so the target judges all seven. Drafting 7 instead of 3 costs +0.74 ms
(3.32 / 2.58 ms):

| | position 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| kept, given the drafts before kept | 0.565 | 0.596 | 0.548 | 0.694 | 0.717 | 0.747 | 0.691 |

At confidence >= 0.98 drafts 4-7 were kept 97.5% of the time (239 cases). Simulated on these cycles with ConfPolicy
(the verify step of 5-8 tokens costed by extrapolation, ~3 ms per token beyond 4), "draft 3, and 4 more when the
policy would verify all 3" gained +4.7% to +5.4% (code +9%, JSON +16%, hash map +12%).

## What was built (and removed again)

- **The verify step for up to 8 tokens** (`spec_cuda` NTM 8, short-conv rings of 16, larger inboxes):
  - the CUDA-core GEMVs, the message gates, the experts and attention ran in two launches past 4 tokens (their
    staging, registers and the experts' 32-pair warp deduplication are sized for 4);
  - the router grouped its tokens by 4;
  - `qkv_post` was templated on the token count;
  - the tensor-core GEMVs take 8 tokens as they are.
- **A two-stage draft** (`DraftTP.draft_plans`): stage 1 the layers, the base logits of 7 rows and head steps 1-3;
  stage 2 head steps 4-7, run when the first stage's confidences would verify all three (`ConfPolicy.extend`).
- **Checks, all passing**:
  - `nb.spec_check()` with 8 tokens: logits within 1.2e-3 of the prompt path, every prefix, greedy tokens identical;
  - `nb.decide_check()` with 8 rows: greedy 48/48, every sampling setting within the noise, both GPUs identical;
  - `nb.spec_e2e(k=7)`: the 7-token draft equals the reference draft, and greedy output equals plain decoding up to
    the known near ties.

## Why it did not pay

The 5-8-token steps cost far more than the extrapolation (`nb.policy_ab()`'s capture, ms):

| tokens | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| verify step | 14.27 | 18.87 | 21.73 | 24.12 | 31.33 | 36.27 | 37.66 | 42.52 |

Token 5 alone added 7.2 ms:

- the experts' second launch reads again every expert both halves picked (the kernels deduplicate up to 32 pairs);
- the message gates, attention and the CUDA-core experts start a second set of launches.

`nb.policy_ab()` (6 chat prompts x 6 seeds, the server loop in one process), against the up-to-7 policy:

| variant | geometric mean |
|---|---|
| ConfPolicy limited to 3 drafts (round 23's) | **+0.5%** |
| 3 drafts every cycle | -5.0% |
| drafts off | -19.1% |
| 7 drafts every cycle | -36.1% |

The up-to-7 policy won only code (+1.1%) and lost math and the English explanation by ~2%.

Re-simulated at the measured costs, the probe's cycles still promised +3.7%: the simulations of this and the last
round have run 2-4 points above the server loop.

Everything above was removed; `spec_cuda`, `specdec`, `serve` and the draft are round 23's again. A verify step of 8
tokens would need the experts deduplicated across all of them (64 pairs, a rework of the tensor-core expert kernels)
and the gates and attention in one launch each. At the probe's +2.5-3 ms per extra token the simulation gives
+6.5-8%, which, by the gap above, might be +3-4% in the server.

## Kept

- `verify.Decider.cn`: one count per draft row the draft model has (8). `draft_cuda` `dsel` clears 8 counts; with 4
  allocated, it wrote 16 bytes past the tensor, harmless only because the allocator rounds blocks up to 512 bytes.
- `nb.spec_check(w8=True)`: the check in the server's weight configuration (int8 weights on tensor cores, int8 KV
  caches). In both configurations the check now also reports:
  - KL(prompt path || step) and the largest error over the prompt path's top 20 tokens, next to the largest logit
    error (A, B, C);
  - D: the experts' tensor-core kernels against the CUDA-core kernels on every layer's own inputs;
  - F: the step's routing against the same step with CUDA-core experts.
- The tools size their host-memory exchanges by `verify.NTM` instead of a literal 4.
- `nb.long_probe()` (new): the drafts' reach beyond 3, for future draft work.

## The 0.229 in the server configuration: a router near-tie, not a kernel

In the server configuration the 3- and 4-token steps (tensor-core experts) were 0.229 from the prompt path. The
1- and 2-token steps (CUDA-core experts) were within 8.6e-4. Greedy tokens were identical. Traced on Kaggle:

- With CUDA-core experts at every token count (`$INKLING_MOE_DDN=0,0,0,0`), the 3- and 4-token steps are within
  8.8e-4. With the gate/up on tensor cores and the down projection on CUDA cores (8): 1.2e-3. The difference comes
  with the tensor-core down projection.
- The kernels are right:
  - on every NVFP4 layer's own inputs they agree with the CUDA-core kernels within 1.5e-6 per token (D);
  - the plan's op is bit-identical to the same op run into scratch buffers;
  - its inbox words decode exactly to the rounded sums, with the right tags;
  - with a sync after every op the error is the same 0.229, so it is not a race;
  - both GPUs see identical x16 and expert ids at every MoE op.
- The step is sensitive to any change of summation order. Scaling the CUDA-core plan's MoE input by 1 + 2^-20 at
  every MoE op moves it to 1.47e-2; by 1 + 2^-23, to the same 1.47e-2. That is a discrete flip, not growth with the
  size of the change.
- The flip (F): until MoE op 21 the two plans' MoE inputs stay within ~9e-4 (fp16 roundings flipping). At op 21
  (layer 9, the loop's second pass) token 0 takes expert 74 instead of 66: its 8th and 9th selection keys were
  2.2e-4 apart. From there token 0 runs through other experts (30 choices differ by the end) and its MoE input ends
  0.5 away. Tokens 1 and 2 follow at 0.07.
- In distribution terms:
  - KL(prompt path || step) is at most 3.4e-6 over the 3-token step and 1.5e-4 for A's fourth token;
  - one token of B reaches 1.3e-3 (B is the next step, and its tokens attend to the diverged token 0);
  - greedy tokens are identical everywhere;
  - the largest error over the top 20 tokens (5.9 logits) is in token 0, whose first token has probability ~1
    (its KL is 8e-11).

Both plans are the model up to rounding: at a near-tie the routing goes to whichever side the rounding lands on.
The CUDA-core plan matches the prompt path this closely because both use the same expert arithmetic, not because it
is closer to the model. The tensor-core experts stay. A large logit error in `spec_check` now comes with F's routing
line, which tells a near-tie flip from a wrong kernel.

## Final build

Build 82f084479b44. Its server code is identical to build dce6ef98d56b, where the numbers below were measured;
the later builds changed only `spec_check`. The machine had no GPU peer-to-peer (round 23's numbers were on a
peer-to-peer machine: decode 74.0).

- `nb.bench()`: decode 69.7 / 69.9 tok/s, prefill 1450 / 1355 tok/s (2184 tokens). A first bench in that session had
  read 46.0; the re-run in the same session gave 69.7 / 69.9.
- `nb.bench_spec()` (plain / with drafts, tok/s): zh 66.7 / 66.4, code 68.2 / 111.9, math 69.6 / 104.2, en 70.3 / 73.6.
- `nb.spec_seeds()`: zh 71.8, story 73.5, code 98.2, en 74.5 tok/s.
- `nb.needle(32000)`: answer correct, prefill 1422 tok/s, decode 83.6 tok/s.

Checks on the final build:

- `nb.spec_check(w8=True)`:
  - A 0.229 (KL 1.5e-4), B 0.116 (KL 1.3e-3), C 8.3e-4 / 8.6e-4 / 0.229 (KL 3.4e-6); greedy tokens identical;
  - D within 1.5e-6;
  - F: 30 choices differ, from op 21 (layer 9, token 0, margin 2.2e-4);
  - verify step 13.19 / 17.21 / 20.59 / 23.35 ms (1-4 tokens), single-token step 15.92 ms.
- `nb.spec_check()` (fp16): A 9.8e-4 (KL 1.1e-7), B 1.1e-3 (KL 2.4e-6), C 4.9e-4 / 8.7e-4 / 9.8e-4; greedy tokens
  identical; D within 2.0e-6; F: routing identical.
