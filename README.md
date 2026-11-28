# inkling-tp

A tensor-parallel inference engine for **Inkling-2-Mini** on two NVIDIA T4s: the free "GPU T4 x2" machine on Kaggle.
It is written from scratch in PyTorch with hand-written CUDA kernels, and it serves an OpenAI-compatible API.

On the same machine llama.cpp decodes 19.8 tok/s (Q8_K_XL). This engine decodes about 70–74 tok/s without drafts
and 100–112 tok/s on code and math with speculative decoding, at the full 262,144-token context.

> Unofficial; not affiliated with the model's authors. The weights are not part of this repository: `nb.download()`
> fetches the official checkpoint (`thinkingmachines/Inkling-2-Mini`, Apache-2.0) from Hugging Face.

## Performance (Kaggle, 2× T4)

| | llama.cpp (Q8_K_XL) | inkling-tp |
|---|---|---|
| decode, 400 tokens, no drafts | 19.8 tok/s | 70–74 tok/s |
| decode with drafts, math (greedy) | – | 104–111 tok/s |
| decode with drafts, sampled over 3 seeds: Chinese essay (T 1.0) / story (T 0.8) / code (T 0.6) / English (T 0.6) | – | 72–74 / 74–79 / 98–112 / 75–84 tok/s |
| prefill, 2,184-token prompt | 232 tok/s | 1,350–1,660 tok/s |
| 32k-token needle in a haystack | – | found; decode 84–88 tok/s |

Ranges span different Kaggle machines: machines with GPU peer-to-peer are about 5% faster than those without. The
T4s decode at their 70 W power cap, so less work per step also means higher clocks.

## What is inside

- **Tensor parallelism over both GPUs.** The MoE experts stay in the checkpoint's own NVFP4 / MXFP8 formats and are
  read directly by the kernels. The attention projections and the unembedding run as int8 copies on tensor cores.
- **Long context.** int8 KV caches for the full-attention layers give the full 262,144-token context on 2 × 15 GB.
- **A fused decode step.** About 12 hand-written kernels per layer, captured in one CUDA graph. The all-reduces go
  through a low-latency inbox, in the other GPU's memory or in pinned host memory when the GPUs cannot reach each
  other, as tagged 4-byte words with no flags or fences.
- **Speculative decoding** with the checkpoint's own draft model (`mtp.safetensors`):
  - up to 3 drafts verified per step, with the count chosen each step from the draft's own confidence;
  - exact speculative sampling for sampled requests (temperature, top-k, top-p);
  - the decision runs on the GPUs.
- **OpenAI-compatible server** (`serve.py`):
  - `POST /v1/chat/completions`, streaming or not;
  - tools and `tool_calls`, `reasoning_effort` (thinking comes back as `reasoning_content`), stop strings, usage;
  - image inputs (the model's vision encoder);
  - `GET /v1/models`, API-key authentication, and keep-alive bytes so tunnels do not drop long requests.
- **Notebook helpers** (`nb.py`): download the checkpoint, start or stop the server, open a public HTTPS endpoint
  (Cloudflare quick tunnel, no account), chat, benchmarks and correctness checks.

## Quick start on Kaggle

1. Create a notebook with **Accelerator: GPU T4 x2** and **Internet on**.
2. In a code cell:

   ```python
   !git clone https://github.com/Wshhgugugu/inkling-tp.git /kaggle/working/inkling-tp
   import os, sys
   sys.path.insert(0, "/kaggle/working/inkling-tp")
   os.environ["INKLING_API_KEY"] = "choose-a-long-random-key"  # optional: else a random key is made and printed
   import inkling_tp.nb as nb
   nb.download()                  # the official checkpoint and its draft model
   nb.start(compile_prompt=True)  # TP server on port 8002, ~1 minute (a few more the first time: kernel builds)
   nb.public()                    # prints https://<random>.trycloudflare.com/v1 and the API key
   nb.watch()                     # optional, blocking: keeps the session busy and restarts what stops
   ```

3. Use it from any OpenAI client:

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="https://<random>.trycloudflare.com/v1", api_key="<the key>")
   r = client.chat.completions.create(model="inkling-2-mini",
                                      messages=[{"role": "user", "content": "Hello!"}])
   print(r.choices[0].message.content)
   ```

Without `git clone`, `python tools/build_cell.py 'nb.download();nb.start()' > cell.txt` packs the whole package and
those commands into one line to paste into a notebook cell.

In the notebook, `nb.chat("question")`, `nb.bench()`, `nb.bench_spec()` and `nb.needle(32000)` talk to the running
server. `nb.start()` takes `ctx`, `spec` (drafts per step, 0 = none), `w8`, `kv8` and `api_key`; its docstring has
the details.

## Layout

| path | what |
|---|---|
| `inkling_tp/engine.py` | model loading, weight layouts, the prompt (prefill) path, tensor-parallel helpers |
| `inkling_tp/fused.py`, `fused_cuda.py` | the fused single-token decode step |
| `inkling_tp/verify.py`, `spec_cuda.py` | the multi-token verify step (1–4 tokens) |
| `inkling_tp/draft_tp.py`, `draft_cuda.py`, `draft.py` | the draft model on both GPUs |
| `inkling_tp/specdec.py` | the speculative decoding loop and the draft-length policy |
| `inkling_tp/serve.py`, `textio.py` | the HTTP server, the chat template and tool calls |
| `inkling_tp/vision.py` | the vision encoder |
| `inkling_tp/cuda_ops.py`, `i8gemm_cuda.py`, `pmoe_cuda.py`, `pattn_cuda.py` | more kernels: experts, int8 GEMM, prompt-path MoE and attention, inboxes |
| `inkling_tp/nb.py` | the notebook helpers |
| `inkling_tp/*_check.py`, `*_bench.py`, `*_probe.py` | correctness checks, benchmarks and probes (run through `nb.*`) |
| `tests/` | CPU tests with tiny random checkpoints at TP 1 and 2, and HTTP API tests |
| `tools/build_cell.py` | packs the package into one notebook cell |
| `tools/cudachk/` | a clang syntax check of the CUDA extension, no CUDA toolkit needed |
| `tools/experiments/` | experiments that worked but did not pay |
| `CHANGES.md` | the development log, round by round: what changed, what was measured, what did not work |

## Correctness checks

On the GPUs, through the notebook helpers:

- `nb.selftest()`: the kernels against PyTorch references.
- `nb.fused_check()`: the fused decode step against the reference decode.
- `nb.spec_check(w8=True)`: the verify step against the prompt path, in the server's weight configuration.
- `nb.decide_check()`: the on-GPU accept/sample decision against a reference.
- `nb.spec_e2e()`: the draft model against its reference.

On a CPU:

- `python tests/test_api.py`: the HTTP layer with a scripted model.
- `tests/make_tiny.py`, then `tests/test_tiny.py` and `tests/test_server.py`: tiny random checkpoints against
  transformers. These need `transformers` with Inkling support; `tests/test_template.py` needs `jinja2`.

## Requirements

Kaggle's GPU image has everything (`requirements.txt`): PyTorch with CUDA, `safetensors`, `tokenizers`,
`huggingface_hub`, `numpy` and `Pillow`. The CUDA kernels are compiled at first use for sm_75 (T4).

## License

MIT for the code in this repository (`LICENSE`). The model weights are downloaded separately and are under the
Apache License 2.0, according to their Hugging Face model card.
