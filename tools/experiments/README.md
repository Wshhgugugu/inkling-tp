# Experiments that worked but did not pay on Kaggle's 2×T4 (not in the package)

`cear_cuda.py`: all-reduce of prompt-sized fp16 partial sums through the copy engines (peer to peer, or through
shared pinned host memory), bit-identical to NCCL's fp16 sum, 14% faster than NCCL alone (2.04 vs 2.37 ms for 9.4 MB),
but prompt throughput is unchanged with or without overlapping it, because the GPUs are power-capped (CHANGES.md,
round 10). `cear_bench.py`: its checks and benchmarks
(`torchrun --nproc_per_node 2 cear_bench.py MODEL_DIR [MODE]` with the package and this folder on `PYTHONPATH`).

To wire it into the engine again: create `CopyEngineAR(rank, 2, "/dev/shm/inkling_cear", 4096 * H * 2, build_root)`
after `torch.distributed` is up, keep it as `tp.ce`, and in `TP.all_reduce` / `TP.all_reduce_async` route fp16
tensors that `ce.fits()` (and not during CUDA-graph capture) through `ce.all_reduce(h)`, or `seq = ce.send(h)` now and
`ce.finish(h, seq)` in the returned function.
