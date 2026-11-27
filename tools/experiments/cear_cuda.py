"""All-reduce of prompt-sized fp16 partial sums for two ranks through the GPUs' copy engines (an extension of its own).

NCCL moves the data with kernels that occupy SMs, so an all-reduce in flight slows the matmuls it should hide behind
(round 8: overlapping them gained nothing). Here each rank DMA-copies its partial straight into the peer's receive
slot (peer-to-peer cudaMemcpyAsync on a copy stream: no SM touches the data in flight), and when the result is needed
a small kernel adds the received slot in place: x = fp16(x + peer's x), the value NCCL's fp16 sum gives, identical
on both ranks (fp16 addition is commutative).

Rounds seq = 1, 2, ... use slot k = seq % NSLOT. Ordering between the two processes uses CUDA IPC events (each rank's
"sent" and "consumed" events of every slot, opened by the peer) and, so that a stream never waits on an event record
the peer has not issued yet, a counter per (rank, kind, slot) in shared host memory that a rank sets right after
issuing that record:
  send(x, seq):   copy stream waits for x (an event on the compute stream); for seq > NSLOT the copy stream waits for
                  the peer's "consumed" record of round seq - NSLOT (after its counter says it was issued), so the
                  peer's slot k is free; DMA x -> peer slot k; record "sent"; publish the counter.
  finish(x, seq): the compute stream waits for the peer's "sent" record of round seq (after its counter) and for this
                  rank's own (x is overwritten); x += slot k; record "consumed"; publish the counter.
A rank re-records an event of slot k only after the peer has issued its wait on the earlier record (each counter a
rank waits for is set after that rank's wait was issued), so no wait ever binds to a later record, and no stream
waits on a record that was not issued: the host side waits only for the peer's host to reach an earlier point of
the same sequence of all-reduces, which both ranks run in the same order (as NCCL requires anyway).

Mode 1 (staged) goes through shared pinned host memory instead, two DMA hops on the two GPUs' own links: send copies
x to this rank's host slot k (copy stream, "staged" event); finish copies the peer's host slot k to the local receive
slot (a second stream, after the peer's "staged" record and this rank's previous add of that slot; "pulled" event,
which also frees the peer's host slot), then adds. The same ordering rules hold with staged / pulled in place of
sent / used.
"""
from __future__ import annotations

import os

CEAR_CPP = r"""
#include <torch/extension.h>
torch::Tensor ce_init(int64_t rank, int64_t cap, int64_t cnt_ptr, double timeout, int64_t mode, int64_t host_ptr);
void ce_connect(torch::Tensor peer);
void ce_send(torch::Tensor x, int64_t seq);
void ce_finish(torch::Tensor x, int64_t seq);
"""

CEAR_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <stdint.h>
#include <thread>

#define CE_NSLOT 4

namespace {
struct CEState {
    int rank = -1;
    long long cap = 0;                                  // bytes per receive slot
    char* local = nullptr;                              // this rank's receive slots
    char* peer = nullptr;                               // the peer's receive slots (IPC)
    cudaEvent_t ready[CE_NSLOT];                        // x complete on the compute stream
    cudaEvent_t sent[CE_NSLOT], used[CE_NSLOT];         // recorded here, opened by the peer (staged: staged, pulled)
    cudaEvent_t psent[CE_NSLOT], pused[CE_NSLOT];       // the peer's
    cudaEvent_t added[CE_NSLOT];                        // staged: this rank's add of slot k is done (local)
    long long* cnt = nullptr;                           // shared host memory: [rank][kind][slot], 64 bytes apart
    char* host = nullptr;                               // staged: shared pinned host slots [rank][slot]
    int mode = 0;                                       // 0 peer to peer, 1 through host memory
    cudaStream_t copy = nullptr, pull = nullptr;
    double timeout = 1800.0;
};
CEState S;

void ok(cudaError_t e, const char* what) { TORCH_CHECK(e == cudaSuccess, "ce_ar ", what, ": ", cudaGetErrorString(e)); }
long long* ctr(int rank, int kind, int slot) { return S.cnt + ((rank * 2 + kind) * CE_NSLOT + slot) * 8; }
void publish(int kind, int slot, long long seq) { __atomic_store_n(ctr(S.rank, kind, slot), seq, __ATOMIC_RELEASE); }
// until the peer has issued its record of `kind` for round >= seq
void await_peer(int kind, int slot, long long seq) {
    long long* p = ctr(1 - S.rank, kind, slot);
    if (__atomic_load_n(p, __ATOMIC_ACQUIRE) >= seq) return;
    const auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; __atomic_load_n(p, __ATOMIC_ACQUIRE) < seq; ++i) {
        if (i > 2000) std::this_thread::yield();
        if ((i & 4095) == 4095) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            TORCH_CHECK(s < S.timeout, "ce_ar: the peer did not reach round ", seq, " (kind ", kind, ") in ", s, " s");
        }
    }
}

__global__ void ce_add_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, long long n16) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
        uint4 a = x[i];
        const uint4 b = __ldcg(y + i);  // written by the peer's DMA: past L1
        __half2* pa = reinterpret_cast<__half2*>(&a);
        const __half2* pb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
        for (int q = 0; q < 4; ++q) pa[q] = __hadd2(pa[q], pb[q]);
        x[i] = a;
    }
}
__global__ void ce_add_tail_kernel(__half* __restrict__ x, const __half* __restrict__ y, long long lo, long long n) {
    const long long i = lo + threadIdx.x;
    if (i < n) x[i] = __hadd(x[i], y[i]);
}
}  // namespace

// receive slots, events and the copy stream; returns this rank's IPC handles: memory, then the "sent" and "used"
// events of every slot (64 bytes each)
torch::Tensor ce_init(int64_t rank, int64_t cap, int64_t cnt_ptr, double timeout, int64_t mode, int64_t host_ptr) {
    TORCH_CHECK(S.rank < 0, "ce_ar: already initialized");
    S.rank = (int)rank;
    S.cap = (cap + 255) / 256 * 256;
    S.cnt = reinterpret_cast<long long*>(cnt_ptr);
    S.timeout = timeout;
    S.mode = (int)mode;
    if (S.mode == 1) {  // the shared host slots, pinned for the copy engines
        S.host = reinterpret_cast<char*>(host_ptr);
        ok(cudaHostRegister(S.host, (size_t)S.cap * CE_NSLOT * 2, cudaHostRegisterPortable), "cudaHostRegister");
        ok(cudaStreamCreateWithFlags(&S.pull, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    ok(cudaMalloc(reinterpret_cast<void**>(&S.local), (size_t)S.cap * CE_NSLOT), "cudaMalloc");
    ok(cudaMemset(S.local, 0, (size_t)S.cap * CE_NSLOT), "cudaMemset");
    for (int k = 0; k < CE_NSLOT; ++k) {
        ok(cudaEventCreateWithFlags(&S.ready[k], cudaEventDisableTiming), "cudaEventCreate");
        ok(cudaEventCreateWithFlags(&S.sent[k], cudaEventDisableTiming | cudaEventInterprocess), "cudaEventCreate");
        ok(cudaEventCreateWithFlags(&S.used[k], cudaEventDisableTiming | cudaEventInterprocess), "cudaEventCreate");
        ok(cudaEventCreateWithFlags(&S.added[k], cudaEventDisableTiming), "cudaEventCreate");
    }
    ok(cudaStreamCreateWithFlags(&S.copy, cudaStreamNonBlocking), "cudaStreamCreate");
    auto out = torch::empty({64 * (1 + 2 * CE_NSLOT)}, torch::TensorOptions().dtype(torch::kUInt8));
    uint8_t* o = out.data_ptr<uint8_t>();
    cudaIpcMemHandle_t mh;
    ok(cudaIpcGetMemHandle(&mh, S.local), "cudaIpcGetMemHandle");
    std::memcpy(o, &mh, 64);
    for (int k = 0; k < CE_NSLOT; ++k) {
        cudaIpcEventHandle_t eh;
        ok(cudaIpcGetEventHandle(&eh, S.sent[k]), "cudaIpcGetEventHandle");
        std::memcpy(o + 64 * (1 + k), &eh, 64);
        ok(cudaIpcGetEventHandle(&eh, S.used[k]), "cudaIpcGetEventHandle");
        std::memcpy(o + 64 * (1 + CE_NSLOT + k), &eh, 64);
    }
    return out;
}

void ce_connect(torch::Tensor peer) {
    TORCH_CHECK(peer.numel() == 64 * (1 + 2 * CE_NSLOT), "ce_ar: handles");
    const uint8_t* h = peer.data_ptr<uint8_t>();
    if (S.mode == 0) {
        cudaIpcMemHandle_t mh;
        std::memcpy(&mh, h, 64);
        void* p = nullptr;
        ok(cudaIpcOpenMemHandle(&p, mh, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
        S.peer = static_cast<char*>(p);
    } else {
        S.peer = S.host;  // (unused as a pointer; marks the connection)
    }
    for (int k = 0; k < CE_NSLOT; ++k) {
        cudaIpcEventHandle_t eh;
        std::memcpy(&eh, h + 64 * (1 + k), 64);
        ok(cudaIpcOpenEventHandle(&S.psent[k], eh), "cudaIpcOpenEventHandle");
        std::memcpy(&eh, h + 64 * (1 + CE_NSLOT + k), 64);
        ok(cudaIpcOpenEventHandle(&S.pused[k], eh), "cudaIpcOpenEventHandle");
    }
}

void ce_send(torch::Tensor x, int64_t seq) {
    const int k = (int)(seq % CE_NSLOT);
    const size_t n = (size_t)x.numel() * x.element_size();
    TORCH_CHECK(S.peer && x.is_cuda() && x.is_contiguous() && (long long)n <= S.cap && seq >= 1, "ce_ar: send");
    auto st = at::cuda::getCurrentCUDAStream();
    ok(cudaEventRecord(S.ready[k], st), "cudaEventRecord");
    ok(cudaStreamWaitEvent(S.copy, S.ready[k], 0), "cudaStreamWaitEvent");
    if (seq > CE_NSLOT) {  // the peer is done with slot k of round seq - NSLOT (added it / pulled it from host)
        await_peer(1, k, seq - CE_NSLOT);
        ok(cudaStreamWaitEvent(S.copy, S.pused[k], 0), "cudaStreamWaitEvent");
    }
    if (S.mode == 0)
        ok(cudaMemcpyAsync(S.peer + (size_t)k * S.cap, x.data_ptr(), n, cudaMemcpyDeviceToDevice, S.copy),
           "cudaMemcpyAsync");
    else
        ok(cudaMemcpyAsync(S.host + ((size_t)S.rank * CE_NSLOT + k) * S.cap, x.data_ptr(), n, cudaMemcpyDeviceToHost,
                           S.copy), "cudaMemcpyAsync");
    ok(cudaEventRecord(S.sent[k], S.copy), "cudaEventRecord");
    publish(0, k, seq);
}

void ce_finish(torch::Tensor x, int64_t seq) {
    const int k = (int)(seq % CE_NSLOT);
    TORCH_CHECK(x.scalar_type() == torch::kHalf, "ce_ar: fp16 only");
    auto st = at::cuda::getCurrentCUDAStream();
    const size_t nb = (size_t)x.numel() * x.element_size();
    await_peer(0, k, seq);
    if (S.mode == 0) {
        ok(cudaStreamWaitEvent(st, S.psent[k], 0), "cudaStreamWaitEvent");  // the peer's partial is in slot k
    } else {  // the peer's host slot k -> the local receive slot k, once both are ready
        ok(cudaStreamWaitEvent(S.pull, S.psent[k], 0), "cudaStreamWaitEvent");
        if (seq > CE_NSLOT) ok(cudaStreamWaitEvent(S.pull, S.added[k], 0), "cudaStreamWaitEvent");
        ok(cudaMemcpyAsync(S.local + (size_t)k * S.cap, S.host + ((size_t)(1 - S.rank) * CE_NSLOT + k) * S.cap, nb,
                           cudaMemcpyHostToDevice, S.pull), "cudaMemcpyAsync");
        ok(cudaEventRecord(S.used[k], S.pull), "cudaEventRecord");  // "pulled": frees the peer's host slot k
        publish(1, k, seq);
        ok(cudaStreamWaitEvent(st, S.used[k], 0), "cudaStreamWaitEvent");
    }
    ok(cudaStreamWaitEvent(st, S.sent[k], 0), "cudaStreamWaitEvent");   // this rank's copy has read x
    const long long n = x.numel(), n16 = n / 8;
    __half* xp = reinterpret_cast<__half*>(x.data_ptr<at::Half>());
    const __half* yp = reinterpret_cast<const __half*>(S.local + (size_t)k * S.cap);
    if (n16 > 0) {
        const int blocks = (int)std::min<long long>((n16 + 255) / 256, 1024);
        ce_add_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<uint4*>(xp), reinterpret_cast<const uint4*>(yp), n16);
    }
    if (n > n16 * 8) ce_add_tail_kernel<<<1, 8, 0, st>>>(xp, yp, n16 * 8, n);
    ok(cudaGetLastError(), "add kernel");
    if (S.mode == 0) {
        ok(cudaEventRecord(S.used[k], st), "cudaEventRecord");
        publish(1, k, seq);
    } else {
        ok(cudaEventRecord(S.added[k], st), "cudaEventRecord");
    }
}
"""

CEAR_FUNCS = ["ce_init", "ce_connect", "ce_send", "ce_finish"]


class CopyEngineAR:
    """fp16 all-reduce of two ranks through peer-to-peer DMA (see the module docstring). cap: the largest tensor in
    bytes (larger ones are left to NCCL by the caller, see fits)."""

    def __init__(self, rank, world, path, cap, build_root, timeout=1800.0, mode=0):
        import ctypes
        import mmap

        import torch
        import torch.distributed as dist
        from torch.utils.cpp_extension import load_inline
        assert world == 2
        build = build_root + "_cear"
        os.makedirs(build, exist_ok=True)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
        self.ext = load_inline(name="inkling_tp_cear", cpp_sources=CEAR_CPP, cuda_sources=CEAR_CUDA,
                               functions=CEAR_FUNCS, build_directory=build,
                               extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
        self.cap = int(cap)
        self.mode = int(mode)
        slot = (self.cap + 255) // 256 * 256
        head = 4096  # counters: [rank][kind][slot], 64 bytes apart; staged mode: host slots [rank][slot] after them
        nbytes = head + (2 * 4 * slot if self.mode == 1 else 0)
        st = os.statvfs(os.path.dirname(path))
        if st.f_bavail * st.f_frsize < nbytes + (16 << 20):  # (a full tmpfs would fault on first touch)
            raise RuntimeError(f"copy-engine all-reduce: {nbytes >> 20} MB do not fit in {os.path.dirname(path)}")
        if rank == 0:  # zeros: a counter left over from an earlier process would let a wait pass too early
            with open(path, "wb") as f:
                f.truncate(nbytes)
        dist.barrier()
        fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, nbytes)
        os.close(fd)
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        mine = self.ext.ce_init(rank, self.cap, ptr, float(timeout), self.mode, ptr + head)
        hs = [None, None]
        dist.all_gather_object(hs, bytes(mine.numpy().tobytes()))
        err = ""
        try:
            self.ext.ce_connect(torch.frombuffer(bytearray(hs[1 - rank]), dtype=torch.uint8))
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        errs = [None, None]
        dist.all_gather_object(errs, err)  # both ranks use it, or neither
        if any(errs):
            raise RuntimeError(f"copy-engine all-reduce unavailable: {errs}")
        self.seq = 0
        dist.barrier()

    def fits(self, t):
        return t.dtype.itemsize * t.numel() <= self.cap and t.is_contiguous()

    def send(self, x):
        """Start the all-reduce of fp16 x (contiguous, on the current stream); returns its round for finish."""
        self.seq += 1
        self.ext.ce_send(x, self.seq)
        return self.seq

    def finish(self, x, seq):
        """x += the peer's x of round seq, in place on the current stream (no host wait for the GPUs)."""
        self.ext.ce_finish(x, seq)
        return x

    def all_reduce(self, x):
        return self.finish(x, self.send(x))
