"""Tensor-parallel server. Launch: torchrun --nproc_per_node 2 -m inkling_tp.serve --model DIR [--port 8002]

Rank 0 serves HTTP and forwards each request to the other ranks over a gloo group; every rank then runs the same
prefill and decode steps. Rank 0 samples and broadcasts each token. The decode step is captured in a CUDA graph.

Endpoints (OpenAI-compatible): POST /v1/chat/completions (stream or not; tools / tool_calls in the model's own format;
stop strings; reasoning_effort; usage), GET /v1/models, POST /v1/ids (raw token ids), GET /health, GET /props. With
--api-key (or $INKLING_API_KEY) every endpoint but /health needs "Authorization: Bearer KEY". Requests run one at a
time; long waits send keep-alive bytes so tunnels and proxies do not time out.
"""
from __future__ import annotations

import argparse
import datetime
import hmac
import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.distributed as dist

from . import fused
from .engine import TP, Model
from .textio import EOS, Stream, Tok, render
from .verify import NTM


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def log(rank, msg):
    print(f"[rank{rank} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample(logits, temp, top_p, top_k, gen):
    if temp <= 0:
        return int(torch.argmax(logits))
    x = logits.float() / temp
    if top_k and top_k > 0:
        kth = torch.topk(x, min(top_k, x.numel())).values[-1]
        x = x.masked_fill(x < kth, float("-inf"))
    probs = torch.softmax(x, dim=-1)
    if top_p < 1.0:
        p, i = torch.sort(probs, descending=True)
        keep = torch.cumsum(p, 0) - p < top_p
        probs = torch.zeros_like(probs).scatter_(0, i[keep], p[keep])
    return int(torch.multinomial(probs, 1, generator=gen))


class Runner:
    def __init__(self, model: Model, rank, world, use_graph=True, chunk=1024, spec_k=0, model_dir=None):
        self.m, self.rank, self.world, self.chunk = model, rank, world, chunk
        self.cancel = None  # rank 0: a threading.Event that ends the current generation (stop string, client gone)
        dev = model.device
        self.tok_t = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos_t = torch.zeros(1, dtype=torch.long, device=dev)
        self.pkt = torch.zeros(3, dtype=torch.long, device=dev)
        self.pkt4 = torch.zeros(5, dtype=torch.long, device=dev)
        self.spec, self.rings_live = None, False
        self.processed, self.snap, self.snap_tokens = [], None, None
        self.proc_keys, self.snap_keys = [], []
        self.graph = None
        self.dec = self.m.decode
        if fused.enabled(model):
            fd = fused.FusedDecoder(model)
            self.dec = fd.decode
            log(rank, f"fused decode step: {len(fd.plan)} ops, about {fd.n_kernels()} kernels")
        if dev.type != "cuda":
            use_graph = False
        else:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.dec(self.tok_t, self.pos_t)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
        if use_graph:
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    self.out = self.dec(self.tok_t, self.pos_t)
                torch.cuda.synchronize()
                self.graph = g
                log(rank, "decode step captured in a CUDA graph")
            except Exception as e:  # keep serving without the graph
                log(rank, f"CUDA graph capture failed, running eagerly: {e!r}")
                torch.cuda.synchronize()
        if spec_k > 0 and fused.enabled(model) and model_dir is not None and \
                os.path.exists(os.path.join(model_dir, "mtp.safetensors")):
            try:
                from .specdec import SpecDecoder
                self.spec = SpecDecoder(model, model_dir, k=spec_k, use_graph=use_graph)
                self.spec.capture()
                log(rank, f"speculative decoding with the draft model: up to {self.spec.kmax} drafts per step "
                          f"({type(self.spec.policy).__name__})")
            except Exception as e:  # noqa: BLE001  keep serving without it
                traceback.print_exc()
                log(rank, f"speculative decoding disabled: {e!r}")
                self.spec = None
        # run_spec: rank 0's records for rank 1 (the graphs to replay, the end of a generation), events of queued cycles
        self.chan = None
        if self.spec is not None and world > 1:
            from .specdec import LoopChannel
            self.chan = LoopChannel(rank, f"/dev/shm/inkling_loop_{os.environ.get('MASTER_PORT', '0')}")
        self.evs = [torch.cuda.Event() for _ in range(4)] if dev.type == "cuda" else None
        self.m.reset()

    def _cancelled(self):
        return self.cancel is not None and self.cancel.is_set()

    def step(self, pos):
        self.tok_t.copy_(self.pkt[:1])
        self.pos_t.fill_(pos)
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self.dec(self.tok_t, self.pos_t)

    def run(self, job, emit=None):
        m, ids = self.m, job["ids"]
        images = job.get("images") or []  # [(pixels, rows, cols, digest)], one per placeholder run, in order
        keys = [im[3] for im in images]
        runs = image_runs(ids, m.image_token)
        if len(runs) != len(images):
            raise ValueError(f"{len(runs)} image token runs for {len(images)} images")

        def reusable(prefix, prefix_keys):  # same tokens, same images, and no image cut at the boundary
            n = len(prefix)
            return (len(ids) > n and ids[:n] == prefix and keys[:len(prefix_keys)] == prefix_keys
                    and not any(a < n < a + k for a, k in runs))

        sync()
        t0 = time.time()
        use_spec = self.spec is not None and not job.get("logprobs")  # ("speculative": false: cycles without drafts)
        if self.snap is not None and reusable(self.snap_tokens, self.snap_keys):
            m.restore(self.snap)
            start = len(self.snap_tokens)
        elif self.processed and reusable(self.processed, self.proc_keys):
            start = len(self.processed)
            if self.rings_live:  # the short-conv states of the last generation live in the verify decoder
                self.spec.vd.export_states(start)
        else:
            m.reset()
            start = 0
        self.rings_live = False
        if len(ids) + 1 >= m.max_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the {m.max_ctx}-token context")
        todo = [(px, r, c) for (a, _), (px, r, c, _) in zip(runs, images) if a >= start]
        feats = m.encode_images(todo) if todo else None
        if self.spec is not None:  # the draft model reads every committed token's target features
            m.tap_log, m.tap_visits = self.spec.prompt_hook(), self.spec.visits
        try:
            logits = m.prefill(ids[start:], start, chunk=self.chunk, img_feats=feats)
        finally:
            m.tap_log = None
        self.processed, self.proc_keys = list(ids), list(keys)
        self.snap, self.snap_tokens, self.snap_keys = m.snapshot(), list(ids), list(keys)
        sync()
        t1 = time.time()
        gen = torch.Generator(device=m.device)
        gen.manual_seed(int(job.get("seed", 0)))
        pos, n, top = len(ids), 0, []
        maxn = int(job.get("max_tokens", 4096))
        if use_spec:
            try:
                return self.run_spec(job, emit, logits, gen, len(ids), start, t0, t1)
            except BaseException:  # both ranks start the next request from a full prompt pass
                self.processed, self.proc_keys, self.snap, self.rings_live = [], [], None, False
                raise
        while True:
            if self.rank == 0:
                tok = sample(logits, job.get("temperature", 1.0), job.get("top_p", 1.0), job.get("top_k", 0), gen)
                if job.get("logprobs"):
                    lp = torch.log_softmax(logits.float(), -1).topk(int(job["logprobs"]))
                    top.append([[int(i), round(float(v), 4)] for v, i in zip(lp.values, lp.indices)])
                stop = tok == EOS or n + 1 >= maxn or pos + 1 >= m.max_ctx or self._cancelled()
                self.pkt[0], self.pkt[1] = tok, int(stop)
            if self.world > 1:
                dist.broadcast(self.pkt, 0)
            tok, stop = self.pkt.tolist()[:2]
            n += 1
            if emit is not None:
                emit(tok)
            if stop:
                break
            logits = self.step(pos)
            self.processed.append(tok)
            pos += 1
        sync()
        t2 = time.time()
        return {"prompt_n": len(ids) - start, "prompt_ms": (t1 - t0) * 1e3,
                "prompt_per_second": (len(ids) - start) / max(t1 - t0, 1e-9), "predicted_n": n,
                "predicted_ms": (t2 - t1) * 1e3, "predicted_per_second": (n - 1) / max(t2 - t1, 1e-9) if n > 1 else 0.0,
                "cached_n": start, "top_logprobs": top}


    def run_spec(self, job, emit, logits, gen, pos, start, t0, t1):
        """Decode with the draft model. A cycle is the draft (drafting cycles: kmax tokens, one CUDA graph) and the
        verify step of nt tokens (the anchor and nt - 1 drafts; injects their draft context, gathers the logits and
        decides; one graph per nt): both GPUs make the decision alike (verify.Decider) and the next cycle starts from
        it, so the host only reads outcomes (pinned memory) and, after each draft, its confidences, from which rank 0
        chooses nt (specdec.ConfPolicy; a fixed draft length queues both graphs at once). Each cycle is queued while
        the one before it runs, so the GPUs run the cycles back to back but for the host's choice after each draft
        (tens of microseconds). Rank 0 alone decides; rank 1 replays the same graphs from rank 0's records
        (specdec.LoopChannel: DRAFT, or nt for a verify step, or the end). A generation that ends leaves at most one
        cycle queued past its end (or only its draft): it writes caches past the last token, which are overwritten
        before anything reads them."""
        from .specdec import DRAFT, spin, wait
        m, spec = self.m, self.spec
        plen = pos
        spec.vd.import_states(pos)
        self.rings_live = True
        temp, top_p, top_k = job.get("temperature", 1.0), job.get("top_p", 1.0), job.get("top_k", 0)
        maxn = int(job.get("max_tokens", 4096))
        fixed_k = job.get("draft_k") if job.get("speculative", True) else 0
        if fixed_k is not None:
            fixed_k = max(0, min(int(fixed_k), spec.kmax))
        room = lambda p: p + 2 * spec.kmax + 4 < m.max_ctx  # noqa: E731  a cycle at p, and the one queued after it
        pol = spec.policy
        if self.rank == 0:  # the first token, from the prompt's logits
            pol.reset(temp > 0)
            tok = sample(logits, temp, top_p, top_k, gen)
            stop = tok == EOS or maxn <= 1 or not room(pos) or self._cancelled()
            self.pkt[0], self.pkt[1], self.pkt[2] = tok, int(stop), 0
        if self.world > 1:
            dist.broadcast(self.pkt, 0)
        anchor, stop, _ = self.pkt.tolist()
        n, cyc, acc, drafted = 1, 0, 0, 0
        if emit is not None:
            emit(anchor)
        t2 = time.time()
        if not stop:
            spec.begin(anchor, pos, temp, top_p, top_k, int(job.get("seed", 0)))
            ch, evs = self.chan, self.evs
            if self.rank == 0:
                nts, confs = [], []  # per queued cycle: tokens verified (None: its draft waits), drafts' confidences
                i, final, told, last_t = 0, False, False, time.time()

                def send(v):
                    if ch is not None:
                        ch.put(v)

                def verify(c, nt, conf=None):
                    send(nt)
                    spec.verify(nt)
                    evs[c % 4].record()
                    nts[c], confs[c] = nt, conf

                def queue():  # cycle len(nts); True if its verify step waits for the draft's confidences
                    c = len(nts)
                    nts.append(None)
                    confs.append(None)
                    k = fixed_k if fixed_k is not None else (spec.kmax if pol.draft_now() else 0)
                    if k > 0:
                        send(DRAFT)
                        spec.draft()
                    if fixed_k is None and k > 0:
                        return True
                    verify(c, k + 1)
                    return False

                pending = queue()
                try:
                    while True:
                        if pending:  # the draft of the last queued cycle: its confidences, then its verify step
                            spin(spec.dev)
                            conf = spec.confidences()
                            verify(len(nts) - 1, pol.choose(conf), conf)
                            pending = False
                        if not final and len(nts) == i + 1:  # queue cycle i + 1 while cycle i runs
                            if n + 1 >= maxn or not room(pos + nts[i]) or self._cancelled():
                                final = True  # cycle i is the last
                                send(-(i + 2))
                                told = True
                            else:
                                pending = queue()
                        wait(evs[i % 4])
                        now = time.time()
                        a, toks = spec.outcome(i)
                        out = []
                        for t in toks:
                            out.append(t)
                            if t == EOS or n + len(out) >= maxn:
                                break
                        n += len(out)
                        self.processed += [anchor] + toks[:a]
                        pos += a + 1
                        anchor = toks[a]
                        cyc, acc, drafted = cyc + 1, acc + a, drafted + nts[i] - 1
                        if fixed_k is None:  # (GPU time: cycles run back to back)
                            pol.observe(nts[i], a, confs[i], (now - last_t) * 1e3)
                        last_t = t2 = now
                        done = final or out[-1] == EOS or n >= maxn or self._cancelled()
                        if done and len(nts) > i + 1:
                            send(-(i + 2))  # (cycle i + 1 runs past the end, uncounted, or only its draft)
                            told = True
                        if emit is not None:
                            for t in out:
                                emit(t)
                        if done:
                            break
                        i += 1
                except BaseException:
                    if ch is not None and not told:  # rank 1 drops the generation too
                        ch.put(-1)
                    raise
            else:
                outs, nv = [], 0
                while True:
                    v = ch.get()
                    if v == -1:
                        raise RuntimeError("rank 0 abandoned the generation")
                    if v < 0:
                        last = -v - 2  # the last cycle that counts
                        break
                    if v == DRAFT:
                        spec.draft()
                        continue
                    spec.verify(v)
                    evs[nv % 4].record()
                    nv += 1
                    if nv >= 2:  # the cycle before it
                        wait(evs[(nv - 2) % 4])
                        outs.append(spec.outcome(nv - 2))
                while len(outs) <= last:
                    wait(evs[len(outs) % 4])
                    outs.append(spec.outcome(len(outs)))
                for a, toks in outs[:last + 1]:
                    self.processed += [anchor] + toks[:a]
                    pos += a + 1
                    anchor = toks[a]
        return {"prompt_n": plen - start, "prompt_ms": (t1 - t0) * 1e3,
                "prompt_per_second": (plen - start) / max(t1 - t0, 1e-9), "predicted_n": n, "predicted_ms": (t2 - t1) * 1e3,
                "predicted_per_second": (n - 1) / max(t2 - t1, 1e-9) if n > 1 else 0.0, "cached_n": start,
                "top_logprobs": [], "draft": {"steps": cyc, "accepted": acc, "drafted": drafted}}


def image_runs(ids, token):
    """(start, length) of every run of image placeholder tokens."""
    runs, i = [], 0
    while i < len(ids):
        if ids[i] == token:
            j = i
            while j < len(ids) and ids[j] == token:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def prepare_images(ids, srcs):
    """Preprocess the images and expand each single placeholder token in ids to one token per 40x40 tile."""
    from .vision import digest, image_bytes, preprocess
    tok = STATE["image_token"]
    pos = [i for i, t in enumerate(ids) if t == tok]
    if len(pos) != len(srcs):
        raise ValueError(f"{len(pos)} image placeholders for {len(srcs)} images")
    images, out, prev = [], [], 0
    for i, src in zip(pos, srcs):
        px, r, c = preprocess(image_bytes(src), STATE["tile"], STATE["max_image_tokens"])
        images.append((px, r, c, digest(px)))
        out += ids[prev:i] + [tok] * (r * c)
        prev = i + 1
    return out + ids[prev:], images


JOBS: "queue.Queue" = queue.Queue()
STATE = {"ready": False}
MODEL_ID = "inkling-2-mini"
API_KEY = None  # set in main (--api-key / INKLING_API_KEY): then every endpoint but /health needs it


class Gen:
    """An OpenAI-style answer built from generated token ids: content and reasoning deltas, tool calls, and stop
    strings (they cut the content; while any are set, the last len(longest) - 1 characters are held back so a stop
    string never reaches the client in pieces)."""

    def __init__(self, tok, stops):
        self.s, self.stops = Stream(tok), [x for x in stops if x]
        self.hold = max((len(x) for x in self.stops), default=1) - 1
        self.content, self.sent, self.reasoning, self.tools, self.n, self.stopped = "", 0, "", [], 0, False

    def _content(self, val):
        self.content += val
        if self.stops:
            cuts = [i for i in (self.content.find(x) for x in self.stops) if i >= 0]
            if cuts:
                self.content, self.stopped = self.content[:min(cuts)], True
            end = len(self.content) if self.stopped else max(self.sent, len(self.content) - self.hold)
        else:
            end = len(self.content)
        out, self.sent = self.content[self.sent:end], max(self.sent, end)
        return [{"content": out}] if out else []

    def _delta(self, d):
        kind, val = d
        if kind == "tool_call":
            tc = {"index": len(self.tools), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                  "function": {"name": val["name"], "arguments": val["arguments"]}}
            self.tools.append(tc)
            return [{"tool_calls": [tc]}]
        if kind == "reasoning_content":
            self.reasoning += val
            return [{"reasoning_content": val}]
        return self._content(val)

    def push(self, t):
        """Deltas to send for one generated token."""
        self.n += 1
        d = self.s.push(t)
        return [] if d is None or self.stopped else self._delta(d)

    def finish(self):
        """Deltas still due at the end (held-back content, an unfinished tool call's text)."""
        out = []
        d = self.s.flush()
        if d is not None and not self.stopped:
            out += self._delta(d)
        if not self.stopped and self.sent < len(self.content):
            out.append({"content": self.content[self.sent:]})
            self.sent = len(self.content)
        return out

    def finish_reason(self, max_tokens):
        if self.tools:
            return "tool_calls"
        if self.stopped or self.s.eos:
            return "stop"
        return "length" if self.n >= max_tokens else "stop"


def make_handler(tok: Tok, cfg):
    def oai_error(msg, kind="invalid_request_error"):
        return {"error": {"message": msg, "type": kind}}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            if not API_KEY:
                return True
            auth = self.headers.get("Authorization") or ""
            key = auth[7:].strip() if auth[:7].lower() == "bearer " else (self.headers.get("x-api-key") or "")
            return hmac.compare_digest(key.encode(), API_KEY.encode())

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/health"):
                return self._json(200 if STATE["ready"] else 503, {"status": "ok" if STATE["ready"] else "loading"})
            if not self._authorized():
                return self._json(401, oai_error("missing or wrong API key (Authorization: Bearer ...)",
                                                 "authentication_error"))
            if path in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [
                    {"id": MODEL_ID, "object": "model", "created": int(STATE.get("started", 0)),
                     "owned_by": "inkling_tp", "context_length": STATE.get("ctx")}]})
            if path.startswith("/props"):
                return self._json(200, {k: v for k, v in STATE.items() if k != "ready"})
            return self._json(404, oai_error("not found"))

        def do_POST(self):
            cancel = threading.Event()
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                path = self.path.split("?")[0].rstrip("/")
                if not self._authorized():
                    return self._json(401, oai_error("missing or wrong API key (Authorization: Bearer ...)",
                                                     "authentication_error"))
                STATE["requests"] = STATE.get("requests", 0) + 1  # shown by /props (nb.watch reports it)
                STATE["last_request"] = time.time()
                chat = path in ("/v1/chat/completions", "/chat/completions")
                if chat:
                    if int(body.get("n") or 1) != 1:
                        return self._json(400, oai_error("n > 1 is not supported"))
                    tools = body.get("tools") or None
                    if body.get("tool_choice") == "none":
                        tools = None
                    kw = body.get("chat_template_kwargs") or {}
                    srcs = [] if STATE.get("vision") else None
                    ids = tok.encode(render(body["messages"], kw.get("reasoning_effort", body.get("reasoning_effort")),
                                            images=srcs, tools=tools))
                elif path.startswith("/v1/ids"):  # raw ids; one placeholder token per entry of "images"
                    ids = [int(i) for i in body["ids"]]
                    srcs = list(body.get("images") or [])
                else:
                    return self._json(404, oai_error("not found"))
                images = []
                if srcs:
                    if not STATE.get("vision"):
                        raise ValueError("this server has no image support (no vision encoder loaded)")
                    ids, images = prepare_images(ids, srcs)
                max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
                job = {"ids": ids, "images": images, "max_tokens": max_tokens,
                       "temperature": body.get("temperature", 1.0) if body.get("temperature") is not None else 1.0,
                       "top_p": body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0,
                       "top_k": body.get("top_k", 0) or 0, "seed": body.get("seed", int(time.time() * 1e3) % 2**31),
                       "logprobs": 0 if chat else body.get("logprobs", 0), "speculative": body.get("speculative", True),
                       "draft_k": body.get("draft_k")}
                q = queue.Queue()
                JOBS.put((job, q, cancel))
                if not chat:
                    out = []
                    while True:
                        kind, val = q.get()
                        if kind == "tok":
                            out.append(val)
                        elif kind == "error":
                            return self._json(500, oai_error(val, "server_error"))
                        else:
                            return self._json(200, {"ids": out, "timings": val})
                stop = body.get("stop")
                gen = Gen(tok, [stop] if isinstance(stop, str) else list(stop or []))
                cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
                usage = lambda: {"prompt_tokens": len(ids), "completion_tokens": gen.n,  # noqa: E731
                                 "total_tokens": len(ids) + gen.n}
                if body.get("stream"):
                    return self._stream(q, gen, cancel, cid, created, max_tokens, usage,
                                        bool((body.get("stream_options") or {}).get("include_usage")))
                return self._complete(q, gen, cancel, cid, created, max_tokens, usage)
            except (BrokenPipeError, ConnectionResetError):  # the client went away: stop generating
                cancel.set()
            except Exception as e:  # noqa: BLE001
                cancel.set()
                traceback.print_exc()
                try:
                    self._json(400 if isinstance(e, (ValueError, KeyError, TypeError)) else 500,
                               oai_error(repr(e), "invalid_request_error" if isinstance(e, (ValueError, KeyError,
                                                                                           TypeError))
                                         else "server_error"))
                except Exception:
                    pass

        def _stream(self, q, gen, cancel, cid, created, max_tokens, usage, include_usage):
            def chunk(delta, reason=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

            last = [time.time()]  # of the last write

            def send(obj):
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
                last[0] = time.time()

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                send(chunk({"role": "assistant", "content": ""}))
                while True:
                    try:
                        kind, val = q.get(timeout=2)
                    except queue.Empty:
                        kind = None
                    if time.time() - last[0] > 10:  # nothing sent for a while (a long prompt, or a tool call being
                        self.wfile.write(b": keep-alive\n\n")  # written): a comment line keeps proxies (tunnels,
                        self.wfile.flush()  # which close silent connections after ~100 s) from timing out
                        last[0] = time.time()
                    if kind is None:
                        continue
                    if kind == "tok":
                        for d in gen.push(val):
                            send(chunk(d))
                        if gen.stopped:
                            cancel.set()
                    elif kind == "error":
                        send(oai_error(val, "server_error"))
                        break
                    else:
                        for d in gen.finish():
                            send(chunk(d))
                        val.pop("top_logprobs", None)
                        last = chunk({}, gen.finish_reason(max_tokens))
                        last["timings"] = val
                        send(last)
                        if include_usage:
                            send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                  "choices": [], "usage": usage()})
                        self.wfile.write(b"data: [DONE]\n\n")
                        break
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                cancel.set()
            self.close_connection = True

        def _complete(self, q, gen, cancel, cid, created, max_tokens, usage):
            started, headers_sent = time.time(), False
            last = started  # of the last write
            try:
                while True:
                    try:
                        kind, val = q.get(timeout=2)
                    except queue.Empty:
                        kind = None
                    now = time.time()
                    if now - started > 10 and now - last > 5:  # a long request: send the headers, then a space now
                        if not headers_sent:  # and then (JSON allows leading whitespace), so proxies (tunnels,
                            self.send_response(200)  # which close silent connections after ~100 s) keep it open
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            headers_sent = True
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        last = now
                    if kind is None:
                        continue
                    if kind == "tok":
                        gen.push(val)
                        if gen.stopped:
                            cancel.set()
                        continue
                    if kind == "error":
                        resp, code = oai_error(val, "server_error"), 500
                    else:
                        gen.finish()
                        val.pop("top_logprobs", None)
                        msg = {"role": "assistant", "content": gen.content if gen.content or not gen.tools else None}
                        if gen.reasoning:
                            msg["reasoning_content"] = gen.reasoning
                        if gen.tools:
                            msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in gen.tools]
                        resp, code = {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                                      "choices": [{"index": 0, "message": msg, "logprobs": None,
                                                   "finish_reason": gen.finish_reason(max_tokens)}],
                                      "usage": usage(), "timings": val}, 200
                    if headers_sent:
                        self.wfile.write(json.dumps(resp, ensure_ascii=False).encode())
                        self.wfile.flush()
                        self.close_connection = True
                    else:
                        self._json(code, resp)
                    return
            except (BrokenPipeError, ConnectionResetError):
                cancel.set()
                self.close_connection = True
    return H


def prompt_peak(model, chunk):
    """Transient GPU memory of one prompt chunk, measured with a dummy prompt (also warms the prompt path up)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    model.reset()
    model.prefill([1000 + i % 50000 for i in range(chunk)], 0, chunk=chunk)
    torch.cuda.synchronize()
    model.reset()
    return torch.cuda.max_memory_allocated() - base


def auto_ctx(model, spec_on, chunk, world, peak=None, slack=0.6, factor=1.15):
    """The longest context (a multiple of 1024, at most the model's maximum) whose KV caches fit in the free GPU
    memory after reserving what the server still needs: the draft model and the decode/verify buffers, CUDA-graph
    pools, the prompt path's transient memory (peak, measured by prompt_peak; at least what the vision encoder needs
    while it runs) and some allocator slack. The same on every rank."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    per = model.kv_bytes_per_position()
    peak = peak if peak is not None else (0.4 + 0.5 * chunk / 1024) * 2**30
    need = ((0.9 if spec_on else 0.0) + slack) * 2**30 + factor * max(peak, 0.8 * 2**30)
    n = int((free + model.max_ctx * per - need) // per) // 1024 * 1024
    top = json.load(open(os.path.join(model.model_dir, "config.json")))
    top = top.get("text_config", top).get("model_max_length", 1 << 20)
    n = max(4096, min(int(top), n))
    if world > 1:
        t = torch.tensor([n], device=model.device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        n = int(t)
    return n


def auto_chunk(model, spec_on, ctx, world, peak, base=1024):
    """The largest prompt chunk (4096, 2048 or base) whose transient memory (scaled from `peak`, measured for base:
    it grows linearly) still leaves room for KV caches of ctx positions, by auto_ctx's accounting with a smaller
    margin (measured: the server peaks at 11.0 GiB of 14.7 with 262,144 positions of int8 caches before any prompt;
    a 2048-token chunk adds 1.8). Larger chunks make long prompts faster (8k-token prompt: 524 / 597 / 634 tok/s for
    1024 / 2048 / 4096). The same on every rank."""
    for c in (4096, 2048):
        if c > base and auto_ctx(model, spec_on, c, world, peak * c / base, slack=0.3, factor=1.05) >= ctx:
            return c
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--ctx", type=int, default=0,
                    help="context length in tokens; 0 = the longest the free GPU memory allows (up to the model's)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="prompt chunk in tokens; 0 = 1024 with --ctx 0, else the largest (up to 4096) that fits")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-w8", action="store_true",
                    help="decode with the fp16 attention projections and unembedding instead of int8 copies")
    ap.add_argument("--w8", action="store_true", help=argparse.SUPPRESS)  # the default now
    ap.add_argument("--kv8", action=argparse.BooleanOptionalAction, default=True,
                    help="int8 KV caches for the full-attention layers (about twice the context, faster long-context "
                         "decoding; --no-kv8 for fp16)")
    ap.add_argument("--spec", type=int, default=3,
                    help="draft tokens per step with the draft model (mtp.safetensors); 0 = plain decoding")
    ap.add_argument("--api-key", default=None,
                    help="require this key (Authorization: Bearer KEY) on every endpoint but /health; default: "
                         "$INKLING_API_KEY, else none")
    ap.add_argument("--max-image-tokens", type=int, default=2048,
                    help="downscale images needing more 40x40 tiles (0 = never, like the official processor)")
    args = ap.parse_args()
    global API_KEY
    API_KEY = args.api_key or os.environ.get("INKLING_API_KEY") or None
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    device = f"cuda:{rank}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(rank)
    ctrl = None
    if world > 1:
        if cuda:
            dist.init_process_group("nccl", device_id=torch.device(device))
            ctrl = dist.new_group(backend="gloo", timeout=datetime.timedelta(days=30))
        else:
            dist.init_process_group("gloo")
    mem = lambda f: f() / 2**30 if cuda else 0.0
    t0 = time.time()
    chunk = args.chunk or 1024
    # on CUDA the caches are sized after the int8 conversions (below); start small, but with room for the dummy
    # prompt chunk that measures a chunk's transient memory (prompt_peak)
    model = Model(args.model, TP(rank, world), device,
                  max_ctx=(0 if cuda else args.ctx) or max(4096, args.chunk) + 64)
    model.model_dir = args.model
    sync()
    log(rank, f"weights loaded in {time.time() - t0:.0f} s; {mem(torch.cuda.memory_allocated):.2f} GiB allocated; "
              f"vision encoder {'loaded' if model.vision is not None else 'not loaded'}")
    if cuda and world == 2 and os.environ.get("INKLING_HOSTAR", "1") == "1":
        from . import kernels
        from .cuda_ops import HostAR
        gcap = NTM * ((model.unembed.shape[0] + 255) // 256 * 256) if args.spec > 0 else 131072  # logits of a step
        model.tp.ar = HostAR(kernels.load(), rank, world, f"/dev/shm/inkling_ar_{args.port}", gcap=gcap)
        log(rank, "host-memory all-reduce enabled")
        from .cuda_ops import attach_p2p
        log(rank, attach_p2p(model, kernels.load(), rank, world, tag=str(args.port)))  # the verify steps' all-reduces
    if cuda and not args.no_w8:
        model.enable_w8(drop_fp16=True)
        log(rank, f"int8 decode weights (fp16 originals freed); {mem(torch.cuda.memory_allocated):.2f} GiB allocated")
    if cuda and args.kv8:
        model.set_kv8(True)
        log(rank, "int8 KV caches for the full-attention layers")
    if cuda:
        spec_on = args.spec > 0 and os.path.exists(os.path.join(args.model, "mtp.safetensors"))
        peak = prompt_peak(model, chunk)
        if args.chunk == 0 and args.ctx > 0:  # a fixed context: spend the memory it leaves on a larger prompt chunk
            c = auto_chunk(model, spec_on, args.ctx, world, peak, chunk)
            if c != chunk:
                chunk, peak = c, prompt_peak(model, c)
        log(rank, f"prompt chunk of {chunk}: {peak / 2**30:.2f} GiB transient")
        # the largest context; for a requested one, the smaller margin of auto_chunk (measured to leave ~1.5 GiB)
        cap = auto_ctx(model, spec_on, chunk, world, peak, **(dict(slack=0.3, factor=1.05) if args.ctx > 0 else {}))
        if args.ctx > cap:
            log(rank, f"--ctx {args.ctx} does not fit; using {cap}")
        model.alloc_cache(min(args.ctx, cap) if args.ctx > 0 else cap)
        log(rank, f"context: {model.max_ctx} tokens (KV caches {model.max_ctx * model.kv_bytes_per_position() / 2**30:.2f}"
                  f" GiB); {mem(torch.cuda.memory_allocated):.2f} GiB allocated")
    runner = Runner(model, rank, world, use_graph=not args.no_graph, chunk=chunk, spec_k=args.spec,
                    model_dir=args.model)
    log(rank, f"ready; {mem(torch.cuda.max_memory_allocated):.2f} GiB peak")
    if rank == 0:
        tok = Tok(args.model) if os.path.exists(os.path.join(args.model, "tokenizer.json")) else None
        STATE.update(ready=True, started=time.time(), model=MODEL_ID, auth=API_KEY is not None, world=world,
                     graph=runner.graph is not None, ctx=model.max_ctx, chunk=chunk,
                     mem_gib=round(mem(torch.cuda.max_memory_allocated), 2), vision=model.vision is not None,
                     image_token=model.image_token, tile=model.vcfg.tile if model.vcfg else 40,
                     max_image_tokens=args.max_image_tokens)
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(tok, model.cfg))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log(rank, f"listening on http://127.0.0.1:{args.port}")
    while True:
        if rank == 0:
            job, q, runner.cancel = JOBS.get()
            obj = [job]
        else:
            obj, q = [None], None
        if world > 1:
            dist.broadcast_object_list(obj, src=0, group=ctrl)
        job = obj[0]
        try:
            timings = runner.run(job, emit=(lambda t: q.put(("tok", t))) if q is not None else None)
            if q is not None:
                q.put(("done", timings))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if q is not None:
                q.put(("error", repr(e)))


if __name__ == "__main__":
    sys.exit(main())
