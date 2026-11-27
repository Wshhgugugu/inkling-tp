"""Notebook helpers for Kaggle: download the official checkpoint, start/stop the TP server (and a public tunnel to
it), check and benchmark it.

Serving to the internet (an OpenAI-compatible API for agents):
    nb.download(); nb.start()   # the server, with an API key (printed by nb.public())
    nb.public()                 # Cloudflare quick tunnel: prints https://....trycloudflare.com/v1 and the key
    nb.watch()                  # optional, blocking: keeps the session busy and the tunnel up
"""
from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.request

REPO = "thinkingmachines/Inkling-2-Mini"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "model-00001-of-00001.safetensors", "mtp.safetensors"]
WORK = "/kaggle/temp/inkling_tp"
MODEL_DIR = os.path.join(WORK, "official")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8002
KEY_FILE = os.path.join(WORK, "api_key")  # the key of the last started server; every request helper sends it
PUBLIC_FILE = os.path.join(WORK, "public.json")
CLOUDFLARED = os.path.join(WORK, "cloudflared")
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
UA = "inkling-tp-nb/1.0"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read_key():
    try:
        return open(KEY_FILE).read().strip()
    except OSError:
        return ""


def _set_key(api_key):
    """The key to start the server with (and save for the request helpers): False/None = none; True = $INKLING_API_KEY,
    else the saved one, else a new random one; a string = that key."""
    if not api_key:
        return None
    k = api_key if isinstance(api_key, str) else (os.environ.get("INKLING_API_KEY") or _read_key()
                                                   or "sk-inkling-" + secrets.token_urlsafe(24))
    os.makedirs(WORK, exist_ok=True)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(k)
    return k


def _headers():
    h = {"Content-Type": "application/json", "User-Agent": UA}
    k = _read_key()
    if k:
        h["Authorization"] = f"Bearer {k}"
    return h


def download():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download
    t = time.time()
    for f in FILES:
        hf_hub_download(REPO, f, local_dir=MODEL_DIR)
    log(f"official checkpoint ready in {MODEL_DIR} ({time.time() - t:.0f} s)")
    return MODEL_DIR


def download_mtp():
    """The draft model (mtp.safetensors, 636 MB) next to the checkpoint."""
    from huggingface_hub import hf_hub_download
    t = time.time()
    hf_hub_download(REPO, "mtp.safetensors", local_dir=MODEL_DIR)
    log(f"draft model ready ({time.time() - t:.0f} s)")


def spec_probe(n_gen=256, timeout=1800):
    """Stop the server; record greedy continuations with draft features (both GPUs), then measure how many draft
    tokens greedy speculative decoding would accept (GPU 0)."""
    stop()
    time.sleep(3)
    out_pt = os.path.join(WORK, "probe.pt")
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29623", "-m", "inkling_tp.spec_probe", MODEL_DIR, out_pt, str(n_gen)], env(), timeout)
    print("\n".join(l for l in out.splitlines() if l.startswith("[probe]"))[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("spec_probe failed")
    draft_eval(timeout=timeout)


def spec_check(profile=False, w8=False, timeout=1800):
    """Stop the server; check the multi-token verify step against the reference prompt path and time it (w8: in the
    server's weight configuration, int8 weights and KV caches)."""
    stop()
    time.sleep(3)
    os.environ["INKLING_PROFILE"] = "1" if profile else "0"
    os.environ["INKLING_SPEC_CHECK_W8"] = "1" if w8 else "0"
    return _bg("inkling_tp.spec_check", [MODEL_DIR], 29625, "/kaggle/working/spec_check.log", timeout)


def spec_e2e(n=200, k=3, timeout=2400):
    """Stop the server; speculative decoding end to end: draft vs reference, greedy output vs plain, speed."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.spec_e2e", [MODEL_DIR, n, k], 29627, "/kaggle/working/spec_e2e.log", timeout)


def ctx_check(timeout=2400):
    """Stop the server; long-context prompt attention vs the masked path, prefill speed by chunk size, memory."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29633", "-m", "inkling_tp.ctx_check", MODEL_DIR], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("ctx_check failed")


def lc_bench(quick=False, kv8=True, timeout=2400):
    """Stop the server; long-context decode attention (vs a float32 reference, time per call, fp16 vs int8 caches)
    and step times by context depth, on random KV caches (no long prompt needed); kv8: int8 caches for the
    full-attention layers (as the server runs)."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29634", "-m", "inkling_tp.lc_bench", MODEL_DIR] + (["quick"] if quick else []) +
                        ([] if kv8 else ["fp16"]), env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-9000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("lc_bench failed")


def roofline(depth=2048, timeout=1800):
    """Stop the server; decode against the T4's limits in the server's configuration: P2P / topology, the host
    all-reduce alone, the single-token and verify steps with kernel times, idle time and GB/s per kernel."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29637", "-m", "inkling_tp.roofline", MODEL_DIR, str(depth)], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-12000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("roofline failed")


def opbench(timeout=1500):
    """Stop the server; candidate kernels against the current ones (peer-memory all-reduce, int8-activation dp4a
    MoE kernels), both GPUs, in their own small extension."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29639", "-m", "inkling_tp.opbench", MODEL_DIR], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l or "TIMEOUT" in l)[-5000:])
        raise RuntimeError("opbench failed")


def kv_check(lengths=(16384, 65536), timeout=2400):
    """Stop the server; decode quality on real text: int8 vs fp16 KV caches (NLL, KL, top-1 over teacher-forced steps
    after prompts of these lengths), and the verify step vs the T = 1 step."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29635", "-m", "inkling_tp.kv_check", MODEL_DIR] + [str(n) for n in lengths], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("kv_check failed")


def nccl_sweep(timeout=600, settings=None, sizes=("9.4", "37.7")):
    """Stop the server; NCCL all-reduce speed (the prompt path's collective) under a few NCCL_* settings."""
    stop()
    time.sleep(3)
    settings = settings if settings is not None else [{}, {"NCCL_SHM_USE_CUDA_MEMCPY": "1"}, {"NCCL_PROTO": "Simple"},
                {"NCCL_SHM_USE_CUDA_MEMCPY": "1", "NCCL_PROTO": "Simple"}, {"NCCL_P2P_DISABLE": "1"},
                {"NCCL_BUFFSIZE": str(16 << 20)}, {"NCCL_NTHREADS": "512"},
                {"NCCL_SHM_USE_CUDA_MEMCPY": "1", "NCCL_BUFFSIZE": str(16 << 20)},
                {"NCCL_P2P_LEVEL": "SYS"}, {"NCCL_P2P_LEVEL": "SYS", "NCCL_BUFFSIZE": str(16 << 20)},
                {"NCCL_P2P_LEVEL": "SYS", "NCCL_P2P_USE_CUDA_MEMCPY": "1"}]
    for extra in settings:
        e = env()
        e.update(extra)
        rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                             "29635", "-m", "inkling_tp.nccl_bench", *sizes], e, timeout)
        line = [l for l in out.splitlines() if l.startswith("[nccl]")]
        print(line[0] if line else f"[nccl] {extra}: failed {err[-300:]}", flush=True)


def needle(n_tokens=150000, depth=0.1, port=PORT, copy=0, max_tokens=320):
    """A long prompt (about n_tokens) with one fact hidden at `depth`; asks for it at the end (greedy). copy > 0 also
    asks to copy the first `copy` records after the answer (a longer reply, to time decoding at that depth)."""
    from .textio import Tok
    tok = Tok(MODEL_DIR)
    fact = "请记住：仓库的密码是 4827。"
    sents, n, i = [], 0, 0
    while n < n_tokens:
        s = f"第{i}条记录：观测站编号{i * 37 % 1000}，温度{(i * 7) % 35}度，湿度{(i * 13) % 100}%，风向{'东南西北'[i % 4]}。"
        sents.append(s)
        n += len(tok.encode(s))
        i += 1
    sents.insert(int(len(sents) * depth), fact)
    ask = "\n问题：仓库的密码是多少？只回答数字。" if not copy else \
        f"\n问题：仓库的密码是多少？先写出密码，再把第0条到第{copy - 1}条记录原样抄写一遍。"
    text = "".join(sents) + ask
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "none"}}
    t0 = time.time()
    out, think, timings = [], [], {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(dict(body, stream=True)).encode(), headers=_headers())
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                ev = json.loads(line[5:])
                timings = ev.get("timings", timings)
                for ch in ev.get("choices", []):
                    dl = ch.get("delta") or {}
                    out.append(dl.get("content") or "")
                    think.append(dl.get("reasoning_content") or "")
    t = timings
    log(f"needle at {depth:.0%} of {t.get('prompt_n')} prompt tokens: prefill {t.get('prompt_ms', 0) / 1e3:.0f} s "
        f"({t.get('prompt_per_second', 0):.0f} tok/s), decode {t.get('predicted_per_second', 0):.1f} tok/s over "
        f"{t.get('predicted_n')} tokens ({time.time() - t0:.0f} s in all)")
    log(f"  thinking: {''.join(think).strip()[-300:]!r}")
    log(f"  answer: {''.join(out).strip()[:120]!r}")


def spec_tf(n=160, nt=4, timeout=1800, w8=False, kv8=False):
    """Stop the server; teacher-forced verify step vs single-token step over a long sequence (w8 / kv8: int8 decode
    weights / KV caches, as the server runs)."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_CHECK_W8"] = "1" if w8 else "0"
    e["INKLING_CHECK_KV8"] = "1" if kv8 else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29629", "-m", "inkling_tp.spec_tf", MODEL_DIR, str(n), str(nt)], e, timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("spec_tf failed")


def w8_check(n=128, timeout=1800):
    """Stop the server; int8 decode weights vs fp16 (KL, top-1 agreement) and step times."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29631", "-m", "inkling_tp.w8_check", MODEL_DIR, str(n)], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("w8_check failed")


def draft_eval(n_exact=24, timeout=1800):
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.draft_eval", MODEL_DIR, os.path.join(WORK, "probe.pt"),
                         str(n_exact)], env(), timeout)
    print(out[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("draft_eval failed")


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = PKG_PARENT + os.pathsep + e.get("PYTHONPATH", "")
    e.setdefault("INKLING_BUILD", os.path.join(WORK, "build"))
    e.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    e.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
    e.setdefault("NCCL_ASYNC_ERROR_HANDLING", "0")
    e.setdefault("NCCL_BUFFSIZE", str(16 << 20))  # ~5% faster prompt all-reduces over PCIe (nccl_sweep)
    return e


def selftest():
    log("compiling kernels and checking them against the PyTorch reference…")
    r = subprocess.run([sys.executable, "-m", "inkling_tp.selftest", MODEL_DIR], env=env(), cwd=PKG_PARENT,
                       capture_output=True, text=True)
    print(r.stdout[-6000:])
    if r.returncode:
        print(r.stderr[-8000:])
        raise RuntimeError("selftest failed")


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def stop():
    pidf = os.path.join(WORK, "server.pid")
    try:
        pid = int(open(pidf).read())
        os.killpg(pid, signal.SIGTERM)
        time.sleep(5)
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass


def start(ctx=262144, graph=True, chunk=0, fused=True, max_image_tokens=2048, spec=3, w8=True, kv8=True,
          api_key=True, compile_prompt=False):
    """ctx: context length (0 = the longest that fits in GPU memory: 385,024 with int8 KV caches); chunk: prompt chunk
    (0 = the largest that fits beside ctx: 4096 for 262,144); spec: draft tokens per step with the draft model
    (0 = plain decoding); w8: int8 decode weights for the attention projections and the unembedding; kv8: int8 KV
    caches for the full-attention layers (about twice the context of fp16 ones); api_key: True = every endpoint but
    /health needs a key ($INKLING_API_KEY, else the one saved in WORK/api_key, else a new random one), a string =
    that key, False = no key (not for a public tunnel); compile_prompt: the prompt path's elementwise functions
    through torch.compile (prompts ~30% faster; 1-3 minutes more at the first start of a session)."""
    stop()
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "start.json"), "w") as f:  # nb.watch() restarts the server with these
        json.dump(dict(ctx=ctx, graph=graph, chunk=chunk, fused=fused, max_image_tokens=max_image_tokens, spec=spec,
                       w8=w8, kv8=kv8, api_key=bool(api_key), compile_prompt=compile_prompt), f)
    logf = os.path.join(WORK, "server.log")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29613",
           "-m", "inkling_tp.serve", "--model", MODEL_DIR, "--port", str(PORT), "--ctx", str(ctx),
           "--chunk", str(chunk), "--max-image-tokens", str(max_image_tokens), "--spec", str(spec)]
    if not w8:
        cmd.append("--no-w8")
    cmd.append("--kv8" if kv8 else "--no-kv8")
    if not graph:
        cmd.append("--no-graph")
    e = env()
    e["INKLING_FUSED"] = "1" if fused else "0"
    e["INKLING_COMPILE_PROMPT"] = "1" if compile_prompt else "0"
    e.pop("INKLING_API_KEY", None)
    key = _set_key(api_key)
    if key:
        e["INKLING_API_KEY"] = key  # in the environment, not on the command line (ps)
    with open(logf, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=PKG_PARENT,
                             start_new_session=True)
    open(os.path.join(WORK, "server.pid"), "w").write(str(p.pid))
    t, pos = time.time(), 0
    while time.time() - t < 1800:
        with open(logf, errors="replace") as f:
            f.seek(pos)
            chunk = f.read()
            pos = f.tell()
        for line in chunk.splitlines():
            if line.startswith("[rank") or "Error" in line or "error" in line:
                print("   | " + line[:240], flush=True)
        if healthy():
            log(f"TP server ready on port {PORT} after {time.time() - t:.0f} s")
            return True
        if p.poll() is not None:
            break
        time.sleep(2)
    print("\n".join(open(logf, errors="replace").read().splitlines()[-80:]))
    raise RuntimeError("TP server did not start")


def _get(url, timeout=10):
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _tunnel_pid():
    """The running tunnel's process id, or None."""
    try:
        pid = int(open(os.path.join(WORK, "tunnel.pid")).read())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def stop_public():
    """Stop the public tunnel (the server keeps running)."""
    pid = _tunnel_pid()
    if pid:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    for f in (os.path.join(WORK, "tunnel.pid"), PUBLIC_FILE):
        try:
            os.remove(f)
        except OSError:
            pass


def public(port=PORT, timeout=180):
    """Make the running server reachable from the internet through a Cloudflare quick tunnel (no account needed; a
    random https://....trycloudflare.com address, new each time the tunnel starts). Prints the base URL and the API
    key for OpenAI-compatible clients and returns the base URL (.../v1)."""
    if not healthy():
        raise RuntimeError("the server is not running: nb.start() first")
    key = _read_key()
    if not key:
        log("WARNING: the server has no API key, so anyone with the address can use it; nb.start() sets one")
    stop_public()
    if not os.path.exists(CLOUDFLARED):
        log("downloading cloudflared (Cloudflare's tunnel client, from its GitHub releases)…")
        urllib.request.urlretrieve(CLOUDFLARED_URL, CLOUDFLARED + ".part")
        os.chmod(CLOUDFLARED + ".part", 0o755)
        os.replace(CLOUDFLARED + ".part", CLOUDFLARED)
    logf = os.path.join(WORK, "tunnel.log")
    with open(logf, "w") as f:
        p = subprocess.Popen([CLOUDFLARED, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                             stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(WORK, "tunnel.pid"), "w").write(str(p.pid))
    t, url = time.time(), None
    while time.time() - t < timeout:  # the address first, then a registered connection to Cloudflare's edge
        text = open(logf, errors="replace").read()
        url = url or (re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", text) or [None])[0]
        if url and "Registered tunnel connection" in text:
            break
        if p.poll() is not None:
            print(text[-3000:])
            raise RuntimeError("cloudflared exited")
        time.sleep(1)
    else:
        print(open(logf, errors="replace").read()[-3000:])
        raise RuntimeError("the tunnel did not come up")
    ok = False
    time.sleep(5)  # the new name takes a few seconds to resolve (asking too early can cache a miss)
    while time.time() - t < timeout and not ok:
        try:
            ok = _get(url + "/v1/models", timeout=15)["data"][0]["id"] is not None
        except Exception:
            time.sleep(5)
    base = url + "/v1"
    with open(PUBLIC_FILE, "w") as f:
        json.dump({"url": url, "base_url": base, "started": time.time()}, f)
    log(f"public endpoint {'up' if ok else 'started (not reachable from here yet; DNS may need a minute)'}")
    print(f"  base_url: {base}\n  api_key:  {key or '(none)'}\n  model:    inkling-2-mini\n"
          f"  curl {base}/chat/completions -H 'Authorization: Bearer {key}' -H 'Content-Type: application/json' "
          "-d '{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'",
          flush=True)
    return base


def watch(hours=12, every=240):
    """Keep the public endpoint up for `hours` while this cell runs (a busy cell also keeps Kaggle from stopping the
    session as idle): every `every` seconds, restart the server if it stopped answering and the tunnel if it stopped
    (a new tunnel has a new address, printed again). Interrupt the cell to stop watching; both keep running."""
    end = time.time() + hours * 3600
    last, last_t = None, 0.0
    while time.time() < end:
        if not healthy():
            log("the server is not answering: restarting it")
            try:
                opts = json.load(open(os.path.join(WORK, "start.json")))
            except (OSError, ValueError):
                opts = {}
            try:
                start(**opts)
            except Exception as ex:
                log(f"restart failed: {ex}")
        if healthy() and not _tunnel_pid():
            log("the tunnel is not running: starting a new one (new address)")
            try:
                public()
            except Exception as ex:
                log(f"tunnel failed: {ex}")
        try:
            props = _get(f"http://127.0.0.1:{PORT}/props", timeout=5)
            url = json.load(open(PUBLIC_FILE))["base_url"] if os.path.exists(PUBLIC_FILE) else "(no tunnel)"
            line = f"up: {url}, {props.get('requests', 0)} requests so far"
        except Exception as ex:
            line = f"status unavailable: {ex}"
        if line != last or time.time() - last_t > 1800:  # on a change, else every 30 min
            log(line)
            last, last_t = line, time.time()
        time.sleep(every)


def _post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def bench(port=PORT):
    """Decode (400 tokens) and prefill (a 2,184-token prompt) speed of the running server: the same prompts as the
    llama.cpp baseline in CHANGES.md."""
    body = {"messages": [{"role": "user", "content": "写一篇大约400字的短文介绍杭州的历史和风景。"}],
            "max_tokens": 400, "temperature": 1.0, "chat_template_kwargs": {"reasoning_effort": "none"}}
    t = _stream(port, body)
    log(f"decode: {t['predicted_n']} tokens at {t['predicted_per_second']:.1f} tok/s")
    long = "请用一句话总结下面的文字。\n" + "杭州是浙江省省会，西湖、灵隐寺、西溪湿地和钱塘江都很有名，历史上是南宋都城。" * 60
    body = {"messages": [{"role": "user", "content": long}], "max_tokens": 16,
            "chat_template_kwargs": {"reasoning_effort": "none"}}
    t = _stream(port, body)
    log(f"prefill: {t['prompt_n']} tokens at {t['prompt_per_second']:.0f} tok/s")


def bench_spec(port=PORT, n=300):
    """Decode speed with and without the draft model on a few kinds of prompts (greedy and sampled)."""
    cases = [("写一篇大约400字的短文介绍杭州的历史和风景。", 1.0, "zh essay, T=1.0"),
             ("Write a Python function that merges two sorted lists, with a docstring and three tests.", 0.6,
              "code, T=0.6"),
             ("A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed in m/s? "
              "Show your steps.", 0.0, "math, greedy"),
             ("Explain how a refrigerator works, in about 250 words.", 0.6, "en explain, T=0.6")]
    for text, temp, name in cases:
        row = []
        for spec in (False, True):
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": temp,
                    "seed": 1, "speculative": spec, "chat_template_kwargs": {"reasoning_effort": "none"}}
            t = _stream(port, body)
            d = t.get("draft") or {}
            row.append(f"{t['predicted_per_second']:.1f} tok/s"
                       + (f" ({d.get('accepted', 0)}/{d.get('drafted', 0)} drafts kept in {d.get('steps', 0)} steps)"
                          if spec else ""))
        log(f"{name:18s} plain {row[0]} | speculative {row[1]}")


def spec_seeds(port=PORT, n=300, seeds=(1, 2, 3)):
    """Speculative decoding only, sampled prompts, several seeds each: tokens per second over all runs and the drafts
    kept (the server's draft settings: compare two servers, e.g. $INKLING_DRAFT_SAMPLE=0 / 1)."""
    cases = [("写一篇大约400字的短文介绍杭州的历史和风景。", 1.0, 1.0, "zh essay, T=1.0"),
             ("Tell me a short story about a lighthouse keeper who finds a message in a bottle.", 0.8, 0.95,
              "story, T=0.8"),
             ("Write a Python function that merges two sorted lists, with a docstring and three tests.", 0.6, 0.95,
              "code, T=0.6"),
             ("Explain how a refrigerator works, in about 250 words.", 0.6, 0.95, "en explain, T=0.6")]
    for text, temp, top_p, name in cases:
        tok, sec, acc, dra = 0, 0.0, 0, 0
        for seed in seeds:
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": temp,
                    "top_p": top_p, "seed": seed, "speculative": True,
                    "chat_template_kwargs": {"reasoning_effort": "none"}}
            t = _stream(port, body)
            d = t.get("draft") or {}
            tok += t.get("predicted_n", 0)
            sec += t.get("predicted_ms", 0.0) / 1e3
            acc, dra = acc + d.get("accepted", 0), dra + d.get("drafted", 0)
        log(f"{name:18s} {tok / max(sec, 1e-9):6.1f} tok/s over {len(seeds)} seeds; {acc}/{dra} drafts kept")


def _stream(port, body):
    body = dict(body, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=_headers())
    timings = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                ev = json.loads(line[5:])
                timings = ev.get("timings", timings)
    return timings


def _run(cmd, env_, timeout):
    """Run a torchrun job in its own process group; kill the whole group on timeout (a stuck all-reduce spins)."""
    p = subprocess.Popen(cmd, env=env_, cwd=PKG_PARENT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        err += f"\nTIMEOUT after {timeout} s: killed"
    return p.returncode, out, err


def fused_check(steps=12, profile=False, timeout=900, categories=False, w8=False, kv8=False):
    """Stop the server; compare the fused decode step with the reference on both GPUs, and time it (w8 / kv8: int8
    decode weights / KV caches, as the server runs)."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_COMPILE"] = "0"
    e["INKLING_CHECK_W8"] = "1" if w8 else "0"
    e["INKLING_CHECK_KV8"] = "1" if kv8 else "0"
    e["INKLING_PROFILE"] = "1" if profile else "0"
    e["INKLING_CATEGORIES"] = "1" if categories else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29619", "-m", "inkling_tp.fused_check", MODEL_DIR, str(steps)], e, timeout)
    print(out[-8000:])
    if rc:
        keep = [l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l or "TIMEOUT" in l
                or "warning" in l.lower() and ".cu(" in l]
        print("\n".join(keep)[-6000:])
        raise RuntimeError("fused_check failed")


def prefill_profile(T=1024, timeout=1800, compile=False):
    """Stop the server and profile two prompt chunks of T tokens on both GPUs (compile: the prompt path's helper
    functions through torch.compile with a dynamic token count)."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_COMPILE_PROMPT"] = "1" if compile else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29621", "-m", "inkling_tp.prefill_profile", MODEL_DIR, str(T)], e, timeout)
    print(out[-9000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def pmoe_check(T=2048, timeout=1800, compile=False):
    """Stop the server; the fused prompt-path experts (pmoe_cuda) against the reference path on real activations
    (per layer visit, logits of every position), their time, and prefill throughput with/without them."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_COMPILE_PROMPT"] = "1" if compile else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29623", "-m", "inkling_tp.pmoe_check", MODEL_DIR, str(T)], e, timeout)
    print(out[-9000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def pattn_check(T=2048, timeout=2400, compile=False):
    """Stop the server; the prompt attention kernel (pattn_cuda) against fp32 and the old fused-attention path (real and
    random inputs up to 126k deep, logits), the time of one layer visit, and prefill throughput with/without it."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_COMPILE_PROMPT"] = "1" if compile else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29627", "-m", "inkling_tp.pattn_check", MODEL_DIR, str(T)], e, timeout)
    print(out[-12000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def int8_probe(timeout=1800):
    """Stop the server; int8 against fp16 tensor-core math on this T4 (rate, power, cuBLASLt GEMMs) and the accuracy
    of int8 activations / queries on real inputs."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29631", "-m", "inkling_tp.int8_probe", MODEL_DIR], env(), timeout)
    print(out[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def i8_check(compile=True, timeout=2400):
    """Stop the server; int8 dense projections for prompts (i8gemm_cuda) against the current path: exactness and
    accuracy on real inputs, time per shape, logits, prefill A/B with GPU power."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_COMPILE_PROMPT"] = "1" if compile else "0"
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29633", "-m", "inkling_tp.i8_check", MODEL_DIR], e, timeout)
    print(out[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def pcie_bench(timeout=600):
    """Stop the server; PCIe copies of a 9.4 MB partial sum between the GPUs (through host memory or peer to peer, one
    or both directions, beside matmuls)."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.pcie_bench"], env(), timeout)
    print(out[-5000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def ar_probe(timeout=600):
    """Stop the server; latency of a two-GPU exchange inside a running kernel (host memory vs peer memory, fences)."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.ar_probe"], env(), timeout)
    print(out[-5000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def l2_probe(timeout=1200):
    """Stop the server; can a latency-bound kernel prefetch the next GEMV's weights into L2 (one GPU)?"""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.l2_probe"], env(), timeout)
    print(out[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def long_probe(n=300, timeout=2400):
    """Stop the server; greedy cycles of 7 drafts on chat prompts, every draft judged by the target: acceptance and
    confidence per position, and the draft-length policy simulated with up to 3 and up to 7 drafts."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.long_probe", [MODEL_DIR, n], 29665, "/kaggle/working/long_probe.log", timeout)


def policy_ab(n_tok=300, seeds=6, timeout=5400):
    """Stop the server; draft-length policies side by side in the server's decode loop (one process, policies swapped
    per request, interleaved) on chat prompts of different kinds, several seeds (both GPUs)."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.policy_ab", [MODEL_DIR, n_tok, seeds], 29647, "/kaggle/working/policy_ab.log", timeout)


def moe_probe(timeout=1200):
    """Stop the server; the decode MoE kernels against load-only kernels (engine layout vs contiguous per block,
    1-4 blocks per SM) on synthetic NVFP4 experts, one GPU."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.moe_probe"], env(), timeout)
    print(out[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def moe_overlap(n_gen=256, timeout=1800):
    """Stop the server; distinct experts among the picks of nt consecutive tokens (what the verify step's (token,
    expert) pairs share) on the model's own greedy continuations of chat prompts and on source code, both GPUs."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.moe_overlap", [MODEL_DIR, n_gen], 29657, "/kaggle/working/moe_overlap.log", timeout)


def tc_bench(timeout=1200):
    """Stop the server; int8 GEMVs on tensor cores vs the CUDA-core kernels (verify shapes, nt 1..4) and the draft's
    8-row GEMVs, one GPU: outputs compared, microseconds per launch."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.tc_bench"], env(), timeout)
    print(out[-8000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def decode_profile(depth=2048, timeout=2400, ctx=65536):
    """Stop the server; where the server's decode time goes: the Runner loop per token (drafts off / plain / drafts
    on), the cycle graphs alone, and both ranks' kernel timelines (gaps, waiting inside the exchanges). ctx: KV cache
    positions (over 32768 the draft's full-attention layer is a ring, as in the server)."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29641", "-m", "inkling_tp.decode_profile", MODEL_DIR, str(depth), str(ctx)], env(), timeout)
    print("\n".join(l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:"))[-16000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])
        raise RuntimeError("decode_profile failed")


def _bg(mod, args, port, log, timeout):
    """torchrun 2 x `mod` in the background (Popen + log file, polled: nb._run once hung on a finished child); prints
    the log's tail and returns the exit code."""
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                              str(port), "-m", mod] + [str(a) for a in args], env=env(), cwd=PKG_PARENT,
                             stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < timeout:
        time.sleep(5)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
        print(f"TIMEOUT after {timeout} s: killed")
    out = open(log).read()
    keep = [l for l in out.splitlines() if not l.startswith("[inkling_tp] fused:") and "OMP" not in l]
    print("\n".join(keep)[-20000:])
    print("exit code", p.returncode)
    return p.returncode


def pp_bench(depth=2048, timeout=3000):
    """Stop the server; the verify step's latency-bound kernels in the whole decode step: logits on the same states,
    cycles alone, kernel timelines, per-phase probe stamps, the server loop per token (pipelined against the host
    loop)."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.pp_bench", [MODEL_DIR, depth], 29651, "/kaggle/working/pp_bench.log", timeout)


def cycle_ab(rounds=7, timeout=3600, ctx=65536, depth=2048, loop=True, vset="moe_tc", loop_rounds=3, tokens=128):
    """Stop the server; variants of the verify step's plans (cycle_ab.VARIANTS): outputs on the same states, cycles
    replayed alone (interleaved), the server loop for the best variant against the first. ctx: KV cache positions
    (over 32768 the draft's full-attention layer is a ring, as in the server); depth: prompt tokens before the cycles;
    loop=False skips the server loop; vset: cycle_ab.VARIANT_SETS key; tokens: per server-loop run."""
    stop()
    time.sleep(3)
    os.environ["INKLING_AB_CTX"] = str(ctx)
    os.environ["INKLING_AB_DEPTH"] = str(depth)
    os.environ["INKLING_AB_LOOP"] = "1" if loop else "0"
    os.environ["INKLING_AB_SET"] = vset
    os.environ["INKLING_AB_LOOPN"] = str(loop_rounds)
    os.environ["INKLING_AB_TOKENS"] = str(tokens + 1)
    return _bg("inkling_tp.cycle_ab", [MODEL_DIR, rounds], 29655, "/kaggle/working/cycle_ab.log", timeout)


def draft4_check(n=160, timeout=1800):
    """Stop the server; the draft's NVFP4 vocabulary products (Round 21) against PyTorch and against the int8 drafts
    in greedy 3-draft cycles on chat prompts, both GPUs."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.draft4_check", [MODEL_DIR, n], 29659, "/kaggle/working/draft4_check.log", timeout)


def samp_probe(n=200, timeout=2400):
    """Stop the server; the drafts sampled decoding would keep with sampled drafts (speculative sampling proper) instead
    of argmax drafts, per draft position, on chat prompts, both GPUs."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.samp_probe", [MODEL_DIR, n], 29661, "/kaggle/working/samp_probe.log", timeout)


def conf_probe(n=300, timeout=2400):
    """Stop the server; whether the draft's own confidence predicts which drafts the target keeps (3-draft cycles on
    chat prompts), the costs of drafting and verifying apart, and draft-length policies simulated on those cycles."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.conf_probe", [MODEL_DIR, n], 29663, "/kaggle/working/conf_probe.log", timeout)


def decide_check(samples=6000, timeout=1200):
    """Stop the server; the cycle's decision on the GPU (verify.Decider) against the host reference on synthetic
    logits (greedy identity, sampling distributions, both GPUs alike, GPU time); no model needed."""
    stop()
    time.sleep(3)
    return _bg("inkling_tp.decide_check", [samples], 29653, "/kaggle/working/decide_check.log", timeout)


def pmoe_bench(T=2048, timeout=900):
    """Stop the server; ablations of the prompt MoE kernels on one layer's real expert weights (GPU 0)."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.pmoe_bench", MODEL_DIR, str(T)], env(), timeout)
    print(out[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def overlap_bench(hipri=False, compile=True, timeout=1500, nccl_env=None):
    """Stop the server; prefill of 8192 tokens in chunks of 4096 with and without the overlapped halves
    (hipri: NCCL on a high-priority stream; nccl_env: extra NCCL_* settings, e.g. {"NCCL_MAX_NCHANNELS": "1"})."""
    stop()
    time.sleep(3)
    e = env()
    e["INKLING_NCCL_HIPRI"] = "1" if hipri else "0"
    e["INKLING_COMPILE_PROMPT"] = "1" if compile else "0"
    e.update(nccl_env or {})
    print("NCCL settings:", nccl_env or "default", flush=True)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29625", "-m", "inkling_tp.overlap_bench", MODEL_DIR], e, timeout)
    print(out[-4000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def arbench(timeout=900):
    """Stop the server; prompt-sized all-reduce: NCCL fp16 vs a multi-block kernel through mapped host memory."""
    stop()
    time.sleep(3)
    rc, out, err = _run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port",
                         "29624", "-m", "inkling_tp.arbench"], env(), timeout)
    print(out[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def vision_check(images=(), timeout=900):
    """Stop the server; compare the fp16 vision encoder with fp32 on the real weights and time it (GPU 0)."""
    stop()
    time.sleep(2)
    rc, out, err = _run([sys.executable, "-m", "inkling_tp.vision_check", MODEL_DIR] + [str(i) for i in images], env(),
                        timeout)
    print(out[-6000:])
    if rc:
        print("\n".join(l for l in err.splitlines() if "rror" in l or "Traceback" in l or "line " in l)[-5000:])


def test_image(path=None):
    """A small test picture: a red square, a blue circle and the text T4x2 on white. Returns its path."""
    from PIL import Image, ImageDraw, ImageFont
    path = path or os.path.join(WORK, "shapes.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.new("RGB", (480, 160), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([20, 30, 120, 130], fill="red")
    d.ellipse([190, 30, 290, 130], fill="blue")
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:
        font = ImageFont.load_default()
    d.text((340, 50), "T4x2", fill="black", font=font)
    im.save(path)
    return path


def chat(text, image=None, effort="low", max_tokens=2048, temperature=0.6, show_thinking=False, port=PORT):
    """One-turn chat with the TP server, streamed. image: a file path, http(s) URL or data URL, or a list of them."""
    content = text
    if image is not None:
        imgs = image if isinstance(image, (list, tuple)) else [image]
        content = [{"type": "image_url", "image_url": {"url": str(i)}} for i in imgs] + [{"type": "text", "text": text}]
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": temperature,
            "stream": True, "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=_headers())
    parts, timings = {"reasoning_content": "", "content": ""}, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError(ev["error"])
            timings = ev.get("timings", timings)
            for ch in ev.get("choices") or []:
                for k, v in (ch.get("delta") or {}).items():
                    if k in ("content", "reasoning_content") and isinstance(v, str):
                        parts[k] += v
                        if k == "content" or show_thinking:
                            print(v, end="", flush=True)
    print()
    log(f"{timings.get('predicted_n', 0)} tokens at {timings.get('predicted_per_second', 0):.1f} tok/s; prompt "
        f"{timings.get('prompt_n', 0)} tokens in {timings.get('prompt_ms', 0) / 1e3:.2f} s")
    return parts["content"]


def profile():
    """Stop the server and profile one decode step on both GPUs."""
    stop()
    time.sleep(3)
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29617",
                        "-m", "inkling_tp.profile_decode", MODEL_DIR], env=env(), cwd=PKG_PARENT,
                       capture_output=True, text=True)
    print(r.stdout[-6000:])
    if r.returncode:
        print("\n".join(l for l in r.stderr.splitlines() if "rror" in l)[-3000:])
