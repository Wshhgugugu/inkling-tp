"""End-to-end: TP=2 server on CPU (gloo) with the tiny quantized checkpoint; greedy output vs transformers,
and prompt-cache reuse vs a fresh prefill. Usage: python tests/test_server.py TINYQ_DIR"""
import json, os, signal, subprocess, sys, time, urllib.error, urllib.request
import torch
from transformers import Inkling2LoopForCausalLM

d = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1")
p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29655",
                      "-m", "inkling_tp.serve", "--model", d, "--port", "8099", "--ctx", "64", "--api-key", "testkey"],
                     env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
def post(body, key="testkey", path="/v1/ids"):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request("http://127.0.0.1:8099" + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=h)
    return json.loads(urllib.request.urlopen(req, timeout=600).read())
def status(body, key, path="/v1/ids"):
    try:
        post(body, key, path)
        return 200
    except urllib.error.HTTPError as e:
        return e.code
try:
    for _ in range(300):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2).status == 200: break
        except Exception: time.sleep(1)
    ids = torch.load(os.path.join(d, "ref.pt"))["ids"].tolist()
    print("auth: no key", status({"ids": [1, 2], "max_tokens": 1}, None), "wrong key",
          status({"ids": [1, 2], "max_tokens": 1}, "nope"), "models", status(None, "testkey", "/v1/models"),
          "(want 401 401 200)")
    A = post({"ids": ids[:10], "max_tokens": 8, "temperature": 0})
    B1 = post({"ids": ids[:10] + [5, 6, 7], "max_tokens": 8, "temperature": 0})   # resumes from A's snapshot
    post({"ids": [1, 2, 3], "max_tokens": 2, "temperature": 0})                     # unrelated: resets
    B2 = post({"ids": ids[:10] + [5, 6, 7], "max_tokens": 8, "temperature": 0})   # fresh
    S = post({"ids": ids[:10], "max_tokens": 6, "temperature": 0.8, "seed": 3})
    m = Inkling2LoopForCausalLM.from_pretrained(d + "_dense", dtype=torch.float32).eval()
    m.config._attn_implementation = "eager"
    def greedy(prompt, n):
        x = torch.tensor([prompt])
        with torch.no_grad():
            for _ in range(n):
                nxt = m(input_ids=x).logits[0, -1].argmax().item()
                x = torch.cat([x, torch.tensor([[nxt]])], 1)
        return x[0, len(prompt):].tolist()
    ga, gb = greedy(ids[:10], 8), greedy(ids[:10] + [5, 6, 7], 8)
    print("A  engine", A["ids"], "\n   transformers", ga, "match" if A["ids"] == ga else "MISMATCH")
    print("B  cached", B1["ids"], "cached_n", B1["timings"]["cached_n"])
    print("   fresh ", B2["ids"], "cached_n", B2["timings"]["cached_n"])
    print("   transformers", gb, "match" if B1["ids"] == B2["ids"] == gb else "MISMATCH")
    print("sampled", S["ids"])
finally:
    os.killpg(p.pid, signal.SIGTERM)
    out = p.communicate(timeout=30)[0].decode()
    print("\n".join(l for l in out.splitlines() if l.startswith("[rank") or "Error" in l)[-1500:])
