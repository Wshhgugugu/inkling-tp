"""TP=2 CPU server with images (tiny multimodal checkpoint): greedy output vs transformers, prompt-cache reuse with the
same images, no reuse when a same-size image differs. Usage: python tests/test_server_vision.py TINYV_DIR"""
import base64
import io
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

d = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""), OMP_NUM_THREADS="1")
p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29657",
                      "-m", "inkling_tp.serve", "--model", d, "--port", "8097", "--ctx", "96"],
                     env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8097/v1/ids", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


try:
    for _ in range(300):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1)
    ref = torch.load(os.path.join(d, "ref_vision.pt"))
    IMG = 297
    b64 = [base64.b64encode(x).decode() for x in ref["pngs"]]
    ids = [10, 11, 12, IMG, 13, 14, IMG, 15, 16, 17]  # one placeholder per image; the server expands them
    A = post({"ids": ids, "images": ["data:image/png;base64," + b64[0], b64[1]], "max_tokens": 6, "temperature": 0})
    print("A  engine", A["ids"], "\n   transformers", ref["greedy"], "match" if A["ids"] == ref["greedy"] else "MISMATCH")
    B1 = post({"ids": ids + [5, 6], "images": b64, "max_tokens": 6, "temperature": 0})  # resumes from A's snapshot
    post({"ids": [1, 2, 3], "max_tokens": 2, "temperature": 0})  # unrelated: resets
    B2 = post({"ids": ids + [5, 6], "images": b64, "max_tokens": 6, "temperature": 0})  # fresh
    print("B  cached", B1["ids"], "cached_n", B1["timings"]["cached_n"])
    print("   fresh ", B2["ids"], "cached_n", B2["timings"]["cached_n"], "match" if B1["ids"] == B2["ids"] else "MISMATCH")
    from PIL import Image
    other = np.random.default_rng(7).integers(0, 256, (50, 45, 3), dtype=np.uint8)  # same size as image 2, new pixels
    buf = io.BytesIO()
    Image.fromarray(other).save(buf, format="PNG")
    b64c = [b64[0], base64.b64encode(buf.getvalue()).decode()]
    C1 = post({"ids": ids + [5, 6], "images": b64c, "max_tokens": 6, "temperature": 0})  # must not reuse B's cache
    post({"ids": [1, 2, 3], "max_tokens": 2, "temperature": 0})
    C2 = post({"ids": ids + [5, 6], "images": b64c, "max_tokens": 6, "temperature": 0})
    print("C  new image", C1["ids"], "cached_n", C1["timings"]["cached_n"], "| fresh", C2["ids"],
          "match" if C1["ids"] == C2["ids"] and C1["timings"]["cached_n"] == 0 else "MISMATCH")
finally:
    os.killpg(p.pid, signal.SIGTERM)
    out = p.communicate(timeout=30)[0].decode()
    print("\n".join(l for l in out.splitlines() if l.startswith("[rank") or "Error" in l)[-1500:])
