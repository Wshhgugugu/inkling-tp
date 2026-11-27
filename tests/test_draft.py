"""Draft-model plumbing on a tiny checkpoint (make_tiny.py + make_tiny_mtp.py), CPU:
- target features recorded by prefill == recorded by prefill + decode steps;
- the reference draft model runs, and its low-rank head gives the same tokens as the direct head.
Usage: python tests/test_draft.py TINY_DIR"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp.draft import DSparkRef  # noqa: E402
from inkling_tp.engine import TP, Model  # noqa: E402

d = sys.argv[1]
torch.manual_seed(0)
ref = DSparkRef(d, "cpu", unembed_dtype=torch.float32)
m = Model(d, TP(0, 1), "cpu")
ids = torch.load(os.path.join(d, "ref.pt"))["ids"].tolist()
vis = ref.tap_visits

m.reset()
m.tap_log, m.tap_visits = [], vis
m.prefill(ids, 0, chunk=64)
full = torch.cat(m.tap_log)
m.reset()
m.tap_log = []
m.prefill(ids[:13], 0, chunk=5)
for t in range(13, len(ids)):
    m.decode(torch.tensor([ids[t]]), torch.tensor([t]))
inc = torch.cat(m.tap_log)
m.tap_log = None
print(f"features {tuple(full.shape)}; prefill vs chunked prefill + decode: max diff "
      f"{(full - inc).abs().max().item():.2e} (scale {full.abs().max().item():.1f})")

kv, f_rnn = ref.context(full, torch.arange(full.shape[0]))
for p in (3, 10, 20):
    a, la = ref.draft(ids[p], p, kv, f_rnn, lowrank=False)
    b, lb = ref.draft(ids[p], p, kv, f_rnn, lowrank=True)
    print(f"anchor {p}: draft {a} | low-rank {'same' if a == b else b}, logits max diff {(la - lb).abs().max():.2e}")
# a context row at or beyond the anchor must not change the draft; one inside the window must
kv2 = [(k.clone(), v.clone()) for k, v in kv]
kv2[0][0][12:] += 5.0
same = ref.draft(ids[12], 12, kv2, f_rnn)[1]
base = ref.draft(ids[12], 12, kv, f_rnn)[1]
kv3 = [(k.clone(), v.clone()) for k, v in kv]
kv3[0][0][11] += 5.0
moved = ref.draft(ids[12], 12, kv3, f_rnn)[1]
kv4 = [(k.clone(), v.clone()) for k, v in kv]
kv4[0][0][12 - ref.window - 1] += 5.0  # outside layer 0's window (sliding)
out = ref.draft(ids[12], 12, kv4, f_rnn)[1]
kv5 = [(k.clone(), v.clone()) for k, v in kv]
kv5[1][0][0] += 5.0  # layer 1 attends to the whole context
full_l = ref.draft(ids[12], 12, kv5, f_rnn)[1]
print(f"rows >= anchor ignored: {torch.equal(same, base)}; row anchor-1 used: {not torch.equal(moved, base)}; "
      f"row outside the window ignored: {torch.equal(out, base)}; full layer sees row 0: {not torch.equal(full_l, base)}")
