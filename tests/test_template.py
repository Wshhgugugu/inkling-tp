import os, sys
import jinja2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp.textio import render
tpl_src = open(sys.argv[1]).read()
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def raise_exception(m): raise ValueError(m)
env.globals["raise_exception"] = raise_exception
# transformers' {% generation %} tag: treat as a no-op block
tpl_src = tpl_src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
tpl = env.from_string(tpl_src)
cases = [
    ([{"role": "user", "content": "你好"}], None),
    ([{"role": "user", "content": "hi"}], "low"),
    ([{"role": "system", "content": "be brief"}, {"role": "user", "content": "q1"},
      {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}], "none"),
    ([{"role": "system", "content": "s"}], 0.5),
    ([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}], "max"),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "think"}], "medium"),
]
img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
cases += [
    ([{"role": "user", "content": [img, {"type": "text", "text": "What is this?"}]}], "low"),
    ([{"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "image": "a.png"},
                                   {"type": "input_image", "image_url": "b.png"}]},
      {"role": "assistant", "content": "ok"}, {"role": "user", "content": [img]}], None),
]
for msgs, eff in cases:
    kw = {} if eff is None else {"reasoning_effort": eff}
    ref = tpl.render(messages=msgs, add_generation_prompt=True, **kw)
    srcs = []
    mine = render(msgs, eff, images=srcs)
    print("OK " if ref == mine else "BAD", f"{len(srcs)} images", repr(mine[:110]))
    if ref != mine: print("   ref:", repr(ref))
