"""Check a running server from outside, through its public address, the way an agent would use it.

Usage: INKLING_BASE_URL=https://....trycloudflare.com/v1 INKLING_API_KEY=... [INKLING_LONG_TOKENS=60000] \
       python tests/remote_check.py

Standard library only: health, 401 without / with a wrong key, /v1/models, a non-streaming answer, a streamed answer
(times when the chunks arrive, to see that the tunnel passes them through instead of buffering), a tool call and the
answer after its result; with INKLING_LONG_TOKENS, a long prompt in both modes (its prefill outlasts the tunnel's idle
limit, so this checks the keep-alive bytes). With the `openai` package installed, the same through the official SDK.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ["INKLING_BASE_URL"].rstrip("/")
KEY = os.environ["INKLING_API_KEY"]
UA = "inkling-remote-check/1.0"
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}]
fails = []


def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {str(info)[:500]}"), flush=True)
    if not cond:
        fails.append(name)


def call(path, body=None, key=KEY, timeout=600):
    h = {"Content-Type": "application/json", "User-Agent": UA}
    if key:
        h["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(BASE.rsplit("/v1", 1)[0] + path if path == "/health" else BASE + path,
                                 data=None if body is None else json.dumps(body).encode(), headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, None


def stream(body, timeout=600):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": UA,
                                          "Authorization": f"Bearer {KEY}"})
    t0, arrivals, text, reason, usage = time.time(), [], "", None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    arrivals.append(time.time() - t0)
                    text += piece
                reason = ch.get("finish_reason") or reason
    return text, reason, arrivals, usage


st, h = call("/health", key=None)
check("health (no key needed)", st == 200 and h.get("status") == "ok", (st, h))
check("models without key -> 401", call("/models", key=None)[0] == 401)
check("models with a wrong key -> 401", call("/models", key="wrong")[0] == 401)
st, m = call("/models")
check("models", st == 200 and m["data"][0]["id"] == "inkling-2-mini", (st, m))
print("     context length:", m["data"][0].get("context_length") if st == 200 else None)

t0 = time.time()
st, r = call("/chat/completions", {"model": "inkling-2-mini", "max_tokens": 200, "temperature": 0,
                                   "reasoning_effort": "none",
                                   "messages": [{"role": "user", "content": "What is the capital of France? One word."}]})
msg = r["choices"][0]["message"] if st == 200 else {}
check("non-streaming answer", st == 200 and "paris" in (msg.get("content") or "").lower(), (st, r))
if st == 200:
    print(f"     {msg.get('content')!r}, usage {r.get('usage')}, {time.time() - t0:.1f} s")

text, reason, arr, usage = stream({"model": "inkling-2-mini", "max_tokens": 300, "temperature": 0.6,
                                   "reasoning_effort": "none", "stream_options": {"include_usage": True},
                                   "messages": [{"role": "user", "content": "Count from 1 to 40, separated by commas."}]})
spread = (arr[-1] - arr[0]) if len(arr) > 1 else 0
check("streaming answer", len(text) > 20 and reason in ("stop", "length"), (text, reason))
check("chunks arrive as they are made (not buffered)", len(arr) > 10 and spread > 0.5,
      f"{len(arr)} chunks over {spread:.2f} s")
print(f"     {len(arr)} chunks, first after {arr[0] if arr else 0:.2f} s, spread over {spread:.2f} s; usage {usage}")

conv = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
st, r = call("/chat/completions", {"model": "inkling-2-mini", "messages": conv, "tools": TOOLS, "temperature": 0,
                                   "reasoning_effort": "low", "max_tokens": 1024})
tcs = (r["choices"][0]["message"].get("tool_calls") or []) if st == 200 else []
check("tool call", st == 200 and tcs and tcs[0]["function"]["name"] == "get_weather"
      and "paris" in json.loads(tcs[0]["function"]["arguments"]).get("city", "").lower()
      and r["choices"][0]["finish_reason"] == "tool_calls", (st, r))
if tcs:
    print(f"     tool call: {tcs[0]['function']}")
    conv += [{"role": "assistant", "content": None, "tool_calls": tcs},
             {"role": "tool", "tool_call_id": tcs[0]["id"], "content": json.dumps({"temp_c": 18, "sky": "light rain"})}]
    st, r = call("/chat/completions", {"model": "inkling-2-mini", "messages": conv, "tools": TOOLS, "temperature": 0,
                                       "reasoning_effort": "low", "max_tokens": 1024})
    ans = (r["choices"][0]["message"].get("content") or "") if st == 200 else ""
    check("answer after the tool result", st == 200 and "18" in ans, (st, r))
    print(f"     {ans[:200]!r}")

LONG = int(os.environ.get("INKLING_LONG_TOKENS", "0"))  # e.g. 60000: a long prompt whose prefill outlasts the
if LONG:  # tunnel's ~100 s idle limit, so only the keep-alive bytes keep the connection open (both modes)
    for mode in ("non-streaming", "streaming"):
        recs = [f"Record {i} ({mode}): station {i * 37 % 1000}, temperature {(i * 7) % 35} C, humidity "
                f"{(i * 13) % 100}%, wind {'NESW'[i % 4]}.\n" for i in range(LONG // 24)]
        recs.insert(len(recs) // 10, "Remember: the warehouse password is 4827.\n")
        body = {"model": "inkling-2-mini", "max_tokens": 64, "temperature": 0, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "".join(recs) + "\nWhat is the warehouse password? "
                              "Answer with the number only."}]}
        t0 = time.time()
        try:
            if mode == "streaming":
                text, reason, arr, usage = stream(dict(body, stream_options={"include_usage": True}), timeout=1800)
                n = (usage or {}).get("prompt_tokens")
            else:
                st, r = call("/chat/completions", body, timeout=1800)
                text = r["choices"][0]["message"]["content"] if st == 200 else str(r)
                n = r.get("usage", {}).get("prompt_tokens") if st == 200 else None
            check(f"long prompt ({mode}): {n} tokens, {time.time() - t0:.0f} s", "4827" in (text or ""), text)
        except Exception as ex:  # e.g. the tunnel closed the connection
            check(f"long prompt ({mode})", False, f"{type(ex).__name__}: {ex} after {time.time() - t0:.0f} s")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    print("(openai package not installed: SDK checks skipped)")
if OpenAI:
    cl = OpenAI(base_url=BASE, api_key=KEY, timeout=900)
    print("models via SDK:", [x.id for x in cl.models.list().data])
    c = cl.chat.completions.create(model="inkling-2-mini", temperature=0, max_tokens=100,
                                   messages=[{"role": "user", "content": "Say hello in French, one word."}],
                                   extra_body={"reasoning_effort": "none"})
    check("SDK non-streaming", bool(c.choices[0].message.content), c)
    print(f"     {c.choices[0].message.content!r}")
    parts = []
    for ch in cl.chat.completions.create(model="inkling-2-mini", temperature=0, max_tokens=100, stream=True,
                                         messages=[{"role": "user", "content": "Name three colors."}],
                                         extra_body={"reasoning_effort": "none"}):
        if ch.choices and ch.choices[0].delta.content:
            parts.append(ch.choices[0].delta.content)
    check("SDK streaming", len(parts) > 2, parts)
    print(f"     {''.join(parts)!r}")
    c = cl.chat.completions.create(model="inkling-2-mini", temperature=0, max_tokens=1024, tools=TOOLS,
                                   messages=[{"role": "user", "content": "Weather in Tokyo? Use the tool."}],
                                   extra_body={"reasoning_effort": "low"})
    tc = c.choices[0].message.tool_calls
    check("SDK tool call", bool(tc) and tc[0].function.name == "get_weather", c)
    if tc:
        print(f"     {tc[0].function.name}({tc[0].function.arguments})")
print("ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
