"""The OpenAI-compatible HTTP layer of serve.py without a model: a fake tokenizer (one character per token) and a
scripted worker in place of the GPU ranks. Checks auth, /v1/models, non-streaming and streaming answers (ids, usage,
finish reasons), tool calls in both modes, stop strings (cut and early end of generation), keep-alive bytes while a
request waits or a tool call is being written, and a multi-turn conversation with tool calls and results. Usage: python tests/test_api.py"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkling_tp import serve  # noqa: E402
from inkling_tp.textio import END, EOS, INVOKE, MODEL, TEXT, THINK  # noqa: E402


class FakeTok:
    def encode(self, text):
        return [1000 + ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i - 1000) for i in ids)


TOK = FakeTok()
enc = TOK.encode
LOG = {}


def worker():
    while True:
        job, q, cancel = serve.JOBS.get()
        prompt = TOK.decode([i for i in job["ids"] if i >= 1000])
        LOG["prompt"] = prompt
        LOG["n_ids"] = len(job["ids"])
        if "SLOWTOOL" in prompt:  # a long tool call: nothing to show until it ends
            toks = [MODEL] + enc("get_weather") + [INVOKE] + enc('{"name":"get_weather","args":{"city":"Paris"}}') + [END, EOS]
        elif "TOOL" in prompt and "tool_declare" in prompt:
            toks = [MODEL] + enc("get_weather") + [INVOKE] + enc('{"name":"get_weather","args":{"city":"Paris"}}') + [END, EOS]
        elif "STOP" in prompt:
            toks = [MODEL, TEXT] + enc("hello STOP world, more and more text") + [END, EOS]
        else:
            toks = [MODEL, THINK] + enc("thinking") + [END, MODEL, TEXT] + enc("Hi there") + [END, EOS]
        if "LONG" in prompt:
            time.sleep(13)
        n = 0
        for t in toks[:job["max_tokens"]]:
            q.put(("tok", t))
            n += 1
            time.sleep(0.25 if "SLOWTOOL" in prompt else 0.01)
            if cancel.is_set():
                break
        LOG["emitted"] = n
        q.put(("done", {"prompt_n": len(job["ids"]), "predicted_n": n}))


def req(path, body=None, key="k", raw=False):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    r = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers=h)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            data = resp.read().decode()
            return resp.status, (data if raw else json.loads(data))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def sse(body):
    st, data = req("/v1/chat/completions", dict(body, stream=True), raw=True)
    events = [json.loads(l[5:]) for l in data.splitlines() if l.startswith("data:") and l[5:].strip() != "[DONE]"]
    return data, events


serve.API_KEY = "k"
serve.STATE.update(ready=True, started=time.time(), ctx=262144)
srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(TOK, None))
BASE = f"http://127.0.0.1:{srv.server_address[1]}"
threading.Thread(target=srv.serve_forever, daemon=True).start()
threading.Thread(target=worker, daemon=True).start()
fails = []


def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {info}"))
    if not cond:
        fails.append(name)


check("health without key", req("/health", key=None)[0] == 200)
check("models without key -> 401", req("/v1/models", key=None)[0] == 401)
check("models with wrong key -> 401", req("/v1/models", key="nope")[0] == 401)
st, models = req("/v1/models")
check("models", st == 200 and models["data"][0]["id"] == serve.MODEL_ID, models)
msgs = [{"role": "user", "content": "hello"}]
st, r = req("/v1/chat/completions", {"messages": msgs}, key=None)
check("chat without key -> 401", st == 401, r)
st, r = req("/v1/chat/completions", {"messages": msgs})
m = r["choices"][0]["message"] if st == 200 else {}
check("non-streaming answer", st == 200 and r["object"] == "chat.completion" and m["content"] == "Hi there"
      and m["reasoning_content"] == "thinking" and r["choices"][0]["finish_reason"] == "stop"
      and r["usage"]["completion_tokens"] == 23 and r["usage"]["prompt_tokens"] == LOG["n_ids"] > 0, (r, LOG.get("n_ids")))
check("non-streaming fields", st == 200 and r["id"].startswith("chatcmpl-") and r["model"] == serve.MODEL_ID, r)
data, ev = sse({"messages": msgs, "stream_options": {"include_usage": True}})
content = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices"))
reason = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices")][-1]
check("streaming answer", content == "Hi there" and reason == "stop", data[-400:])
check("streaming chunk fields", all(e["object"] == "chat.completion.chunk" and e["id"] == ev[0]["id"] for e in ev)
      and ev[0]["choices"][0]["delta"].get("role") == "assistant", ev[:2])
check("streaming usage chunk", ev[-1].get("usage", {}).get("completion_tokens", 0) > 0, ev[-1])
check("streaming [DONE]", data.rstrip().endswith("data: [DONE]"))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
st, r = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "TOOL please"}], "tools": tools})
tc = (r["choices"][0]["message"].get("tool_calls") or [{}])[0] if st == 200 else {}
check("tool call (non-streaming)", st == 200 and tc.get("function", {}).get("name") == "get_weather"
      and json.loads(tc["function"]["arguments"]) == {"city": "Paris"} and tc["id"].startswith("call_")
      and r["choices"][0]["message"]["content"] is None and r["choices"][0]["finish_reason"] == "tool_calls", r)
check("tools in the prompt", "tool_declare" in LOG["prompt"] and '"name":"get_weather"' in LOG["prompt"], LOG["prompt"][:200])
data, ev = sse({"messages": [{"role": "user", "content": "TOOL please"}], "tools": tools})
deltas = [e["choices"][0]["delta"] for e in ev if e.get("choices")]
tcs = [d["tool_calls"][0] for d in deltas if d.get("tool_calls")]
check("tool call (streaming)", len(tcs) == 1 and tcs[0]["index"] == 0 and tcs[0]["function"]["name"] == "get_weather"
      and [e["choices"][0]["finish_reason"] for e in ev if e.get("choices")][-1] == "tool_calls", data[-600:])
st, r = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "TOOL please"}], "tools": tools,
                                     "tool_choice": "none"})
check("tool_choice none drops the tools", "tool_declare" not in LOG["prompt"])
st, r = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "STOP"}], "stop": ["STOP"]})
check("stop string (non-streaming)", st == 200 and r["choices"][0]["message"]["content"] == "hello "
      and r["choices"][0]["finish_reason"] == "stop" and LOG["emitted"] < 20, (r, LOG.get("emitted")))
data, ev = sse({"messages": [{"role": "user", "content": "STOP"}], "stop": "STOP"})
content = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices"))
check("stop string (streaming), no piece of it sent", content == "hello " and LOG["emitted"] < 20, (content, LOG))
st, r = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 5})
check("finish_reason length", st == 200 and r["choices"][0]["finish_reason"] == "length", r)
t0 = time.time()
st, raw = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "LONG"}]}, raw=True)
check("keep-alive (non-streaming): spaces, then JSON", st == 200 and raw.startswith(" ") and
      json.loads(raw)["choices"][0]["message"]["content"] == "Hi there" and time.time() - t0 > 12, raw[:60])
data, ev = sse({"messages": [{"role": "user", "content": "LONG"}]})
check("keep-alive (streaming): comment lines", ": keep-alive" in data and
      "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices")) == "Hi there")
st, raw = req("/v1/chat/completions", {"messages": [{"role": "user", "content": "SLOWTOOL"}], "tools": tools}, raw=True)
check("keep-alive while a tool call is written (non-streaming)", st == 200 and raw.startswith(" ") and
      json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather", raw[:80])
data, ev = sse({"messages": [{"role": "user", "content": "SLOWTOOL"}], "tools": tools})
check("keep-alive while a tool call is written (streaming)", ": keep-alive" in data and
      any(e["choices"][0]["delta"].get("tool_calls") for e in ev if e.get("choices")), data[-300:])
conv = [{"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
                                                               "function": {"name": "get_weather",
                                                                            "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18}"}]
st, r = req("/v1/chat/completions", {"messages": conv, "tools": tools})
check("tool results in the conversation", st == 200 and '<|message_tool|>get_weather<|content_text|>{"temp": 18}' in
      LOG["prompt"] and '"args":{"city":"Paris"}' in LOG["prompt"], LOG["prompt"][-300:])
st, r = req("/v1/chat/completions", {"messages": [{"role": "bogus", "content": "x"}]})
check("bad request -> 400", st == 400 and "error" in r, r)
print("ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")
srv.shutdown()
sys.exit(1 if fails else 0)
