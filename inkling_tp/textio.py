"""Chat template, tokenizer and streaming output parsing for Inkling 2 (text, images, tool calls)."""
from __future__ import annotations

import json
import os

EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
ROLE = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>",
        "tool": "<|message_tool|>"}

MODEL, THINK, TEXT, END, EOS, INVOKE = 200001, 200008, 200004, 200010, 200006, 200049  # INVOKE: content_invoke_tool_json


def _num(x: float) -> str:
    return "0" if x == 0 else repr(float(x))


def effort_value(effort) -> float:
    if effort is None:
        return 0.9
    if isinstance(effort, str):
        if effort.strip() not in EFFORT:
            raise ValueError(f"unknown reasoning_effort {effort!r}")
        return EFFORT[effort.strip()]
    v = float(effort)
    if not 0.0 <= v <= 0.99:
        raise ValueError("reasoning_effort must be in [0, 0.99]")
    return v


def _parts(content, images):
    """(kind, text) parts of a message's content; image parts append their source (URL, data URL, path, base64) to
    `images`, or raise when images is None."""
    if isinstance(content, str):
        return [("text", content)]
    parts = []
    for p in content or []:
        if isinstance(p, str):
            parts.append(("text", p))
            continue
        kind = p.get("type", "text")
        if kind in ("text", "input_text"):
            parts.append(("text", p.get("text", "")))
        elif kind in ("image", "input_image", "image_url"):
            if images is None:
                raise ValueError("this server has no image support (no vision encoder loaded)")
            src = p.get("image_url") or p.get("image") or p.get("url")
            if isinstance(src, dict):
                src = src.get("url")
            if not src:
                raise ValueError("image content part without an image")
            images.append(src)
            parts.append(("image", None))
        else:
            raise ValueError(f"unsupported content part type {kind!r}")
    return parts


def _tool_specs(tools) -> str:
    """The tool_declare payload of the official template: [{description, name, parameters, type}], sorted keys."""
    specs = []
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("every tool needs a function with a string name")
        specs.append({"description": fn.get("description") or "", "name": fn["name"],
                      "parameters": fn.get("parameters") or {}, "type": tool.get("type") or "function"})
    return json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def tool_call_text(name: str, args: dict) -> str:
    """A tool call as the template writes it: {"name":...,"args":{...}} with the top-level argument keys sorted."""
    body = ",".join(json.dumps(k, ensure_ascii=False) + ":" + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    for k, v in sorted(args.items()))
    return '{"name":' + json.dumps(name, ensure_ascii=False) + ',"args":{' + body + "}}"


def _call_args(fn) -> dict:
    """A tool call's arguments as an object (OpenAI clients send a JSON string; the template wants the object)."""
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError("tool call arguments must be an object")
    return args


def render(messages, effort=None, images=None, tools=None) -> str:
    """Same string as the model's chat template (chat_template.jinja of the checkpoint), with tools: a tool_declare
    system message first, assistant tool calls as <|message_model|>NAME<|content_invoke_tool_json|>{"name","args"},
    tool results as <|message_tool|>NAME<|content_text|>... (NAME from the message or its tool_call_id). Each image
    part becomes <|content_image|><|unused_200054|> in its own message segment; pass a list as `images` to collect
    their sources (the caller expands every placeholder to one token per 40x40 tile)."""
    eff = effort_value(effort)
    eff_msg = f"<|message_system|><|content_text|>Thinking effort level: {_num(eff)}<|end_message|>"
    out, emitted = [], False
    if tools:
        out.append("<|message_system|>tool_declare<|content_xml|>" + _tool_specs(tools) + "<|end_message|>")
    for m in messages:
        role = m["role"]
        if role not in ROLE:
            raise ValueError(f"unknown role {role}")
        if not emitted and role != "system":
            out.append(eff_msg)
            emitted = True
        rt = ROLE[role]
        if role == "tool":
            if m.get("name"):
                rt += m["name"]
            elif m.get("tool_call_id"):
                for prev in messages:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            fname = (tc.get("function") or {}).get("name")
                            if tc.get("id") == m["tool_call_id"] and isinstance(fname, str):
                                rt += fname
        elif role == "assistant" and m.get("name"):
            rt += m["name"]
        calls = m.get("tool_calls") if role == "assistant" else None
        if role == "assistant" and m.get("reasoning_content"):
            out.append(f"{rt}<|content_thinking|>{m['reasoning_content']}<|end_message|>")
        content = m.get("content")
        if isinstance(content, str):
            if content or not (role == "assistant" and (calls or m.get("reasoning_content"))):
                out.append(f"{rt}<|content_text|>{content}<|end_message|>")
        elif content:
            for kind, part in _parts(content, images):
                if kind == "text":
                    out.append(f"{rt}<|content_text|>{part}<|end_message|>")
                else:
                    if role not in ("user", "tool"):
                        raise ValueError("image content is only supported for user and tool messages")
                    out.append(f"{rt}<|content_image|><|unused_200054|><|end_message|>")
        for tc in calls or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not isinstance(name, str):
                raise ValueError("tool call function name must be a string")
            if m.get("name") and m["name"] != name:
                raise ValueError(f"assistant name {m['name']} does not match its tool call {name}")
            out.append("<|message_model|>" + name + "<|content_invoke_tool_json|>" + tool_call_text(name, _call_args(fn))
                       + "<|end_message|>")
        if role == "assistant":
            out.append("<|content_model_end_sampling|>")
    if not emitted:
        out.append(eff_msg)
    return "".join(out)


class Tok:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)


class Stream:
    """Turns generated token ids into deltas: ("reasoning_content", text), ("content", text), or, when a tool call
    message ends, ("tool_call", {"name", "arguments": JSON string}). After <|message_model|> the model may write a name
    before the content type; with <|content_invoke_tool_json|> that name starts a tool call."""

    def __init__(self, tok: Tok):
        self.tok, self.mode, self.ids, self.sent, self.header, self.name = tok, "content", [], "", None, ""
        self.eos = False

    def push(self, t):
        if t == MODEL:
            self.mode, self.ids, self.sent, self.header = None, [], "", []
            return None
        if t == EOS:
            self.eos = True
            return None
        if t == END:
            out = self._tool() if self.mode == "tool" else None
            self.mode, self.ids, self.sent, self.header = None, [], "", None
            return out
        if t in (THINK, TEXT, INVOKE):
            if t == INVOKE:
                self.name, self.mode = self.tok.decode(self.header or []).strip(), "tool"
            else:
                self.mode = "reasoning_content" if t == THINK else "content"
            self.ids, self.sent, self.header = [], "", None
            return None
        if self.mode is None and self.header is not None:  # a name after <|message_model|>
            self.header.append(t)
            return None
        if self.mode is None:
            self.mode = "content"
        self.ids.append(t)
        if self.mode == "tool":
            return None
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return None
        delta, self.sent = text[len(self.sent):], text
        return (self.mode, delta) if delta else None

    def flush(self):
        """At the end of generation: an unfinished tool call comes out as its raw text."""
        if self.mode == "tool" and self.ids:
            raw, self.ids = self.tok.decode(self.ids), []
            return ("content", raw)
        return None

    def _tool(self):
        raw = self.tok.decode(self.ids)
        try:
            obj = json.loads(raw)
            args = obj.get("args", obj.get("arguments", {}))
            return ("tool_call", {"name": obj.get("name") or self.name,
                                  "arguments": json.dumps(args, ensure_ascii=False)})
        except (ValueError, AttributeError):  # not a JSON object: hand the text over as it is
            return ("content", raw)
