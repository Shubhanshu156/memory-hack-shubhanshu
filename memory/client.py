"""The only place that talks to the model gateway."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .store import approx_tokens


BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")


API_KEY = os.environ.get("OPENAI_API_KEY", "")


MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")


def http_json(url: str, body: dict | None = None, headers: dict | None = None, timeout: int = 60):
    """GET (no body) or POST (JSON body) and parse the JSON reply. Raises on HTTP errors."""
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **(headers or {})},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _chat(payload: dict) -> dict:
    """One chat completion through the allowed model (reasoning off, as the evaluation gateway does)."""
    body = {"model": MODEL, "reasoning": {"effort": "none"}, "temperature": 0.0, **payload}
    return http_json(f"{BASE_URL}/chat/completions", body, {"Authorization": f"Bearer {API_KEY}"})["choices"][0]["message"]


def llm(messages, max_tokens: int = 900) -> str:
    """Plain completion. Raises on 413/429 etc."""
    return _chat({"messages": messages, "max_tokens": max_tokens}).get("content") or ""


def llm_tools(messages, tools, max_tokens: int = 900) -> dict:
    """Completion with tool schemas; returns the assistant message (content and any tool_calls)."""
    m = _chat({"messages": messages, "tools": tools, "tool_choice": "auto", "max_tokens": max_tokens})
    out = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    return out


def clip_tokens(text: str, limit: int) -> str:
    """Trim text until its estimated token count (non-ASCII = 1 token each) fits the limit."""
    while approx_tokens(text) > limit and len(text) > 50:
        text = text[: int(len(text) * 0.85)]
    return text
