"""Low-level provider adapters for NEXUS v5.

Each adapter talks to one LLM provider over plain HTTP (``requests``) and returns
a NORMALIZED dict::

    {"content": str | None, "tool_calls": [{"id", "name", "arguments"}, ...]}

Adapters RAISE on HTTP / parse errors so the router can rotate keys and fall
back to other providers.

Helpers convert our generic message list (roles: system/user/assistant/tool)
and OpenAI-style tool specs into each provider's wire format, and convert each
provider's tool-call representation back into the normalized shape.
"""
from __future__ import annotations

import json
import re

import requests

from core.logger import get_logger

log = get_logger(__name__)

DEFAULT_TIMEOUT = 90

# Local reasoning models (deepseek-r1, qwen3, ...) emit their chain-of-thought
# inline inside <think>...</think> tags. Strip it so spoken replies stay clean.
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def _strip_think(text):
    """Remove <think>...</think> reasoning blocks from model output."""
    if not text:
        return text
    cleaned = _THINK_RE.sub("", text).strip()
    return cleaned or text  # if that removed everything, keep the original


# ===========================================================================
# Shared helpers
# ===========================================================================
def _coerce_args(raw) -> dict:
    """Coerce a tool-call ``arguments`` payload into a dict."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            return {}
    return {}


def _image_data_url(img: str) -> str:
    """Return a data URL for an image given a path or an existing data/HTTP URL."""
    if img.startswith("data:") or img.startswith("http://") or img.startswith("https://"):
        return img
    import base64
    import mimetypes

    mime = mimetypes.guess_type(img)[0] or "image/png"
    with open(img, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _image_b64_parts(img: str):
    """Return (mime, base64_str) for Anthropic / Gemini inline images."""
    import base64
    import mimetypes

    if img.startswith("data:"):
        header, _, data = img.partition(",")
        mime = header[5:].split(";")[0] or "image/png"
        return mime, data
    mime = mimetypes.guess_type(img)[0] or "image/png"
    with open(img, "rb") as fh:
        return mime, base64.b64encode(fh.read()).decode("ascii")


# ===========================================================================
# OpenAI-compatible (Groq, OpenRouter, Cerebras, NVIDIA, GitHub Models, Ollama)
# ===========================================================================
def _to_openai_messages(messages: list[dict], images: list[str] | None) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id") or m.get("id") or "",
                    "name": m.get("name", ""),
                    "content": str(m.get("content", "")),
                }
            )
            continue
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tcs.append(
                    {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("arguments", {})),
                        },
                    }
                )
            out.append(
                {"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs}
            )
            continue
        out.append({"role": role, "content": str(m.get("content", ""))})

    # Attach images to the last user message as a multimodal content array.
    if images:
        for i in range(len(out) - 1, -1, -1):
            if out[i]["role"] == "user":
                text = out[i]["content"]
                parts = [{"type": "text", "text": text}]
                for img in images:
                    try:
                        parts.append(
                            {"type": "image_url",
                             "image_url": {"url": _image_data_url(img)}}
                        )
                    except Exception as e:
                        log.warning("Skipping image %s: %s", img, e)
                out[i]["content"] = parts
                break
    return out


def call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    images: list[str] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    extra_headers: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    extra_body: dict | None = None,
) -> dict:
    """Call any OpenAI-compatible /chat/completions endpoint.

    ``extra_body`` merges provider-specific fields into the request (for
    example Groq's ``reasoning_effort`` for gpt-oss models).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    payload: dict = {
        "model": model,
        "messages": _to_openai_messages(messages, images),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra_body:
        payload.update(extra_body)

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    content = msg.get("content")
    if isinstance(content, list):  # some servers return content parts
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict)
        ) or None
    content = _strip_think(content)

    tool_calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {}) or {}
        tool_calls.append(
            {
                "id": tc.get("id", ""),
                "name": fn.get("name", ""),
                "arguments": _coerce_args(fn.get("arguments")),
            }
        )
    return {"content": content, "tool_calls": tool_calls}


# ===========================================================================
# Anthropic (Claude) - Messages REST
# ===========================================================================
def _to_anthropic(messages: list[dict], images: list[str] | None):
    system_parts: list[str] = []
    conv: list[dict] = []

    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            system_parts.append(str(m.get("content", "")))
            continue
        if role == "tool":
            conv.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id") or m.get("id") or "",
                            "content": str(m.get("content", "")),
                        }
                    ],
                }
            )
            continue
        if role == "assistant" and m.get("tool_calls"):
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in m["tool_calls"]:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": tc.get("name", ""),
                        "input": tc.get("arguments", {}),
                    }
                )
            conv.append({"role": "assistant", "content": blocks})
            continue
        conv.append({"role": role, "content": str(m.get("content", ""))})

    # Attach images to last user message.
    if images:
        for i in range(len(conv) - 1, -1, -1):
            if conv[i]["role"] == "user":
                text = conv[i]["content"]
                parts: list[dict] = []
                if isinstance(text, str):
                    parts.append({"type": "text", "text": text})
                elif isinstance(text, list):
                    parts.extend(text)
                for img in images:
                    try:
                        mime, b64 = _image_b64_parts(img)
                        parts.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": mime,
                                    "data": b64,
                                },
                            }
                        )
                    except Exception as e:
                        log.warning("Skipping image %s: %s", img, e)
                conv[i]["content"] = parts
                break

    return "\n".join([s for s in system_parts if s]), conv


def call_anthropic(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    api_key: str = "",
    images: list[str] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> dict:
    """Call the Anthropic Messages API."""
    model = model or "claude-3-5-sonnet-latest"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    system, conv = _to_anthropic(messages, images)
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": conv,
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            }
            for t in tools
        ]

    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers,
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()

    content_text = []
    tool_calls = []
    for block in data.get("content", []) or []:
        btype = block.get("type")
        if btype == "text":
            content_text.append(block.get("text", ""))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "arguments": _coerce_args(block.get("input")),
                }
            )
    content = "".join(content_text) or None
    return {"content": content, "tool_calls": tool_calls}


# ===========================================================================
# Google Gemini - Generative Language REST
# ===========================================================================
def _to_gemini(messages: list[dict], images: list[str] | None):
    system_parts: list[str] = []
    contents: list[dict] = []

    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            system_parts.append(str(m.get("content", "")))
            continue
        if role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": m.get("name", ""),
                                "response": {"result": str(m.get("content", ""))},
                            }
                        }
                    ],
                }
            )
            continue
        g_role = "model" if role == "assistant" else "user"
        if role == "assistant" and m.get("tool_calls"):
            parts = []
            if m.get("content"):
                parts.append({"text": str(m["content"])})
            for tc in m["tool_calls"]:
                parts.append(
                    {"functionCall": {"name": tc.get("name", ""),
                                      "args": tc.get("arguments", {})}}
                )
            contents.append({"role": "model", "parts": parts})
            continue
        contents.append({"role": g_role, "parts": [{"text": str(m.get("content", ""))}]})

    if images:
        for i in range(len(contents) - 1, -1, -1):
            if contents[i]["role"] == "user":
                for img in images:
                    try:
                        mime, b64 = _image_b64_parts(img)
                        contents[i]["parts"].append(
                            {"inlineData": {"mimeType": mime, "data": b64}}
                        )
                    except Exception as e:
                        log.warning("Skipping image %s: %s", img, e)
                break

    return "\n".join([s for s in system_parts if s]), contents


def call_gemini(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    api_key: str = "",
    images: list[str] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Call the Google Generative Language (Gemini) API."""
    model = model or "gemini-2.5-flash"
    # Send the key as a header (x-goog-api-key) instead of in the query string,
    # so it can never leak into an HTTPError's "...for url: ...?key=AIza..." text
    # (which gets logged on the very common 429/403 free-tier failures).
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    system, contents = _to_gemini(messages, images)
    payload: dict = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"].get("description", ""),
                        "parameters": t["function"].get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    }
                    for t in tools
                ]
            }
        ]

    resp = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        return {"content": None, "tool_calls": []}
    parts = (candidates[0].get("content") or {}).get("parts", []) or []

    content_text = []
    tool_calls = []
    for p in parts:
        if "text" in p:
            content_text.append(p["text"])
        elif "functionCall" in p:
            fc = p["functionCall"]
            tool_calls.append(
                {
                    "id": fc.get("name", ""),  # Gemini has no call id; use name
                    "name": fc.get("name", ""),
                    "arguments": _coerce_args(fc.get("args")),
                }
            )
    content = "".join(content_text) or None
    return {"content": content, "tool_calls": tool_calls}
