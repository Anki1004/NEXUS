"""Multi-provider LLM router for NEXUS v5.

``LLMRouter.chat(...)`` tries providers in a task-dependent order, skipping any
provider without a configured key. Multi-key providers rotate keys round-robin
and retry the next key on error before falling through to the next provider.
Returns the normalized ``{"content", "tool_calls"}`` dict from
``core.providers``. On total failure returns a friendly fallback message.
"""
from __future__ import annotations

import json

import re
import time

from core.logger import get_logger
from core import providers
from core import ollama_models
from config.settings import settings

log = get_logger(__name__)


def _redact(s: str) -> str:
    """Scrub API keys / bearer tokens out of text before it is logged.

    Defense-in-depth: even though no provider should put a secret in an error
    string, a rate-limited (429/403) free-tier key can surface in an HTTPError
    URL or header echo. Logs are routinely zipped/shared, so never write a key.
    """
    s = re.sub(r"(?i)(key=)[\w\-.]+", r"\1***", s)
    s = re.sub(r"(?i)(x-goog-api-key[\"\s:=]+)[\w\-.]+", r"\1***", s)
    s = re.sub(r"(?i)(Bearer\s+)[\w\-.]+", r"\1***", s)
    return s

# Cloud providers must answer quickly or we move on - a slow/unreachable cloud
# endpoint should NOT make the whole request hang. Ollama runs locally but may
# need to cold-load a multi-GB model into VRAM, so it gets a longer budget.
_CLOUD_TIMEOUT = 30
_OLLAMA_TIMEOUT = 120

# Groq's API rejects requests carrying more than 128 tool definitions.
_GROQ_MAX_TOOLS = 128

# NVIDIA NIM retires hosted models over time; a model that 404s wastes a chain
# slot. Map known-dead names to a currently-hosted equivalent so the provider
# keeps working without editing .env.
# Verified 2026-09-08 against /v1/models + a live tool-call probe:
#   normal  -> nvidia/nemotron-3.5-lightning-30b-a3b (2.5 s, tool calls OK)
#   complex -> nvidia/nemotron-3-super-120b-a12b     (3.2 s, tool calls OK)
#   vision  -> meta/llama-3.2-11b-vision-instruct     (1.0 s; the 90b variant
#              times out on a cold start)
# Dead: every meta/llama-3.x text model (410 Gone), mistral-large-3-675b,
# gemma-2-*, llama-3.1-405b, nemotron-ultra-253b (listed but 404s).
_NVIDIA_DEAD_MODELS = {
    "google/gemma-2-27b-it",
    "google/gemma-2-9b-it",
    "mistralai/mistral-small-24b-instruct",
    "mistralai/mistral-large-3-675b-instruct-2512",
    "meta/llama-3.3-70b-instruct",
    "meta/llama-3.1-405b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-8b-instruct",
    "nvidia/llama-3.1-nemotron-ultra-253b-v1",
}
_NVIDIA_NORMAL_DEFAULT = "nvidia/nemotron-3.5-lightning-30b-a3b"
_NVIDIA_COMPLEX_DEFAULT = "nvidia/nemotron-3-super-120b-a12b"

# Same story for the other hosted providers (all verified 2026-09-08):
#   groq      llama-3.3-70b-versatile is gone (404); openai/gpt-oss-120b answers
#             tool calls in <1 s. It is a reasoning model, so reasoning_effort is
#             pinned low or the thinking eats the completion budget.
#   openrouter meta-llama/llama-3.3-70b-instruct:free is no longer free (404);
#             nvidia/nemotron-3.5-lightning:free answers tool calls; the gemma-4
#             :free models are permanently 429 on the free tier.
#   github    models.inference.ai.azure.com no longer resolves and the new
#             models.github.ai endpoint returns 410 Gone for both the catalog
#             and chat -> the GitHub Models free API is retired; kept last.
_GROQ_MODEL = "openai/gpt-oss-120b"
_GROQ_EXTRA_BODY = {"reasoning_effort": "low"}
# Groq also rejects large request BODIES (413 Payload Too Large), not just >128
# tools. Measured 2026-09-08 with the real registry: 50 selected tools (28 KB
# of JSON) succeed, 66 tools (37 KB) fail. The brain's select_specs() can hand
# over 60+ tools for a broad query, so trim by bytes, keeping the most relevant
# (they arrive relevance-ordered).
_GROQ_TOOL_BYTES = 24000


def _trim_tools_for_groq(tools):
    """Keep the leading tools whose JSON fits Groq's request-body limit."""
    if not tools:
        return tools
    kept, used = [], 2
    for t in tools[:_GROQ_MAX_TOOLS]:
        size = len(json.dumps(t)) + 1
        if used + size > _GROQ_TOOL_BYTES:
            break
        kept.append(t)
        used += size
    return kept
_OPENROUTER_DEFAULT = "nvidia/nemotron-3.5-lightning:free"
_OPENROUTER_DEAD_MODELS = {
    "meta-llama/llama-3.3-70b-instruct:free",
    "meta-llama/llama-3.1-70b-instruct:free",
    "meta-llama/llama-3.1-8b-instruct:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
}
_GITHUB_BASE_URL = "https://models.github.ai/inference"
_GITHUB_MODEL = "openai/gpt-4o-mini"


def _nvidia_model(configured: str | None, default: str) -> str:
    """Return a usable NVIDIA model, healing empty/retired model names."""
    if not configured or configured in _NVIDIA_DEAD_MODELS:
        return default
    return configured


def _openrouter_model(configured: str | None) -> str:
    """Return a usable OpenRouter model, healing empty/retired model names."""
    if not configured or configured in _OPENROUTER_DEAD_MODELS:
        return _OPENROUTER_DEFAULT
    return configured


class LLMRouter:
    """Routes chat requests across configured AI providers with fallback."""

    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        # Round-robin cursors for multi-key providers.
        self._rr: dict[str, int] = {}
        # Providers whose credentials were rejected (401/403) this session; we
        # stop retrying them so a dead key doesn't add latency to every request.
        # Cleared on restart, so it auto-recovers once the key is fixed.
        self._dead: set[str] = set()
        # Per-key 429 cooldowns: key string -> monotonic time it may be used
        # again. A just-throttled key is skipped on the next request so the
        # round-robin doesn't immediately re-hammer it.
        self._cooldown: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        task: str = "normal",
        want_vision: bool = False,
        images: list[str] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> dict:
        chain = self._build_chain(task, want_vision, bool(images))
        if not chain:
            log.error("No AI providers are configured (no API keys).")
            return {
                "content": "I'm having trouble reaching my AI providers right now.",
                "tool_calls": [],
            }

        last_err: Exception | None = None
        saw_empty = False
        for provider in chain:
            try:
                result = self._dispatch(
                    provider, messages, tools, images, temperature, max_tokens
                )
                if result is not None and (
                    result.get("content") or result.get("tool_calls")
                ):
                    log.debug("LLM served by provider: %s", provider)
                    return result
                # HTTP-200 but the model returned nothing useful (no text and
                # no tool call). Treat it as a soft failure and try the next
                # provider rather than handing the brain a blank reply.
                if result is not None:
                    saw_empty = True
                    log.warning(
                        "Provider '%s' returned an empty response - trying next.",
                        provider,
                    )
                continue
            except Exception as e:  # noqa: BLE001
                last_err = e
                if self._is_auth_error(e):
                    self._dead.add(provider)
                    log.warning(
                        "Provider '%s' rejected the credentials (401/403) - "
                        "disabling it for this session. Fix the key and restart "
                        "to re-enable.", provider,
                    )
                else:
                    log.warning("Provider '%s' failed: %s", provider, e)
                continue

        if last_err is not None:
            log.error("All providers failed. Last error: %s", last_err)
        elif saw_empty:
            log.error("All providers returned empty responses.")
        return {
            "content": "I'm having trouble reaching my AI providers right now. "
            "Please try again in a moment.",
            "tool_calls": [],
        }

    # ------------------------------------------------------------------ #
    # Provider ordering
    # ------------------------------------------------------------------ #
    def _build_chain(self, task: str, want_vision: bool, has_images: bool) -> list[str]:
        c = self.cfg
        chain: list[str] = []

        # Order = what actually answers, fastest first (re-measured 2026-09-08
        # with a live tool-call probe through core.providers):
        #   groq gpt-oss-120b 0.8 s, nvidia nemotron 2.5-3.2 s, gemini 2.5-flash
        #   ~1 s, openrouter nemotron:free ~4 s. cerebras now answers 402
        #   (free credit exhausted) and github's free API is 410 Gone, so both
        #   sit at the very end where they cost nothing unless everything else
        #   is down. groq HARD-CAPS at 128 tools (trimmed in _dispatch) and its
        #   free TPM is tight, which is exactly what the failover is for.
        # ollama is the always-available local last resort.
        if want_vision or has_images:
            candidates = ["nvidia_vision", "gemini", "ollama_vision"]
        elif task == "complex":
            candidates = [
                "groq", "nvidia_complex", "gemini", "glm", "openrouter",
                "nvidia_normal", "cerebras", "github",
                "ollama_complex", "ollama",
            ]
        elif task == "fast":
            # No tools + short prompt -> lead with the lowest-latency providers.
            candidates = [
                "groq", "gemini", "nvidia_normal", "openrouter", "cerebras",
                "github", "ollama",
            ]
        else:  # normal
            candidates = [
                "groq", "nvidia_normal", "gemini", "glm", "openrouter",
                "cerebras", "github", "ollama",
            ]

        for p in candidates:
            if p in self._dead:
                continue
            if self._has_keys(p):
                chain.append(p)
        return chain

    def _has_keys(self, provider: str) -> bool:
        c = self.cfg
        return {
            "groq": bool(c.GROQ_API_KEYS),
            "gemini": bool(c.GEMINI_API_KEYS),
            "glm": bool(c.GLM_API_KEYS),
            "cerebras": bool(c.CEREBRAS_API_KEY),
            "openrouter": bool(c.OPENROUTER_API_KEY),
            "github": bool(c.GITHUB_TOKEN),
            "nvidia_normal": bool(c.NVIDIA_KEYS_NORMAL),
            "nvidia_complex": bool(c.NVIDIA_KEYS_COMPLEX or c.NVIDIA_KEYS_NORMAL),
            "nvidia_vision": bool(c.NVIDIA_KEYS_VISION),
            "ollama": True,         # local, assume reachable; failure falls through
            "ollama_complex": True,
            "ollama_vision": True,
        }.get(provider, False)

    @staticmethod
    def _is_auth_error(e) -> bool:
        """True when an exception represents an auth rejection (401/403)."""
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None)
        if code in (401, 403):
            return True
        text = str(e).lower()
        return "401" in text or "403" in text or "unauthorized" in text

    @staticmethod
    def _is_rate_limit(e) -> bool:
        """True when an exception represents a rate-limit / overload (429/503)."""
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None)
        if code in (429, 503):
            return True
        t = str(e).lower()
        return "429" in t or "too many requests" in t or "rate limit" in t

    @staticmethod
    def _retry_after(e, cap: float = 2.0) -> float:
        """Honor a small Retry-After header, capped so we still fail fast."""
        resp = getattr(e, "response", None)
        ra = (getattr(resp, "headers", {}) or {}).get("Retry-After")
        try:
            return min(float(ra), cap) if ra is not None else 0.0
        except Exception:
            return 0.0

    # Per-request total added backoff is bounded so a fully-throttled request
    # still fails fast instead of stacking sleeps across keys/providers.
    _COOLDOWN_SECS = 25.0
    _MAX_BACKOFF_BUDGET = 2.5

    def _next_key(self, name: str, keys: list[str]) -> int:
        """Advance & return the round-robin start index for a key list."""
        idx = self._rr.get(name, 0) % len(keys)
        self._rr[name] = idx + 1
        return idx

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #
    def _dispatch(self, provider, messages, tools, images, temperature, max_tokens):
        c = self.cfg
        if provider == "groq":
            # Groq rejects requests with more than 128 tools (and its free-tier
            # TPM is tight), so trim to stay under the hard limit.
            groq_tools = _trim_tools_for_groq(tools)
            return self._rotate(
                "groq", c.GROQ_API_KEYS,
                base_url="https://api.groq.com/openai/v1",
                model=_GROQ_MODEL,
                messages=messages, tools=groq_tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                extra_body=_GROQ_EXTRA_BODY,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "gemini":
            return self._rotate_gemini(
                c.GEMINI_API_KEYS, model="gemini-2.5-flash",
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "glm":
            # Zhipu AI / Z.ai - OpenAI-compatible, free-tier "flash" models.
            return self._rotate(
                "glm", c.GLM_API_KEYS,
                base_url=c.GLM_BASE_URL,
                model=c.GLM_MODEL or "glm-4.5-flash",
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "cerebras":
            return providers.call_openai_compatible(
                "https://api.cerebras.ai/v1", c.CEREBRAS_API_KEY,
                model="gpt-oss-120b", messages=messages, tools=tools,
                images=images, max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "openrouter":
            return providers.call_openai_compatible(
                "https://openrouter.ai/api/v1", c.OPENROUTER_API_KEY,
                model=_openrouter_model(c.OPENROUTER_MODEL),
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                extra_headers={
                    "HTTP-Referer": "https://github.com/nexus-v5",
                    "X-Title": "NEXUS v5",
                },
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "github":
            return providers.call_openai_compatible(
                _GITHUB_BASE_URL, c.GITHUB_TOKEN,
                model=_GITHUB_MODEL, messages=messages, tools=tools,
                images=images, max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "nvidia_normal":
            return self._rotate(
                "nvidia_normal", c.NVIDIA_KEYS_NORMAL,
                base_url="https://integrate.api.nvidia.com/v1",
                model=_nvidia_model(c.NVIDIA_MODEL_NORMAL, _NVIDIA_NORMAL_DEFAULT),
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "nvidia_complex":
            keys = c.NVIDIA_KEYS_COMPLEX or c.NVIDIA_KEYS_NORMAL
            return self._rotate(
                "nvidia_complex", keys,
                base_url="https://integrate.api.nvidia.com/v1",
                model=_nvidia_model(c.NVIDIA_MODEL_COMPLEX, _NVIDIA_COMPLEX_DEFAULT),
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "nvidia_vision":
            return self._rotate(
                "nvidia_vision", c.NVIDIA_KEYS_VISION,
                base_url="https://integrate.api.nvidia.com/v1",
                model=c.NVIDIA_MODEL_VISION or "meta/llama-3.2-90b-vision-instruct",
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_CLOUD_TIMEOUT,
            )

        if provider == "ollama":
            return providers.call_openai_compatible(
                c.OLLAMA_HOST.rstrip("/") + "/v1", api_key="ollama",
                model=ollama_models.pick("chat"),
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_OLLAMA_TIMEOUT,
            )

        if provider == "ollama_complex":
            return providers.call_openai_compatible(
                c.OLLAMA_HOST.rstrip("/") + "/v1", api_key="ollama",
                model=ollama_models.pick("complex"),
                messages=messages, tools=tools, images=images,
                max_tokens=max(max_tokens, 2048), temperature=temperature,
                timeout=_OLLAMA_TIMEOUT,
            )

        if provider == "ollama_vision":
            return providers.call_openai_compatible(
                c.OLLAMA_HOST.rstrip("/") + "/v1", api_key="ollama",
                model=ollama_models.pick("vision", c.OLLAMA_VISION_MODEL),
                messages=messages, tools=tools, images=images,
                max_tokens=max_tokens, temperature=temperature,
                timeout=_OLLAMA_TIMEOUT,
            )

        raise ValueError(f"Unknown provider: {provider}")

    # --- multi-key rotation helpers ----------------------------------- #
    def _rotate(self, name, keys, *, base_url, model, messages, tools, images,
                max_tokens, temperature, timeout=_CLOUD_TIMEOUT, extra_body=None):
        if not keys:
            raise RuntimeError(f"{name}: no keys configured")
        start = self._next_key(name, keys)
        last_err = None
        budget = self._MAX_BACKOFF_BUDGET
        for off in range(len(keys)):
            idx = (start + off) % len(keys)
            key = keys[idx]
            # Skip a key that 429'd recently so we don't re-hammer a throttled
            # key (the round-robin would otherwise return straight to it).
            if self._cooldown.get(key, 0.0) > time.monotonic():
                continue
            try:
                return providers.call_openai_compatible(
                    base_url, key, model=model, messages=messages, tools=tools,
                    images=images, max_tokens=max_tokens, temperature=temperature,
                    timeout=timeout, extra_body=extra_body,
                )
            except Exception as e:  # noqa: BLE001
                last_err = e
                log.warning("%s key #%d failed: %s", name, idx, _redact(str(e)))
                if self._is_rate_limit(e):
                    self._cooldown[key] = time.monotonic() + self._COOLDOWN_SECS
                    nap = min(self._retry_after(e, cap=1.0), budget)
                    if nap > 0:
                        time.sleep(nap)
                        budget -= nap
        raise last_err if last_err else RuntimeError(f"{name}: all keys failed")

    def _rotate_gemini(self, keys, *, model, messages, tools, images,
                       max_tokens, temperature, timeout=_CLOUD_TIMEOUT):
        if not keys:
            raise RuntimeError("gemini: no keys configured")
        start = self._next_key("gemini", keys)
        last_err = None
        budget = self._MAX_BACKOFF_BUDGET
        for off in range(len(keys)):
            idx = (start + off) % len(keys)
            key = keys[idx]
            # Skip a key that 429'd recently (Gemini free tier rate-limits a lot).
            if self._cooldown.get(key, 0.0) > time.monotonic():
                continue
            try:
                return providers.call_gemini(
                    messages, tools=tools, model=model, api_key=key, images=images,
                    max_tokens=max_tokens, temperature=temperature, timeout=timeout,
                )
            except Exception as e:  # noqa: BLE001
                last_err = e
                log.warning("gemini key #%d failed: %s", idx, _redact(str(e)))
                if self._is_rate_limit(e):
                    self._cooldown[key] = time.monotonic() + self._COOLDOWN_SECS
                    nap = min(self._retry_after(e, cap=1.0), budget)
                    if nap > 0:
                        time.sleep(nap)
                        budget -= nap
        raise last_err if last_err else RuntimeError("gemini: all keys failed")
