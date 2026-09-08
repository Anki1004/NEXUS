"""Resolve the best locally-installed Ollama model for each role.

NEXUS uses local Ollama models as a fully-offline fallback when every cloud
provider is rate-limited or its key has failed. This module queries the local
Ollama server once (``/api/tags``), caches the installed model tags, and picks
the most capable installed model for a given role (chat / complex reasoning /
vision / code / embeddings) from a preference list.

This makes the fallback resilient to whatever the user has pulled: if a preferred
model isn't installed, the next-best installed one is chosen automatically.
"""
from __future__ import annotations

import requests

from core.logger import get_logger
from config.settings import settings

log = get_logger(__name__)

# Preference order per role. Matched as substrings against installed tag names,
# so "qwen3" matches "qwen3:14b". Ordered best -> acceptable. Local models are
# preferred (offline). The cloud-routed tags (glm-5:cloud, minimax-m2.5:cloud)
# were both retired by Ollama in July 2026 and answer 410 Gone, so they are no
# longer listed; qwen3:4b is the small local model pulled 2026-09-08 so the
# "qwen3" entry always has something to match.
_PREFS = {
    "chat": [
        "qwen3:14b", "qwen3:8b", "qwen3", "mistral-nemo", "command-r", "gemma3",
        "phi4:latest", "phi4", "llama3.1", "llama3",
    ],
    "complex": [
        "deepseek-r1", "phi4-reasoning", "qwen3:14b", "qwen3:8b", "command-r",
        "qwen3", "mixtral", "llama3.1",
    ],
    "vision": [
        "qwen2.5vl", "qwen3-vl", "gemma3", "llava", "minicpm-v", "moondream",
    ],
    "code": [
        "qwen2.5-coder", "qwen3-coder", "deepseek-coder", "codellama",
        "qwen3:14b", "qwen3",
    ],
    "embed": [
        "nomic-embed-text", "mxbai-embed", "bge-", "all-minilm", "snowflake",
    ],
}

# Ollama /api/show capability required for each role.
_NEED = {
    "chat": "completion", "complex": "completion", "code": "completion",
    "vision": "vision", "embed": "embedding",
}

_DEFAULTS = {
    "chat": "llama3.1",
    "complex": "llama3.1",
    "vision": "llava:7b",
    "code": "qwen2.5-coder:14b",
    "embed": "nomic-embed-text",
}

_cache: dict = {"models": None}
_caps_cache: dict = {}


def _capabilities(name: str) -> list[str]:
    """Return a model's Ollama capabilities (e.g. completion/vision/embedding)."""
    if name in _caps_cache:
        return _caps_cache[name]
    caps: list[str] = []
    try:
        host = settings.OLLAMA_HOST.rstrip("/")
        r = requests.post(host + "/api/show", json={"model": name}, timeout=15)
        if r.ok:
            caps = r.json().get("capabilities", []) or []
    except Exception as e:  # noqa: BLE001
        log.debug("capabilities(%s) failed: %s", name, e)
    _caps_cache[name] = caps
    return caps


def available_models(refresh: bool = False) -> list[str]:
    """Return installed Ollama model tags (cached). [] if Ollama is unreachable."""
    if _cache["models"] is not None and not refresh:
        return _cache["models"]
    models: list[str] = []
    try:
        host = settings.OLLAMA_HOST.rstrip("/")
        r = requests.get(host + "/api/tags", timeout=4)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        if models:
            log.info("Ollama models available locally: %s", ", ".join(models))
    except Exception as e:  # noqa: BLE001
        log.debug("Ollama not reachable for model list: %s", e)
        models = []
    _cache["models"] = models
    return models


def _capable(name: str, role: str) -> bool:
    """True if ``name`` actually advertises the capability this role needs.

    Models with empty capabilities (broken/partial pulls that Ollama can't chat
    with) are treated as NOT capable, so the resolver skips them instead of
    looping on '... does not support chat' 400s.
    """
    need = _NEED.get(role, "completion")
    return need in _capabilities(name)


def pick(role: str, override: str = "") -> str:
    """Best WORKING installed model for ``role``.

    Honors a valid+capable override, then walks the preference list choosing the
    first installed model that advertises the needed capability, then any capable
    model, then a default name as a last resort.
    """
    models = available_models()

    def find(tag):
        return next((m for m in models if tag == m or tag in m), "")

    # Honor an explicit override only if installed AND capable.
    if override:
        m = find(override)
        if m and _capable(m, role):
            return m

    # Preferred models that are installed AND capable.
    for pref in _PREFS.get(role, []):
        for m in models:
            if pref in m and _capable(m, role):
                return m

    # Any installed model that advertises the capability.
    for m in models:
        if _capable(m, role):
            return m

    # Nothing usable: fall back to override / default name (may still fail, but try).
    if override:
        return override
    return _DEFAULTS.get(role, "llama3.1")


def has_ollama() -> bool:
    """True if the local Ollama server has at least one model installed."""
    return bool(available_models())
