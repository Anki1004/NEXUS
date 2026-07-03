"""Visual asset helpers for NEXUS beautiful documents.

Fetches topic-relevant images and returns them as base64 data URIs so they can
be embedded directly into HTML (guaranteeing they're present when headless
Chrome renders to PDF/PNG - no network-timing races).

Primary source: Pollinations AI (free, no API key, prompt-driven, ~2s).
Fallback: Picsum (random photo). On total failure returns None and callers use
a CSS gradient instead, so output is always attractive.
"""
from __future__ import annotations

import base64
import threading
import urllib.parse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import requests

from core.logger import get_logger

log = get_logger(__name__)

_TIMEOUT = 30
# Bounded LRU-ish cache of successful data URIs. fetch_many drives this from up
# to 6 worker threads, so guard reads/inserts/eviction with a lock.
_CACHE_MAX = 128
_cache: "OrderedDict[str, str]" = OrderedDict()
_cache_lock = threading.Lock()


def _pollinations_url(prompt: str, w: int, h: int, seed: int = 0) -> str:
    p = urllib.parse.quote(prompt.strip()[:200])
    return (
        f"https://image.pollinations.ai/prompt/{p}"
        f"?width={w}&height={h}&nologo=true&model=flux&seed={seed}"
    )


def fetch_image_data_uri(prompt: str, w: int = 1280, h: int = 720, seed: int = 0) -> str | None:
    """Return a base64 data URI for a topic image, or None on failure (cached)."""
    key = f"{prompt}|{w}x{h}|{seed}"
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    data = None
    # 1) Pollinations (prompt-relevant, AI-generated)
    try:
        r = requests.get(_pollinations_url(prompt, w, h, seed), timeout=_TIMEOUT)
        if r.ok and r.content and "image" in r.headers.get("content-type", ""):
            data = r.content
    except Exception as e:  # noqa: BLE001
        log.debug("pollinations fetch failed for %r: %s", prompt, e)
    # 2) Picsum fallback (random but pleasant)
    if data is None:
        try:
            r = requests.get(f"https://picsum.photos/{w}/{h}", timeout=_TIMEOUT)
            if r.ok and r.content:
                data = r.content
        except Exception as e:  # noqa: BLE001
            log.debug("picsum fallback failed: %s", e)
    uri = None
    if data:
        try:
            uri = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        except Exception:  # noqa: BLE001
            uri = None
    # Only cache successes so a transient outage is retried next time. Bound the
    # cache by evicting the oldest entries once it grows past _CACHE_MAX.
    if uri is not None:
        with _cache_lock:
            _cache[key] = uri
            _cache.move_to_end(key)
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
    return uri


def fetch_many(prompts: list[tuple[str, int, int]]) -> list[str | None]:
    """Fetch several images concurrently. Each item is (prompt, w, h)."""
    if not prompts:
        return []
    try:
        with ThreadPoolExecutor(max_workers=min(6, len(prompts))) as ex:
            return list(ex.map(lambda t: fetch_image_data_uri(t[0], t[1], t[2]), prompts))
    except Exception as e:  # noqa: BLE001
        log.warning("fetch_many failed, falling back to serial: %s", e)
        return [fetch_image_data_uri(p, w, h) for (p, w, h) in prompts]
