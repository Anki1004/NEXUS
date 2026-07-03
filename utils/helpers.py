"""Small shared utilities for NEXUS v5.

JSON load/save with safe defaults, a friendly timestamp, a daemon-thread spawner,
and a contacts loader.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from core.logger import get_logger

log = get_logger(__name__)


def load_json(path, default=None):
    """Load JSON from ``path``; return ``default`` on any error."""
    try:
        p = Path(path)
        if not p.exists():
            return default
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as e:  # noqa: BLE001
        log.warning("load_json(%s) failed: %s", path, e)
        return default


def save_json(path, obj) -> bool:
    """Write ``obj`` as pretty JSON to ``path`` (atomic-ish). Returns success."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
        tmp.replace(p)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("save_json(%s) failed: %s", path, e)
        return False


def human_time() -> str:
    """Return a friendly local time string, e.g. 'Thursday, 25 June 2026, 02:41 PM'."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def nexus_dir(sub: str = "") -> Path:
    """Return (creating) the single NEXUS output folder on the Desktop, optionally
    a named subfolder. So everything NEXUS builds lives under Desktop\\NEXUS\\...
    (Projects / Sites / Apps / Research / Documents / Posters / Inbox) instead of
    scattering across the Desktop. Falls back to the home dir if no Desktop."""
    base = Path.home() / "Desktop"
    try:
        if not base.is_dir():
            base = Path.home()
    except Exception:  # noqa: BLE001
        base = Path.home()
    d = (base / "NEXUS" / sub) if sub else (base / "NEXUS")
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        pass
    return d


def safe_thread(fn, *args, **kwargs) -> threading.Thread:
    """Run ``fn(*args, **kwargs)`` in a daemon thread that never crashes the app."""

    def _wrapped():
        try:
            fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            log.error("Thread %s crashed: %s", getattr(fn, "__name__", fn), e)

    t = threading.Thread(target=_wrapped, daemon=True)
    t.start()
    return t


def load_contacts(data_dir) -> dict:
    """Load ``data/contacts.json`` as {name: number}; {} if absent/invalid."""
    data = load_json(Path(data_dir) / "contacts.json", {})
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    return {}
