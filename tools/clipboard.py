"""Clipboard tools for NEXUS v5 (Windows).

Exposes three voice-friendly tools to the LLM:

- ``copy_text``        : copy a piece of text to the system clipboard.
- ``get_clipboard``    : read whatever is currently on the clipboard.
- ``clipboard_history``: recall the last N things NEXUS copied.

A module-level, capped history list records every successful ``copy_text`` so
the user can ask "what did I copy earlier?". History lives only in memory for
the current session.

Backed by :mod:`pyperclip` (cross-platform; uses the native Windows clipboard).
"""
from __future__ import annotations

from collections import deque

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

try:
    import pyperclip
except Exception as _e:  # pragma: no cover - degrade gracefully if missing
    pyperclip = None
    log.warning("pyperclip unavailable; clipboard tools will be limited: %s", _e)

# Module-level, capped clipboard history (most-recent first).
_MAX_HISTORY = 50
_history: deque[str] = deque(maxlen=_MAX_HISTORY)


def _preview(text: str, limit: int = 60) -> str:
    """Return a short, single-line preview of ``text`` for speaking."""
    clean = " ".join(str(text).split())
    if len(clean) > limit:
        return clean[: limit - 1].rstrip() + "…"
    return clean


@tool(
    name="copy_text",
    description=(
        "Copy a piece of text to the Windows clipboard so it can be pasted "
        "elsewhere. Also records it in the clipboard history."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to place on the clipboard.",
            }
        },
        "required": ["text"],
    },
)
def copy_text(text):
    try:
        if pyperclip is None:
            return "Sorry, clipboard support isn't available on this machine."
        if text is None:
            return "There's nothing to copy."
        text = str(text)
        if not text.strip():
            return "There's nothing to copy."
        pyperclip.copy(text)
        _history.appendleft(text)
        log.info("Copied %d chars to clipboard.", len(text))
        return f"Copied to clipboard: {_preview(text)}"
    except Exception as e:
        log.error("copy_text failed: %s", e)
        return "Sorry, I couldn't copy that to the clipboard."


@tool(
    name="get_clipboard",
    description="Read the text currently on the Windows clipboard.",
    parameters={"type": "object", "properties": {}},
)
def get_clipboard():
    try:
        if pyperclip is None:
            return "Sorry, clipboard support isn't available on this machine."
        current = pyperclip.paste()
        if not current or not str(current).strip():
            return "The clipboard is empty."
        return f"The clipboard has: {_preview(current, 200)}"
    except Exception as e:
        log.error("get_clipboard failed: %s", e)
        return "Sorry, I couldn't read the clipboard."


@tool(
    name="clipboard_history",
    description=(
        "Recall the most recent items copied to the clipboard during this "
        "session, newest first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "n": {
                "type": "integer",
                "description": "How many recent items to recall (default 10).",
            }
        },
        "required": [],
    },
)
def clipboard_history(n=10):
    try:
        try:
            count = int(n)
        except (TypeError, ValueError):
            count = 10
        if count <= 0:
            count = 10
        if not _history:
            return "Your clipboard history is empty so far."
        items = list(_history)[:count]
        lines = [f"{i}. {_preview(item)}" for i, item in enumerate(items, 1)]
        header = (
            f"Here are your last {len(lines)} copied items: "
            if len(lines) > 1
            else "Your most recent copied item: "
        )
        return header + "; ".join(lines)
    except Exception as e:
        log.error("clipboard_history failed: %s", e)
        return "Sorry, I couldn't get your clipboard history."
