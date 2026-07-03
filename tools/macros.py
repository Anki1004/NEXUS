"""Macro tools for NEXUS v5.

A *macro* is a named, ordered list of steps. Each step is a small object of the
shape ``{"tool": "<registered tool name>", "arguments": {<kwargs>}}``. Macros let
the user bundle several existing tool calls under one name and replay them with a
single command - e.g. a "morning" macro that reads the weather, the news and the
calendar.

Tools exposed:

* ``save_macro``   - create or overwrite a macro from a JSON list of steps.
* ``run_macro``    - execute every step in order via ``registry.call`` and return
                     a combined spoken-friendly summary.
* ``list_macros``  - describe the macros that are saved.
* ``delete_macro`` - remove a saved macro.

Macros persist to ``data/macros.json`` (via ``utils.helpers``) so they survive a
restart. Every tool catches its own exceptions and returns a short string; a tool
never raises out into the agentic loop.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from core.registry import tool, registry
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# Serialise reads/writes of the on-disk macro store.
_LOCK = threading.RLock()

# Hard caps so a malformed/huge payload can never blow up storage or playback.
_MAX_STEPS = 50
_MAX_SUMMARY_CHARS = 1200


# --------------------------------------------------------------------------- #
# Storage location
# --------------------------------------------------------------------------- #
def _data_file() -> Path:
    """Resolve data/macros.json, preferring the live settings DATA_DIR."""
    try:
        data_dir = ctx.settings.DATA_DIR  # type: ignore[union-attr]
        if data_dir:
            return Path(data_dir) / "macros.json"
    except Exception:
        pass
    # Fallback: project_root/data/macros.json (this file lives in tools/).
    return Path(__file__).resolve().parent.parent / "data" / "macros.json"


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _load_all() -> dict:
    """Return the {name: [steps]} mapping from disk; {} on any problem."""
    from utils.helpers import load_json

    data = load_json(_data_file(), {})
    if not isinstance(data, dict):
        return {}
    # Keep only well-formed entries (name -> list of step dicts).
    clean: dict = {}
    for name, steps in data.items():
        if isinstance(name, str) and isinstance(steps, list):
            clean[name] = steps
    return clean


def _save_all(data: dict) -> bool:
    """Persist the whole {name: [steps]} mapping. Returns success."""
    from utils.helpers import save_json

    return save_json(_data_file(), data)


def _norm_name(name) -> str:
    """Normalise a macro name to a trimmed, lowercase key. '' if empty."""
    if name is None:
        return ""
    return str(name).strip().lower()


def _coerce_steps(steps_json):
    """Parse/validate ``steps_json`` into a list of clean step dicts.

    Accepts either a JSON string or an already-decoded list/dict. Returns
    ``(steps, error_message)`` where exactly one is truthy.
    """
    raw = steps_json
    if isinstance(raw, (str, bytes)):
        text = raw.decode() if isinstance(raw, bytes) else raw
        text = text.strip()
        if not text:
            return None, "No steps were provided."
        try:
            raw = json.loads(text)
        except Exception as e:  # noqa: BLE001
            log.error("save_macro bad JSON: %s", e)
            return None, "The steps must be valid JSON. Please check the format."

    # A single step object is allowed; wrap it into a list.
    if isinstance(raw, dict):
        raw = [raw]

    if not isinstance(raw, list):
        return None, "Steps must be a JSON list of {tool, arguments} objects."
    if not raw:
        return None, "The macro has no steps. Add at least one step."
    if len(raw) > _MAX_STEPS:
        return None, f"That's too many steps; the limit is {_MAX_STEPS}."

    clean: list = []
    for idx, step in enumerate(raw, start=1):
        if not isinstance(step, dict):
            return None, f"Step {idx} is not a valid object."
        tool_name = step.get("tool") or step.get("name")
        if not tool_name or not str(tool_name).strip():
            return None, f"Step {idx} is missing a tool name."
        args = step.get("arguments", step.get("args", {})) or {}
        if not isinstance(args, dict):
            return None, f"Step {idx} arguments must be an object."
        clean.append({"tool": str(tool_name).strip(), "arguments": args})

    return clean, ""


def _shorten(text: str, limit: int = 220) -> str:
    """Trim a step result to keep the combined summary spoken-friendly."""
    text = " ".join(str(text).split())
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "..."
    return text


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="save_macro",
    description=(
        "Save (or overwrite) a named macro: an ordered list of tool steps that "
        "can be replayed later with run_macro. 'steps_json' is a JSON string "
        "holding a list of objects, each like "
        '{"tool": "get_weather", "arguments": {"city": "Delhi"}}. '
        "Use the exact names of other available tools for each step."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name for the macro, e.g. 'morning routine'.",
            },
            "steps_json": {
                "type": "string",
                "description": (
                    "JSON string: a list of {\"tool\": <tool name>, "
                    "\"arguments\": {<kwargs>}} steps, run top to bottom."
                ),
            },
        },
        "required": ["name", "steps_json"],
    },
)
def save_macro(name=None, steps_json=None):
    try:
        key = _norm_name(name)
        if not key:
            return "Please give the macro a name."

        steps, err = _coerce_steps(steps_json)
        if err:
            return err

        # Warn (don't block) about steps referencing unknown tools, so a macro
        # can still be saved if the tool registers later.
        unknown = [
            s["tool"] for s in steps if registry.get(s["tool"]) is None
        ]

        with _LOCK:
            data = _load_all()
            existed = key in data
            data[key] = steps
            if not _save_all(data):
                return "Sorry, I couldn't save the macro to disk."

        verb = "Updated" if existed else "Saved"
        count = len(steps)
        plural = "step" if count == 1 else "steps"
        msg = f"{verb} the '{key}' macro with {count} {plural}."
        if unknown:
            uniq = ", ".join(dict.fromkeys(unknown))
            msg += f" Note: I don't recognise these tools yet: {uniq}."
        return msg
    except Exception as e:  # noqa: BLE001
        log.error("save_macro failed: %s", e)
        return "Sorry, I couldn't save that macro."


@tool(
    name="run_macro",
    description=(
        "Run a saved macro by name: execute each of its tool steps in order and "
        "return a combined summary of what happened."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the macro to run.",
            }
        },
        "required": ["name"],
    },
)
def run_macro(name=None):
    try:
        key = _norm_name(name)
        if not key:
            return "Which macro should I run?"

        with _LOCK:
            data = _load_all()
            steps = data.get(key)

        if not steps:
            available = ", ".join(sorted(data)) if data else "none saved yet"
            return f"I don't have a macro called '{key}'. Available: {available}."

        results: list[str] = []
        for idx, step in enumerate(steps, start=1):
            tool_name = step.get("tool", "")
            args = step.get("arguments") or {}
            if not isinstance(args, dict):
                args = {}
            try:
                # registry.call never raises; it returns an error string instead.
                outcome = registry.call(tool_name, args)
            except Exception as e:  # noqa: BLE001 - belt and suspenders
                log.error("run_macro step %d (%s) failed: %s", idx, tool_name, e)
                outcome = f"step failed: {e}"
            results.append(f"{idx}. {tool_name}: {_shorten(outcome)}")

        count = len(results)
        plural = "step" if count == 1 else "steps"
        summary = f"Ran the '{key}' macro ({count} {plural}). " + " ".join(results)
        if len(summary) > _MAX_SUMMARY_CHARS:
            summary = summary[: _MAX_SUMMARY_CHARS - 3].rstrip() + "..."
        return summary
    except Exception as e:  # noqa: BLE001
        log.error("run_macro failed: %s", e)
        return "Sorry, I couldn't run that macro."


@tool(
    name="list_macros",
    description="List the saved macros and how many steps each one has.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def list_macros():
    try:
        with _LOCK:
            data = _load_all()

        if not data:
            return "You don't have any macros saved yet."

        parts: list[str] = []
        for name in sorted(data):
            steps = data.get(name) or []
            count = len(steps) if isinstance(steps, list) else 0
            tools_used = ", ".join(
                dict.fromkeys(
                    s.get("tool", "?")
                    for s in steps
                    if isinstance(s, dict)
                )
            )
            plural = "step" if count == 1 else "steps"
            detail = f" ({tools_used})" if tools_used else ""
            parts.append(f"{name}: {count} {plural}{detail}")

        count = len(parts)
        noun = "macro" if count == 1 else "macros"
        return f"You have {count} {noun}. " + ". ".join(parts) + "."
    except Exception as e:  # noqa: BLE001
        log.error("list_macros failed: %s", e)
        return "Sorry, I couldn't list your macros."


@tool(
    name="delete_macro",
    description="Delete a saved macro by name.",
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the macro to delete.",
            }
        },
        "required": ["name"],
    },
)
def delete_macro(name=None):
    try:
        key = _norm_name(name)
        if not key:
            return "Which macro should I delete?"

        with _LOCK:
            data = _load_all()
            if key not in data:
                available = ", ".join(sorted(data)) if data else "none saved yet"
                return f"There's no macro called '{key}'. Available: {available}."
            del data[key]
            if not _save_all(data):
                return "Sorry, I couldn't update the macro store on disk."

        return f"Deleted the '{key}' macro."
    except Exception as e:  # noqa: BLE001
        log.error("delete_macro failed: %s", e)
        return "Sorry, I couldn't delete that macro."
