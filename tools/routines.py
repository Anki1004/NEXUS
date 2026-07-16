"""Teachable voice routines for NEXUS v5.

Lets the user TEACH a multi-step routine once ("jab main bolun 'padhai mode'
to chrome band karo, DND on karo aur 50 minute ka timer lagao") and then run
it any time with just its trigger phrase. A routine is a named list of plain
commands; each command is executed through the normal Brain pipeline, so a
routine can use every tool NEXUS has.

Storage: ``data/routines.json`` — { name: { "commands": [...], "created": ts } }.
Guard: routines cannot invoke other routines (no recursion / loops).
"""
from __future__ import annotations

import json
import os
import threading
import time

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

_LOCK = threading.Lock()
# One flag per thread would be overkill: NEXUS runs one conversation at a
# time, so a simple module flag safely blocks routine-in-routine recursion.
_RUNNING = False


def _store_path() -> str:
    base = getattr(ctx.settings, "DATA_DIR", None) if getattr(ctx, "settings", None) else None
    root = str(base) if base else os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "routines.json")


def _load() -> dict:
    try:
        with open(_store_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save(data: dict) -> None:
    with open(_store_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def _norm(name: str) -> str:
    return " ".join(str(name or "").lower().strip().strip('"“”‘’\'').split())


@tool(
    name="teach_routine",
    description=(
        "Save a reusable multi-step routine the user is teaching. Call this when "
        "the user says things like 'jab main bolun X to ...', 'when I say X do ...', "
        "'X naam ka routine banao', or asks to create/update a shortcut phrase that "
        "should run several actions. 'name' is the trigger phrase (e.g. 'padhai mode'); "
        "'commands' is the ordered list of plain-language actions, each phrased as a "
        "normal instruction NEXUS could execute on its own (e.g. 'close chrome', "
        "'do not disturb on karo', 'set a timer for 50 minutes')."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "trigger phrase for the routine"},
            "commands": {
                "type": "array",
                "items": {"type": "string"},
                "description": "ordered plain-language steps",
            },
        },
        "required": ["name", "commands"],
    },
)
def teach_routine(name, commands):
    try:
        key = _norm(name)
        steps = [str(c).strip() for c in (commands or []) if str(c).strip()]
        if not key:
            return "Routine ka naam kya rakhun?"
        if not steps:
            return "Is routine mein karna kya hai? Steps batao."
        if len(steps) > 12:
            return "Ek routine mein 12 se zyada steps nahi rakh sakta."
        with _LOCK:
            data = _load()
            existed = key in data
            data[key] = {"commands": steps, "created": time.time()}
            _save(data)
        log.info("Routine %s: %s -> %d steps", "updated" if existed else "saved", key, len(steps))
        verb = "update ho gaya" if existed else "seekh liya"
        return f"Routine '{key}' {verb} — {len(steps)} steps. Bas '{key}' bolna, main sab kar dunga."
    except Exception as e:  # noqa: BLE001
        log.error("teach_routine failed: %s", e)
        return "Sorry, routine save nahi ho paya."


@tool(
    name="run_routine",
    description=(
        "Run a routine the user previously taught. Call this when the user says a "
        "known routine's trigger phrase (e.g. 'padhai mode', 'movie mode on karo') "
        "or explicitly asks to run a routine. If unsure whether a routine exists, "
        "call list_routines first."
    ),
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "the routine's trigger phrase"}},
        "required": ["name"],
    },
)
def run_routine(name):
    global _RUNNING
    try:
        key = _norm(name)
        data = _load()
        if key not in data:
            # forgiving lookup: substring / contained match
            hits = [k for k in data if key in k or k in key]
            if len(hits) == 1:
                key = hits[0]
            elif not hits:
                known = ", ".join(sorted(data)) or "koi nahi"
                return f"'{key}' naam ka routine nahi mila. Abhi ke routines: {known}."
            else:
                return "Ek se zyada routines match hue: " + ", ".join(sorted(hits)) + ". Kaunsa chalaun?"
        if _RUNNING:
            return "Ek routine pehle se chal raha hai — routine ke andar routine nahi chala sakta."
        brain = getattr(ctx, "brain", None)
        if brain is None:
            return "Brain available nahi hai, routine nahi chala sakta."
        steps = data[key]["commands"]
        results: list[str] = []
        _RUNNING = True
        try:
            for step in steps:
                try:
                    out = brain.handle(step, "hi")
                except Exception as e:  # noqa: BLE001
                    out = f"step failed: {e}"
                results.append(f"{step} -> {str(out)[:120]}")
        finally:
            _RUNNING = False
        log.info("Routine '%s' ran %d steps.", key, len(steps))
        return f"Routine '{key}' ho gaya ({len(steps)} steps). " + " | ".join(results)
    except Exception as e:  # noqa: BLE001
        _RUNNING = False
        log.error("run_routine failed: %s", e)
        return "Sorry, routine chalate waqt dikkat aa gayi."


@tool(
    name="list_routines",
    description=(
        "List the user's taught routines with their steps. Call when the user asks "
        "'mere routines kya hain', 'what routines do I have', or before running a "
        "routine whose exact name is unclear."
    ),
    parameters={"type": "object", "properties": {}},
)
def list_routines():
    try:
        data = _load()
        if not data:
            return "Abhi koi routine nahi sikhaya gaya. Bolo 'jab main bolun X to ...' aur main seekh lunga."
        lines = []
        for k in sorted(data):
            steps = data[k].get("commands", [])
            lines.append(f"'{k}' ({len(steps)} steps: " + "; ".join(steps[:4]) + ("..." if len(steps) > 4 else "") + ")")
        return "Routines: " + " | ".join(lines)
    except Exception as e:  # noqa: BLE001
        log.error("list_routines failed: %s", e)
        return "Sorry, routines padh nahi paya."


@tool(
    name="delete_routine",
    description="Delete a taught routine by its trigger phrase when the user asks to remove/forget it.",
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    },
)
def delete_routine(name):
    try:
        key = _norm(name)
        with _LOCK:
            data = _load()
            if key not in data:
                return f"'{key}' naam ka routine mila hi nahi."
            del data[key]
            _save(data)
        return f"Routine '{key}' delete ho gaya."
    except Exception as e:  # noqa: BLE001
        log.error("delete_routine failed: %s", e)
        return "Sorry, routine delete nahi ho paya."
