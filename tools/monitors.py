"""Autonomous monitors: NEXUS watches something and acts on its own.

A monitor = {name, type, target, action}. A background checker evaluates them
periodically; when a monitor's condition fires, NEXUS runs its `action` (a
plain-language command) through the Brain and notifies you.

Types:
  - folder_new : new files appear in a folder -> run the action
  - time       : a given HH:MM each day -> run the action

Stored in data/monitors.json. Bounded, and every action is one of YOUR normal
commands — agency inside the limits you set.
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
_CHECK_EVERY = 60.0
_MAX = 20
_started = False


def _path() -> str:
    base = getattr(ctx.settings, "DATA_DIR", None) if getattr(ctx, "settings", None) else None
    root = str(base) if base else os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "monitors.json")


def _load() -> list:
    try:
        with open(_path(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, list) else []
    except Exception:
        return []


def _save(mons: list) -> None:
    with open(_path(), "w", encoding="utf-8") as f:
        json.dump(mons, f, ensure_ascii=False, indent=1)


def _snapshot_folder(path: str) -> list:
    try:
        return sorted(os.listdir(path))
    except Exception:
        return []


def check_monitors(force_time: str | None = None) -> list:
    """Evaluate all monitors once; fire any whose condition is met. Returns a
    list of (name, action, result) for fired ones. Also used by tests."""
    fired = []
    with _LOCK:
        mons = _load()
    changed = False
    brain = getattr(ctx, "brain", None)
    for m in mons:
        try:
            typ = m.get("type")
            hit = False
            if typ == "folder_new":
                folder = m.get("target", "")
                now = _snapshot_folder(folder)
                prev = m.get("_seen")
                if prev is None:
                    m["_seen"] = now  # first sight: baseline, don't fire
                    changed = True
                else:
                    new_files = [f for f in now if f not in set(prev)]
                    if new_files:
                        m["_seen"] = now
                        m["_last_new"] = new_files[:10]
                        changed = True
                        hit = True
            elif typ == "time":
                hhmm = force_time or time.strftime("%H:%M")
                today = time.strftime("%Y-%m-%d")
                if m.get("target") == hhmm and m.get("_last_date") != today:
                    m["_last_date"] = today
                    changed = True
                    hit = True
            if hit and brain is not None:
                action = m.get("action", "")
                try:
                    res = str(brain.handle(action, "hi"))[:400]
                except Exception as e:  # noqa: BLE001
                    res = f"(action failed: {e})"
                fired.append((m.get("name"), action, res))
                log.info("Monitor '%s' fired -> %s", m.get("name"), action[:60])
                try:
                    if ctx.notify:
                        ctx.notify(f"Monitor '{m.get('name')}': {res}")
                except Exception:
                    pass
        except Exception as e:  # noqa: BLE001
            log.debug("monitor eval error: %s", e)
    if changed:
        with _LOCK:
            _save(mons)
    return fired


def _loop() -> None:
    while True:
        time.sleep(_CHECK_EVERY)
        try:
            check_monitors()
        except Exception as e:  # noqa: BLE001
            log.debug("monitor loop error: %s", e)


def _ensure_started() -> None:
    global _started
    if _started:
        return
    if getattr(ctx.settings, "MONITORS_ENABLED", True) if getattr(ctx, "settings", None) else True:
        threading.Thread(target=_loop, name="monitors", daemon=True).start()
        _started = True
        log.info("Monitor checker started (every %.0fs).", _CHECK_EVERY)


@tool(
    name="add_monitor",
    description=(
        "Set up an autonomous monitor: NEXUS watches something and runs an "
        "action on its own when it triggers. Use for 'downloads folder pe nazar "
        "rakh aur naye files aayein to organize karo', 'har roz 9 baje briefing "
        "do', 'watch this folder and do X when new files arrive'. type is "
        "'folder_new' (target = folder path) or 'time' (target = HH:MM). action "
        "is the plain-language command to run when it fires."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "short name for the monitor"},
            "type": {"type": "string", "enum": ["folder_new", "time"]},
            "target": {"type": "string", "description": "folder path, or HH:MM time"},
            "action": {"type": "string", "description": "command to run when it fires"},
        },
        "required": ["name", "type", "target", "action"],
    },
)
def add_monitor(name, type, target, action):
    try:
        name = str(name or "").strip()
        typ = str(type or "").strip()
        target = str(target or "").strip()
        action = str(action or "").strip()
        if not (name and typ and target and action):
            return "Monitor ke liye name, type, target aur action — sab chahiye."
        if typ not in ("folder_new", "time"):
            return "type sirf 'folder_new' ya 'time' ho sakta hai."
        if typ == "folder_new" and not os.path.isdir(target):
            return f"Folder nahi mila: {target}"
        if typ == "time" and not __import__("re").match(r"^\d{1,2}:\d{2}$", target):
            return "time HH:MM format mein do (jaise 21:30)."
        with _LOCK:
            mons = _load()
            if len(mons) >= _MAX:
                return f"{_MAX} se zyada monitors nahi rakh sakte."
            mons = [m for m in mons if m.get("name") != name]  # replace same name
            mons.append({"name": name, "type": typ, "target": target, "action": action})
            _save(mons)
        _ensure_started()
        return (f"Monitor '{name}' set — {typ} on '{target}', "
                f"trigger hote hi: '{action}'. Main khud nazar rakhunga.")
    except Exception as e:  # noqa: BLE001
        log.error("add_monitor failed: %s", e)
        return "Sorry, monitor set nahi ho paya."


@tool(
    name="list_monitors",
    description="List the autonomous monitors NEXUS is running ('mere monitors kya hain').",
    parameters={"type": "object", "properties": {}},
)
def list_monitors():
    try:
        mons = _load()
        if not mons:
            return "Abhi koi monitor set nahi. 'X folder pe nazar rakho' bolo to laga dunga."
        return "Monitors: " + " | ".join(
            f"{m['name']} ({m['type']} '{m['target']}' -> {m['action'][:40]})" for m in mons)
    except Exception as e:  # noqa: BLE001
        log.error("list_monitors failed: %s", e)
        return "Sorry, monitors padh nahi paya."


@tool(
    name="remove_monitor",
    description="Stop/remove an autonomous monitor by name ('X monitor band karo').",
    parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
)
def remove_monitor(name):
    try:
        name = str(name or "").strip()
        with _LOCK:
            mons = _load()
            new = [m for m in mons if m.get("name") != name]
            if len(new) == len(mons):
                return f"'{name}' naam ka monitor nahi mila."
            _save(new)
        return f"Monitor '{name}' band kar diya."
    except Exception as e:  # noqa: BLE001
        log.error("remove_monitor failed: %s", e)
        return "Sorry, monitor hata nahi paya."


# Start the checker if any monitors already exist (e.g. after a restart).
try:
    if _load():
        _ensure_started()
except Exception:  # noqa: BLE001
    pass
