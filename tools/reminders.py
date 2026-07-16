"""Timers and reminders for NEXUS v5.

Exposes four tools to the LLM:

* ``set_timer``     -- a one-shot countdown ("in 5 minutes") with a label.
* ``set_reminder``  -- a reminder for a clock time or relative time, with text.
* ``list_reminders`` -- read back everything pending.
* ``cancel_reminder`` -- remove a pending item by its id.

A single background daemon thread wakes every few seconds, fires any due item
(speaks it and pushes a notification via ``ctx``), and prunes it from the store.
Everything is persisted to ``data/reminders.json`` so pending items survive a
restart -- anything already overdue at startup is fired once on the first tick.

Only the standard library is used for parsing durations and times; no heavy
date-parsing dependency is required.
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from core.context import ctx
from core.logger import get_logger
from core.registry import tool

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Storage location
# ---------------------------------------------------------------------------
def _data_file() -> Path:
    """Resolve data/reminders.json, preferring the live settings DATA_DIR."""
    try:
        data_dir = ctx.settings.DATA_DIR  # type: ignore[union-attr]
        if data_dir:
            return Path(data_dir) / "reminders.json"
    except Exception:
        pass
    # Fallback: project_root/data/reminders.json (this file lives in tools/).
    return Path(__file__).resolve().parent.parent / "data" / "reminders.json"


_FILE = _data_file()
_LOCK = threading.RLock()
_SCHEDULER_STARTED = False
_CHECK_INTERVAL = 5.0  # seconds between scheduler ticks

# In-memory mirror of the on-disk list. Each item:
#   {"id": int, "kind": "timer"|"reminder", "due": <epoch float>,
#    "text": str, "label": str, "created": <epoch float>}
_items: list[dict] = []
_next_id = 1


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def _load() -> None:
    """Load items from disk into memory (best effort)."""
    global _items, _next_id
    with _LOCK:
        try:
            if _FILE.exists():
                raw = json.loads(_FILE.read_text(encoding="utf-8") or "[]")
                if isinstance(raw, list):
                    _items = [i for i in raw if isinstance(i, dict) and "due" in i]
                else:
                    _items = []
            else:
                _items = []
        except Exception as e:
            log.warning("Could not read %s: %s", _FILE, e)
            _items = []
        max_id = 0
        for i in _items:
            try:
                max_id = max(max_id, int(i.get("id", 0)))
            except Exception:
                pass
        _next_id = max_id + 1


def _save() -> None:
    """Persist the in-memory list to disk (best effort, atomic-ish)."""
    with _LOCK:
        try:
            _FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = _FILE.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(_items, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            tmp.replace(_FILE)
        except Exception as e:
            log.error("Could not write %s: %s", _FILE, e)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
_UNIT_SECONDS = {
    "sec": 1, "secs": 1, "second": 1, "seconds": 1, "s": 1,
    "min": 60, "mins": 60, "minute": 60, "minutes": 60, "m": 60,
    "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "h": 3600,
    "day": 86400, "days": 86400, "d": 86400,
}

# Words people speak for small numbers.
_WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "forty-five": 45, "forty five": 45, "half": 0.5, "quarter": 0.25,
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def parse_duration(text: str) -> float | None:
    """Parse a human duration like '5 minutes', 'an hour and a half',
    '90s', '2h 30m' into total seconds. Returns None if nothing usable."""
    if not text:
        return None
    s = _normalize(text)

    # Standalone fraction-of-an-hour phrases.
    s = s.replace("half an hour", "30 minutes").replace("half hour", "30 minutes")
    s = s.replace("quarter of an hour", "15 minutes").replace(
        "quarter hour", "15 minutes"
    )
    # Trailing fractions that attach to the preceding hour/minute, e.g.
    # "an hour and a half" -> "an hour 30 minutes".
    s = s.replace("hour and a half", "hour 30 minutes")
    s = s.replace("hour and a quarter", "hour 15 minutes")
    s = s.replace("minute and a half", "minute 30 seconds")

    s = s.replace(" and ", " ").replace("-", " ")
    total = 0.0
    found = False

    # Tokenized number+unit scan, supporting both "5 minutes" and "5min".
    pattern = re.compile(
        r"(\d+(?:\.\d+)?|[a-z]+)\s*"
        r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b"
    )
    for num_raw, unit in pattern.findall(s):
        if num_raw in _UNIT_SECONDS:  # bare unit token misread as number
            continue
        try:
            qty = float(num_raw)
        except ValueError:
            qty = float(_WORD_NUMBERS.get(num_raw, 0))
        mult = _UNIT_SECONDS.get(unit)
        if mult and qty:
            total += qty * mult
            found = True

    if found:
        return total

    # Bare number with no unit -> assume minutes (common for timers).
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)) * 60.0
    return None


def parse_when(text: str, now: datetime | None = None) -> datetime | None:
    """Parse a 'when' phrase into an absolute datetime.

    Handles relative phrases ('in 10 minutes', 'in 2 hours'), clock times
    ('at 7 pm', '7:30', 'tomorrow at 9am'), and the keywords
    'tomorrow'/'tonight'/'noon'/'midnight'. Returns None if unparseable.
    """
    if not text:
        return None
    now = now or datetime.now()
    s = _normalize(text)

    # --- relative "in X" / pure duration --------------------------------
    rel = s
    if rel.startswith("in "):
        rel = rel[3:]
    dur = parse_duration(rel)
    if dur is not None and ("in " in (" " + s) or re.search(r"\b(sec|min|hour|hr|day)", s)):
        # Only treat as relative if it really looks like a duration phrase.
        if s.startswith("in ") or re.fullmatch(
            r"[\d.\sa-z]*?(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)[\d.\sa-z]*",
            s,
        ):
            return now + timedelta(seconds=dur)

    # --- day offset -----------------------------------------------------
    base = now
    day_offset = 0
    if "day after tomorrow" in s:
        day_offset = 2
        s = s.replace("day after tomorrow", "").strip()
    elif "tomorrow" in s:
        day_offset = 1
        s = s.replace("tomorrow", "").strip()
    elif "tonight" in s:
        s = s.replace("tonight", "").strip()
        # default tonight to 8pm unless a time is given
        if not re.search(r"\d", s) and "noon" not in s and "midnight" not in s:
            s = "8 pm"
    elif "today" in s:
        s = s.replace("today", "").strip()

    s = s.replace("at ", "").strip()

    # --- named times ----------------------------------------------------
    target_h = target_m = None
    if "noon" in s:
        target_h, target_m = 12, 0
    elif "midnight" in s:
        target_h, target_m = 0, 0
    else:
        # Clock time: "7", "7:30", "7 30", "7pm", "7:30 am", "0730"
        m = re.search(
            r"\b(\d{1,2})(?::|\s|\.)?(\d{2})?\s*(am|pm|a\.m\.|p\.m\.)?\b", s
        )
        if m:
            try:
                target_h = int(m.group(1))
                target_m = int(m.group(2)) if m.group(2) else 0
                ampm = (m.group(3) or "").replace(".", "")
                if ampm == "pm" and target_h < 12:
                    target_h += 12
                elif ampm == "am" and target_h == 12:
                    target_h = 0
                if not (0 <= target_h <= 23 and 0 <= target_m <= 59):
                    target_h = target_m = None
            except Exception:
                target_h = target_m = None

    if target_h is None:
        # Last chance: maybe the whole thing was a relative duration.
        if dur is not None:
            return now + timedelta(seconds=dur)
        return None

    target = base.replace(
        hour=target_h, minute=target_m, second=0, microsecond=0
    ) + timedelta(days=day_offset)

    # If no explicit day offset and the time already passed today, roll to
    # tomorrow so "at 7" never schedules in the past.
    if day_offset == 0 and target <= now:
        target += timedelta(days=1)
    return target


# ---------------------------------------------------------------------------
# Human formatting
# ---------------------------------------------------------------------------
def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    parts = []
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days:
        parts.append(f"{days} day{'s' if days != 1 else ''}")
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if mins:
        parts.append(f"{mins} minute{'s' if mins != 1 else ''}")
    if secs and not days and not hours:
        parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " and ".join(parts) if parts else "0 seconds"


def _fmt_when(dt: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now()
    same_day = dt.date() == now.date()
    tomorrow = dt.date() == (now + timedelta(days=1)).date()
    clock = dt.strftime("%I:%M %p").lstrip("0")
    if same_day:
        return f"today at {clock}"
    if tomorrow:
        return f"tomorrow at {clock}"
    return dt.strftime("%a %b %d at ") + clock


# ---------------------------------------------------------------------------
# Firing + scheduler
# ---------------------------------------------------------------------------
def _announce(item: dict) -> None:
    """Speak and notify a due item. Never raises."""
    kind = item.get("kind", "reminder")
    label = (item.get("label") or "").strip()
    text = (item.get("text") or "").strip()
    from core.language import detect_language
    lang = detect_language(text or label or "")
    if kind == "timer":
        if lang == "hi":
            spoken = f"टाइमर{(' — ' + label) if label else ''} पूरा हो गया।"
        else:
            spoken = f"Timer{(' for ' + label) if label else ''} is up."
    else:
        if lang == "hi":
            spoken = f"रिमाइंडर: {text}" if text else "आपका एक रिमाइंडर है।"
        else:
            spoken = f"Reminder: {text}" if text else "You have a reminder."

    try:
        if ctx.speaker is not None:
            ctx.speaker.say(spoken, language=lang, blocking=False)
    except Exception as e:
        log.error("speaker.say failed for due item: %s", e)
    try:
        ctx.notify(spoken)
    except Exception as e:
        log.error("notify failed for due item: %s", e)
    log.info("Fired %s #%s: %s", kind, item.get("id"), spoken)


def _check_due() -> None:
    """Fire and remove every item whose due time has passed."""
    now_ts = time.time()
    fired: list[dict] = []
    with _LOCK:
        still: list[dict] = []
        for item in _items:
            try:
                due = float(item.get("due", 0))
            except Exception:
                due = 0
            if due <= now_ts:
                fired.append(item)
            else:
                still.append(item)
        if fired:
            _items[:] = still
            _save()
    # Announce outside the lock so TTS can't block other tools.
    for item in fired:
        _announce(item)


def _scheduler_loop() -> None:
    log.info("Reminder scheduler started (interval=%ss).", _CHECK_INTERVAL)
    while True:
        try:
            _check_due()
        except Exception as e:  # noqa: BLE001 - daemon must never die
            log.error("Scheduler tick error: %s", e)
        time.sleep(_CHECK_INTERVAL)


def _ensure_scheduler() -> None:
    """Start the daemon scheduler once, lazily, on first tool use."""
    global _SCHEDULER_STARTED
    with _LOCK:
        if _SCHEDULER_STARTED:
            return
        _SCHEDULER_STARTED = True
    t = threading.Thread(
        target=_scheduler_loop, name="nexus-reminders", daemon=True
    )
    t.start()


def _new_item(kind: str, due_ts: float, text: str = "", label: str = "") -> dict:
    global _next_id
    with _LOCK:
        item = {
            "id": _next_id,
            "kind": kind,
            "due": float(due_ts),
            "text": text or "",
            "label": label or "",
            "created": time.time(),
        }
        _next_id += 1
        _items.append(item)
        _save()
    return item


# Load persisted items at import time; start scheduler immediately so anything
# already overdue (e.g. across a restart) is fired on the first tick.
_load()
_ensure_scheduler()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool(
    name="set_timer",
    description=(
        "Start a countdown timer that alerts you when it finishes. Use for "
        "phrases like 'set a timer for 5 minutes' or 'timer 90 seconds for "
        "pasta'. Provide the duration as natural text."
    ),
    parameters={
        "type": "object",
        "properties": {
            "duration_text": {
                "type": "string",
                "description": "How long the timer runs, e.g. '5 minutes', "
                "'90 seconds', '1 hour and 30 minutes'.",
            },
            "label": {
                "type": "string",
                "description": "Optional name for the timer, e.g. 'pasta'.",
            },
        },
        "required": ["duration_text"],
    },
)
def set_timer(duration_text, label=None):
    try:
        _ensure_scheduler()
        seconds = parse_duration(duration_text or "")
        if seconds is None or seconds <= 0:
            return (
                "I couldn't understand that duration. Try something like "
                "'5 minutes' or '90 seconds'."
            )
        if seconds > 7 * 86400:
            return "That timer is too long. Please keep it under a week."
        due = time.time() + seconds
        item = _new_item("timer", due, text="", label=(label or "").strip())
        label_part = f" for {item['label']}" if item["label"] else ""
        return (
            f"Timer{label_part} set for {_fmt_duration(seconds)}. "
            f"(id {item['id']})"
        )
    except Exception as e:
        log.error("set_timer failed: %s", e)
        return "Sorry, I couldn't set that timer."


@tool(
    name="set_reminder",
    description=(
        "Schedule a spoken reminder for a specific time or after a delay. Use "
        "for 'remind me to call mom at 7 pm', 'remind me in 2 hours to stretch', "
        "or 'remind me tomorrow at 9am about the meeting'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "when_text": {
                "type": "string",
                "description": "When to fire: a time ('7 pm', '9:30 am'), a "
                "relative delay ('in 2 hours'), or 'tomorrow at 8am'.",
            },
            "text": {
                "type": "string",
                "description": "What to remind about, e.g. 'call mom'.",
            },
        },
        "required": ["when_text", "text"],
    },
)
def set_reminder(when_text, text):
    try:
        _ensure_scheduler()
        now = datetime.now()
        when = parse_when(when_text or "", now=now)
        if when is None:
            return (
                "I couldn't understand when to remind you. Try 'in 30 minutes', "
                "'at 7 pm', or 'tomorrow at 9am'."
            )
        if when <= now:
            return "That time is already in the past. Please give a future time."
        body = (text or "").strip()
        if not body:
            return "What should I remind you about?"
        item = _new_item("reminder", when.timestamp(), text=body, label="")
        return (
            f"Okay, I'll remind you to {body} {_fmt_when(when, now)}. "
            f"(id {item['id']})"
        )
    except Exception as e:
        log.error("set_reminder failed: %s", e)
        return "Sorry, I couldn't set that reminder."


@tool(
    name="list_reminders",
    description=(
        "List all pending timers and reminders with their ids and due times. "
        "Use when asked 'what reminders do I have' or 'list my timers'."
    ),
    parameters={"type": "object", "properties": {}},
)
def list_reminders():
    try:
        now = datetime.now()
        now_ts = now.timestamp()
        with _LOCK:
            pending = sorted(
                (i for i in _items if float(i.get("due", 0)) > now_ts),
                key=lambda i: float(i.get("due", 0)),
            )
        if not pending:
            return "You have no pending timers or reminders."
        lines = []
        for i in pending:
            dt = datetime.fromtimestamp(float(i["due"]))
            if i.get("kind") == "timer":
                remaining = _fmt_duration(float(i["due"]) - now_ts)
                label = f" ({i['label']})" if i.get("label") else ""
                lines.append(f"#{i['id']}: timer{label} in {remaining}")
            else:
                lines.append(
                    f"#{i['id']}: {i.get('text', '').strip() or 'reminder'} "
                    f"{_fmt_when(dt, now)}"
                )
        count = len(pending)
        header = f"You have {count} pending item{'s' if count != 1 else ''}: "
        return header + "; ".join(lines) + "."
    except Exception as e:
        log.error("list_reminders failed: %s", e)
        return "Sorry, I couldn't read your reminders."


@tool(
    name="cancel_reminder",
    description=(
        "Cancel a pending timer or reminder by its id. Get ids from "
        "list_reminders. Pass id 0 or omit to cancel all pending items."
    ),
    parameters={
        "type": "object",
        "properties": {
            "id": {
                "type": "integer",
                "description": "The id of the item to cancel. Use 0 to cancel "
                "everything.",
            },
        },
        "required": ["id"],
    },
)
def cancel_reminder(id=None):
    try:
        # Cancel-all path.
        if id is None or id == 0 or str(id).strip().lower() in ("all", "0", ""):
            with _LOCK:
                count = len(_items)
                _items.clear()
                _save()
            if count == 0:
                return "There was nothing to cancel."
            return f"Cancelled all {count} pending item{'s' if count != 1 else ''}."

        try:
            target = int(id)
        except (TypeError, ValueError):
            return "Please give me a valid reminder id number."

        with _LOCK:
            match = next((i for i in _items if int(i.get("id", -1)) == target), None)
            if match is None:
                return f"I couldn't find a reminder with id {target}."
            _items.remove(match)
            _save()

        if match.get("kind") == "timer":
            label = f" ({match['label']})" if match.get("label") else ""
            return f"Cancelled timer #{target}{label}."
        body = match.get("text", "").strip()
        return f"Cancelled reminder #{target}{(': ' + body) if body else ''}."
    except Exception as e:
        log.error("cancel_reminder failed: %s", e)
        return "Sorry, I couldn't cancel that reminder."
