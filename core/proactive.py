"""Proactive engine for NEXUS v5 — the part that speaks up on its own.

A single daemon thread ticks every ~20 seconds and runs a set of watchers,
each behind its own guard and its own toggle in settings:

* battery  (PROACTIVE_BATTERY)  - warns at 20% and again at 10% on battery.
* gmail    (PROACTIVE_GMAIL)    - announces NEW unread inbox mail (from + subject).
* briefing (PROACTIVE_BRIEFING) - one morning briefing per day after
                                  MORNING_BRIEFING_HOUR: date/time, weather,
                                  unread mail count, today's reminders.
* idle     (PROACTIVE_IDLE)     - suggests a break after BREAK_AFTER_MIN
                                  minutes of continuous keyboard/mouse activity.

Announcements are spoken (only when NEXUS isn't already mid-conversation),
pushed via ``ctx.notify`` (Telegram when configured), logged, and written into
conversation memory so the brain knows what it told you.

State (which emails were announced, last briefing date, ...) is persisted to
``data/proactive_state.json`` so restarts don't re-announce old events.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

from core.context import ctx
from core.logger import get_logger
from utils.helpers import load_json, save_json

log = get_logger(__name__)

_TICK_SECONDS = 20.0
_MAX_ANNOUNCED_IDS = 500   # cap on remembered email ids
_MAX_MAILS_PER_PASS = 3    # never announce more than this in one tick
_IDLE_RESET_SECONDS = 300  # this much input-idle counts as "away from PC"


class ProactiveEngine:
    """Background watchers that produce spoken/pushed announcements."""

    def __init__(self, settings) -> None:
        self.settings = settings
        self._state_path = Path(settings.DATA_DIR) / "proactive_state.json"
        self._state: dict = load_json(self._state_path, {}) or {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._next_gmail_check = 0.0
        self._battery_warned: set[int] = set()
        self._activity_start: float | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name="nexus-proactive", daemon=True
        )
        self._thread.start()
        log.info("Proactive engine started.")

    def _run(self) -> None:
        while True:
            for check in (
                self._check_battery,
                self._check_gmail,
                self._check_briefing,
                self._check_idle,
            ):
                try:
                    check()
                except Exception as e:  # noqa: BLE001 - watchers must never die
                    log.error("Proactive watcher %s failed: %s",
                              check.__name__, e)
            time.sleep(_TICK_SECONDS)

    def _save_state(self) -> None:
        with self._lock:
            save_json(self._state_path, self._state)

    # ------------------------------------------------------------------ #
    # Announcing
    # ------------------------------------------------------------------ #
    def announce(self, text: str, lang: str = "en") -> None:
        """Speak + notify + log + HUD + remember. Never raises."""
        text = (text or "").strip()
        if not text:
            return
        log.info("Proactive: %s", text)
        try:
            from core.hud_link import hud_event

            hud_event("proactive", text)
        except Exception:
            pass
        try:
            speaker = ctx.speaker
            # Don't talk over an ongoing exchange; Telegram still gets it.
            if speaker is not None and not speaker.is_busy():
                speaker.say(text, language=lang)
        except Exception as e:  # noqa: BLE001
            log.debug("Proactive speech failed: %s", e)
        try:
            ctx.notify(text)
        except Exception as e:  # noqa: BLE001
            log.debug("Proactive notify failed: %s", e)
        try:
            if ctx.memory is not None:
                ctx.memory.add_turn("assistant", f"(proactive) {text}")
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Battery
    # ------------------------------------------------------------------ #
    def _check_battery(self) -> None:
        if not getattr(self.settings, "PROACTIVE_BATTERY", True):
            return
        try:
            import psutil

            batt = psutil.sensors_battery()
        except Exception:  # noqa: BLE001
            return
        if batt is None:
            return
        pct = int(batt.percent)
        if batt.power_plugged or pct > 30:
            self._battery_warned.clear()
            return
        for level, msg in (
            (10, f"Battery critically low at {pct} percent. Plug in now, sir."),
            (20, f"Heads up - battery is at {pct} percent. You might want to plug in."),
        ):
            if pct <= level and level not in self._battery_warned:
                self._battery_warned.add(level)
                self.announce(msg)
                break

    # ------------------------------------------------------------------ #
    # Gmail
    # ------------------------------------------------------------------ #
    def _gmail_service(self):
        """Reuse the gmail tool's client, but ONLY if OAuth already happened.

        A background thread must never pop the OAuth browser flow, so we skip
        entirely until data/google_token.json exists.
        """
        try:
            from tools import gmail_tools as gm
        except Exception:  # noqa: BLE001
            return None
        try:
            if not Path(gm._TOKEN_PATH).exists():
                return None
            return gm._get_service()
        except Exception as e:  # noqa: BLE001
            log.debug("Gmail service unavailable: %s", e)
            return None

    def _check_gmail(self) -> None:
        if not getattr(self.settings, "PROACTIVE_GMAIL", True):
            return
        now = time.time()
        if now < self._next_gmail_check:
            return
        interval = max(float(getattr(self.settings, "GMAIL_CHECK_MIN", 5.0)), 1.0)
        self._next_gmail_check = now + interval * 60.0

        service = self._gmail_service()
        if service is None:
            return
        try:
            resp = (
                service.users()
                .messages()
                .list(userId="me", q="is:unread in:inbox newer_than:1d",
                      maxResults=20)
                .execute()
            )
            ids = [m["id"] for m in resp.get("messages", []) or []]
        except Exception as e:  # noqa: BLE001
            log.debug("Gmail poll failed: %s", e)
            return

        with self._lock:
            seen = set(self._state.get("announced_email_ids", []))
            seeded = bool(self._state.get("gmail_seeded"))
        fresh = [i for i in ids if i not in seen]

        if not seeded:
            # First run: mark whatever is already unread as seen, silently,
            # so booting NEXUS doesn't dump the whole backlog out loud.
            with self._lock:
                self._state["gmail_seeded"] = True
                self._state["announced_email_ids"] = list(seen | set(ids))[-_MAX_ANNOUNCED_IDS:]
            self._save_state()
            return
        if not fresh:
            return

        announced = []
        for msg_id in fresh[:_MAX_MAILS_PER_PASS]:
            try:
                meta = (
                    service.users()
                    .messages()
                    .get(userId="me", id=msg_id, format="metadata",
                         metadataHeaders=["From", "Subject"])
                    .execute()
                )
                headers = meta.get("payload", {}).get("headers", [])
                sender = subject = ""
                for h in headers:
                    if h.get("name", "").lower() == "from":
                        sender = h.get("value", "")
                    elif h.get("name", "").lower() == "subject":
                        subject = h.get("value", "")
                # "Name <mail@x.com>" -> "Name"
                sender = sender.split("<")[0].strip().strip('"') or sender
                self.announce(
                    f"New email from {sender or 'someone'}"
                    + (f": {subject}" if subject else ".")
                )
            except Exception as e:  # noqa: BLE001
                log.debug("Gmail metadata fetch failed: %s", e)
            announced.append(msg_id)

        extra = len(fresh) - len(announced)
        if extra > 0:
            self.announce(f"And {extra} more new email{'s' if extra != 1 else ''}.")
            announced.extend(fresh[_MAX_MAILS_PER_PASS:])

        with self._lock:
            merged = (self._state.get("announced_email_ids", []) + announced)
            self._state["announced_email_ids"] = merged[-_MAX_ANNOUNCED_IDS:]
        self._save_state()

    # ------------------------------------------------------------------ #
    # Morning briefing
    # ------------------------------------------------------------------ #
    def _check_briefing(self) -> None:
        if not getattr(self.settings, "PROACTIVE_BRIEFING", True):
            return
        now = datetime.now()
        hour = int(getattr(self.settings, "MORNING_BRIEFING_HOUR", 8))
        # Fire in a 4-hour window so a late boot still gets one, but a night
        # boot doesn't.
        if not (hour <= now.hour < hour + 4):
            return
        today = now.strftime("%Y-%m-%d")
        with self._lock:
            if self._state.get("last_briefing_date") == today:
                return
            self._state["last_briefing_date"] = today
        self._save_state()
        text = self._build_briefing(now)
        text, lang = self._localize_briefing(text)
        self.announce(text, lang)

    def _localize_briefing(self, text: str) -> tuple:
        """Translate the briefing to natural spoken Hindi when REPLY_LANG=hi.

        Fail-soft: any problem returns the original English text.
        """
        try:
            if (getattr(self.settings, "REPLY_LANG", "auto") or "auto").lower() != "hi":
                return text, "en"
            from core.context import ctx
            router = getattr(ctx, "router", None)
            if router is None:
                return text, "en"
            resp = router.chat([
                {"role": "system",
                 "content": ("Translate the user's text into natural, spoken "
                             "Hindi (Devanagari). Keep numbers and times as "
                             "digits. Return ONLY the translation.")},
                {"role": "user", "content": text},
            ])
            out = (resp.get("content") or "").strip() if isinstance(resp, dict) else ""
            if out:
                return out, "hi"
        except Exception as e:  # noqa: BLE001
            log.debug("Briefing translation skipped: %s", e)
        return text, "en"

    def _build_briefing(self, now: datetime) -> str:
        parts = [f"Good morning, sir. It's {now.strftime('%A, %d %B')}."]

        # Weather (uses the existing weather tool; HOME_CITY overrides default).
        try:
            from tools.weather import get_weather

            city = getattr(self.settings, "HOME_CITY", "") or None
            report = get_weather(city)
            if report and "couldn't" not in str(report).lower():
                parts.append(str(report).strip())
        except Exception as e:  # noqa: BLE001
            log.debug("Briefing weather failed: %s", e)

        # Unread mail count.
        service = self._gmail_service()
        if service is not None:
            try:
                resp = (
                    service.users()
                    .messages()
                    .list(userId="me", q="is:unread in:inbox", maxResults=50)
                    .execute()
                )
                n = len(resp.get("messages", []) or [])
                if n:
                    parts.append(
                        f"You have {n} unread email{'s' if n != 1 else ''}."
                    )
            except Exception:  # noqa: BLE001
                pass

        # Today's reminders.
        try:
            from tools import reminders as rem

            end_of_day = now.replace(hour=23, minute=59, second=59).timestamp()
            with rem._LOCK:
                todays = [
                    i for i in rem._items
                    if now.timestamp() < float(i.get("due", 0)) <= end_of_day
                    and i.get("kind") == "reminder"
                ]
            if todays:
                todays.sort(key=lambda i: float(i.get("due", 0)))
                texts = [
                    f"{(i.get('text') or 'reminder').strip()} at "
                    f"{datetime.fromtimestamp(float(i['due'])).strftime('%I:%M %p').lstrip('0')}"
                    for i in todays[:4]
                ]
                parts.append(
                    f"Today you have {len(todays)} reminder"
                    f"{'s' if len(todays) != 1 else ''}: " + "; ".join(texts) + "."
                )
        except Exception as e:  # noqa: BLE001
            log.debug("Briefing reminders failed: %s", e)

        return " ".join(parts)

    # ------------------------------------------------------------------ #
    # Break nudge (continuous PC use)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _input_idle_seconds() -> float | None:
        """Seconds since the last keyboard/mouse input (Windows only)."""
        try:
            import ctypes

            class _LASTINPUTINFO(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

            info = _LASTINPUTINFO()
            info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
                return None
            millis = ctypes.windll.kernel32.GetTickCount() - info.dwTime
            return max(millis, 0) / 1000.0
        except Exception:  # noqa: BLE001
            return None

    def _check_idle(self) -> None:
        if not getattr(self.settings, "PROACTIVE_IDLE", False):
            return
        idle = self._input_idle_seconds()
        if idle is None:
            return
        now = time.time()
        if idle >= _IDLE_RESET_SECONDS:
            # User stepped away - the continuous-use clock resets.
            self._activity_start = None
            return
        if self._activity_start is None:
            self._activity_start = now
            return
        limit = max(float(getattr(self.settings, "BREAK_AFTER_MIN", 120.0)), 10.0) * 60.0
        if now - self._activity_start >= limit:
            self._activity_start = now  # restart the clock after nudging
            mins = int(limit // 60)
            self.announce(
                f"You've been at the PC for about {mins} minutes straight. "
                "A short break might do you good, sir."
            )


# --------------------------------------------------------------------------- #
# Module-level singleton helper
# --------------------------------------------------------------------------- #
_engine: ProactiveEngine | None = None
_engine_lock = threading.Lock()


def start_proactive(settings) -> ProactiveEngine:
    """Get-or-create the process-wide engine and start it."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = ProactiveEngine(settings)
        _engine.start()
        return _engine
