"""WhatsApp tools for NEXUS v5 (Windows) — uses the WhatsApp DESKTOP app.

Messages and calls are routed through the installed WhatsApp **desktop
application** via the ``whatsapp://`` URI scheme (NOT WhatsApp Web). Sending a
message opens the chat with the text pre-filled and NEXUS presses Enter
(pyautogui) to send it.

Tools:
* ``send_whatsapp``       - send a text message to a saved contact (now).
* ``schedule_whatsapp``   - schedule a text message for a future time (in-process timer).
* ``broadcast_whatsapp``  - send the same message to several contacts.
* ``whatsapp_call``       - open the desktop chat to place a voice call.
* ``whatsapp_video_call`` - open the desktop chat to place a video call.

Contact names resolve to phone numbers via ``ctx.contacts`` (data/contacts.json).
A bare local number gets the default country code (DEFAULT_COUNTRY_CODE, default
'91') prepended. ``pyautogui`` is imported lazily so the module always loads.
"""
from __future__ import annotations

import datetime
import os
import queue
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# Seconds to let the desktop app open/focus the chat before pressing Enter.
DEFAULT_WAIT = 9


# --------------------------------------------------------------------------- #
# Serialized GUI worker
# --------------------------------------------------------------------------- #
# All WhatsApp sends drive pyautogui keystrokes into the focused window. We run
# them off the caller's (poll/voice) thread so the assistant is never frozen for
# ~9-11s per message, but funnel them through ONE dedicated worker thread so a
# background send and a foreground action never fight over keyboard focus.
_GUI_QUEUE: "queue.Queue" = queue.Queue()
_GUI_WORKER_LOCK = threading.Lock()
_GUI_WORKER_STARTED = False


def _gui_worker_loop() -> None:
    while True:
        job = _GUI_QUEUE.get()
        try:
            job()
        except Exception as e:  # noqa: BLE001 - one bad job must not kill the worker
            log.error("WhatsApp GUI job failed: %s", e)
        finally:
            _GUI_QUEUE.task_done()


def _dispatch_gui(job) -> None:
    """Queue a GUI send onto the single serialized WhatsApp worker thread."""
    global _GUI_WORKER_STARTED
    with _GUI_WORKER_LOCK:
        if not _GUI_WORKER_STARTED:
            threading.Thread(
                target=_gui_worker_loop, name="nexus-wa-gui", daemon=True
            ).start()
            _GUI_WORKER_STARTED = True
    _GUI_QUEUE.put(job)


# --------------------------------------------------------------------------- #
# Contact / number helpers
# --------------------------------------------------------------------------- #
def _contacts() -> dict:
    """Return the contact book, merging the live ``ctx.contacts`` with whatever
    is currently on disk (data/contacts.json).

    Reading the file too means contacts added by another process (or after this
    process started) are found immediately - no restart or in-memory sync needed.
    The on-disk copy wins on conflicts since it is the persisted truth.
    """
    live = getattr(ctx, "contacts", None)
    book: dict = dict(live) if isinstance(live, dict) else {}
    try:
        from utils.helpers import load_json  # lazy
        data_dir = None
        if getattr(ctx, "settings", None) is not None:
            data_dir = ctx.settings.get("DATA_DIR", None)
        if not data_dir:
            from config.settings import settings as _s
            data_dir = _s.DATA_DIR
        disk = load_json(Path(data_dir) / "contacts.json", {})
        if isinstance(disk, dict):
            for k, v in disk.items():
                if str(k).strip():
                    book[str(k).strip()] = v
    except Exception:  # noqa: BLE001 - fall back to the in-memory book
        pass
    return book


def _resolve_contact(contact: str):
    """Resolve a contact name (or raw number) to a phone number string.

    Returns ``(number, error)`` where exactly one is truthy. Matching is
    case-insensitive with a substring fallback ("mom" -> "Mom (home)").
    """
    if not contact or not str(contact).strip():
        return None, "Please tell me who to reach on WhatsApp."

    query = str(contact).strip()
    contacts = _contacts()

    digits = query.replace("+", "").replace("-", "").replace(" ", "")
    if digits.isdigit() and len(digits) >= 7:
        return _normalize_number(query), None

    if contacts:
        lowered = {str(k).strip().lower(): v for k, v in contacts.items()}
        if query.lower() in lowered:
            return _normalize_number(str(lowered[query.lower()])), None
        for name, number in contacts.items():
            if query.lower() in str(name).strip().lower():
                return _normalize_number(str(number)), None

    return None, (
        f"I don't have a WhatsApp contact named {contact}. "
        "Add them to data/contacts.json first."
    )


def _normalize_number(number: str) -> str:
    """Clean a phone number into ``+<countrycode><digits>``.

    A bare local number (<=10 digits, no leading +) gets the default country code
    prepended (DEFAULT_COUNTRY_CODE, default '91'). Numbers with '+' or an
    existing country code are kept as-is.
    """
    number = str(number).strip()
    has_plus = number.startswith("+")
    digits = "".join(ch for ch in number if ch.isdigit())
    if not digits:
        return number
    if has_plus:
        return "+" + digits
    cc = "91"
    try:
        if getattr(ctx, "settings", None) is not None:
            cc = str(ctx.settings.get("DEFAULT_COUNTRY_CODE", "91") or "91")
    except Exception:
        cc = "91"
    cc = "".join(ch for ch in cc if ch.isdigit()) or "91"
    if len(digits) <= 10:
        return "+" + cc + digits
    return "+" + digits


# --------------------------------------------------------------------------- #
# Desktop-app drivers (whatsapp:// scheme)
# --------------------------------------------------------------------------- #
def _open_desktop_chat(number: str, message: str | None = None) -> bool:
    """Open the WhatsApp desktop app on ``number``'s chat (text pre-filled)."""
    digits = "".join(ch for ch in str(number) if ch.isdigit())
    uri = "whatsapp://send?phone=" + digits
    if message:
        uri += "&text=" + urllib.parse.quote(str(message))
    # Preferred: let the OS launch the registered whatsapp:// protocol handler.
    try:
        os.startfile(uri)  # type: ignore[attr-defined]
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("os.startfile failed for whatsapp uri (%s); trying 'start'.", e)
    try:
        subprocess.Popen(["cmd", "/c", "start", "", uri], shell=False)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("Could not open WhatsApp desktop app: %s", e)
        return False


def _press_enter(times: int = 1) -> bool:
    """Press Enter via pyautogui to send the pre-filled message."""
    try:
        import pyautogui
    except Exception:
        log.warning("pyautogui not installed; cannot auto-send WhatsApp message.")
        return False
    try:
        for _ in range(max(1, times)):
            pyautogui.press("enter")
            time.sleep(0.3)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("pyautogui enter failed: %s", e)
        return False


def _send_desktop(number: str, message: str, wait: int = DEFAULT_WAIT):
    """Open the desktop chat with the message pre-filled and press Enter.

    Returns ``(ok: bool, error_message: str | None)``.
    """
    if not _open_desktop_chat(number, message):
        return False, (
            "I couldn't open the WhatsApp desktop app. Make sure WhatsApp is "
            "installed from the Microsoft Store and you're signed in."
        )
    time.sleep(wait)  # let the app open/focus the chat with the text ready
    if not _press_enter():
        return False, (
            "I opened the chat with your message ready, but couldn't press send "
            "automatically. Just hit Enter to send it."
        )
    return True, None


def _copy_file_to_clipboard(path: str) -> bool:
    """Put an actual FILE on the Windows clipboard (so Ctrl+V pastes it as an
    attachment in WhatsApp), via PowerShell Set-Clipboard -LiteralPath."""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Set-Clipboard -LiteralPath " + '"' + str(path).replace('"', '') + '"'],
            timeout=15, check=False,
        )
        return True
    except Exception as e:  # noqa: BLE001
        log.error("Set-Clipboard of file failed: %s", e)
        return False


def _send_file_desktop(number: str, file_path: str, caption: str | None, wait: int):
    """Open the chat, paste the FILE as an attachment, optional caption, send.

    Returns ``(ok, error)``. Uses clipboard-paste because the whatsapp:// scheme
    cannot attach files. GUI-driven, so it needs WhatsApp focused and unobstructed.
    """
    try:
        import pyautogui
    except Exception:
        return False, ("pyautogui isn't installed, so I can't attach files to "
                       "WhatsApp automatically.")

    if not _copy_file_to_clipboard(file_path):
        return False, "I couldn't copy the file to the clipboard to attach it."

    # Open the chat (no pre-filled text - we're pasting a file).
    if not _open_desktop_chat(number, None):
        return False, ("I couldn't open the WhatsApp desktop app. Make sure it's "
                       "installed and you're signed in.")
    time.sleep(wait + 1)  # extra time: the chat must be fully focused before paste

    try:
        pyautogui.hotkey("ctrl", "v")     # paste the file -> attachment preview
        time.sleep(3.0)                   # let the media/preview panel render
        if caption and str(caption).strip():
            pyautogui.typewrite(str(caption)[:300], interval=0.02)
            time.sleep(0.5)
        pyautogui.press("enter")          # send
        time.sleep(0.6)
        return True, None
    except Exception as e:  # noqa: BLE001
        log.error("file paste/send failed: %s", e)
        return False, ("I attached the file but couldn't auto-send it - press "
                       "Enter in WhatsApp to send.")


def _resolve_file(file_path):
    """Find the file to send: the given path (placeholder-tolerant) or the most
    recently created file (ctx.last_file). Returns an absolute path or None."""
    if file_path and str(file_path).strip():
        try:
            from tools.file_ops import _resolve_existing
            found = _resolve_existing(str(file_path))
            if found:
                return str(found)
        except Exception:  # noqa: BLE001
            pass
        p = Path(os.path.expandvars(os.path.expanduser(str(file_path).strip())))
        if p.is_file():
            return str(p)
    last = getattr(ctx, "last_file", None)
    if last and Path(last).is_file():
        return str(last)
    return None


# --------------------------------------------------------------------------- #
# Scheduling-time helpers
# --------------------------------------------------------------------------- #
def _parse_clock(text: str):
    """Parse "18:30" / "6:30 pm" / "6 pm" / "1830" into (hour, minute) 24h."""
    raw = str(text).strip().lower()
    if not raw:
        return None, None
    is_pm = "pm" in raw
    is_am = "am" in raw
    cleaned = raw.replace("am", "").replace("pm", "").replace(".", "").strip()
    hour = minute = None
    if ":" in cleaned:
        parts = cleaned.split(":", 1)
        try:
            hour = int(parts[0].strip())
            minute = int(parts[1].strip() or "0")
        except ValueError:
            return None, None
    else:
        d = "".join(ch for ch in cleaned if ch.isdigit())
        if not d:
            return None, None
        if len(d) <= 2:
            hour, minute = int(d), 0
        else:
            hour, minute = int(d[:-2]), int(d[-2:])
    if is_pm and hour < 12:
        hour += 12
    if is_am and hour == 12:
        hour = 0
    if not (0 <= hour <= 23) or not (0 <= minute <= 59):
        return None, None
    return hour, minute


def _delay_seconds(time_hhmm=None, minutes_from_now=None):
    """Return ``(delay_seconds, label, error)`` for a future send."""
    now = datetime.datetime.now()
    if minutes_from_now is not None and str(minutes_from_now).strip() != "":
        try:
            mins = int(float(str(minutes_from_now).strip()))
        except (TypeError, ValueError):
            return None, None, "I couldn't understand how many minutes from now."
        if mins < 0:
            return None, None, "I can't schedule a message in the past."
        return max(60, mins * 60), f"in {mins} minute(s)", None
    if time_hhmm is not None and str(time_hhmm).strip() != "":
        hour, minute = _parse_clock(str(time_hhmm))
        if hour is None:
            return None, None, f"I couldn't understand the time '{time_hhmm}'."
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += datetime.timedelta(days=1)
        return (target - now).total_seconds(), f"at {hour:02d}:{minute:02d}", None
    return None, None, "Tell me when to send it - a time like 18:30, or minutes from now."


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
_SENDABLE_EXTS = (
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".csv", ".txt",
    ".md", ".markdown", ".rtf", ".odt", ".json", ".py", ".js", ".log", ".ipynb",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp",
    ".mp4", ".mkv", ".mov", ".mp3", ".wav", ".m4a",
    ".zip", ".rar", ".7z", ".apk",
    ".html", ".htm",
)


def _looks_like_file_path(s: str) -> bool:
    """True if the string is really a file path/name (ends in a known extension)
    rather than a sentence - so we never text a file path by mistake."""
    t = str(s or "").strip().strip('"').strip("'").rstrip(".")
    return t.lower().endswith(_SENDABLE_EXTS)


@tool(
    name="send_whatsapp",
    description=(
        "Send a plain TEXT WhatsApp message to a saved contact via the WhatsApp "
        "desktop app. TEXT ONLY. If the user wants to send a FILE, PDF, document, "
        "image, report or presentation (or 'the thing you just made'), do NOT use "
        "this — use `send_whatsapp_file` instead (this tool would only send words, "
        "not the file)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "Saved contact name or phone number."},
            "message": {"type": "string", "description": "The text message to send."},
        },
        "required": ["contact", "message"],
    },
)
def send_whatsapp(contact, message):
    try:
        msg = str(message or "").strip()
        # SAFETY NET: if the "message" is actually a file (path or name that
        # resolves to a real file), the user meant to SEND THAT FILE - attach it
        # instead of texting the path (the exact bug this fixes).
        if msg and _looks_like_file_path(msg):
            found = _resolve_file(msg)
            if found:
                log.info("send_whatsapp got a file path; routing to file send.")
                return send_whatsapp_file(contact, file_path=found)
        if not msg:
            return "What message would you like me to send?"
        # Resolve synchronously (immediate, accurate validation), then send on the
        # serialized GUI worker so the poll/voice loop isn't blocked for ~9-11s.
        number, error = _resolve_contact(contact)
        if error:
            return error

        def _run():
            ok, err = _send_desktop(number, msg)
            if ok:
                log.info("Sent WhatsApp (desktop) to %s", contact)
            try:
                ctx.notify(
                    f"WhatsApp to {contact} sent." if ok
                    else f"WhatsApp to {contact} couldn't be sent: {err}"
                )
            except Exception:  # noqa: BLE001
                pass

        _dispatch_gui(_run)
        return f"Sending your message to {contact} on WhatsApp now."
    except Exception as e:  # noqa: BLE001
        log.error("send_whatsapp failed: %s", e)
        return f"Sorry, I couldn't send the WhatsApp message to {contact}."


@tool(
    name="send_whatsapp_file",
    description=(
        "Send a FILE / DOCUMENT (PDF, image, etc.) as a WhatsApp ATTACHMENT to a "
        "saved contact. ALWAYS use this (not send_whatsapp) when the user wants to "
        "send/share a file, document, PDF, report, image, presentation or 'the "
        "thing you just made' to someone - send_whatsapp only sends text and would "
        "wrongly send the file PATH. If no file_path is given, the most recently "
        "created file is used. Optionally include a caption."
    ),
    parameters={
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "Saved contact name or phone number."},
            "file_path": {
                "type": "string",
                "description": "Path or name of the file to attach. Omit to send the "
                "file NEXUS most recently created (e.g. the PDF just made).",
            },
            "caption": {"type": "string", "description": "Optional caption/message to send with the file."},
        },
        "required": ["contact"],
    },
)
def send_whatsapp_file(contact, file_path=None, caption=None):
    try:
        number, error = _resolve_contact(contact)
        if error:
            return error
        path = _resolve_file(file_path)
        if not path:
            return ("I couldn't find the file to send. Tell me the file name, or "
                    "create it first and I'll attach it.")
        fname = os.path.basename(path)

        # Resolve synchronously; do the (longer) GUI attach/send on the serialized
        # worker so the poll/voice loop isn't blocked while WhatsApp pastes the file.
        def _run():
            ok, err = _send_file_desktop(number, path, caption, wait=DEFAULT_WAIT)
            if ok:
                log.info("Sent WhatsApp file '%s' to %s", fname, contact)
            try:
                ctx.notify(
                    f"Sent {fname} to {contact} on WhatsApp." if ok
                    else f"Couldn't send {fname} to {contact}: {err}"
                )
            except Exception:  # noqa: BLE001
                pass

        _dispatch_gui(_run)
        return f"Sending {fname} to {contact} on WhatsApp now."
    except Exception as e:  # noqa: BLE001
        log.error("send_whatsapp_file failed: %s", e)
        return f"Sorry, I couldn't send that file to {contact} on WhatsApp."


@tool(
    name="schedule_whatsapp",
    description=(
        "Schedule a WhatsApp text message to a saved contact for a future time "
        "using the WhatsApp desktop app. Provide either an absolute time "
        "(time_hhmm, e.g. '18:30' or '6:30 pm') OR a relative delay "
        "(minutes_from_now). NEXUS must stay running until the send time."
    ),
    parameters={
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "Saved contact name or phone number."},
            "message": {"type": "string", "description": "The text message to send."},
            "time_hhmm": {"type": "string", "description": "Absolute time, e.g. '18:30' or '6:30 pm'."},
            "minutes_from_now": {"type": "integer", "description": "Send this many minutes from now."},
        },
        "required": ["contact", "message"],
    },
)
def schedule_whatsapp(contact, message, time_hhmm=None, minutes_from_now=None):
    try:
        if not message or not str(message).strip():
            return "What message would you like me to schedule?"
        number, error = _resolve_contact(contact)
        if error:
            return error
        delay, label, terr = _delay_seconds(time_hhmm, minutes_from_now)
        if terr:
            return terr

        def _send():
            ok, _err = _send_desktop(number, message)
            try:
                ctx.notify(
                    f"WhatsApp to {contact} {'sent' if ok else 'could not be sent'} ({label})."
                )
            except Exception:
                pass

        # When the timer fires, hand the GUI send to the serialized worker so it
        # never fights a foreground send for keyboard focus.
        def _fire():
            _dispatch_gui(_send)

        t = threading.Timer(delay, _fire)
        t.daemon = True
        t.start()
        log.info("Scheduled WhatsApp to %s %s (%.0fs)", contact, label, delay)
        return f"Scheduled your WhatsApp message to {contact} {label}."
    except Exception as e:  # noqa: BLE001
        log.error("schedule_whatsapp failed: %s", e)
        return f"Sorry, I couldn't schedule the WhatsApp message to {contact}."


@tool(
    name="broadcast_whatsapp",
    description=(
        "Send the same WhatsApp text message to several saved contacts at once "
        "via the WhatsApp desktop app. Recipients are a comma-separated list of "
        "contact names or phone numbers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "contacts_csv": {"type": "string", "description": "Comma-separated names/numbers."},
            "message": {"type": "string", "description": "The text message to send to everyone."},
        },
        "required": ["contacts_csv", "message"],
    },
)
def broadcast_whatsapp(contacts_csv, message):
    try:
        if not message or not str(message).strip():
            return "What message would you like me to broadcast?"
        if not contacts_csv or not str(contacts_csv).strip():
            return "Who should I broadcast this to? Give me some contacts."
        raw = str(contacts_csv).replace(";", ",").replace("\n", ",")
        names = [p.strip() for p in raw.split(",") if p.strip()]
        if not names:
            return "I couldn't find any contacts to broadcast to."

        # Resolve contacts SYNCHRONOUSLY so the user gets immediate, accurate
        # validation, then run the (slow, GUI-driving) sends on a daemon thread
        # so the poll/voice loop is never blocked for ~11s per recipient.
        resolved, failed = [], []
        for name in names:
            number, error = _resolve_contact(name)
            if error:
                failed.append(name)
            else:
                resolved.append((name, number))
        if not resolved:
            return "I couldn't broadcast to anyone - check the names in data/contacts.json."

        def _run():
            sent, failed_send = [], list(failed)
            for name, number in resolved:
                ok, _err = _send_desktop(number, message)
                (sent if ok else failed_send).append(name)
                time.sleep(2)  # let the app settle before the next chat
            try:
                ctx.notify(
                    f"WhatsApp broadcast finished: sent to {len(sent)}; "
                    f"failed: {', '.join(failed_send) or 'none'}."
                )
            except Exception:  # noqa: BLE001
                pass

        # Run on the serialized GUI worker (one queued job) so the whole broadcast
        # never interleaves keystrokes with a foreground send.
        _dispatch_gui(_run)
        log.info("Broadcasting WhatsApp to %d contact(s) in background.", len(resolved))
        note = ""
        if failed:
            note = f" (couldn't find: {', '.join(failed)})"
        return (
            f"Broadcasting to {len(resolved)} contact(s) in the background{note}; "
            "I'll let you know when it's done."
        )
    except Exception as e:  # noqa: BLE001
        log.error("broadcast_whatsapp failed: %s", e)
        return "Sorry, I couldn't send the WhatsApp broadcast."


@tool(
    name="whatsapp_call",
    description="Open the WhatsApp desktop chat with a saved contact to start a voice call.",
    parameters={
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "Saved contact name or phone number."},
        },
        "required": ["contact"],
    },
)
def whatsapp_call(contact):
    return _place_call(contact, video=False)


@tool(
    name="whatsapp_video_call",
    description="Open the WhatsApp desktop chat with a saved contact to start a video call.",
    parameters={
        "type": "object",
        "properties": {
            "contact": {"type": "string", "description": "Saved contact name or phone number."},
        },
        "required": ["contact"],
    },
)
def whatsapp_video_call(contact):
    return _place_call(contact, video=True)


def _place_call(contact, video: bool):
    """Open the contact's desktop chat and best-effort click the call button."""
    kind = "video" if video else "voice"
    try:
        number, error = _resolve_contact(contact)
        if error:
            return error
        if not _open_desktop_chat(number):
            return "I couldn't open the WhatsApp desktop app."
        time.sleep(DEFAULT_WAIT)
        # Best-effort: click the voice/video call icon (top-right of the WhatsApp
        # window). Positions vary, so if this misses, the user can click manually.
        try:
            import pyautogui
            w, _h = pyautogui.size()
            target_x = int(w * (0.86 if not video else 0.90))
            pyautogui.moveTo(target_x, 95, duration=0.3)
            pyautogui.click()
        except Exception as e:  # noqa: BLE001
            log.warning("call button click failed: %s", e)
            return (
                f"I opened the chat with {contact}. Tap the {kind} call button "
                "at the top-right to start the call."
            )
        log.info("Initiated WhatsApp %s call (desktop) to %s", kind, contact)
        try:
            ctx.notify(f"WhatsApp {kind} call to {contact} started.")
        except Exception:
            pass
        return f"Starting a WhatsApp {kind} call with {contact}."
    except Exception as e:  # noqa: BLE001
        log.error("whatsapp %s call failed: %s", kind, e)
        return f"Sorry, I couldn't start the WhatsApp {kind} call to {contact}."
