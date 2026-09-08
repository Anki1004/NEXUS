"""Mobile control for NEXUS via Telegram (fresh full build).

Turns a Telegram bot into a phone remote for NEXUS. From your phone you can:

* TYPE a command          -> runs on the laptop, reply comes back.
* SEND A VOICE NOTE       -> transcribed (Groq Whisper) -> runs as a command.
* ATTACH ANY FILE         -> downloaded to Desktop/NEXUS_Inbox and remembered as
                             the "last file", so "send this to Papa" attaches it.
* GET PREVIEWS BACK       -> when NEXUS makes a PDF/image it's sent to your phone;
                             a built website is screenshotted and sent as a photo.

Built only on ``requests`` against the Telegram Bot HTTP API (long-poll
getUpdates in a daemon thread). main.py wires:

    safe_thread(telegram_bot.start)      # start()
    ctx.notify = telegram_bot.send       # push notifications to the phone

Public module API (unchanged + extended): start(), send(text), send_document(path,
caption), send_photo(path, caption), send_launcher_url(url), get_bot(), stop().
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

try:
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore

from core.context import ctx
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)

_API = "https://api.telegram.org/bot{token}/{method}"
_FILE_API = "https://api.telegram.org/file/bot{token}/{path}"
_POLL_TIMEOUT = 30
_HTTP_TIMEOUT = _POLL_TIMEOUT + 15
_MAX_MSG_LEN = 4096

# Files we'll send back to the phone as a document when NEXUS produces them.
_DOC_EXTS = (".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".csv",
             ".txt", ".md", ".zip")
# Images go back as inline PHOTOS (screenshots, webcam, posters, generated images).
_IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
_WEB_EXTS = (".html", ".htm")

# Tappable / spoken QUICK ACTIONS -> direct tool calls (instant, no LLM routing).
_QUICK_ACTIONS = {
    "security_on": ("security_mode", {"action": "arm"}),
    "security on": ("security_mode", {"action": "arm"}),
    "arm security": ("security_mode", {"action": "arm"}),
    "arm": ("security_mode", {"action": "arm"}),
    "security_off": ("security_mode", {"action": "disarm"}),
    "security off": ("security_mode", {"action": "disarm"}),
    "disarm security": ("security_mode", {"action": "disarm"}),
    "disarm": ("security_mode", {"action": "disarm"}),
    "security_status": ("security_mode", {"action": "status"}),
    "security status": ("security_mode", {"action": "status"}),
    "lock": ("power_control", {"action": "lock"}),
    "lock pc": ("power_control", {"action": "lock"}),
    "lock my pc": ("power_control", {"action": "lock"}),
    "unlock": ("unlock_pc", {}),
    "unlock pc": ("unlock_pc", {}),
    "unlock my pc": ("unlock_pc", {}),
    "screenshot": ("take_screenshot", {}),
    "take a screenshot": ("take_screenshot", {}),
    "webcam": ("webcam_photo", {}),
    "webcam photo": ("webcam_photo", {}),
    "free ram": ("free_up_ram", {}),
    "free up ram": ("free_up_ram", {}),
    "freeram": ("free_up_ram", {}),
    "free memory": ("free_up_ram", {}),
    "clean": ("free_up_ram", {}),
    "cleanup": ("free_up_ram", {}),
    "clean pc": ("free_up_ram", {}),
    "clean my pc": ("free_up_ram", {}),
    "boost": ("free_up_ram", {}),
    "deep clean": ("free_up_ram", {"deep": True}),
}

# SLOW Claude-powered shortcuts -> run on the WORKER thread (not inline), with an
# "on it" ack. File-based ones use the most recently uploaded file automatically.
_CLAUDE_ACTIONS = {
    "analyze data": ("analyze_data", {}), "data analysis": ("analyze_data", {}),
    "analyse data": ("analyze_data", {}), "analyze": ("analyze_data", {}),
    "translate": ("translate_doc", {}), "translate this": ("translate_doc", {}),
    "translate to hindi": ("translate_doc", {}), "hindi translate": ("translate_doc", {}),
    "review code": ("review_code", {}), "code review": ("review_code", {}),
    "review": ("review_code", {}),
    "screen help": ("screen_help", {}), "screenhelp": ("screen_help", {}),
    "read my screen": ("screen_help", {}), "what's on my screen": ("screen_help", {}),
    "whats on my screen": ("screen_help", {}), "screen pe kya hai": ("screen_help", {}),
}


def _setting(key: str, default=""):
    s = getattr(ctx, "settings", None)
    if s is None:
        # main.py starts subsystems BEFORE build_core sets ctx.settings, so fall
        # back to the global settings object (always available) - otherwise the
        # Telegram bot would see no token and silently disable itself.
        try:
            from config.settings import settings as s
        except Exception:  # noqa: BLE001
            return default
    try:
        return s.get(key, default)
    except Exception:  # noqa: BLE001
        return getattr(s, key, default)


class TelegramBot:
    """Telegram phone-remote for NEXUS (text + voice + files + previews back)."""

    def __init__(self, token, chat_id, on_message=None) -> None:
        self.token = str(token).strip() if token else ""
        self.chat_id = str(chat_id).strip() if chat_id else ""
        self.on_message = on_message
        self._offset = 0
        self._thread = None
        self._stop = threading.Event()
        self._session = requests.Session() if requests else None
        # Single-worker queue: heavy updates (brain.handle / code / research /
        # file reads) run here so the poll loop keeps calling getUpdates and
        # quick actions like 'cancel'/'stop'/'lock' still arrive immediately.
        # ONE worker preserves ordering and avoids brain thread-safety issues.
        self._work: "queue.Queue[dict]" = queue.Queue()
        self._worker = None
        # File-browser state: short token -> absolute path (callback_data is
        # capped at 64 bytes, so we can't put full paths in buttons).
        self._paths: dict[str, str] = {}
        self._ptok = 0
        # When set, the user's next text is a coding task for this existing folder.
        self._pending_code: str | None = None
        # When set, the user uploaded an image with no caption; their next text is
        # the edit instruction for this image.
        self._pending_image: str | None = None

    # ------------------------------------------------------------------ #
    # HTTP
    # ------------------------------------------------------------------ #
    def _api(self, method, params=None, files=None, timeout=20):
        if requests is None or not self.token:
            return None
        url = _API.format(token=self.token, method=method)
        try:
            sess = self._session or requests
            resp = sess.post(url, data=(params or {}), files=files, timeout=timeout)
            data = resp.json()
        except Exception as e:  # noqa: BLE001
            log.debug("Telegram %s failed: %s", method, e)
            return None
        if not data.get("ok"):
            log.warning("Telegram %s error: %s", method, data.get("description"))
            return None
        return data.get("result")

    # ------------------------------------------------------------------ #
    # Inbox / downloads
    # ------------------------------------------------------------------ #
    def _inbox(self) -> Path:
        return nexus_dir("Inbox")  # Desktop\NEXUS\Inbox

    def _download(self, file_id: str, fallback_name: str = "file") -> str | None:
        """Download a Telegram file by id into the inbox. Returns the local path."""
        info = self._api("getFile", {"file_id": file_id})
        if not info or not info.get("file_path"):
            return None
        fp = info["file_path"]
        try:
            url = _FILE_API.format(token=self.token, path=fp)
            sess = self._session or requests
            r = sess.get(url, timeout=120)
            if not r.ok or not r.content:
                return None
        except Exception as e:  # noqa: BLE001
            log.error("Telegram file download failed: %s", e)
            return None
        name = os.path.basename(fp) or fallback_name
        out = self._inbox() / name
        try:
            # Avoid clobbering an identically-named earlier file.
            if out.exists():
                stem, ext = os.path.splitext(name)
                out = self._inbox() / f"{stem}_{int(time.time())}{ext}"
            out.write_bytes(r.content)
            return str(out)
        except Exception as e:  # noqa: BLE001
            log.error("Could not save downloaded file: %s", e)
            return None

    def _augment_with_file(self, path: str, request: str) -> str:
        """When the user sends a file WITH a command, read the file's content and
        hand it to the brain inline, so it acts on the real file instead of asking
        for it again."""
        ext = os.path.splitext(path)[1].lower()
        name = os.path.basename(path)
        content = ""
        try:
            if ext == ".pdf":
                from tools.documents import read_pdf
                content = read_pdf(path)
            elif ext in (".docx", ".doc", ".pptx", ".xlsx"):
                from tools.documents import read_document
                content = read_document(path)
            elif ext in (".txt", ".md", ".markdown", ".csv", ".json", ".py", ".js",
                         ".html", ".htm", ".log", ".yml", ".yaml", ".xml", ".rtf"):
                from tools.file_ops import read_file
                content = read_file(path)
        except Exception as e:  # noqa: BLE001
            log.debug("augment read failed: %s", e)
        content = (content or "").strip()
        bad = content.lower().startswith(("sorry", "i couldn't", "error", "i didn't"))
        if content and not bad:
            return (f'The user attached a file named "{name}" (saved at {path}). '
                    "Here is its ACTUAL content — use it directly and do NOT ask the "
                    "user to upload or paste it again:\n\n"
                    "--- FILE CONTENT START ---\n" + content[:8000] +
                    "\n--- FILE CONTENT END ---\n\n"
                    f"User request about this file: {request}")
        # Couldn't extract text (e.g. an image) — give the path + how to use it.
        return (f'The user attached a file "{name}" at {path}. You can read it with '
                "read_pdf / read_document / read_file on that path, or describe it if "
                f"it's an image. Do NOT ask them to upload it again. Request: {request}")

    def _do_image_edit(self, chat_id, image_path: str, instruction: str) -> None:
        """Edit an uploaded image with ChatGPT and send the result back to the
        phone. Runs on a daemon thread so the ~1-minute GUI flow doesn't block the
        Telegram poll loop (other phone commands stay responsive)."""
        def _work():
            before = getattr(ctx, "last_file", None)
            try:
                from core.registry import registry
                res = registry.call("edit_image_chatgpt",
                                    {"image_path": image_path, "instruction": instruction})
            except Exception as e:  # noqa: BLE001
                res = f"Couldn't edit that image: {e}"
            self._send_to(chat_id, str(res))
            after = getattr(ctx, "last_file", None)
            if after and after != before and os.path.isfile(after):
                self._preview_artifact(after)   # edited image -> phone (as a photo)
        import threading
        threading.Thread(target=_work, name="nexus-image-edit", daemon=True).start()

    def _transcribe(self, path: str) -> str | None:
        """Transcribe an audio file to text via Groq Whisper. None on failure."""
        keys = _setting("GROQ_API_KEYS", []) or getattr(
            getattr(ctx, "settings", None), "GROQ_API_KEYS", [])
        if not keys:
            return None
        try:
            with open(path, "rb") as fh:
                r = (self._session or requests).post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": "Bearer " + keys[0]},
                    files={"file": (os.path.basename(path), fh)},
                    data={"model": "whisper-large-v3", "response_format": "text"},
                    timeout=90,
                )
            if r.ok:
                return (r.text or "").strip()
            log.warning("Groq transcribe %s: %s", r.status_code, r.text[:160])
        except Exception as e:  # noqa: BLE001
            log.error("transcription failed: %s", e)
        return None

    # ------------------------------------------------------------------ #
    # Outbound
    # ------------------------------------------------------------------ #
    def _send_to(self, chat_id, text: str) -> bool:
        if not text:
            return False
        ok = True
        text = str(text)
        for i in range(0, len(text), _MAX_MSG_LEN):
            r = self._api("sendMessage", {"chat_id": chat_id,
                                          "text": text[i:i + _MAX_MSG_LEN],
                                          "disable_web_page_preview": True})
            ok = ok and (r is not None)
        return ok

    def send(self, text: str) -> bool:
        if not self.chat_id:
            return False
        try:
            return self._send_to(self.chat_id, text)
        except Exception as e:  # noqa: BLE001
            log.error("Telegram send failed: %s", e)
            return False

    def send_document(self, path: str, caption: str = "") -> bool:
        if not self.chat_id or not path or not os.path.isfile(path):
            return False
        try:
            with open(path, "rb") as fh:
                r = self._api("sendDocument",
                              {"chat_id": self.chat_id, "caption": (caption or "")[:1000]},
                              files={"document": (os.path.basename(path), fh)},
                              timeout=180)
            return r is not None
        except Exception as e:  # noqa: BLE001
            log.error("Telegram send_document failed: %s", e)
            return False

    def send_photo(self, path: str, caption: str = "") -> bool:
        if not self.chat_id or not path or not os.path.isfile(path):
            return False
        try:
            with open(path, "rb") as fh:
                r = self._api("sendPhoto",
                              {"chat_id": self.chat_id, "caption": (caption or "")[:1000]},
                              files={"photo": (os.path.basename(path), fh)},
                              timeout=120)
            return r is not None
        except Exception as e:  # noqa: BLE001
            log.error("Telegram send_photo failed: %s", e)
            return False

    def send_launcher_url(self, url: str) -> bool:
        return self._send_to(self.chat_id, f"NEXUS launcher is live:\n{url}") if url else False

    # ------------------------------------------------------------------ #
    # Preview-back
    # ------------------------------------------------------------------ #
    def _preview_artifact(self, path: str, caption: str = "Here you go 👇") -> None:
        """Send a freshly-made artifact to the phone (screenshot a site, else file)."""
        try:
            ext = Path(path).suffix.lower()
            if ext in _IMG_EXTS:
                # screenshots, webcam photos, posters, generated images -> inline photo
                self.send_photo(path, Path(path).name)
            elif ext in _WEB_EXTS:
                from core import render  # lazy
                shot = self._inbox() / (Path(path).stem + "_preview.png")
                if render.screenshot_url(path, str(shot), 1280, 1600):
                    if self.send_photo(str(shot), "🌐 Website preview"):
                        return
                self.send_document(path, "🌐 " + Path(path).name)
            elif ext in _DOC_EXTS:
                self.send_document(path, caption)
        except Exception as e:  # noqa: BLE001
            log.debug("preview-back failed: %s", e)

    # ------------------------------------------------------------------ #
    # File browser (interactive, via inline-keyboard buttons)
    # ------------------------------------------------------------------ #
    _BROWSE_PER_PAGE = 8

    # Path segments that must never be sent/browsed, even inside an allowed root
    # (cookies, credentials, key stores, the .env with API keys, etc.).
    _BLOCK_SEGMENTS = (".ssh", ".env", "appdata", "cookies", "login data",
                       "credentials", ".aws", ".gnupg", "id_rsa", ".git/config",
                       "key3.db", "key4.db", "logins.json")

    @property
    def _full_disk(self) -> bool:
        """Owner opt-in to browse the whole disk (default OFF = safe-by-default)."""
        try:
            v = _setting("TELEGRAM_FULL_DISK", "")
            return str(v).strip().lower() in ("1", "true", "yes", "on")
        except Exception:  # noqa: BLE001
            return False

    def _allowed_roots(self):
        """Resolved, lowercased allow-list of roots the browser may touch."""
        h = Path(os.path.expanduser("~"))
        cands = [h / "Desktop", h / "Downloads", h / "Documents",
                 h / "Pictures", h / "Videos", h / "Music",
                 h / "Desktop" / "NEXUS",
                 h / "OneDrive" / "Desktop", h / "OneDrive" / "Documents"]
        roots = []
        for p in cands:
            try:
                roots.append(os.path.realpath(str(p)).lower())
            except Exception:  # noqa: BLE001
                pass
        return roots

    def _allowed(self, path) -> bool:
        """True if `path` is inside an allowed root (or full-disk is opted in)
        and contains no blocked segment."""
        try:
            rp = os.path.realpath(str(path)).lower()
        except Exception:  # noqa: BLE001
            return False
        low = rp.replace("\\", "/")
        if any(seg in low for seg in self._BLOCK_SEGMENTS):
            return False
        if self._full_disk:
            return True
        return any(rp == r or rp.startswith(r + os.sep)
                   for r in self._allowed_roots())

    def _reg_path(self, path) -> str:
        """Map a path to a short token (callback_data is capped at 64 bytes)."""
        self._ptok += 1
        tok = str(self._ptok)
        self._paths[tok] = str(path)
        if len(self._paths) > 4000:  # keep memory bounded
            for k in list(self._paths)[:2000]:
                self._paths.pop(k, None)
        return tok

    def _browse_roots(self):
        h = Path(os.path.expanduser("~"))
        cands = [("🖥 Desktop", h / "Desktop"), ("⬇ Downloads", h / "Downloads"),
                 ("📄 Documents", h / "Documents"),
                 ("🖼 Pictures", h / "Pictures"), ("🎬 Videos", h / "Videos"),
                 ("🎵 Music", h / "Music"),
                 ("☁ OneDrive Desktop", h / "OneDrive" / "Desktop"),
                 ("☁ OneDrive Docs", h / "OneDrive" / "Documents")]
        # Whole-home + every drive are only exposed when the owner opts into
        # full-disk browsing; by default we stay within the NEXUS/output scope.
        if self._full_disk:
            cands.append(("🏠 Home (whole user folder)", h))
        out, seen = [], set()
        for label, p in cands:
            try:
                if p.exists() and str(p).lower() not in seen:
                    seen.add(str(p).lower()); out.append((label, p))
            except Exception:  # noqa: BLE001
                pass
        if self._full_disk:
            import string
            for d in string.ascii_uppercase:
                dp = Path(f"{d}:/")
                try:
                    if dp.exists():
                        out.append((f"💽 {d}: drive", dp))
                except Exception:  # noqa: BLE001
                    pass
        return out

    def _send_or_edit(self, chat_id, text, kb, message_id=None):
        params = {"chat_id": chat_id, "text": text, "reply_markup": json.dumps(kb)}
        if message_id:
            params["message_id"] = message_id
            if self._api("editMessageText", params) is not None:
                return
            params.pop("message_id", None)
        self._api("sendMessage", params)

    def _send_browser(self, chat_id, path=None, page=0, message_id=None):
        """Render one level of the file browser as tappable buttons."""
        # Roots view.
        if path is None:
            rows = [[{"text": label, "callback_data": "cd:" + self._reg_path(p)}]
                    for label, p in self._browse_roots()]
            rows.append([{"text": "✖ Close", "callback_data": "close"}])
            self._send_or_edit(chat_id, "📁 Browse your laptop — pick a location:",
                               {"inline_keyboard": rows}, message_id)
            return
        # Scope guard: never browse outside the allowed roots (unless full-disk
        # is opted in) — fall back to the safe roots view.
        if not self._allowed(path):
            self._send_or_edit(
                chat_id, "🚫 That location is outside the allowed folders.",
                {"inline_keyboard": [[{"text": "🏠 Roots", "callback_data": "root"},
                                      {"text": "✖ Close", "callback_data": "close"}]]},
                message_id)
            return
        p = Path(path)
        try:
            entries = sorted([e for e in p.iterdir() if not e.name.startswith(".")],
                             key=lambda e: (e.is_file(), e.name.lower()))
        except Exception:  # noqa: BLE001 - permission denied etc.
            self._send_or_edit(
                chat_id, f"🚫 Can't open {p.name or path}.",
                {"inline_keyboard": [
                    [{"text": "⬆ Up", "callback_data": "cd:" + self._reg_path(p.parent)}],
                    [{"text": "🏠 Roots", "callback_data": "root"},
                     {"text": "✖ Close", "callback_data": "close"}]]},
                message_id)
            return
        per = self._BROWSE_PER_PAGE
        total = len(entries)
        pages = max(1, (total + per - 1) // per)
        page = max(0, min(page, pages - 1))
        rows = []
        for e in entries[page * per:(page + 1) * per]:
            try:
                isdir = e.is_dir()
            except Exception:  # noqa: BLE001
                isdir = False
            icon, act = ("📁", "cd:") if isdir else ("📄", "gf:")
            rows.append([{"text": f"{icon} {e.name[:50]}",
                          "callback_data": act + self._reg_path(e)}])
        nav = []
        if page > 0:
            nav.append({"text": "◀ Prev", "callback_data": f"pg:{self._reg_path(p)}:{page-1}"})
        nav.append({"text": "⬆ Up", "callback_data": "cd:" + self._reg_path(p.parent)})
        if page < pages - 1:
            nav.append({"text": "Next ▶", "callback_data": f"pg:{self._reg_path(p)}:{page+1}"})
        rows.append(nav)
        # Act on THIS folder: open it in VS Code + Claude Code and take a task.
        rows.append([{"text": "🤖 Code here (VS Code + Claude)",
                      "callback_data": "code:" + self._reg_path(p)}])
        rows.append([{"text": "🏠 Roots", "callback_data": "root"},
                     {"text": "✖ Close", "callback_data": "close"}])
        header = (f"📂 {p}\n(empty)" if total == 0 else
                  f"📂 {p}\n({total} items" + (f" · page {page+1}/{pages}" if pages > 1 else "") + ")")
        self._send_or_edit(chat_id, header, {"inline_keyboard": rows}, message_id)

    def _handle_callback(self, cb: dict) -> None:
        try:
            cid = ((cb.get("message") or {}).get("chat") or {}).get("id")
            mid = (cb.get("message") or {}).get("message_id")
            cqid = cb.get("id")
            data = cb.get("data") or ""
            # Callbacks carry no pairing text, so they can NEVER establish the
            # first bind — require an already-bound, matching chat id.
            if not self.chat_id or str(cid) != self.chat_id:
                self._api("answerCallbackQuery", {"callback_query_id": cqid, "text": "Not authorized"})
                return
            self._api("answerCallbackQuery", {"callback_query_id": cqid})
            if data == "close":
                self._api("editMessageText", {"chat_id": cid, "message_id": mid,
                                              "text": "📁 Browser closed."})
            elif data == "root":
                self._send_browser(cid, None, message_id=mid)
            elif data.startswith("cd:"):
                path = self._paths.get(data[3:])
                if path and not self._allowed(path):
                    self._send_to(cid, "🚫 Outside allowed folders.")
                    return
                if path:
                    self._send_browser(cid, path, message_id=mid)
                else:
                    self._send_to(cid, "That link expired — send 'browse' again.")
            elif data.startswith("pg:"):
                _, tok, pg = data.split(":", 2)
                path = self._paths.get(tok)
                if path and not self._allowed(path):
                    self._send_to(cid, "🚫 Outside allowed folders.")
                    return
                if path:
                    self._send_browser(cid, path, page=int(pg), message_id=mid)
            elif data.startswith("code:"):
                path = self._paths.get(data[5:])
                if path and not self._allowed(path):
                    self._send_to(cid, "🚫 Outside allowed folders.")
                    return
                if path and os.path.isdir(path):
                    self._pending_code = path
                    self._send_to(cid, f"📂 Selected: {path}\n\n🤖 Now send the coding "
                                       "task for Claude Code (e.g. \"add a dark-mode "
                                       "toggle\" or \"fix the login bug\"). I'll open it "
                                       "in VS Code and hand Claude the task.")
                else:
                    self._send_to(cid, "That folder is gone — browse again.")
            elif data.startswith("gf:"):
                path = self._paths.get(data[3:])
                if path and not self._allowed(path):
                    self._send_to(cid, "🚫 Outside allowed folders.")
                    return
                if not path or not os.path.isfile(path):
                    self._send_to(cid, "That file is gone.")
                    return
                try:
                    mb = os.path.getsize(path) / (1024 * 1024)
                except Exception:  # noqa: BLE001
                    mb = 0
                if mb > 49:
                    self._send_to(cid, f"'{os.path.basename(path)}' is {mb:.0f} MB — too big "
                                       "to send over Telegram (limit ~50 MB).")
                    return
                try:
                    ctx.last_file = path   # so NEXUS can act on it next ("summarize this")
                except Exception:  # noqa: BLE001
                    pass
                ext = os.path.splitext(path)[1].lower()
                ok = (self.send_photo(path, os.path.basename(path))
                      if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp")
                      else self.send_document(path, os.path.basename(path)))
                if not ok:
                    self._send_to(cid, "Couldn't send that file.")
        except Exception as e:  # noqa: BLE001
            log.error("Telegram callback failed: %s", e)

    # ------------------------------------------------------------------ #
    # Inbound
    # ------------------------------------------------------------------ #
    def _persist_chat(self, chat_id) -> None:
        self.chat_id = str(chat_id)
        try:
            from config.settings import settings as s
            (Path(s.DATA_DIR) / "telegram_chat.json").write_text(
                json.dumps({"chat_id": self.chat_id}), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _authorize(self, chat_id, text: str = "") -> bool:
        """Authorize the chat.

        Trust-on-first-use is GONE: the bot token is public-facing, so we never
        auto-bind to whoever messages first. If no chat is bound yet, the only
        way to pair is to send the one-time secret JARVIS_MOBILE_TOKEN; any other
        message gets a "send the pairing code" prompt and is refused.
        """
        if self.chat_id:
            return str(chat_id) == self.chat_id
        pair = str(_setting("JARVIS_MOBILE_TOKEN", "") or "").strip()
        if pair and (text or "").strip() == pair:
            self._persist_chat(chat_id)
            self._send_to(chat_id, "✅ Paired! I'm NEXUS — your laptop's now in "
                                   "your pocket. Send me text, a voice note, or a "
                                   "file (with 'send this to <name>').")
            return True
        self._send_to(chat_id, "🔒 Send the pairing code (JARVIS_MOBILE_TOKEN) to "
                               "connect this chat.")
        return False

    def _handle_update(self, update: dict) -> None:
        try:
            uid = update.get("update_id")
            if isinstance(uid, int):
                self._offset = max(self._offset, uid + 1)
            # Inline-keyboard button taps (the file browser) arrive as callbacks.
            cb = update.get("callback_query")
            if isinstance(cb, dict):
                self._handle_callback(cb)
                return
            msg = update.get("message") or update.get("edited_message")
            if not isinstance(msg, dict):
                return
            chat_id = (msg.get("chat") or {}).get("id")
            # Extract the message text up-front so it can be used as the one-time
            # pairing code when no chat is bound yet (no trust-on-first-use).
            msg_text = (msg.get("text") or msg.get("caption") or "").strip()
            if not self._authorize(chat_id, msg_text):
                log.warning("Ignoring Telegram msg from unauthorized chat %s.", chat_id)
                return

            command = None

            # 1) Voice / audio -> transcribe.
            voice = msg.get("voice") or msg.get("audio")
            if voice and voice.get("file_id"):
                self._send_to(chat_id, "🎙️ Transcribing…")
                apath = self._download(voice["file_id"], "voice.ogg")
                # Ensure a whisper-friendly extension.
                if apath and not apath.lower().endswith(
                        (".ogg", ".oga", ".mp3", ".wav", ".m4a", ".webm")):
                    try:
                        newp = apath + ".ogg"; os.rename(apath, newp); apath = newp
                    except Exception:  # noqa: BLE001
                        pass
                text = self._transcribe(apath) if apath else None
                if not text:
                    self._send_to(chat_id, "Couldn't understand the audio — type it instead?")
                    return
                self._send_to(chat_id, f'🗣️ "{text}"')
                command = text

            # 2) Document / photo -> save + remember as last_file.
            elif msg.get("document") or msg.get("photo"):
                doc_mime = ""
                if msg.get("document"):
                    doc = msg["document"]; fid = doc.get("file_id"); nm = doc.get("file_name", "file")
                    doc_mime = (doc.get("mime_type") or "").lower()
                else:
                    photos = msg.get("photo") or []
                    fid = photos[-1].get("file_id") if photos else None; nm = "photo.jpg"
                    doc_mime = "image/jpeg"
                fpath = self._download(fid, nm) if fid else None
                if not fpath:
                    self._send_to(chat_id, "I couldn't download that file, try again.")
                    return
                try:
                    ctx.last_file = fpath
                    ctx.last_upload = fpath   # source pointer for image-edit
                except Exception:  # noqa: BLE001
                    pass
                cap = (msg.get("caption") or "").strip()
                ext = os.path.splitext(fpath)[1].lower()

                # IMAGE uploads -> edit with ChatGPT (image-director skill).
                # Classify by extension OR the Telegram mime-type (uncompressed image
                # documents may have an odd/missing extension).
                if ext in _IMG_EXTS or doc_mime.startswith("image/"):
                    self._pending_image = None   # a new upload supersedes any stale one
                    if cap:
                        self._send_to(chat_id, "🎨 On it — editing your image with "
                                               "ChatGPT… (~1 min; don't use the laptop "
                                               "while it works).")
                        self._do_image_edit(chat_id, fpath, cap)
                    else:
                        self._pending_image = fpath
                        self._send_to(chat_id, f'🖼️ Got your image "{os.path.basename(fpath)}". '
                                               "What edit should I make? e.g. \"make it a "
                                               "cartoon\", \"remove the background\", \"black "
                                               "and white\".")
                    return

                if cap:
                    # Read the file's content and hand it to the brain inline so it
                    # actually works on the attached file (e.g. "improve this resume").
                    command = self._augment_with_file(fpath, cap)
                else:
                    self._send_to(chat_id, f'📎 Got "{os.path.basename(fpath)}". What '
                                           "should I do with it? e.g. \"improve this and "
                                           "send a PDF\" or \"send this to Papa\".")
                    return

            # 3) Plain text.
            elif msg.get("text"):
                command = msg["text"].strip()

            if not command:
                return

            # If an image was just uploaded without a caption, this text is the
            # edit instruction for it — UNLESS it's clearly a different command
            # (a slash command, the browser, or a known quick action), which wins.
            if self._pending_image:
                low = command.strip().lower()
                qk = low.rstrip("!. ")
                if low in ("cancel", "stop"):
                    self._pending_image = None
                    self._send_to(chat_id, "Okay, cancelled the image edit.")
                    return
                is_other = (command.startswith("/") or qk in _QUICK_ACTIONS
                            or qk in ("browse", "files", "file browser", "explorer",
                                      "browse files", "open files"))
                if is_other:
                    self._pending_image = None   # let the real command run
                else:
                    img = self._pending_image
                    self._pending_image = None
                    self._send_to(chat_id, "🎨 On it — editing your image with ChatGPT… "
                                           "(~1 min; don't use the laptop while it works).")
                    self._do_image_edit(chat_id, img, command)
                    return

            # If a folder was just selected for coding, this message is the task:
            # open that EXISTING folder in VS Code + Claude Code with the task.
            if self._pending_code and command.strip().lower() not in ("cancel", "stop"):
                folder = self._pending_code
                self._pending_code = None
                self._send_to(chat_id, f"🤖 Opening {os.path.basename(folder)} in VS Code + "
                                       "Claude Code and handing over the task… (don't touch "
                                       "the laptop's keyboard/mouse while it sets up).")
                try:
                    from core.registry import registry
                    res = registry.call("code_with_claude",
                                        {"task": command, "folder_path": folder})
                except Exception as e:  # noqa: BLE001
                    res = f"Couldn't start coding: {e}"
                self._send_to(chat_id, str(res))
                return
            if self._pending_code and command.strip().lower() in ("cancel", "stop"):
                self._pending_code = None
                self._send_to(chat_id, "Cancelled.")
                return

            # Slash-menu commands ("/browse", "/research x") -> treat naturally.
            if command.startswith("/"):
                command = command[1:].strip()

            # File browser: open the interactive folder navigator.
            if command.lower() in ("browse", "files", "file browser", "explorer",
                                    "browse files", "open files"):
                self._send_browser(chat_id, None)
                return

            # Quick actions (security/lock/unlock/screenshot/webcam) - run the
            # tool directly so taps & one-word commands are instant and reliable.
            qk = command.strip().lower().rstrip("!. ")
            if qk in _QUICK_ACTIONS:
                tool_name, targs = _QUICK_ACTIONS[qk]
                before = getattr(ctx, "last_file", None)
                try:
                    from core.registry import registry
                    res = registry.call(tool_name, targs)
                except Exception as e:  # noqa: BLE001
                    res = f"Couldn't do that: {e}"
                self._send_to(chat_id, str(res))
                after = getattr(ctx, "last_file", None)
                if after and after != before and os.path.isfile(after):
                    self._preview_artifact(after)   # webcam/screenshot photo -> phone
                return

            # Slow Claude-powered shortcuts (analyze / translate / review / screen):
            # this code already runs on the worker thread, so it won't block the
            # poll loop. Ack, run the tool, then send the result + any artifact.
            if qk in _CLAUDE_ACTIONS:
                tool_name, targs = _CLAUDE_ACTIONS[qk]
                self._send_to(chat_id, "🤖 On it — Claude is working on this (~1-2 min). "
                                       "I'll send the result here.")
                before = getattr(ctx, "last_file", None)
                try:
                    from core.registry import registry
                    res = registry.call(tool_name, targs)
                except Exception as e:  # noqa: BLE001
                    res = f"Couldn't do that: {e}"
                self._send_to(chat_id, str(res))
                after = getattr(ctx, "last_file", None)
                if after and after != before and os.path.isfile(after):
                    self._preview_artifact(after)   # PDF / screenshot -> phone
                return

            # Heavy commands (research / build / document) take a while - let the
            # user know it's working so they don't think it hung.
            low = command.lower()
            if any(k in low for k in ("deep research", "research", "build ",
                                      "website", "presentation", " ppt", "report on",
                                      "make a pdf", "create a pdf", "code ",
                                      "image", "picture", "photo of", "banao",
                                      "draw ", "logo", "poster", "wallpaper")):
                self._send_to(chat_id, "⏳ On it — this can take a minute. I'll send "
                                       "the result here when it's ready.")

            # Run it. Track last_file so a NEW artifact can be previewed back.
            before = getattr(ctx, "last_file", None)
            reply = None
            if callable(self.on_message):
                try:
                    reply = self.on_message(command)
                except Exception as e:  # noqa: BLE001
                    log.error("on_message failed: %s", e)
                    reply = "Sorry, I hit an error handling that."
            if reply:
                self._send_to(chat_id, str(reply))
            after = getattr(ctx, "last_file", None)
            if after and after != before and os.path.isfile(after):
                self._preview_artifact(after)
        except Exception as e:  # noqa: BLE001
            log.error("Telegram update handling failed: %s", e)

    def _is_fast_update(self, update: dict) -> bool:
        """True for instant updates safe to run on the poll thread itself:
        callback button taps, the file browser, quick actions, and cancel/stop.
        These must stay responsive even while a heavy command runs in the worker.
        Heavy paths (LLM routing, code, research, file reads) return False so the
        poll thread keeps calling getUpdates instead of blocking on them."""
        try:
            if isinstance(update.get("callback_query"), dict):
                return True
            msg = update.get("message") or update.get("edited_message")
            if not isinstance(msg, dict):
                return True  # nothing to do; cheap no-op
            # Anything with media (voice/file/photo) may download/transcribe/read
            # synchronously, so treat it as heavy.
            if (msg.get("voice") or msg.get("audio") or msg.get("document")
                    or msg.get("photo")):
                return False
            text = (msg.get("text") or "").strip()
            if not text:
                return False
            low = text.lower()
            cmd = low.lstrip("/").strip()
            qk = cmd.rstrip("!. ")
            if qk in ("cancel", "stop"):
                return True
            if qk in _QUICK_ACTIONS:
                return True
            if cmd in ("browse", "files", "file browser", "explorer",
                       "browse files", "open files"):
                return True
            return False
        except Exception:  # noqa: BLE001
            return False

    def _worker_loop(self) -> None:
        """Single serialized worker draining heavy updates. Preserves ordering
        and avoids brain.handle thread-safety concerns while the poll thread
        stays free to keep fetching getUpdates."""
        while not self._stop.is_set():
            try:
                update = self._work.get(timeout=1.0)
            except queue.Empty:
                continue
            if update is None:  # sentinel -> shutdown
                break
            try:
                self._handle_update(update)
            except Exception as e:  # noqa: BLE001
                log.error("Telegram worker handling failed: %s", e)
            finally:
                try:
                    self._work.task_done()
                except Exception:  # noqa: BLE001
                    pass

    def _poll_loop(self) -> None:
        if requests is None or not self.token:
            log.warning("Telegram not started (no requests/token).")
            return
        log.info("Telegram long-poll loop started (@mobile bridge).")
        backoff = 1.0
        try:
            pend = self._api("getUpdates", {"timeout": 0, "offset": -1}, timeout=20)
            if pend:
                last = pend[-1].get("update_id")
                if isinstance(last, int):
                    self._offset = last + 1
        except Exception:  # noqa: BLE001
            pass
        while not self._stop.is_set():
            try:
                updates = self._api("getUpdates", {
                    "timeout": _POLL_TIMEOUT, "offset": self._offset,
                    "allowed_updates": '["message","edited_message","callback_query"]',
                }, timeout=_HTTP_TIMEOUT)
                if updates is None:
                    if self._stop.wait(backoff):
                        break
                    backoff = min(backoff * 2, 30.0)
                    continue
                backoff = 1.0
                for u in updates:
                    if self._stop.is_set():
                        break
                    if not isinstance(u, dict):
                        continue
                    # Advance the offset BEFORE dispatching so a queued/slow
                    # update is never re-fetched while the worker is busy.
                    uid = u.get("update_id")
                    if isinstance(uid, int):
                        self._offset = max(self._offset, uid + 1)
                    # Fast (instant) updates run inline so cancel/stop/quick
                    # actions stay responsive; heavy work goes to the 1-worker
                    # queue so getUpdates keeps running.
                    if self._is_fast_update(u):
                        self._handle_update(u)
                    else:
                        self._work.put(u)
            except Exception as e:  # noqa: BLE001
                log.error("Telegram poll error: %s", e)
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, 30.0)
        log.info("Telegram long-poll loop stopped.")

    def start(self):
        if requests is None or not self.token:
            log.warning("Cannot start Telegram bot (no requests/token).")
            return None
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop.clear()
        # Register a tappable command menu (best-effort).
        try:
            self._api("setMyCommands", {"commands": json.dumps([
                {"command": "browse", "description": "Browse laptop folders & files"},
                {"command": "research", "description": "Deep research a topic -> PDF"},
                {"command": "screenshot", "description": "Capture the laptop screen"},
                {"command": "webcam", "description": "Take a webcam photo"},
                {"command": "analyze", "description": "Analyze uploaded data -> insights PDF"},
                {"command": "translate", "description": "Translate uploaded doc -> PDF"},
                {"command": "review", "description": "Claude code review of uploaded file"},
                {"command": "screenhelp", "description": "Claude looks at the screen & helps"},
                {"command": "security_on", "description": "Arm intruder security mode"},
                {"command": "security_off", "description": "Disarm security mode"},
                {"command": "lock", "description": "Lock the PC"},
                {"command": "unlock", "description": "Unlock / wake the PC"},
                {"command": "cleanup", "description": "Free up RAM & clean junk"},
                {"command": "battery", "description": "Battery & system status"},
            ])})
        except Exception:  # noqa: BLE001
            pass
        # Single serialized worker for heavy updates (keeps the poll loop free).
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop, name="telegram-worker", daemon=True)
            self._worker.start()
        self._thread = threading.Thread(target=self._poll_loop, name="telegram-poll", daemon=True)
        self._thread.start()

        # Announce "online" to the phone once the brain is actually ready
        # (main.py starts subsystems before build_core, so wait for ctx.brain).
        def _announce():
            try:
                for _ in range(60):
                    if getattr(ctx, "brain", None) is not None:
                        break
                    if self._stop.wait(1):
                        return
                self.send(
                    "🟢 NEXUS is online — ready on your phone.\n"
                    "• text or 🎙 voice note = a command\n"
                    "• 📎 send a photo + an edit = AI image edit\n"
                    "• 📎 send a file + \"send this to <name>\"\n"
                    "• \"browse\" = explore laptop files\n"
                    "• \"deep research <topic>\" = researched PDF"
                )
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=_announce, name="nexus-tg-announce", daemon=True).start()
        return self._thread

    def stop(self) -> None:
        self._stop.set()
        try:
            self._work.put_nowait(None)  # wake the worker so it exits promptly
        except Exception:  # noqa: BLE001
            pass


# =========================================================================== #
# Module-level singleton + wiring
# =========================================================================== #
_bot: TelegramBot | None = None
_lock = threading.Lock()


def _load_saved_chat_id() -> str:
    try:
        from config.settings import settings as s
        p = Path(s.DATA_DIR) / "telegram_chat.json"
        if p.is_file():
            return str(json.loads(p.read_text(encoding="utf-8")).get("chat_id", "")).strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _build_bot() -> TelegramBot | None:
    token = _setting("TELEGRAM_BOT_TOKEN", "")
    if not token:
        log.warning("TELEGRAM_BOT_TOKEN not configured; Telegram disabled.")
        return None
    chat_id = _setting("TELEGRAM_CHAT_ID", "") or _load_saved_chat_id()

    def _on_message(text: str):
        brain = getattr(ctx, "brain", None)
        if brain is None or not hasattr(brain, "handle"):
            return "NEXUS is still starting up. One moment…"
        try:
            from core.language import detect_language
            lang = detect_language(text)
        except Exception:  # noqa: BLE001
            lang = "en"
        # Mark the request as remote for its whole lifetime so code_headless
        # and friends refuse --dangerously-skip-permissions: a phone message
        # must never become remote code execution on the laptop.
        ctx.remote_request = True
        try:
            return brain.handle(text, lang)
        except Exception as e:  # noqa: BLE001
            log.error("brain.handle failed (telegram): %s", e)
            return "Sorry, I couldn't process that."
        finally:
            ctx.remote_request = False

    return TelegramBot(token=token, chat_id=chat_id, on_message=_on_message)


def get_bot() -> TelegramBot | None:
    global _bot
    if _bot is not None:
        return _bot
    with _lock:
        if _bot is None:
            _bot = _build_bot()
    return _bot


def start():
    bot = get_bot()
    return bot.start() if bot else None


def send(text: str) -> bool:
    try:
        bot = get_bot()
        return bot.send(text) if bot else False
    except Exception as e:  # noqa: BLE001
        log.error("Telegram send (module) failed: %s", e)
        return False


def send_document(path: str, caption: str = "") -> bool:
    try:
        bot = get_bot()
        return bot.send_document(path, caption) if bot else False
    except Exception as e:  # noqa: BLE001
        log.error("Telegram send_document (module) failed: %s", e)
        return False


def send_photo(path: str, caption: str = "") -> bool:
    try:
        bot = get_bot()
        return bot.send_photo(path, caption) if bot else False
    except Exception as e:  # noqa: BLE001
        log.error("Telegram send_photo (module) failed: %s", e)
        return False


def send_launcher_url(url: str) -> bool:
    try:
        bot = get_bot()
        return bot.send_launcher_url(url) if bot else False
    except Exception as e:  # noqa: BLE001
        return False


def stop() -> None:
    if _bot is not None:
        _bot.stop()
