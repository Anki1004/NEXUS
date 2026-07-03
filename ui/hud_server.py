"""Premium web HUD for NEXUS - "Neural Execution Core".

A small Flask application that serves a single self-contained dark dashboard
(``ui/hud.html``) and streams live events to the browser over Server-Sent
Events (SSE). It also exposes a vitals snapshot and a command endpoint so the
HUD can drive NEXUS directly from the browser.

Public API (used by ``main.py`` and tool/integration modules):

    start(port)                       -> launch Flask in a daemon thread (non-blocking)
    push_log(level, msg)              -> mirror a log record to the HUD activity feed
    push_state(state)                 -> set the core/state indicator
                                         (idle | listening | thinking | speaking | error)
    push_text(role, text)             -> show the last command/response
                                         (role: "user" | "nexus")
    push_tool(name, args, result)     -> show a tool call in the activity feed
    push_event(etype, data)           -> generic SSE event

``main.py`` wires ``logger.set_hud_sink(push_log)`` so every INFO+ log record
is mirrored to the HUD. Because of that, NOTHING in this module's hot path
(``push_log`` in particular) may itself emit a log record through ``get_logger``
- that would recurse. We therefore log only on rare, guarded startup/shutdown
paths and never inside the per-event enqueue functions.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from core.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_HTML_PATH = _HERE / "hud.html"

# Valid core/state indicator values.
_VALID_STATES = ("idle", "listening", "thinking", "speaking", "error")

# One queue per connected browser client. Guarded by ``_clients_lock``.
_clients: "list[queue.Queue]" = []
_clients_lock = threading.Lock()

# A small ring buffer of recent events so a freshly-connected browser can be
# back-filled with what it missed (logs, last command/response, current state).
_HISTORY_MAX = 200
_history: "list[dict]" = []
_history_lock = threading.Lock()

# Current indicator state, replayed to new clients.
_current_state = "idle"

# Guard so we only ever start one Flask server.
_started = False
_start_lock = threading.Lock()

# Remember the port we bound to (for the best-effort browser auto-open).
_bound_port = 5000

# Max events a single client queue may buffer before we start dropping the
# oldest (protects memory if a browser tab is frozen / very slow).
_CLIENT_QUEUE_MAX = 1000


# ---------------------------------------------------------------------------
# Event plumbing
# ---------------------------------------------------------------------------
def _now_ms() -> int:
    return int(time.time() * 1000)


def _record_history(event: dict) -> None:
    """Append to the replay buffer.

    State events are deduplicated (only the latest matters); other events are
    appended and the buffer is trimmed to ``_HISTORY_MAX``.
    """
    with _history_lock:
        etype = event.get("type")
        if etype == "state":
            # Keep only the most recent state event in history.
            _history[:] = [e for e in _history if e.get("type") != "state"]
        _history.append(event)
        if len(_history) > _HISTORY_MAX:
            del _history[: len(_history) - _HISTORY_MAX]


def _broadcast(event: dict) -> None:
    """Enqueue ``event`` for every connected client and record it for replay.

    Never raises - the HUD must never break the caller (it is on the logging
    hot path). Slow/full client queues drop their oldest event rather than
    block the producer.
    """
    try:
        _record_history(event)
        with _clients_lock:
            targets = list(_clients)
        for q in targets:
            try:
                q.put_nowait(event)
            except queue.Full:
                # Drop oldest, then retry once. Best-effort only.
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:
                    pass
            except Exception:
                pass
    except Exception:
        # Absolutely never propagate from the event path.
        pass


# ---------------------------------------------------------------------------
# Public push_* API
# ---------------------------------------------------------------------------
def push_log(level, msg) -> None:
    """Mirror a log record to the HUD activity feed.

    Signature matches ``logger.set_hud_sink`` (``fn(level:str, msg:str)``).
    MUST NOT emit a log record itself (recursion guard).
    """
    try:
        event = {
            "type": "log",
            "level": str(level or "INFO").upper(),
            "msg": str(msg),
            "ts": _now_ms(),
        }
        _broadcast(event)
    except Exception:
        pass


def push_state(state) -> None:
    """Set the core/state indicator.

    One of: idle, listening, thinking, speaking, error.
    """
    try:
        global _current_state
        s = str(state or "idle").lower().strip()
        if s not in _VALID_STATES:
            s = "idle"
        _current_state = s
        _broadcast({"type": "state", "state": s, "ts": _now_ms()})
    except Exception:
        pass


def push_text(role, text) -> None:
    """Show the last command (role='user') or response (role='nexus')."""
    try:
        r = str(role or "nexus").lower().strip()
        if r not in ("user", "nexus"):
            # Map common aliases.
            r = "user" if r in ("you", "human", "me") else "nexus"
        _broadcast(
            {"type": "text", "role": r, "text": str(text), "ts": _now_ms()}
        )
    except Exception:
        pass


def push_tool(name, args=None, result=None) -> None:
    """Show a tool invocation in the HUD activity feed."""
    try:
        _broadcast(
            {
                "type": "tool",
                "name": str(name),
                "args": _jsonable(args),
                "result": _jsonable(result),
                "ts": _now_ms(),
            }
        )
    except Exception:
        pass


def push_event(etype, data=None) -> None:
    """Broadcast a generic event of arbitrary ``etype`` carrying ``data``."""
    try:
        _broadcast(
            {"type": str(etype), "data": _jsonable(data), "ts": _now_ms()}
        )
    except Exception:
        pass


def _speak_reply(text: str, lang: str = "en") -> bool:
    """Speak ``text`` aloud via the server-side TTS engine (plays on this PC).

    Non-blocking: queues the utterance, sets the reactor to 'speaking', and a
    tiny watcher flips it back to 'idle' once playback finishes. Returns True if
    a speaker was available. Never raises.
    """
    try:
        from core.context import ctx

        sp = getattr(ctx, "speaker", None)
        if sp is None or not (text or "").strip():
            push_state("idle")
            return False

        # Interrupt any in-progress utterance so a new command speaks promptly.
        try:
            sp.stop()
        except Exception:
            pass

        sp.say(text, language=lang)
        push_state("speaking")

        def _watch():
            try:
                # Give the worker a moment to start, then wait for it to finish.
                time.sleep(0.4)
                deadline = time.time() + 90
                while time.time() < deadline:
                    if not sp.is_speaking() and getattr(sp, "_queue", None) is not None \
                            and sp._queue.empty():
                        break
                    time.sleep(0.12)
            except Exception:
                pass
            finally:
                push_state("idle")

        threading.Thread(target=_watch, name="nexus-tts-state", daemon=True).start()
        return True
    except Exception:
        try:
            push_state("idle")
        except Exception:
            pass
        return False


def _jsonable(value):
    """Best-effort coerce ``value`` to something json.dumps can handle."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


# ---------------------------------------------------------------------------
# Vitals snapshot
# ---------------------------------------------------------------------------
def _gather_vitals() -> dict:
    """Collect a best-effort vitals snapshot. Never raises."""
    vitals = {
        "cpu_percent": 0.0,
        "ram_percent": 0.0,
        "ram_used_gb": 0.0,
        "ram_total_gb": 0.0,
        "battery_percent": None,
        "battery_plugged": False,
        "providers": {
            "anthropic": False,
            "groq": False,
            "gemini": False,
            "cerebras": False,
            "openrouter": False,
            "github": False,
            "nvidia": False,
            "ollama": True,
        },
        "telegram": False,
        "ngrok": False,
        "tool_count": 0,
    }

    # --- Hardware metrics via psutil --------------------------------------
    try:
        import psutil

        try:
            # Non-blocking sample; the browser polls every 2s which is plenty
            # of delta time for psutil to compute a meaningful percentage.
            vitals["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 1)
        except Exception:
            pass
        try:
            vm = psutil.virtual_memory()
            vitals["ram_percent"] = round(float(vm.percent), 1)
            vitals["ram_used_gb"] = round(float(vm.used) / (1024 ** 3), 2)
            vitals["ram_total_gb"] = round(float(vm.total) / (1024 ** 3), 2)
        except Exception:
            pass
        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                vitals["battery_percent"] = round(float(batt.percent), 0)
                vitals["battery_plugged"] = bool(batt.power_plugged)
        except Exception:
            pass
    except Exception:
        pass

    # --- Provider / integration presence ----------------------------------
    try:
        from config.settings import settings

        def _present(value) -> bool:
            try:
                if isinstance(value, (list, tuple, dict, set)):
                    return len(value) > 0
                if isinstance(value, str):
                    return bool(value.strip())
                return bool(value)
            except Exception:
                return False

        nvidia = (
            _present(getattr(settings, "NVIDIA_KEYS_NORMAL", None))
            or _present(getattr(settings, "NVIDIA_KEYS_COMPLEX", None))
            or _present(getattr(settings, "NVIDIA_KEYS_VISION", None))
        )
        vitals["providers"] = {
            "anthropic": _present(getattr(settings, "ANTHROPIC_API_KEY", None)),
            "groq": _present(getattr(settings, "GROQ_API_KEYS", None)),
            "gemini": _present(getattr(settings, "GEMINI_API_KEYS", None)),
            "cerebras": _present(getattr(settings, "CEREBRAS_API_KEY", None)),
            "openrouter": _present(getattr(settings, "OPENROUTER_API_KEY", None)),
            "github": _present(getattr(settings, "GITHUB_TOKEN", None)),
            "nvidia": nvidia,
            "ollama": True,
        }
        vitals["telegram"] = _present(getattr(settings, "TELEGRAM_BOT_TOKEN", None))
        vitals["ngrok"] = _present(getattr(settings, "NGROK_AUTHTOKEN", None))
    except Exception:
        pass

    # --- Tool count -------------------------------------------------------
    try:
        from core.registry import registry

        vitals["tool_count"] = len(registry.all())
    except Exception:
        pass

    return vitals


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
def _build_app():
    """Create and return the Flask app, or None if Flask is unavailable."""
    try:
        from flask import Flask, Response, request, send_file, send_from_directory
    except Exception as e:  # noqa: BLE001
        log.warning("HUD disabled: Flask not installed (%s)", e)
        return None

    app = Flask(__name__)

    # Quiet Flask/werkzeug's own request logging so it doesn't spam the console
    # or, via the HUD sink, the HUD itself.
    try:
        import logging as _logging

        _logging.getLogger("werkzeug").setLevel(_logging.ERROR)
    except Exception:
        pass

    @app.route("/")
    def index():  # noqa: ANN202
        # Read the file at request time so edits show on refresh.
        try:
            if _HTML_PATH.exists():
                return send_file(str(_HTML_PATH))
            return Response(_FALLBACK_HTML, mimetype="text/html")
        except Exception:
            return Response(_FALLBACK_HTML, mimetype="text/html")

    @app.route("/assets/<path:fn>")
    def assets(fn):  # noqa: ANN202
        # Serve the locally-stored HUD images (Higgsfield-generated, downloaded
        # into ui/assets/ so the UI is permanent and self-contained).
        try:
            return send_from_directory(str(_HERE / "assets"), fn)
        except Exception:
            return Response("not found", status=404)

    @app.route("/health")
    def health():  # noqa: ANN202
        return Response(
            json.dumps({"ok": True, "state": _current_state}),
            mimetype="application/json",
        )

    @app.route("/vitals")
    def vitals():  # noqa: ANN202
        try:
            data = _gather_vitals()
        except Exception:
            data = {}
        return Response(json.dumps(data), mimetype="application/json")

    @app.route("/command", methods=["POST"])
    def command():  # noqa: ANN202
        # Anti-CSRF / anti-DNS-rebinding gate: a cross-origin page in the user's
        # browser (or any other host) must not be able to drive the assistant.
        # Validate Origin/Referer against the HUD's own origin, and require a
        # JSON content-type (a simple text/plain form POST cannot set it, and a
        # real cross-origin JSON POST triggers a CORS preflight we never allow).
        allowed = {
            f"http://127.0.0.1:{_bound_port}",
            f"http://localhost:{_bound_port}",
        }
        origin = request.headers.get("Origin") or ""
        if origin and origin not in allowed:
            return Response(
                json.dumps({"reply": "forbidden"}),
                status=403,
                mimetype="application/json",
            )
        ref = request.headers.get("Referer") or ""
        if ref:
            p = urlparse(ref)
            if f"{p.scheme}://{p.netloc}" not in allowed:
                return Response(
                    json.dumps({"reply": "forbidden"}),
                    status=403,
                    mimetype="application/json",
                )
        ctype = (request.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            return Response(
                json.dumps({"reply": "forbidden"}),
                status=403,
                mimetype="application/json",
            )

        try:
            # Require a genuine JSON body (no force=True text/plain bypass).
            payload = request.get_json(silent=True) or {}
            text = str(payload.get("text", "")).strip()
        except Exception:
            text = ""

        if not text:
            return Response(
                json.dumps({"reply": "Say something and I'll handle it, sir."}),
                mimetype="application/json",
            )

        try:
            from core.context import ctx

            # ctx.brain may be None for ~1s after startup; handle gracefully.
            if getattr(ctx, "brain", None) is None:
                return Response(
                    json.dumps(
                        {"reply": "NEXUS is still starting up, one moment..."}
                    ),
                    mimetype="application/json",
                )

            try:
                from core.language import detect_language

                lang = detect_language(text)
            except Exception:
                lang = "en"

            push_text("user", text)
            push_state("thinking")
            reply = ctx.brain.handle(text, lang)
            reply = "" if reply is None else str(reply)
            push_text("nexus", reply)
            # The BROWSER speaks the reply (reliable Web Speech audio) and drives
            # the 'speaking' -> 'idle' reactor states. Here we only flag an error,
            # otherwise return to idle as the resting state.
            push_state("error" if "trouble reaching" in reply.lower() else "idle")
            return Response(
                json.dumps({"reply": reply, "lang": lang}),
                mimetype="application/json",
            )
        except Exception as e:  # noqa: BLE001
            push_state("error")
            push_text("nexus", "Sorry, I hit an error handling that.")
            return Response(
                json.dumps({"reply": "Sorry, I hit an error handling that."}),
                mimetype="application/json",
            )

    @app.route("/stream")
    def stream():  # noqa: ANN202
        client_q: "queue.Queue" = queue.Queue(maxsize=_CLIENT_QUEUE_MAX)

        # Register this client and seed it with the replay buffer so the page
        # is immediately populated on (re)connect.
        with _history_lock:
            backlog = list(_history)
        with _clients_lock:
            _clients.append(client_q)
        for ev in backlog:
            try:
                client_q.put_nowait(ev)
            except Exception:
                break
        # Ensure the current state is reflected even if it scrolled out.
        try:
            client_q.put_nowait(
                {"type": "state", "state": _current_state, "ts": _now_ms()}
            )
        except Exception:
            pass

        def _gen():  # noqa: ANN202
            # Tell the browser to retry quickly if the connection drops.
            yield "retry: 2000\n\n"
            try:
                while True:
                    try:
                        event = client_q.get(timeout=15)
                        yield "data: " + json.dumps(event) + "\n\n"
                    except queue.Empty:
                        # Keepalive comment keeps the connection (and any proxy)
                        # alive without registering as a real event.
                        yield ":keepalive\n\n"
            except GeneratorExit:
                # Client disconnected.
                pass
            finally:
                with _clients_lock:
                    try:
                        _clients.remove(client_q)
                    except ValueError:
                        pass

        resp = Response(_gen(), mimetype="text/event-stream")
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["X-Accel-Buffering"] = "no"
        resp.headers["Connection"] = "keep-alive"
        return resp

    return app


def _run(port: int) -> None:
    """Blocking: build and serve the Flask app on ``port``.

    Bind to 127.0.0.1 so the HUD is reachable only from this machine.
    """
    app = _build_app()
    if app is None:
        return
    # Try a production-ish server first (waitress) for stability under SSE,
    # then fall back to Flask's built-in dev server (threaded).
    try:
        from waitress import serve as _waitress_serve

        _waitress_serve(app, host="127.0.0.1", port=port, threads=12)
        return
    except Exception:
        pass
    try:
        app.run(
            host="127.0.0.1",
            port=port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("HUD server stopped: %s", e)


def _open_browser_later(port: int) -> None:
    """Best-effort: open the HUD in the default browser once, after a short
    delay so the server has time to start listening. Skipped when the
    ``NEXUS_NO_BROWSER`` env var is set. Never raises.
    """
    if os.environ.get("NEXUS_NO_BROWSER"):
        return

    def _open():
        try:
            time.sleep(1.5)
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{port}/")
        except Exception:
            pass

    try:
        threading.Thread(target=_open, name="nexus-hud-browser", daemon=True).start()
    except Exception:
        pass


def start(port: int = None) -> None:
    """Start the HUD web server in a daemon thread (idempotent, non-blocking).

    ``main.py`` already calls this via ``safe_thread``; we add our own daemon
    thread anyway so the function returns immediately whether called directly
    or wrapped, and so a second call is a harmless no-op. Also best-effort opens
    the HUD in the default browser once (guard with NEXUS_NO_BROWSER to skip).
    """
    global _started, _bound_port

    if port is None:
        port = 5000
    try:
        port = int(port)
    except Exception:
        port = 5000
    _bound_port = port

    with _start_lock:
        if _started:
            return
        _started = True

    def _serve():
        try:
            _run(port)
        except Exception as e:  # noqa: BLE001
            log.warning("HUD thread crashed: %s", e)

    t = threading.Thread(target=_serve, name="nexus-hud", daemon=True)
    t.start()
    log.info("HUD server listening on http://127.0.0.1:%s", port)

    # Seed an initial state so the very first browser shows something sensible.
    push_state(_current_state)

    # Best-effort open the HUD for the user.
    _open_browser_later(port)


# ---------------------------------------------------------------------------
# Minimal fallback page (only used if ui/hud.html is missing)
# ---------------------------------------------------------------------------
_FALLBACK_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>NEXUS HUD</title><style>body{background:#06080f;color:#22d3ee;
font-family:Segoe UI,system-ui,sans-serif;padding:24px}#log{white-space:pre-wrap}</style>
</head><body><h2>NEXUS</h2><p id="state">state: idle</p>
<div id="log"></div><script>
var es=new EventSource('/stream');
es.onmessage=function(e){try{var d=JSON.parse(e.data);
if(d.type==='state'){document.getElementById('state').textContent='state: '+d.state;}
else if(d.type==='log'){document.getElementById('log').textContent+=
'['+d.level+'] '+d.msg+'\\n';}
else if(d.type==='text'){document.getElementById('log').textContent+=
d.role+': '+d.text+'\\n';}}catch(err){}};
</script></body></html>"""
