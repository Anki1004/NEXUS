"""Mobile web server for NEXUS v5.

Exposes a tiny, phone-friendly web page and a JSON command endpoint so you can
talk to NEXUS from your phone (over LAN or, optionally, an ngrok tunnel).

Endpoints:
    GET  /          -> minimal mobile HTML UI (text box -> POST /command)
    POST /command   -> {"text": "..."} -> runs ctx.brain.handle(text) -> {"reply": "..."}
                       Auth required: header ``X-Token`` or query ``?token=``
                       must equal ``settings.NEXUS_MOBILE_TOKEN``.
    GET  /health    -> {"status": "ok", ...}

Public API used by ``main.py``:
    start(port)        -> launch Flask in a daemon thread (non-blocking).
    start_tunnel()     -> open an ngrok tunnel via pyngrok and return the public
                          URL. REFUSES (logs a security warning, returns None)
                          when ``settings.NEXUS_MOBILE_TOKEN`` is empty, so the
                          assistant is never exposed to the internet unauthed.

Access live subsystems only through ``core.context.ctx``.
"""
from __future__ import annotations

import hmac
import threading
import time

from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------
_app = None              # the Flask app (built lazily)
_server_thread = None    # the daemon thread running Flask
_started = False         # guard against double-starts
_lock = threading.Lock()

# Per-IP failed-attempt guard for /command (brute-force protection).
#   {ip: [fail_count, blocked_until_monotonic]}
_FAIL_GUARD: "dict[str, list]" = {}
_FAIL_GUARD_LOCK = threading.Lock()
_MAX_FAILS = 5           # consecutive failures before a temporary ban
_BLOCK_BASE = 60.0       # base block window (seconds); grows exponentially


# ---------------------------------------------------------------------------
# Mobile HTML page
# ---------------------------------------------------------------------------
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1"/>
<meta name="theme-color" content="#0b1020"/>
<title>NEXUS</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: radial-gradient(1200px 600px at 50% -10%, #15224a 0%, #0b1020 60%);
    color: #e7ecff; display: flex; flex-direction: column; min-height: 100%;
  }
  header { padding: 18px 16px 6px; text-align: center; }
  header h1 { margin: 0; font-size: 22px; letter-spacing: 3px; color: #6fb3ff; }
  header p  { margin: 4px 0 0; font-size: 12px; opacity: .6; }
  main { flex: 1; overflow-y: auto; padding: 12px 14px 4px; }
  .msg { max-width: 86%; padding: 10px 13px; margin: 8px 0; border-radius: 14px;
         line-height: 1.4; font-size: 15px; white-space: pre-wrap; word-wrap: break-word; }
  .me  { margin-left: auto; background: #2a4dad; border-bottom-right-radius: 4px; }
  .bot { margin-right: auto; background: #1b2547; border-bottom-left-radius: 4px; }
  .sys { margin: 8px auto; font-size: 12px; opacity: .6; text-align: center; }
  form { display: flex; gap: 8px; padding: 10px 12px calc(12px + env(safe-area-inset-bottom));
         background: rgba(8,12,28,.8); backdrop-filter: blur(8px);
         border-top: 1px solid rgba(120,150,255,.15); }
  input[type=text] {
    flex: 1; padding: 13px 14px; border-radius: 12px; border: 1px solid #2a3566;
    background: #0e1430; color: #e7ecff; font-size: 16px; outline: none;
  }
  input[type=text]:focus { border-color: #4b7bff; }
  button {
    padding: 0 18px; border: 0; border-radius: 12px; font-size: 16px; font-weight: 600;
    background: #4b7bff; color: #fff;
  }
  button:disabled { opacity: .5; }
  .tokrow { padding: 0 14px 6px; }
  .tokrow input { width: 100%; padding: 9px 12px; border-radius: 10px;
    border: 1px solid #2a3566; background: #0e1430; color: #e7ecff; font-size: 13px; }
  .tokrow label { font-size: 11px; opacity: .6; display: block; margin: 4px 2px; }
</style>
</head>
<body>
  <header>
    <h1>J A R V I S</h1>
    <p>mobile console</p>
  </header>
  <div class="tokrow">
    <label for="token">access token (stored on this device only)</label>
    <input id="token" type="password" placeholder="X-Token" autocomplete="off"/>
  </div>
  <main id="log">
    <div class="sys">Type a command and NEXUS will respond.</div>
  </main>
  <form id="f">
    <input id="t" type="text" placeholder="Ask NEXUS..." autocomplete="off"
           autocapitalize="sentences"/>
    <button id="send" type="submit">Send</button>
  </form>
<script>
  var logEl = document.getElementById('log');
  var form  = document.getElementById('f');
  var input = document.getElementById('t');
  var send  = document.getElementById('send');
  var tokEl = document.getElementById('token');

  // Persist the token in localStorage so it survives reloads.
  try { tokEl.value = localStorage.getItem('nexus_token') || ''; } catch (e) {}
  tokEl.addEventListener('change', function () {
    try { localStorage.setItem('nexus_token', tokEl.value); } catch (e) {}
  });

  function add(text, cls) {
    var d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.textContent = text;
    logEl.appendChild(d);
    logEl.scrollTop = logEl.scrollHeight;
    return d;
  }

  form.addEventListener('submit', function (ev) {
    ev.preventDefault();
    var text = input.value.trim();
    if (!text) return;
    add(text, 'me');
    input.value = '';
    send.disabled = true;
    try { localStorage.setItem('nexus_token', tokEl.value); } catch (e) {}
    var pending = add('...', 'bot');
    fetch('/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Token': tokEl.value },
      body: JSON.stringify({ text: text })
    }).then(function (r) {
      return r.json().then(function (j) { return { ok: r.ok, j: j }; });
    }).then(function (res) {
      if (!res.ok) {
        pending.textContent = (res.j && res.j.error) ? res.j.error : 'Request failed.';
        pending.className = 'msg sys';
      } else {
        pending.textContent = (res.j && res.j.reply) ? res.j.reply : '(no reply)';
      }
    }).catch(function () {
      pending.textContent = 'Network error.';
      pending.className = 'msg sys';
    }).finally(function () {
      send.disabled = false;
      input.focus();
    });
  });
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Auth helper
# ---------------------------------------------------------------------------
def _expected_token() -> str:
    """Return the configured mobile token (empty string if unset)."""
    try:
        if ctx.settings is not None:
            return (ctx.settings.get("NEXUS_MOBILE_TOKEN", "") or "").strip()
    except Exception:
        pass
    # Fall back to the module-level settings singleton.
    try:
        from config.settings import settings
        return (settings.NEXUS_MOBILE_TOKEN or "").strip()
    except Exception:
        return ""


def _request_token(request) -> str:
    """Extract the supplied token from header or query string."""
    tok = request.headers.get("X-Token")
    if not tok:
        tok = request.args.get("token", "")
    return (tok or "").strip()


def _bind_lan() -> bool:
    """Whether to listen on the whole LAN (0.0.0.0). Defaults to False.

    Opt in via settings ``MOBILE_BIND_LAN`` (truthy) so the server is bound to
    localhost-only by default, mirroring the HUD.
    """
    def _truthy(v) -> bool:
        return str(v).strip().lower() in ("1", "true", "yes", "on", "lan")

    try:
        if ctx.settings is not None:
            return _truthy(ctx.settings.get("MOBILE_BIND_LAN", False))
    except Exception:
        pass
    try:
        from config.settings import settings
        return _truthy(getattr(settings, "MOBILE_BIND_LAN", False))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Per-IP brute-force lockout
# ---------------------------------------------------------------------------
def _blocked_for(ip: str) -> float:
    """Return remaining block seconds for ``ip`` (0 if not blocked)."""
    with _FAIL_GUARD_LOCK:
        entry = _FAIL_GUARD.get(ip)
        if not entry:
            return 0.0
        remaining = entry[1] - time.monotonic()
        return remaining if remaining > 0 else 0.0


def _register_fail(ip: str) -> None:
    """Record a failed attempt for ``ip`` and apply exponential backoff."""
    with _FAIL_GUARD_LOCK:
        entry = _FAIL_GUARD.get(ip) or [0, 0.0]
        entry[0] += 1
        if entry[0] >= _MAX_FAILS:
            # Exponential backoff once the threshold is crossed.
            over = entry[0] - _MAX_FAILS
            entry[1] = time.monotonic() + _BLOCK_BASE * (2 ** min(over, 6))
        _FAIL_GUARD[ip] = entry


def _reset_fail(ip: str) -> None:
    """Clear the failure record for ``ip`` after a successful auth."""
    with _FAIL_GUARD_LOCK:
        _FAIL_GUARD.pop(ip, None)


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
def _build_app():
    """Construct and return the Flask app (idempotent via module cache)."""
    global _app
    if _app is not None:
        return _app

    from flask import Flask, jsonify, request

    app = Flask(__name__)

    # Enable CORS so the page works when reached through a tunnel / different host.
    try:
        from flask_cors import CORS

        CORS(app)
    except Exception as e:  # noqa: BLE001 - CORS is nice-to-have, not required
        log.warning("flask-cors unavailable (%s); continuing without CORS.", e)

    @app.get("/")
    def index():
        return _PAGE, 200, {"Content-Type": "text/html; charset=utf-8"}

    @app.get("/health")
    def health():
        brain_ready = getattr(ctx, "brain", None) is not None
        return jsonify(
            status="ok",
            brain_ready=brain_ready,
            auth_required=bool(_expected_token()),
        )

    @app.post("/command")
    def command():
        ip = request.remote_addr or "?"

        # Per-IP lockout: reject brute-force callers while they are banned.
        remaining = _blocked_for(ip)
        if remaining > 0:
            log.warning("Rejected /command from %s: temporarily locked out.", ip)
            return jsonify(error="Too many attempts. Try again later."), 429

        expected = _expected_token()
        if not expected:
            # No token configured -> refuse all commands rather than run open.
            log.warning("Rejected /command: NEXUS_MOBILE_TOKEN is not configured.")
            return jsonify(error="Server has no access token configured."), 503

        supplied = _request_token(request)
        # Constant-time comparison defeats timing side-channels on the token.
        if not hmac.compare_digest(supplied, expected):
            _register_fail(ip)
            log.warning("Rejected /command from %s: invalid or missing token.", ip)
            return jsonify(error="Unauthorized: invalid token."), 401

        # Successful auth -> clear any prior failure record for this IP.
        _reset_fail(ip)

        # Parse the request body for the command text.
        text = ""
        try:
            data = request.get_json(silent=True) or {}
            if isinstance(data, dict):
                text = data.get("text", "")
            if not text:
                text = request.form.get("text", "") or request.args.get("text", "")
        except Exception as e:  # noqa: BLE001
            log.error("Failed to parse /command body: %s", e)
            text = ""

        text = (text or "").strip()
        if not text:
            return jsonify(error="Missing 'text'."), 400

        brain = getattr(ctx, "brain", None)
        if brain is None:
            log.error("/command received but ctx.brain is not initialized.")
            return jsonify(error="Assistant is not ready yet."), 503

        try:
            from core.language import detect_language

            lang = detect_language(text)
        except Exception:
            lang = "en"

        # Remote trigger: tools that could execute commands read this flag and
        # downgrade to edit-only (see tools/code_agent.py code_headless).
        ctx.remote_request = True
        try:
            log.info("Mobile command (%s): %s", lang, text)
            reply = brain.handle(text, lang)
            reply = "" if reply is None else str(reply)
        except Exception as e:  # noqa: BLE001
            log.error("brain.handle failed for mobile command: %s", e)
            return jsonify(error="Sorry, something went wrong handling that."), 500
        finally:
            ctx.remote_request = False

        return jsonify(reply=reply, lang=lang)

    _app = app
    return _app


# ---------------------------------------------------------------------------
# Public API (used by main.py)
# ---------------------------------------------------------------------------
def _resolve_port(port=None) -> int:
    if port is not None:
        try:
            return int(port)
        except Exception:
            pass
    try:
        if ctx.settings is not None:
            return int(ctx.settings.get("MOBILE_PORT", 8000))
    except Exception:
        pass
    return 8000


def _serve(app, port: int, host: str = "127.0.0.1") -> None:
    """Run the Flask dev server (blocking); invoked inside a daemon thread."""
    try:
        app.run(
            host=host,
            port=port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
    except Exception as e:  # noqa: BLE001
        log.error("Mobile server crashed: %s", e)


def start(port=None):
    """Start the mobile web server in a daemon thread (non-blocking).

    Safe to call once; subsequent calls are ignored. Returns the thread.
    """
    global _server_thread, _started
    with _lock:
        if _started:
            log.info("Mobile server already running; ignoring duplicate start().")
            return _server_thread

        resolved = _resolve_port(port)
        try:
            app = _build_app()
        except Exception as e:  # noqa: BLE001 - missing flask, etc.
            log.error("Could not build mobile server app: %s", e)
            return None

        token = _expected_token()
        if not token:
            log.warning(
                "Mobile server starting WITHOUT a NEXUS_MOBILE_TOKEN set: "
                "/command will reject every request until one is configured."
            )
        elif len(token) < 24:
            log.warning(
                "NEXUS_MOBILE_TOKEN is short (%d chars); use a long random "
                "token (>= 24 chars) so it cannot be brute-forced.", len(token)
            )

        # Bind to localhost by default; only expose to the LAN when explicitly
        # opted in via the MOBILE_BIND_LAN setting.
        host = "0.0.0.0" if _bind_lan() else "127.0.0.1"
        if host == "0.0.0.0":
            log.warning(
                "Mobile server bound to 0.0.0.0 (whole LAN) via MOBILE_BIND_LAN. "
                "Ensure NEXUS_MOBILE_TOKEN is long and random."
            )

        t = threading.Thread(
            target=_serve,
            args=(app, resolved, host),
            name="nexus-mobile-server",
            daemon=True,
        )
        t.start()
        _server_thread = t
        _started = True
        log.info("Mobile server listening on http://%s:%s", host, resolved)
        return t


def start_tunnel():
    """Open an ngrok tunnel to the mobile server and return its public URL.

    Refuses to start (logs a security warning, returns ``None``) when no
    ``NEXUS_MOBILE_TOKEN`` is configured, so the assistant is never exposed to
    the public internet without authentication. Also returns ``None`` when no
    ngrok authtoken is configured or pyngrok is unavailable.
    """
    # Hard security gate: never tunnel an unauthenticated endpoint.
    if not _expected_token():
        log.warning(
            "SECURITY: refusing to open an ngrok tunnel because "
            "NEXUS_MOBILE_TOKEN is not set. Anyone with the public URL could "
            "control NEXUS. Set NEXUS_MOBILE_TOKEN in .env first."
        )
        return None

    authtoken = ""
    try:
        if ctx.settings is not None:
            authtoken = (ctx.settings.get("NGROK_AUTHTOKEN", "") or "").strip()
        if not authtoken:
            from config.settings import settings
            authtoken = (settings.NGROK_AUTHTOKEN or "").strip()
    except Exception:
        authtoken = ""

    if not authtoken:
        log.warning("Cannot open tunnel: NGROK_AUTHTOKEN is not configured.")
        return None

    try:
        from pyngrok import conf, ngrok
    except Exception as e:  # noqa: BLE001
        log.error("pyngrok is not installed (%s); cannot open tunnel.", e)
        return None

    port = _resolve_port()
    try:
        conf.get_default().auth_token = authtoken
        # Some pyngrok versions also read this explicit setter.
        try:
            ngrok.set_auth_token(authtoken)
        except Exception:
            pass

        tunnel = ngrok.connect(addr=port, proto="http", bind_tls=True)
        public_url = getattr(tunnel, "public_url", None) or str(tunnel)
        log.info("ngrok tunnel open: %s -> http://localhost:%s", public_url, port)
        try:
            ctx.notify(f"NEXUS mobile is reachable at: {public_url}")
        except Exception:
            pass
        return public_url
    except Exception as e:  # noqa: BLE001
        log.error("Failed to open ngrok tunnel: %s", e)
        return None
