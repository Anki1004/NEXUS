"""Application control tools for NEXUS v5 (Windows).

Exposes voice-friendly tools to open, close, focus and list desktop
applications. Prefers the optional ``AppOpener`` package for opening/closing by
friendly name, and degrades gracefully to ``os.startfile`` / ``subprocess`` for
launching and ``psutil`` (plus optional ``pywin32``) for closing/focusing by
process name when ``AppOpener`` is not installed.

Every public function is registered via ``@tool`` and returns a short string.
No exception is ever allowed to escape a tool function.
"""
from __future__ import annotations

import os
import subprocess

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Optional dependencies (imported defensively so the module always loads)
# --------------------------------------------------------------------------- #
try:
    import psutil  # type: ignore
except Exception as _e:  # pragma: no cover - psutil is expected on the target box
    psutil = None  # type: ignore
    log.warning("psutil not available; close/focus/list will be limited: %s", _e)

try:
    from AppOpener import open as _appopener_open  # type: ignore
    from AppOpener import close as _appopener_close  # type: ignore
    _HAS_APPOPENER = True
except Exception:  # AppOpener is optional
    _appopener_open = None  # type: ignore
    _appopener_close = None  # type: ignore
    _HAS_APPOPENER = False

try:
    import win32gui  # type: ignore
    import win32con  # type: ignore
    import win32process  # type: ignore
    _HAS_WIN32 = True
except Exception:  # pywin32 is optional for focusing windows
    win32gui = None  # type: ignore
    win32con = None  # type: ignore
    win32process = None  # type: ignore
    _HAS_WIN32 = False


# --------------------------------------------------------------------------- #
# Helpers (not registered as tools)
# --------------------------------------------------------------------------- #
def _clean(name) -> str:
    """Normalise a user-provided app name to a non-empty stripped string."""
    return str(name or "").strip()


def _basename_noext(name: str) -> str:
    """Return the lowercase basename without extension (for matching procs)."""
    base = os.path.basename(name).strip().lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def _iter_processes():
    """Yield psutil.Process objects with name+pid, swallowing per-proc errors."""
    if psutil is None:
        return
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            yield proc
        except Exception:
            continue


def _matching_processes(name: str):
    """Return processes whose name matches the requested app (loose match)."""
    target = _basename_noext(name)
    if not target:
        return []
    matches = []
    for proc in _iter_processes():
        try:
            pname = (proc.info.get("name") or "").lower()
        except Exception:
            continue
        if not pname:
            continue
        pbase = pname[:-4] if pname.endswith(".exe") else pname
        if pbase == target or target in pbase or pbase in target:
            matches.append(proc)
    return matches


# Known browsers: launch the real exe directly with --new-window so "open
# chrome" reliably opens a fresh window even when the browser is already
# running (with any number of profiles), instead of depending on AppOpener's
# fuzzy match doing the right thing.
_BROWSER_PATHS = {
    "chrome": (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
    ),
    "edge": (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ),
    "brave": (
        r"C:\Program Files\BraveSoftware\Brave-Browser\Applicationrave.exe",
        r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Applicationrave.exe",
    ),
    "firefox": (
        r"C:\Program Files\Mozilla Firefoxirefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefoxirefox.exe",
    ),
}
_BROWSER_ALIASES = {
    "google chrome": "chrome", "chrome browser": "chrome", "krome": "chrome",
    "microsoft edge": "edge", "mozilla firefox": "firefox",
    "brave browser": "brave",
}


def _open_browser_direct(name: str) -> bool:
    key = _BROWSER_ALIASES.get(name.lower(), name.lower())
    for raw in _BROWSER_PATHS.get(key, ()):
        path = os.path.expandvars(raw)
        try:
            if os.path.isfile(path):
                subprocess.Popen([path, "--new-window"], shell=False)
                return True
        except Exception as e:
            log.debug("direct browser launch failed for %s: %s", path, e)
    return False


def _launch_fallback(name: str) -> bool:
    """Launch an app without AppOpener. Returns True if a launch was attempted.

    Tries, in order: os.startfile on a path/URL, then the Windows ``start``
    shell command (resolves apps on PATH and registered app names).
    """
    # 1) If it looks like an existing file/path or a URL, use os.startfile.
    try:
        if os.path.exists(name) or "://" in name:
            os.startfile(name)  # type: ignore[attr-defined]  # noqa: S606
            return True
    except Exception as e:
        log.debug("os.startfile failed for %s: %s", name, e)

    # 2) Try launching the bare executable name via subprocess (PATH lookup).
    exe = name if name.lower().endswith(".exe") else name + ".exe"
    try:
        subprocess.Popen([exe], shell=False)
        return True
    except Exception as e:
        log.debug("Popen direct exe failed for %s: %s", exe, e)

    # 3) Last resort: the shell 'start' command (handles app names & UWP-ish).
    try:
        # The empty "" is the window title arg required by cmd's start.
        subprocess.Popen(f'start "" "{name}"', shell=True)
        return True
    except Exception as e:
        log.debug("shell start failed for %s: %s", name, e)

    return False


def _focus_via_win32(name: str) -> bool:
    """Bring a window belonging to the named app to the foreground."""
    if not _HAS_WIN32 or psutil is None:
        return False

    target_pids = set()
    for proc in _matching_processes(name):
        try:
            target_pids.add(proc.pid)
        except Exception:
            continue
    if not target_pids:
        return False

    found = {"hwnd": None}

    def _enum(hwnd, _):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            if not win32gui.GetWindowText(hwnd):
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in target_pids:
                found["hwnd"] = hwnd
                return False  # stop enumeration
        except Exception:
            return True
        return True

    try:
        win32gui.EnumWindows(_enum, None)
    except Exception as e:
        log.debug("EnumWindows failed: %s", e)

    hwnd = found["hwnd"]
    if not hwnd:
        return False

    try:
        # Restore if minimised, then bring to foreground.
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception as e:
        log.debug("SetForegroundWindow failed: %s", e)
        return False


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="open_app",
    description=(
        "Open or launch a desktop application by its friendly name, for example "
        "'chrome', 'notepad', 'spotify' or 'visual studio code'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the application to open (e.g. 'notepad').",
            }
        },
        "required": ["name"],
    },
)
def open_app(name):
    try:
        app = _clean(name)
        if not app:
            return "Which application should I open?"

        # Browsers first: exact exe + --new-window works even when the app
        # is already running with multiple profiles.
        if _open_browser_direct(app):
            return f"Opening {app}."

        if _HAS_APPOPENER and _appopener_open is not None:
            try:
                _appopener_open(app, match_closest=True, output=False, throw_error=True)
                return f"Opening {app}."
            except Exception as e:
                log.warning("AppOpener could not open '%s': %s; trying fallback", app, e)

        if _launch_fallback(app):
            return f"Opening {app}."

        return f"Sorry, I couldn't find an app called {app}."
    except Exception as e:
        log.error("open_app failed: %s", e)
        return "Sorry, I couldn't open that app."


@tool(
    name="close_app",
    description=(
        "Close or quit a running desktop application by name, for example "
        "'chrome', 'notepad' or 'spotify'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the application to close (e.g. 'notepad').",
            }
        },
        "required": ["name"],
    },
)
def close_app(name):
    try:
        app = _clean(name)
        if not app:
            return "Which application should I close?"

        # First, count matching processes so we can report accurately.
        matches = _matching_processes(app)

        if _HAS_APPOPENER and _appopener_close is not None:
            try:
                _appopener_close(app, match_closest=True, output=False, throw_error=True)
                return f"Closed {app}."
            except Exception as e:
                log.warning("AppOpener could not close '%s': %s; trying fallback", app, e)

        if not matches:
            return f"{app} doesn't seem to be running."

        killed = 0
        for proc in matches:
            try:
                proc.terminate()
                killed += 1
            except Exception as e:
                log.debug("terminate failed for pid %s: %s", getattr(proc, "pid", "?"), e)

        # Give them a moment, then force-kill any survivors.
        if psutil is not None and matches:
            try:
                _, alive = psutil.wait_procs(matches, timeout=3)
                for proc in alive:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass

        if killed:
            return f"Closed {app}."
        return f"Sorry, I couldn't close {app}."
    except Exception as e:  # noqa: BLE001
        log.error("close_app failed: %s", e)
        return f"Sorry, I couldn't close {name}."


@tool(
    name="list_processes",
    description=(
        "List the apps/processes currently running on the PC (top by memory), so "
        "you know what's open and can close one. Use for 'what's running', 'what's "
        "open', or 'which apps are using memory'."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def list_processes():
    if psutil is None:
        return "I can't list processes because psutil isn't installed."
    try:
        agg: dict[str, int] = {}
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                nm = (p.info.get("name") or "").strip()
                if not nm:
                    continue
                mi = p.info.get("memory_info")
                agg[nm] = agg.get(nm, 0) + (mi.rss if mi else 0)
            except Exception:  # noqa: BLE001
                continue
        top = sorted(agg.items(), key=lambda x: -x[1])[:15]
        if not top:
            return "No running processes found."
        lines = [f"{nm} (~{rss / (1024 * 1024):.0f} MB)" for nm, rss in top]
        return "Top running apps by memory:\n- " + "\n- ".join(lines)
    except Exception as e:  # noqa: BLE001
        log.error("list_processes failed: %s", e)
        return "Sorry, I couldn't list the running processes."


@tool(
    name="focus_app",
    description=(
        "Bring a running desktop application to the foreground / switch to it, "
        "for example 'chrome', 'notepad' or 'spotify'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the application to focus (e.g. 'notepad').",
            }
        },
        "required": ["name"],
    },
)
def focus_app(name):
    try:
        app = _clean(name)
        if not app:
            return "Which application should I switch to?"

        if not _matching_processes(app):
            # Not running - try to open it instead so the request still succeeds.
            if _launch_fallback(app):
                return f"{app} wasn't running, so I'm opening it."
            return f"{app} doesn't seem to be running."

        if _focus_via_win32(app):
            return f"Switched to {app}."

        # Couldn't raise the window (e.g. pywin32 missing) - best-effort relaunch
        # which Windows usually foregrounds an existing instance for.
        if _launch_fallback(app):
            return f"Bringing {app} to the front."

        return f"Sorry, I couldn't switch to {app}."
    except Exception as e:
        log.error("focus_app failed: %s", e)
        return "Sorry, I couldn't switch to that app."


@tool(
    name="list_running_apps",
    description=(
        "List the desktop applications that currently have visible windows "
        "(the apps the user can see and switch between)."
    ),
    parameters={"type": "object", "properties": {}},
)
def list_running_apps():
    try:
        if psutil is None:
            return "Sorry, I can't list running apps right now."

        names: set[str] = set()

        # Preferred: apps that own a visible, titled window (real foreground apps).
        if _HAS_WIN32:
            pid_to_name: dict[int, str] = {}

            def _enum(hwnd, _):
                try:
                    if not win32gui.IsWindowVisible(hwnd):
                        return True
                    if not win32gui.GetWindowText(hwnd):
                        return True
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if pid and pid not in pid_to_name:
                        try:
                            pname = psutil.Process(pid).name()
                        except Exception:
                            pname = ""
                        if pname:
                            pid_to_name[pid] = pname
                except Exception:
                    return True
                return True

            try:
                win32gui.EnumWindows(_enum, None)
            except Exception as e:
                log.debug("EnumWindows (list) failed: %s", e)

            for pname in pid_to_name.values():
                pretty = pname[:-4] if pname.lower().endswith(".exe") else pname
                names.add(pretty)

        # Fallback / supplement: distinct top-level process names.
        if not names:
            for proc in _iter_processes():
                try:
                    pname = proc.info.get("name") or ""
                except Exception:
                    continue
                if not pname:
                    continue
                pretty = pname[:-4] if pname.lower().endswith(".exe") else pname
                names.add(pretty)

        if not names:
            return "I couldn't find any running applications."

        ordered = sorted(names, key=str.lower)
        shown = ordered[:15]
        listing = ", ".join(shown)
        extra = len(ordered) - len(shown)
        if extra > 0:
            return f"Running apps: {listing}, and {extra} more."
        return f"Running apps: {listing}."
    except Exception as e:
        log.error("list_running_apps failed: %s", e)
        return "Sorry, I couldn't list the running apps."
