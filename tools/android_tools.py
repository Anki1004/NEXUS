"""Android control tools for NEXUS v5 (Windows host, ADB over USB/Wi-Fi).

Drives a connected Android phone through the Android Debug Bridge (``adb``)
command-line tool. There is no Python dependency here: everything goes through
``subprocess`` against the ``adb`` binary, which the user installs separately
(Android Platform Tools).

Exposed tools:
    * ``android_devices``       - list attached/authorised devices.
    * ``android_battery``       - report the phone battery level and state.
    * ``android_notifications`` - summarise current status-bar notifications.
    * ``android_open_app``      - launch an app by package name or friendly name.
    * ``android_tap``           - tap the screen at (x, y).
    * ``android_swipe``         - swipe from (x1, y1) to (x2, y2).
    * ``android_screenshot``    - capture the screen and pull it into ``data/``.
    * ``android_toggle``        - toggle Wi-Fi, Bluetooth, or the flashlight.
    * ``push_to_phone``         - copy a local file to the phone.
    * ``pull_from_phone``       - copy a file off the phone into ``data/``.

Every function follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps work in try/except and returns a short, spoken-friendly string,
    * never raises.

The ``adb`` binary is located lazily and cached; if it is missing, or no phone
is connected/authorised, every tool degrades to a clear "needs setup" message
instead of crashing. The binary path may be overridden via the ``ADB_PATH``
setting (``ctx.settings.get("ADB_PATH")`` / env var) - useful when adb is not
on the system PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Module state
# --------------------------------------------------------------------------- #
# Cached, resolved absolute path to the adb executable (or None once we have
# searched and failed). ``False`` means "not yet searched".
_ADB_CACHE: object = False

# Friendly app-name -> Android package-name aliases for android_open_app.
_APP_ALIASES = {
    "whatsapp": "com.whatsapp",
    "youtube": "com.google.android.youtube",
    "chrome": "com.android.chrome",
    "gmail": "com.google.android.gm",
    "maps": "com.google.android.apps.maps",
    "google maps": "com.google.android.apps.maps",
    "camera": "com.android.camera2",
    "settings": "com.android.settings",
    "play store": "com.android.vending",
    "playstore": "com.android.vending",
    "instagram": "com.instagram.android",
    "facebook": "com.facebook.katana",
    "messenger": "com.facebook.orca",
    "telegram": "org.telegram.messenger",
    "spotify": "com.spotify.music",
    "phone": "com.android.dialer",
    "dialer": "com.android.dialer",
    "messages": "com.google.android.apps.messaging",
    "contacts": "com.android.contacts",
    "calculator": "com.android.calculator2",
    "clock": "com.android.deskclock",
    "calendar": "com.google.android.calendar",
    "files": "com.google.android.documentsui",
    "photos": "com.google.android.apps.photos",
    "netflix": "com.netflix.mediaclient",
}

# Setting -> the device's settings package, used when toggling things we can't
# flip via a service call (Bluetooth opens the settings panel as a fallback).
_SETUP_HINT = (
    "Android control needs the adb tool. Install Android Platform Tools, add "
    "adb to your PATH (or set ADB_PATH in the .env), enable Developer Options "
    "and USB debugging on the phone, then plug it in and tap Allow."
)


# --------------------------------------------------------------------------- #
# adb plumbing
# --------------------------------------------------------------------------- #
def _settings_adb_path() -> str:
    """Return a user-configured adb path from settings/env, or '' if unset."""
    try:
        val = ctx.settings.get("ADB_PATH", "") if ctx.settings else ""
    except Exception:
        val = ""
    if not val:
        # ctx.settings may be unset very early; fall back to the singleton.
        try:
            from config.settings import settings as _s
            val = _s.get("ADB_PATH", "") or ""
        except Exception:
            val = ""
    if not val:
        # Last resort: raw environment variable.
        val = os.getenv("ADB_PATH", "") or ""
    return str(val).strip()


def _locate_adb():
    """Find the adb executable, caching the result. Returns a path or None."""
    global _ADB_CACHE
    if _ADB_CACHE is not False:
        return _ADB_CACHE  # already searched (path or None)

    found = None

    # 1) Explicit override via settings / env.
    override = _settings_adb_path()
    if override:
        cand = override
        # Allow either a direct file path or a directory holding adb.
        if os.path.isdir(cand):
            for name in ("adb.exe", "adb"):
                p = os.path.join(cand, name)
                if os.path.isfile(p):
                    cand = p
                    break
        if os.path.isfile(cand):
            found = cand
        else:
            log.warning("ADB_PATH set but not found: %s", override)

    # 2) On PATH.
    if not found:
        found = shutil.which("adb") or shutil.which("adb.exe")

    # 3) Common Windows install locations for Platform Tools.
    if not found:
        candidates = []
        local = os.getenv("LOCALAPPDATA", "")
        if local:
            candidates.append(
                os.path.join(local, "Android", "Sdk", "platform-tools", "adb.exe")
            )
        userprofile = os.getenv("USERPROFILE", "")
        if userprofile:
            candidates.append(
                os.path.join(
                    userprofile, "AppData", "Local", "Android", "Sdk",
                    "platform-tools", "adb.exe",
                )
            )
        candidates.extend(
            [
                r"C:\platform-tools\adb.exe",
                r"C:\Android\platform-tools\adb.exe",
                r"C:\Program Files\Android\platform-tools\adb.exe",
                r"C:\Program Files (x86)\Android\platform-tools\adb.exe",
            ]
        )
        for cand in candidates:
            if cand and os.path.isfile(cand):
                found = cand
                break

    _ADB_CACHE = found
    if found:
        log.debug("Located adb at: %s", found)
    else:
        log.warning("adb executable not found on this machine.")
    return found


def _run_adb(args, serial=None, timeout=30, binary=False):
    """Run an adb command, returning a CompletedProcess.

    ``args`` is the list of arguments AFTER the adb executable (and optional
    ``-s <serial>``). Raises FileNotFoundError if adb is missing. When
    ``binary`` is True the output is captured as raw bytes (used for exec-out
    screenshots).
    """
    adb = _locate_adb()
    if not adb:
        raise FileNotFoundError("adb not found")

    cmd = [adb]
    if serial:
        cmd += ["-s", str(serial)]
    cmd += list(args)

    creationflags = 0
    try:
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    except AttributeError:
        creationflags = 0

    return subprocess.run(
        cmd,
        capture_output=True,
        text=not binary,
        timeout=timeout,
        creationflags=creationflags,
    )


def _list_devices():
    """Return a list of (serial, state) for every attached device.

    ``state`` is e.g. 'device', 'unauthorized', 'offline'. Returns [] when adb
    runs but nothing is attached. Raises FileNotFoundError if adb is missing.
    """
    res = _run_adb(["devices"], timeout=15)
    devices = []
    for line in (res.stdout or "").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        if "*" in line or line.startswith("adb "):  # daemon chatter
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices.append((parts[0], parts[1]))
    return devices


def _ready_device():
    """Resolve a single ready device serial, or return an error string.

    Returns a tuple ``(serial, None)`` on success, or ``(None, message)`` with a
    friendly, spoken setup/error message when adb is missing or no authorised
    device is available.
    """
    try:
        devices = _list_devices()
    except FileNotFoundError:
        return None, _SETUP_HINT
    except subprocess.TimeoutExpired:
        return None, "The phone connection timed out. Please reconnect the device."

    if not devices:
        return None, (
            "No phone is connected. Plug in your Android phone over USB with USB "
            "debugging turned on."
        )

    ready = [s for s, state in devices if state == "device"]
    if not ready:
        # Surface the most useful non-ready state.
        states = {state for _, state in devices}
        if "unauthorized" in states:
            return None, (
                "The phone is connected but not authorised. Unlock it and tap "
                "Allow on the USB debugging prompt, then try again."
            )
        if "offline" in states:
            return None, (
                "The phone appears offline. Reconnect the cable or replug the "
                "device and try again."
            )
        return None, "The phone is connected but not ready for commands yet."

    return ready[0], None


def _shell(args, serial, timeout=20):
    """Run ``adb shell <args>`` and return stripped stdout text."""
    res = _run_adb(["shell"] + list(args), serial=serial, timeout=timeout)
    return (res.stdout or "").strip()


def _data_dir():
    """Return the project data directory as a string, creating it if needed."""
    path = None
    try:
        if ctx.settings is not None:
            path = ctx.settings.get("DATA_DIR", None)
    except Exception:
        path = None
    if not path:
        try:
            from config.settings import settings as _s
            path = _s.DATA_DIR
        except Exception:
            path = os.path.join(os.getcwd(), "data")
    path = str(path)
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass
    return path


# --------------------------------------------------------------------------- #
# Tools: status / discovery
# --------------------------------------------------------------------------- #
@tool(
    name="android_devices",
    description=(
        "List the Android phones currently connected to this computer over adb, "
        "including their connection state (ready, unauthorised, or offline)."
    ),
    parameters={"type": "object", "properties": {}},
)
def android_devices():
    try:
        if not _locate_adb():
            return _SETUP_HINT
        devices = _list_devices()
        if not devices:
            return (
                "No Android phones are connected. Plug one in over USB with USB "
                "debugging enabled."
            )

        label = {
            "device": "ready",
            "unauthorized": "not authorised (tap Allow on the phone)",
            "offline": "offline",
        }
        parts = []
        for serial, state in devices:
            parts.append(f"{serial} ({label.get(state, state)})")
        count = len(devices)
        noun = "phone" if count == 1 else "phones"
        return f"{count} {noun} connected: " + ", ".join(parts) + "."
    except subprocess.TimeoutExpired:
        return "The phone connection timed out. Please reconnect the device."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_devices failed: %s", e)
        return "Sorry, I couldn't list connected phones."


@tool(
    name="android_battery",
    description=(
        "Report the connected Android phone's battery level, whether it's "
        "charging, and its temperature."
    ),
    parameters={"type": "object", "properties": {}},
)
def android_battery():
    try:
        serial, err = _ready_device()
        if err:
            return err

        out = _shell(["dumpsys", "battery"], serial)
        if not out:
            return "Sorry, I couldn't read the phone's battery."

        level = None
        scale = 100
        status_code = None
        plugged = 0
        temp_raw = None
        for line in out.splitlines():
            line = line.strip()
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key = key.strip().lower()
            val = val.strip()
            try:
                if key == "level":
                    level = int(val)
                elif key == "scale":
                    scale = int(val) or 100
                elif key == "status":
                    status_code = int(val)
                elif key == "plugged":
                    plugged = int(val)
                elif key == "temperature":
                    temp_raw = int(val)
            except ValueError:
                continue

        if level is None:
            return "Sorry, I couldn't read the phone's battery level."

        pct = int(round(level * 100.0 / scale))
        # Android battery status codes: 2 = charging, 5 = full.
        charging = status_code == 2 or (plugged and status_code != 3)
        full = status_code == 5 or pct >= 100

        msg = f"The phone battery is at {pct} percent"
        if full:
            msg += " and fully charged"
        elif charging:
            msg += " and charging"
        else:
            msg += " on battery power"

        if temp_raw is not None:
            # dumpsys reports temperature in tenths of a degree Celsius.
            temp_c = temp_raw / 10.0
            msg += f". Temperature {temp_c:.0f} degrees"
        return msg + "."
    except subprocess.TimeoutExpired:
        return "Reading the phone battery timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_battery failed: %s", e)
        return "Sorry, I couldn't read the phone's battery."


@tool(
    name="android_notifications",
    description=(
        "Summarise the current status-bar notifications on the connected "
        "Android phone (app names and short snippets)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of notifications to read out. "
                "Defaults to 5.",
            }
        },
        "required": [],
    },
)
def android_notifications(limit=5):
    try:
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 5
        limit = max(1, min(limit, 15))

        serial, err = _ready_device()
        if err:
            return err

        out = _shell(["dumpsys", "notification", "--noredact"], serial, timeout=25)
        if not out:
            # Older Android builds may not accept --noredact.
            out = _shell(["dumpsys", "notification"], serial, timeout=25)
        if not out:
            return "I couldn't read the phone's notifications."

        titles = []
        texts = []
        pkgs = []
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("android.title="):
                titles.append(s.split("=", 1)[1].strip())
            elif s.startswith("android.text="):
                texts.append(s.split("=", 1)[1].strip())
            elif s.startswith("pkg="):
                # e.g. "pkg=com.whatsapp ..." - take the first token.
                pkgs.append(s.split("=", 1)[1].split()[0].strip())

        # Build human entries, pairing titles with text where possible.
        entries = []
        for i, title in enumerate(titles):
            title = _clean_notif(title)
            if not title:
                continue
            body = _clean_notif(texts[i]) if i < len(texts) else ""
            if body and body.lower() != title.lower():
                entries.append(f"{title}: {body}")
            else:
                entries.append(title)
            if len(entries) >= limit:
                break

        if not entries:
            return "You have no notifications right now."

        count = len(entries)
        noun = "notification" if count == 1 else "notifications"
        return f"You have {count} {noun}. " + ". ".join(entries) + "."
    except subprocess.TimeoutExpired:
        return "Reading notifications timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_notifications failed: %s", e)
        return "Sorry, I couldn't read the phone's notifications."


def _clean_notif(value) -> str:
    """Tidy a raw dumpsys notification field into spoken-friendly text."""
    if value is None:
        return ""
    text = str(value).strip()
    # dumpsys sometimes wraps values like "String (length): actual text".
    if text.startswith("String "):
        idx = text.find(": ")
        if idx != -1:
            text = text[idx + 2:].strip()
    # Collapse obvious null markers.
    if text.lower() in ("null", "none", ""):
        return ""
    # Keep it short for speech.
    if len(text) > 120:
        text = text[:117].rstrip() + "..."
    return text


# --------------------------------------------------------------------------- #
# Tools: actions
# --------------------------------------------------------------------------- #
@tool(
    name="android_open_app",
    description=(
        "Open an app on the connected Android phone by package name (e.g. "
        "'com.whatsapp') or by a common friendly name (e.g. 'whatsapp', "
        "'youtube', 'chrome', 'settings')."
    ),
    parameters={
        "type": "object",
        "properties": {
            "package_or_name": {
                "type": "string",
                "description": "App package name or friendly app name to launch.",
            }
        },
        "required": ["package_or_name"],
    },
)
def android_open_app(package_or_name=None):
    try:
        name = (package_or_name or "").strip()
        if not name:
            return "Please tell me which app to open."

        serial, err = _ready_device()
        if err:
            return err

        # Resolve a friendly name to a package; otherwise assume it's a package.
        key = name.lower()
        package = _APP_ALIASES.get(key, name)

        # Prefer monkey, which launches the app's main activity by package.
        res = _run_adb(
            [
                "shell", "monkey", "-p", package,
                "-c", "android.intent.category.LAUNCHER", "1",
            ],
            serial=serial,
            timeout=20,
        )
        combined = ((res.stdout or "") + (res.stderr or "")).lower()
        ok = res.returncode == 0 and "no activities found" not in combined \
            and "error" not in combined and "exception" not in combined

        if not ok:
            return (
                f"I couldn't find an app called {name} on the phone. "
                "Try giving the exact package name."
            )

        friendly = name if key in _APP_ALIASES or name == package else package
        return f"Opening {friendly} on the phone."
    except subprocess.TimeoutExpired:
        return "Opening the app timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_open_app failed: %s", e)
        return "Sorry, I couldn't open that app on the phone."


@tool(
    name="android_tap",
    description=(
        "Tap the connected Android phone's screen at pixel coordinates (x, y). "
        "The origin (0,0) is the top-left corner."
    ),
    parameters={
        "type": "object",
        "properties": {
            "x": {"type": "integer", "description": "Horizontal pixel position."},
            "y": {"type": "integer", "description": "Vertical pixel position."},
        },
        "required": ["x", "y"],
    },
)
def android_tap(x=None, y=None):
    try:
        xi = _as_int(x)
        yi = _as_int(y)
        if xi is None or yi is None:
            return "Please give me the x and y screen coordinates to tap."

        serial, err = _ready_device()
        if err:
            return err

        res = _run_adb(
            ["shell", "input", "tap", str(xi), str(yi)],
            serial=serial,
            timeout=15,
        )
        if res.returncode != 0:
            log.error("android_tap failed: %s", (res.stderr or "").strip())
            return "Sorry, I couldn't tap the phone screen."
        return f"Tapped the screen at {xi}, {yi}."
    except subprocess.TimeoutExpired:
        return "The tap timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_tap failed: %s", e)
        return "Sorry, I couldn't tap the phone screen."


@tool(
    name="android_swipe",
    description=(
        "Swipe on the connected Android phone's screen from (x1, y1) to "
        "(x2, y2). Useful for scrolling or unlocking. Optional duration in "
        "milliseconds controls how fast the swipe is."
    ),
    parameters={
        "type": "object",
        "properties": {
            "x1": {"type": "integer", "description": "Start horizontal position."},
            "y1": {"type": "integer", "description": "Start vertical position."},
            "x2": {"type": "integer", "description": "End horizontal position."},
            "y2": {"type": "integer", "description": "End vertical position."},
            "duration_ms": {
                "type": "integer",
                "description": "Swipe duration in milliseconds (default 300).",
            },
        },
        "required": ["x1", "y1", "x2", "y2"],
    },
)
def android_swipe(x1=None, y1=None, x2=None, y2=None, duration_ms=None):
    try:
        coords = [_as_int(v) for v in (x1, y1, x2, y2)]
        if any(c is None for c in coords):
            return "Please give me the start and end coordinates to swipe."
        dur = _as_int(duration_ms)
        if dur is None or dur <= 0:
            dur = 300
        dur = max(50, min(dur, 10000))

        serial, err = _ready_device()
        if err:
            return err

        a, b, c, d = coords
        res = _run_adb(
            ["shell", "input", "swipe", str(a), str(b), str(c), str(d), str(dur)],
            serial=serial,
            timeout=15,
        )
        if res.returncode != 0:
            log.error("android_swipe failed: %s", (res.stderr or "").strip())
            return "Sorry, I couldn't swipe the phone screen."
        return f"Swiped from {a},{b} to {c},{d}."
    except subprocess.TimeoutExpired:
        return "The swipe timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_swipe failed: %s", e)
        return "Sorry, I couldn't swipe the phone screen."


@tool(
    name="android_screenshot",
    description=(
        "Take a screenshot of the connected Android phone and save it to the "
        "computer's data folder."
    ),
    parameters={"type": "object", "properties": {}},
)
def android_screenshot():
    try:
        serial, err = _ready_device()
        if err:
            return err

        stamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"android_screenshot_{stamp}.png"
        local_path = os.path.join(_data_dir(), filename)

        # Preferred path: exec-out screencap streams PNG bytes straight to us,
        # avoiding a temp file on the phone. Capture as raw binary.
        res = _run_adb(
            ["exec-out", "screencap", "-p"],
            serial=serial,
            timeout=30,
            binary=True,
        )
        data = res.stdout if isinstance(res.stdout, (bytes, bytearray)) else b""
        if res.returncode == 0 and data[:8] == b"\x89PNG\r\n\x1a\n":
            with open(local_path, "wb") as fh:
                fh.write(data)
            return f"Phone screenshot saved to {local_path}."

        # Fallback: capture to the phone, pull it, then clean up.
        remote = "/sdcard/nexus_screen.png"
        cap = _run_adb(
            ["shell", "screencap", "-p", remote], serial=serial, timeout=30
        )
        if cap.returncode != 0:
            log.error("screencap failed: %s", (cap.stderr or "").strip())
            return "Sorry, I couldn't capture the phone screen."
        pull = _run_adb(["pull", remote, local_path], serial=serial, timeout=60)
        # Best-effort cleanup of the temp file on the phone.
        try:
            _run_adb(["shell", "rm", "-f", remote], serial=serial, timeout=15)
        except Exception:
            pass
        if pull.returncode != 0 or not os.path.isfile(local_path):
            log.error("pull screenshot failed: %s", (pull.stderr or "").strip())
            return "I captured the screen but couldn't copy it to the computer."
        return f"Phone screenshot saved to {local_path}."
    except subprocess.TimeoutExpired:
        return "The screenshot timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_screenshot failed: %s", e)
        return "Sorry, I couldn't take a screenshot of the phone."


@tool(
    name="android_toggle",
    description=(
        "Toggle a phone feature on or off: 'wifi', 'bluetooth', or "
        "'flashlight'. If no on/off state is given, it is toggled. Note: some "
        "toggles need root or only work on certain Android versions."
    ),
    parameters={
        "type": "object",
        "properties": {
            "setting": {
                "type": "string",
                "enum": ["wifi", "bluetooth", "flashlight"],
                "description": "Which phone feature to toggle.",
            },
            "state": {
                "type": "string",
                "enum": ["on", "off", "toggle"],
                "description": "Turn the feature on, off, or just toggle it "
                "(default 'toggle').",
            },
        },
        "required": ["setting"],
    },
)
def android_toggle(setting=None, state=None):
    try:
        feat = (setting or "").strip().lower()
        if feat not in ("wifi", "bluetooth", "flashlight"):
            return "I can toggle wifi, bluetooth, or the flashlight."

        want = (state or "toggle").strip().lower()
        if want not in ("on", "off", "toggle"):
            want = "toggle"

        serial, err = _ready_device()
        if err:
            return err

        if feat == "wifi":
            return _toggle_wifi(serial, want)
        if feat == "bluetooth":
            return _toggle_bluetooth(serial, want)
        return _toggle_flashlight(serial, want)
    except subprocess.TimeoutExpired:
        return "The toggle timed out. Please try again."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("android_toggle failed: %s", e)
        return "Sorry, I couldn't change that setting on the phone."


def _toggle_wifi(serial, want):
    """Enable/disable Wi-Fi via 'svc wifi'."""
    if want == "toggle":
        cur = _shell(["settings", "get", "global", "wifi_on"], serial)
        want = "off" if cur.strip() == "1" else "on"
    verb = "enable" if want == "on" else "disable"
    res = _run_adb(["shell", "svc", "wifi", verb], serial=serial, timeout=15)
    combined = ((res.stdout or "") + (res.stderr or "")).lower()
    if res.returncode != 0 or "permission" in combined or "denied" in combined:
        return (
            "I couldn't change Wi-Fi. Newer Android versions block this without "
            "root."
        )
    return f"Phone Wi-Fi turned {want}."


def _toggle_bluetooth(serial, want):
    """Enable/disable Bluetooth, trying svc then a settings write."""
    if want == "toggle":
        cur = _shell(["settings", "get", "global", "bluetooth_on"], serial)
        want = "off" if cur.strip() == "1" else "on"
    verb = "enable" if want == "on" else "disable"
    res = _run_adb(
        ["shell", "svc", "bluetooth", verb], serial=serial, timeout=15
    )
    combined = ((res.stdout or "") + (res.stderr or "")).lower()
    if res.returncode == 0 and "unknown command" not in combined \
            and "permission" not in combined and "denied" not in combined:
        return f"Phone Bluetooth turned {want}."

    # Older devices: 'svc bluetooth' may not exist. Open settings as a fallback.
    try:
        _run_adb(
            [
                "shell", "am", "start", "-a",
                "android.settings.BLUETOOTH_SETTINGS",
            ],
            serial=serial,
            timeout=15,
        )
    except Exception:
        pass
    return (
        "I couldn't toggle Bluetooth directly on this phone, so I opened the "
        "Bluetooth settings for you."
    )


def _toggle_flashlight(serial, want):
    """Toggle the camera flashlight via a settings shortcut intent.

    There's no universal adb command for the torch. We use the system "toggle
    flashlight" cmd available on many builds, falling back to a friendly note.
    """
    if want == "off":
        # Mirror 'on' behaviour; the cmd is a toggle on most builds.
        pass
    res = _run_adb(
        ["shell", "cmd", "statusbar", "click-tile",
         "com.android.systemui/.qs.tiles.FlashlightTile"],
        serial=serial,
        timeout=15,
    )
    combined = ((res.stdout or "") + (res.stderr or "")).lower()
    if res.returncode == 0 and "unknown" not in combined \
            and "exception" not in combined and "permission" not in combined:
        if want == "toggle":
            return "Toggled the phone flashlight."
        return f"Turned the phone flashlight {want} (toggle)."
    return (
        "I couldn't control the flashlight on this phone; it isn't supported "
        "over adb on this Android version."
    )


# --------------------------------------------------------------------------- #
# Tools: file transfer
# --------------------------------------------------------------------------- #
@tool(
    name="push_to_phone",
    description=(
        "Copy a file from this computer to the connected Android phone. By "
        "default it lands in the phone's Download folder."
    ),
    parameters={
        "type": "object",
        "properties": {
            "local": {
                "type": "string",
                "description": "Path to the local file on this computer to send.",
            },
            "remote": {
                "type": "string",
                "description": "Optional destination path/folder on the phone "
                "(default /sdcard/Download/).",
            },
        },
        "required": ["local"],
    },
)
def push_to_phone(local=None, remote=None):
    try:
        local_path = (local or "").strip().strip('"')
        if not local_path:
            return "Please tell me which file to send to the phone."
        local_path = os.path.expanduser(local_path)
        if not os.path.isfile(local_path):
            return f"I couldn't find the file '{local_path}' on this computer."

        serial, err = _ready_device()
        if err:
            return err

        dest = (remote or "").strip().strip('"') or "/sdcard/Download/"
        # If the destination looks like a folder, append the filename.
        if dest.endswith("/"):
            dest = dest + os.path.basename(local_path)

        res = _run_adb(["push", local_path, dest], serial=serial, timeout=300)
        combined = ((res.stdout or "") + (res.stderr or "")).lower()
        if res.returncode != 0 or "error" in combined or "failed" in combined:
            log.error("push_to_phone failed: %s", (res.stderr or "").strip())
            if "read-only" in combined or "permission" in combined:
                return (
                    "I couldn't write there on the phone. Try sending to the "
                    "Download folder instead."
                )
            return "Sorry, I couldn't send that file to the phone."
        return f"Sent {os.path.basename(local_path)} to the phone at {dest}."
    except subprocess.TimeoutExpired:
        return "Sending the file timed out. The file may be too large."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("push_to_phone failed: %s", e)
        return "Sorry, I couldn't send that file to the phone."


@tool(
    name="pull_from_phone",
    description=(
        "Copy a file off the connected Android phone onto this computer (saved "
        "into the data folder). Give the file's path on the phone."
    ),
    parameters={
        "type": "object",
        "properties": {
            "remote": {
                "type": "string",
                "description": "Path of the file on the phone, e.g. "
                "'/sdcard/Download/photo.jpg'.",
            }
        },
        "required": ["remote"],
    },
)
def pull_from_phone(remote=None):
    try:
        remote_path = (remote or "").strip().strip('"')
        if not remote_path:
            return "Please tell me which file on the phone to copy."

        serial, err = _ready_device()
        if err:
            return err

        filename = os.path.basename(remote_path.rstrip("/")) or "phone_file"
        local_path = os.path.join(_data_dir(), filename)

        res = _run_adb(["pull", remote_path, local_path], serial=serial, timeout=300)
        combined = ((res.stdout or "") + (res.stderr or "")).lower()
        if (
            res.returncode != 0
            or "no such file" in combined
            or "does not exist" in combined
            or "error" in combined
        ):
            log.error("pull_from_phone failed: %s", (res.stderr or "").strip())
            if "no such file" in combined or "does not exist" in combined:
                return f"There's no file at '{remote_path}' on the phone."
            return "Sorry, I couldn't copy that file from the phone."
        if not os.path.isfile(local_path):
            return "Sorry, I couldn't copy that file from the phone."
        return f"Copied {filename} from the phone to {local_path}."
    except subprocess.TimeoutExpired:
        return "Copying the file timed out. The file may be too large."
    except FileNotFoundError:
        return _SETUP_HINT
    except Exception as e:  # noqa: BLE001
        log.error("pull_from_phone failed: %s", e)
        return "Sorry, I couldn't copy that file from the phone."


# --------------------------------------------------------------------------- #
# Small shared helpers
# --------------------------------------------------------------------------- #
def _as_int(value):
    """Coerce a value to int, returning None on failure (no exceptions)."""
    if value is None:
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None
