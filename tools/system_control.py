"""System control tools for NEXUS v5 (Windows).

Exposes voice-friendly tools for controlling the local machine: volume,
screen brightness, power (shutdown / restart / sleep / lock / log off),
Wi-Fi, and read-only status reports for battery and network.

Each function follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps work in try/except and returns a short, spoken-friendly string,
    * never raises.

All heavy / optional imports are done lazily inside the functions so that a
missing dependency only breaks the single tool that needs it (and degrades to
a friendly message) rather than failing the whole module import.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess

from core.registry import tool
from core.context import ctx  # noqa: F401  (available for future use / contract)
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _clamp(value, lo=0, hi=100):
    """Clamp ``value`` into the inclusive [lo, hi] range as an int."""
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, v))


def _run(cmd: list[str], timeout: int = 15) -> subprocess.CompletedProcess:
    """Run a console command without popping up a window, capturing output."""
    creationflags = 0
    try:
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    except AttributeError:
        creationflags = 0
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=creationflags,
    )


def _get_volume_interface():
    """Return a pycaw IAudioEndpointVolume interface for the default speakers.

    Handles both the modern pycaw API (``AudioDevice.EndpointVolume`` is already
    a ready-to-use ``POINTER(IAudioEndpointVolume)``) and the legacy API where
    the raw device must be ``Activate``-d for the interface.
    """
    from ctypes import POINTER, cast
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    devices = AudioUtilities.GetSpeakers()

    # Modern pycaw: convenience property already returns the volume interface.
    endpoint = getattr(devices, "EndpointVolume", None)
    if endpoint is not None:
        return endpoint

    # Legacy pycaw: device itself exposes Activate().
    if hasattr(devices, "Activate"):
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return cast(interface, POINTER(IAudioEndpointVolume))

    # Newer wrapper that keeps the raw IMMDevice on ``_dev``.
    raw = getattr(devices, "_dev", None)
    if raw is not None and hasattr(raw, "Activate"):
        interface = raw.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return cast(interface, POINTER(IAudioEndpointVolume))

    raise RuntimeError("Could not obtain the audio endpoint volume interface.")


# --------------------------------------------------------------------------- #
# Volume
# --------------------------------------------------------------------------- #
@tool(
    name="set_volume",
    description=(
        "Control the system master volume. Use action 'up' or 'down' to nudge "
        "by a step, 'set' with a level (0-100) for an exact volume, or 'mute' / "
        "'unmute' to toggle audio."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["up", "down", "set", "mute", "unmute"],
                "description": "What to do to the volume.",
            },
            "level": {
                "type": "integer",
                "description": "Target volume 0-100 (used with 'set'); also the "
                "step size for 'up'/'down' (defaults to 10).",
            },
        },
        "required": ["action"],
    },
)
def set_volume(action, level=None):
    try:
        act = str(action).strip().lower()
        volume = _get_volume_interface()

        if act == "mute":
            volume.SetMute(1, None)
            return "Muted."
        if act == "unmute":
            volume.SetMute(0, None)
            return "Unmuted."

        if act == "set":
            target = _clamp(level)
            if target is None:
                return "Please tell me a volume level between 0 and 100."
            volume.SetMasterVolumeLevelScalar(target / 100.0, None)
            if target == 0:
                volume.SetMute(1, None)
            else:
                volume.SetMute(0, None)
            return f"Volume set to {target} percent."

        if act in ("up", "down"):
            step = _clamp(level, 1, 100)
            if step is None:
                step = 10
            # Make sure changing volume un-mutes so the user actually hears it.
            try:
                volume.SetMute(0, None)
            except Exception:
                pass
            current = volume.GetMasterVolumeLevelScalar() * 100.0
            new = current + step if act == "up" else current - step
            new = _clamp(new)
            volume.SetMasterVolumeLevelScalar(new / 100.0, None)
            return f"Volume {act}. Now at {new} percent."

        return "I can turn the volume up, down, set it, mute, or unmute."
    except Exception as e:
        log.error("set_volume failed: %s", e)
        return "Sorry, I couldn't change the volume."


# --------------------------------------------------------------------------- #
# Brightness
# --------------------------------------------------------------------------- #
@tool(
    name="set_brightness",
    description=(
        "Control the screen brightness. Use action 'up' or 'down' to adjust by a "
        "step, or 'set' with a level (0-100) for an exact brightness."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["up", "down", "set"],
                "description": "How to change the brightness.",
            },
            "level": {
                "type": "integer",
                "description": "Target brightness 0-100 (used with 'set'); also "
                "the step size for 'up'/'down' (defaults to 10).",
            },
        },
        "required": ["action"],
    },
)
def set_brightness(action, level=None):
    try:
        import screen_brightness_control as sbc

        act = str(action).strip().lower()

        if act == "set":
            target = _clamp(level)
            if target is None:
                return "Please tell me a brightness level between 0 and 100."
            sbc.set_brightness(target)
            return f"Brightness set to {target} percent."

        if act in ("up", "down"):
            step = _clamp(level, 1, 100)
            if step is None:
                step = 10
            try:
                current_vals = sbc.get_brightness()
                current = current_vals[0] if isinstance(current_vals, list) else current_vals
            except Exception:
                current = 50
            new = current + step if act == "up" else current - step
            new = _clamp(new)
            sbc.set_brightness(new)
            return f"Brightness {act}. Now at {new} percent."

        return "I can set the brightness or turn it up and down."
    except Exception as e:
        log.error("set_brightness failed: %s", e)
        return "Sorry, I couldn't change the brightness. Your display may not support it."


# --------------------------------------------------------------------------- #
# Power
# --------------------------------------------------------------------------- #
# NOTE: the ACTIVE power_control tool lives in tools/utility_tools.py (lock/sleep/
# hibernate/shutdown/restart/cancel + Telegram shortcuts). This legacy version is
# kept UNREGISTERED (no @tool) to avoid the duplicate-registration warning.
def _power_control_legacy(action, delay_seconds=None):
    try:
        act = str(action).strip().lower()
        delay = _clamp(delay_seconds, 0, 86400)
        if delay is None:
            delay = 0

        if act == "lock":
            # LockWorkStation is the documented way to lock the session.
            locked = ctypes.windll.user32.LockWorkStation()
            if not locked:
                return "Sorry, I couldn't lock the screen."
            return "Locking the screen."

        if act == "sleep":
            # Suspend (not hibernate). Force=False, DisableWakeEvent=False.
            ctypes.windll.powrprof.SetSuspendState(0, 0, 0)
            return "Going to sleep."

        if act == "logoff":
            res = _run(["shutdown.exe", "/l"])
            if res.returncode != 0:
                log.error("logoff failed: %s", res.stderr.strip())
                return "Sorry, I couldn't log off."
            return "Logging off."

        if act == "cancel":
            res = _run(["shutdown.exe", "/a"])
            if res.returncode != 0:
                return "There was no pending shutdown to cancel."
            return "Cancelled the pending shutdown."

        if act in ("shutdown", "restart"):
            flag = "/s" if act == "shutdown" else "/r"
            res = _run(["shutdown.exe", flag, "/t", str(delay)])
            if res.returncode != 0:
                log.error("%s failed: %s", act, res.stderr.strip())
                return f"Sorry, I couldn't {act} the computer."
            verb = "Shutting down" if act == "shutdown" else "Restarting"
            if delay > 0:
                return f"{verb} in {delay} seconds. Say cancel to stop it."
            return f"{verb} now."

        return "I can shut down, restart, sleep, lock, or log off."
    except Exception as e:
        log.error("power_control failed: %s", e)
        return "Sorry, I couldn't perform that power action."


# --------------------------------------------------------------------------- #
# Wi-Fi
# --------------------------------------------------------------------------- #
def _find_wifi_interface() -> str:
    """Return the name of the wireless interface, defaulting to 'Wi-Fi'."""
    try:
        res = _run(["netsh", "wlan", "show", "interfaces"])
        for line in res.stdout.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("name") and ":" in stripped:
                name = stripped.split(":", 1)[1].strip()
                if name:
                    return name
    except Exception:
        pass
    return "Wi-Fi"


@tool(
    name="wifi_control",
    description=(
        "Turn the computer's Wi-Fi adapter on or off, or report whether Wi-Fi is "
        "connected and to which network."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["on", "off", "status"],
                "description": "Enable Wi-Fi, disable it, or check its status.",
            },
        },
        "required": ["action"],
    },
)
def wifi_control(action):
    try:
        act = str(action).strip().lower()

        if act == "status":
            res = _run(["netsh", "wlan", "show", "interfaces"])
            out = res.stdout
            state = ""
            ssid = ""
            for line in out.splitlines():
                s = line.strip()
                low = s.lower()
                if low.startswith("state") and ":" in s:
                    state = s.split(":", 1)[1].strip()
                elif low.startswith("ssid") and not low.startswith("bssid") and ":" in s:
                    ssid = s.split(":", 1)[1].strip()
            if not state:
                return "Wi-Fi doesn't seem to be available on this machine."
            if state.lower() == "connected" and ssid:
                return f"Wi-Fi is connected to {ssid}."
            if state.lower() == "connected":
                return "Wi-Fi is connected."
            return "Wi-Fi is on but not connected to any network."

        if act in ("on", "off"):
            iface = _find_wifi_interface()
            enable = "enable" if act == "on" else "disable"
            res = _run(
                ["netsh", "interface", "set", "interface",
                 f"name={iface}", f"admin={enable}"]
            )
            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip()
                log.error("wifi_control %s failed: %s", act, err)
                if "requires elevation" in err.lower() or "access is denied" in err.lower():
                    return "I need administrator rights to change the Wi-Fi adapter."
                return f"Sorry, I couldn't turn Wi-Fi {act}."
            return f"Wi-Fi turned {act}."

        return "I can turn Wi-Fi on, off, or check its status."
    except Exception as e:
        log.error("wifi_control failed: %s", e)
        return "Sorry, I couldn't control the Wi-Fi."


# --------------------------------------------------------------------------- #
# Battery status
# --------------------------------------------------------------------------- #
@tool(
    name="battery_status",
    description=(
        "Report the laptop battery percentage, whether it's plugged in and "
        "charging, and the estimated time remaining."
    ),
    parameters={"type": "object", "properties": {}},
)
def battery_status():
    try:
        import psutil

        batt = psutil.sensors_battery()
        if batt is None:
            return "I couldn't find a battery. This may be a desktop computer."

        pct = int(round(batt.percent))
        plugged = bool(batt.power_plugged)

        if plugged:
            if pct >= 100:
                return "The battery is fully charged and plugged in."
            return f"The battery is at {pct} percent and charging."

        secs = batt.secsleft
        if secs is None or secs < 0 or secs == psutil.POWER_TIME_UNLIMITED:
            return f"The battery is at {pct} percent and running on battery power."

        hours, rem = divmod(int(secs), 3600)
        minutes = rem // 60
        if hours > 0:
            time_str = f"about {hours} hour{'s' if hours != 1 else ''} "
            if minutes:
                time_str += f"and {minutes} minute{'s' if minutes != 1 else ''} "
            time_str += "remaining"
        else:
            time_str = f"about {minutes} minute{'s' if minutes != 1 else ''} remaining"
        return f"The battery is at {pct} percent with {time_str}."
    except Exception as e:
        log.error("battery_status failed: %s", e)
        return "Sorry, I couldn't read the battery status."


# --------------------------------------------------------------------------- #
# Network status
# --------------------------------------------------------------------------- #
def _human_bytes(n: float) -> str:
    """Format a byte count as a friendly string."""
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "0 bytes"
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            if unit == "bytes":
                return f"{int(n)} {unit}"
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


@tool(
    name="network_status",
    description=(
        "Report network connectivity: whether any interface is up, the local IP "
        "address, and how much data has been sent and received."
    ),
    parameters={"type": "object", "properties": {}},
)
def network_status():
    try:
        import socket

        import psutil

        # Determine if any non-loopback interface is up.
        stats = psutil.net_if_stats()
        up_ifaces = [
            name for name, st in stats.items()
            if st.isup and name.lower() not in ("lo", "loopback")
        ]
        if not up_ifaces:
            return "There are no active network connections right now."

        # Best-effort local IP via a dummy UDP socket (no traffic actually sent).
        local_ip = ""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            try:
                local_ip = socket.gethostbyname(socket.gethostname())
            except Exception:
                local_ip = ""

        io = psutil.net_io_counters()
        sent = _human_bytes(io.bytes_sent)
        recv = _human_bytes(io.bytes_recv)

        parts = ["You're connected to the network."]
        if local_ip:
            parts.append(f"Your local IP is {local_ip}.")
        parts.append(f"Sent {sent}, received {recv} this session.")
        return " ".join(parts)
    except Exception as e:
        log.error("network_status failed: %s", e)
        return "Sorry, I couldn't read the network status."
