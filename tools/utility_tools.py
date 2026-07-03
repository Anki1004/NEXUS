"""Utility tools for NEXUS v5.

A small grab-bag of offline, no-dependency helpers exposed to the LLM:
the current date/time, a quick system health snapshot, a joke, a safe
arithmetic calculator, a coin flip, and a dice roll.

Every function follows the NEXUS tool contract: it takes keyword args that
match its JSON-Schema ``properties``, wraps work in try/except, and returns a
short, voice-friendly string (never raises).
"""
from __future__ import annotations

import ast
import datetime as _dt
import operator
import os
import random
import subprocess
import threading
import time

from core.registry import tool
from core.context import ctx  # noqa: F401  (available for subsystem access)
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# get_datetime
# --------------------------------------------------------------------------- #
@tool(
    name="get_datetime",
    description=(
        "Get the current local date and time. Use this whenever the user asks "
        "for the time, the date, the day of the week, or 'what day is it'."
    ),
    parameters={"type": "object", "properties": {}},
)
def get_datetime():
    try:
        now = _dt.datetime.now()
        # e.g. "Thursday, 25 June 2026 at 02:55 PM"
        stamp = now.strftime("%A, %d %B %Y at %I:%M %p")
        return f"It's {stamp}."
    except Exception as e:
        log.error("get_datetime failed: %s", e)
        return "Sorry, I couldn't read the current time."


# --------------------------------------------------------------------------- #
# system_info
# --------------------------------------------------------------------------- #
def _fmt_gb(num_bytes: float) -> str:
    """Render a byte count as a human GB string."""
    return f"{num_bytes / (1024 ** 3):.1f} GB"


def _fmt_uptime(seconds: float) -> str:
    """Render a duration in seconds as a friendly 'Xd Yh Zm' string."""
    seconds = int(max(0, seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    parts = []
    if days:
        parts.append(f"{days} day{'s' if days != 1 else ''}")
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes or not parts:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    return ", ".join(parts)


@tool(
    name="system_info",
    description=(
        "Report a quick health snapshot of this Windows PC: CPU usage, RAM "
        "used vs total, free disk space, and system uptime. Use for questions "
        "like 'how is my PC doing', 'how much RAM is free', or 'system status'."
    ),
    parameters={"type": "object", "properties": {}},
)
def system_info():
    try:
        import psutil
    except Exception as e:
        log.error("system_info missing psutil: %s", e)
        return "I can't check system info because psutil isn't installed."

    try:
        cpu = psutil.cpu_percent(interval=0.5)

        mem = psutil.virtual_memory()
        ram_used = _fmt_gb(mem.total - mem.available)
        ram_total = _fmt_gb(mem.total)
        ram_pct = mem.percent

        # Disk usage for the drive NEXUS is running from (C:\ on Windows).
        try:
            disk_path = str(ctx.settings.BASE_DIR) if getattr(ctx, "settings", None) else "C:\\"
        except Exception:
            disk_path = "C:\\"
        try:
            disk = psutil.disk_usage(disk_path)
        except Exception:
            disk = psutil.disk_usage("C:\\")
        disk_free = _fmt_gb(disk.free)

        try:
            boot = psutil.boot_time()
            uptime = _fmt_uptime(_dt.datetime.now().timestamp() - boot)
        except Exception:
            uptime = "unknown"

        return (
            f"CPU is at {cpu:.0f} percent. RAM {ram_used} of {ram_total} used "
            f"({ram_pct:.0f} percent). {disk_free} free on disk. "
            f"Up for {uptime}."
        )
    except Exception as e:
        log.error("system_info failed: %s", e)
        return "Sorry, I couldn't read the system info."


# --------------------------------------------------------------------------- #
# power_control
# --------------------------------------------------------------------------- #
@tool(
    name="power_control",
    description=(
        "Control the PC's power state: lock the screen, sleep, hibernate, shut "
        "down, restart, or cancel a scheduled shutdown. Shutdown/restart take an "
        "optional 'minutes' delay (default ~30 second grace so it can be cancelled). "
        "Use for 'lock my pc', 'shutdown', 'shutdown in 30 minutes', 'restart', "
        "'go to sleep', 'cancel shutdown'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "One of: lock, sleep, hibernate, shutdown, restart, cancel.",
            },
            "minutes": {
                "type": "integer",
                "description": "Delay in minutes for shutdown/restart (0 = a short grace period).",
            },
        },
        "required": ["action"],
    },
)
def power_control(action, minutes=0):
    try:
        a = str(action or "").strip().lower()
        try:
            mins = int(float(minutes)) if str(minutes).strip() not in ("", "None") else 0
        except (TypeError, ValueError):
            mins = 0
        cnw = 0x08000000 if os.name == "nt" else 0

        def _run(cmd):
            subprocess.Popen(cmd, shell=True, creationflags=cnw)

        if a in ("lock", "lock screen", "lock pc"):
            _run("rundll32.exe user32.dll,LockWorkStation")
            return "🔒 Locked the PC."
        if a in ("sleep", "suspend"):
            _run("rundll32.exe powrprof.dll,SetSuspendState 0,1,0")
            return "😴 Putting the PC to sleep."
        if a in ("hibernate",):
            _run("shutdown /h")
            return "🛌 Hibernating the PC."
        if a in ("cancel", "abort", "stop", "cancel shutdown", "cancel restart"):
            subprocess.run("shutdown /a", shell=True, creationflags=cnw)
            return "✅ Cancelled any scheduled shutdown or restart."
        if a in ("shutdown", "shut down", "power off", "turn off"):
            secs = max(0, mins * 60) if mins > 0 else 30
            _run(f"shutdown /s /t {secs}")
            when = f"in {mins} minute(s)" if mins > 0 else "in 30 seconds"
            return f"⏻ Shutting down {when}. Say 'cancel shutdown' to stop."
        if a in ("restart", "reboot"):
            secs = max(0, mins * 60) if mins > 0 else 30
            _run(f"shutdown /r /t {secs}")
            when = f"in {mins} minute(s)" if mins > 0 else "in 30 seconds"
            return f"♻️ Restarting {when}. Say 'cancel shutdown' to stop."
        return ("Tell me which power action: lock, sleep, hibernate, shutdown, "
                "restart, or cancel.")
    except Exception as e:  # noqa: BLE001
        log.error("power_control failed: %s", e)
        return "Sorry, I couldn't perform that power action."


# --------------------------------------------------------------------------- #
# unlock_pc  (best-effort)
# --------------------------------------------------------------------------- #
def _unlock_password() -> str:
    try:
        s = getattr(ctx, "settings", None)
        pw = (s.get("WINDOWS_UNLOCK_PASSWORD", "") if s and hasattr(s, "get")
              else getattr(s, "WINDOWS_UNLOCK_PASSWORD", "")) if s else ""
        if not pw:
            from config.settings import settings as _s
            pw = getattr(_s, "WINDOWS_UNLOCK_PASSWORD", "") or ""
        return pw or ""
    except Exception:  # noqa: BLE001
        return ""


@tool(
    name="unlock_pc",
    description=(
        "Best-effort: wake the screen and unlock Windows by typing the saved "
        "unlock password (WINDOWS_UNLOCK_PASSWORD from .env). NOTE: Windows blocks "
        "input to the SECURE lock screen, so this reliably works only when the "
        "display is asleep / screensaver, not a full secure lock. Use for 'unlock "
        "my pc' or 'wake my laptop'."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def unlock_pc():
    pw = _unlock_password()
    if not pw:
        return ("No unlock password is set. Add WINDOWS_UNLOCK_PASSWORD to the .env "
                "file first.")
    try:
        import pyautogui
        # The lock screen reports the cursor at a corner (0,0), which trips
        # pyautogui's fail-safe and aborts before any key is sent. Disable it.
        pyautogui.FAILSAFE = False
    except Exception:  # noqa: BLE001
        return "I can't type the password (pyautogui isn't installed)."
    try:
        # Wake the display + move the cursor off any corner.
        try:
            pyautogui.moveTo(700, 450)
        except Exception:  # noqa: BLE001
            pass
        pyautogui.press("space"); time.sleep(0.6)      # wake / dismiss lock image
        pyautogui.press("esc"); time.sleep(0.9)        # -> password box
        pyautogui.typewrite(pw, interval=0.04); time.sleep(0.3)
        pyautogui.press("enter")
        return ("Tried to unlock the PC. If it stayed locked, Windows blocked the "
                "keystrokes to its SECURE lock screen (a Windows security limit) — "
                "software unlock only works when the screen is asleep/screensaver, "
                "not a full lock. Tip: use 'sleep' instead of 'lock' for remote wake.")
    except Exception as e:  # noqa: BLE001
        log.error("unlock_pc failed: %s", e)
        return "Sorry, I couldn't unlock the PC."


# --------------------------------------------------------------------------- #
# security_mode  (intruder detection)
# --------------------------------------------------------------------------- #
_sec_state = {"armed": False}


def _idle_ms() -> int:
    """Milliseconds since the last user input (mouse/keyboard), via WinAPI."""
    import ctypes

    class _LII(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

    lii = _LII()
    lii.cbSize = ctypes.sizeof(lii)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii))
    return ctypes.windll.kernel32.GetTickCount() - lii.dwTime


def _trigger_intruder() -> None:
    log.warning("SECURITY: input activity detected while armed -> intruder.")
    photo = None
    try:
        from core.registry import registry
        registry.call("webcam_photo", {})         # captures + sets ctx.last_file
        photo = getattr(ctx, "last_file", None)
    except Exception as e:  # noqa: BLE001
        log.debug("intruder webcam failed: %s", e)
    try:
        from integrations import telegram_bot as tg
        tg.send("🚨 SECURITY ALERT: someone is using your laptop right now!")
        if photo and os.path.exists(photo):
            tg.send_photo(photo, "🚨 Intruder snapshot")
    except Exception as e:  # noqa: BLE001
        log.debug("intruder alert failed: %s", e)
    try:
        from core.registry import registry
        registry.call("power_control", {"action": "lock"})   # lock them out
    except Exception as e:  # noqa: BLE001
        log.debug("intruder lock failed: %s", e)


def _security_watch() -> None:
    time.sleep(8)  # grace: let whoever armed it step away from the laptop
    while _sec_state.get("armed"):
        try:
            if _idle_ms() < 1500:   # someone just used mouse/keyboard
                _trigger_intruder()
                _sec_state["armed"] = False
                break
        except Exception as e:  # noqa: BLE001
            log.debug("security watch error: %s", e)
        time.sleep(1.0)


@tool(
    name="security_mode",
    description=(
        "Arm or disarm intruder SECURITY mode. When ARMED and someone uses the "
        "laptop (mouse/keyboard activity after a short grace period), NEXUS snaps a "
        "webcam photo, locks the PC, and alerts you on Telegram. Use 'security on' / "
        "'arm security' to arm, 'security off' / 'disarm' to disarm, 'security status'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "description": "arm / disarm / status"},
        },
        "required": ["action"],
    },
)
def security_mode(action):
    a = str(action or "").strip().lower()
    if a in ("status", "state"):
        return "🛡️ Security mode is " + ("ARMED." if _sec_state["armed"] else "off.")
    if a in ("off", "disarm", "stop", "disable", "cancel"):
        _sec_state["armed"] = False
        return "🛡️ Security mode disarmed."
    if a in ("on", "arm", "enable", "start", "armed"):
        if _sec_state["armed"]:
            return "🛡️ Security mode is already armed."
        _sec_state["armed"] = True
        threading.Thread(target=_security_watch, name="nexus-security", daemon=True).start()
        return ("🛡️ Security mode ARMED. If anyone uses the laptop, I'll snap a webcam "
                "photo, lock the PC, and alert you here. Say 'disarm' to turn it off. "
                "(8-second grace so you can step away.)")
    return "Say 'arm' to turn security on, or 'disarm' to turn it off."


# --------------------------------------------------------------------------- #
# free_up_ram  (advanced, SAFE cleanup: RAM trim + recycle bin + temp)
# --------------------------------------------------------------------------- #
def _trim_working_sets() -> int:
    """Ask Windows to trim every accessible process's working set (frees physical
    RAM to standby WITHOUT closing anything / losing work). Returns count trimmed."""
    n = 0
    try:
        import ctypes
        import psutil
    except Exception:  # noqa: BLE001
        return 0
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    PROCESS_ACCESS = 0x0500  # QUERY_INFORMATION | SET_QUOTA
    for p in psutil.process_iter(["pid"]):
        pid = p.info.get("pid")
        if not pid:
            continue
        try:
            h = k32.OpenProcess(PROCESS_ACCESS, False, int(pid))
            if h:
                try:
                    if psapi.EmptyWorkingSet(h):
                        n += 1
                finally:
                    k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            continue
    return n


def _empty_recycle_bin() -> bool:
    try:
        import ctypes
        # SHEmptyRecycleBinW(hwnd, root=NULL=all drives, flags) ; flags 0x07 = no
        # confirm + no UI + no sound. Returns S_OK(0) on success.
        rc = ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, 0x07)
        return rc in (0, -2147418113)  # S_OK or "already empty"
    except Exception:  # noqa: BLE001
        return False


def _clean_temp(older_than_h: float = 24.0) -> int:
    """Delete temp files older than N hours from the temp dirs. Returns bytes freed."""
    import glob
    import shutil
    freed = 0
    cutoff = time.time() - older_than_h * 3600
    dirs = {os.environ.get("TEMP"), os.environ.get("TMP"), r"C:\Windows\Temp"}
    for d in [x for x in dirs if x and os.path.isdir(x)]:
        for entry in glob.glob(os.path.join(d, "*")):
            try:
                if os.path.getmtime(entry) >= cutoff:
                    continue
                if os.path.isfile(entry) or os.path.islink(entry):
                    sz = os.path.getsize(entry)
                    os.remove(entry); freed += sz
                elif os.path.isdir(entry):
                    sz = sum(os.path.getsize(os.path.join(r, f))
                             for r, _, fs in os.walk(entry) for f in fs
                             if os.path.isfile(os.path.join(r, f)))
                    shutil.rmtree(entry, ignore_errors=True); freed += sz
            except Exception:  # noqa: BLE001 - skip locked/in-use
                continue
    return freed


def _clean_downloads_junk() -> int:
    """Remove incomplete/partial download junk from Downloads. Returns bytes freed.
    Only touches obviously-temporary files (never real documents)."""
    import glob
    freed = 0
    dl = os.path.join(os.path.expanduser("~"), "Downloads")
    if not os.path.isdir(dl):
        return 0
    for pat in ("*.crdownload", "*.part", "*.partial", "*.tmp", "*.download"):
        for f in glob.glob(os.path.join(dl, pat)):
            try:
                sz = os.path.getsize(f); os.remove(f); freed += sz
            except Exception:  # noqa: BLE001
                continue
    return freed


def _mb(b) -> int:
    return int(round((b or 0) / (1024 * 1024)))


@tool(
    name="free_up_ram",
    description=(
        "Free up RAM and clean junk on the PC: safely trims every app's memory "
        "(without closing them or losing work), empties the Recycle Bin, clears "
        "temp files, and reports the biggest memory-using apps so you can close "
        "one. Use for 'free up ram', 'clean my pc', 'speed up the laptop', "
        "'cleanup', 'boost performance'. Pass deep=true to also remove incomplete "
        "download junk."
    ),
    parameters={
        "type": "object",
        "properties": {
            "deep": {"type": "boolean",
                     "description": "Also remove incomplete/partial download junk from Downloads."},
        },
        "required": [],
    },
)
def free_up_ram(deep=False):
    try:
        try:
            import psutil
        except Exception:  # noqa: BLE001
            return "I can't optimize memory (psutil isn't installed)."
        before = psutil.virtual_memory()
        trimmed = _trim_working_sets()
        time.sleep(0.6)  # let the OS reclaim trimmed pages
        after = psutil.virtual_memory()
        ram_freed = _mb(after.available - before.available)

        rb = _empty_recycle_bin()
        temp_freed = _mb(_clean_temp())
        dl_freed = _mb(_clean_downloads_junk()) if deep else 0

        # Biggest CLOSEABLE user apps still running (skip OS/system processes that
        # shouldn't or can't be closed, and NEXUS's own python).
        _SYS = {"memcompression", "msmpeng.exe", "svchost.exe", "system", "registry",
                "csrss.exe", "wininit.exe", "services.exe", "lsass.exe", "dwm.exe",
                "explorer.exe", "fontdrvhost.exe", "smss.exe", "winlogon.exe",
                "runtimebroker.exe", "searchhost.exe", "shellexperiencehost.exe",
                "ctfmon.exe", "sihost.exe", "taskhostw.exe", "python.exe",
                "pythonw.exe", "system idle process", "audiodg.exe"}
        agg: dict[str, int] = {}
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                nm = (p.info.get("name") or "").strip()
                mi = p.info.get("memory_info")
                if nm and mi and nm.lower() not in _SYS:
                    agg[nm] = agg.get(nm, 0) + mi.rss
            except Exception:  # noqa: BLE001
                continue
        top = sorted(agg.items(), key=lambda x: -x[1])[:3]
        hogs = ", ".join(f"{nm} (~{_mb(rss)} MB)" for nm, rss in top)

        disk_freed = temp_freed + dl_freed
        parts = ["🧹 Cleanup done."]
        if ram_freed > 0:
            parts.append(f"Freed ~{ram_freed} MB RAM (trimmed {trimmed} apps).")
        else:
            parts.append(f"Trimmed {trimmed} apps' memory.")
        parts.append(f"RAM now {after.percent:.0f}% used.")
        if rb:
            parts.append("Recycle Bin emptied.")
        if disk_freed > 0:
            parts.append(f"Cleared ~{disk_freed} MB of junk files.")
        if hogs:
            parts.append(f"Biggest apps: {hogs} — say e.g. \"close {top[0][0].replace('.exe','')}\" to close one.")
        return " ".join(parts)
    except Exception as e:  # noqa: BLE001
        log.error("free_up_ram failed: %s", e)
        return "Sorry, I couldn't free up memory just now."


# --------------------------------------------------------------------------- #
# tell_joke
# --------------------------------------------------------------------------- #
_JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "I told my computer I needed a break, and now it won't stop sending me KitKat ads.",
    "Why did the developer go broke? Because he used up all his cache.",
    "There are only 10 kinds of people in the world: those who understand binary and those who don't.",
    "Why was the JavaScript developer sad? Because he didn't Node how to Express himself.",
    "I would tell you a UDP joke, but you might not get it.",
    "Why do Java developers wear glasses? Because they can't C sharp.",
    "A SQL query walks into a bar, walks up to two tables and asks: can I join you?",
    "Why did the function stop calling itself? It hit a base case of common sense.",
    "How many programmers does it take to change a light bulb? None, that's a hardware problem.",
    "My code doesn't have bugs. It just develops random unexpected features.",
    "Why do robots never panic? They have nerves of steel and a good exception handler.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "Why don't scientists trust atoms? Because they make up everything.",
    "I asked the Wi-Fi to marry me. It said it needed more connection first.",
]


@tool(
    name="tell_joke",
    description="Tell a short, family-friendly joke. Use when the user asks for a joke or to be made to laugh.",
    parameters={"type": "object", "properties": {}},
)
def tell_joke():
    try:
        return random.choice(_JOKES)
    except Exception as e:
        log.error("tell_joke failed: %s", e)
        return "Sorry, my joke box is empty right now."


# --------------------------------------------------------------------------- #
# calculate
# --------------------------------------------------------------------------- #
# Safe arithmetic evaluator: only numeric literals and basic operators.
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """Recursively evaluate an AST of arithmetic, rejecting anything else."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    # Python 3.8+: numeric literals are ast.Constant.
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numbers are allowed")
        return node.value
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_BINOPS:
            raise ValueError("operator not allowed")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        # Guard against runaway exponentiation.
        if op_type is ast.Pow and (abs(left) > 1e6 or abs(right) > 1000):
            raise ValueError("exponent too large")
        return _ALLOWED_BINOPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_UNARYOPS:
            raise ValueError("operator not allowed")
        return _ALLOWED_UNARYOPS[op_type](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def _format_number(value: float) -> str:
    """Render a numeric result cleanly (drop trailing .0 on whole numbers)."""
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


@tool(
    name="calculate",
    description=(
        "Safely evaluate a basic arithmetic expression and return the result. "
        "Supports + - * / // % ** and parentheses, e.g. '12 * (3 + 4)' or "
        "'2 ** 10'. Use for any math the user asks you to compute."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The arithmetic expression to evaluate, e.g. '7 * 8 + 1'.",
            }
        },
        "required": ["expression"],
    },
)
def calculate(expression):
    try:
        if expression is None or not str(expression).strip():
            return "Please give me something to calculate."
        expr = str(expression).strip()
        if len(expr) > 200:
            return "That expression is too long for me to calculate."
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            return f"I couldn't understand the expression '{expr}'."
        result = _safe_eval(tree)
        return f"{expr} = {_format_number(result)}"
    except ZeroDivisionError:
        return "I can't divide by zero."
    except ValueError as e:
        log.warning("calculate rejected '%s': %s", expression, e)
        return "Sorry, I can only do basic arithmetic with numbers."
    except Exception as e:
        log.error("calculate failed: %s", e)
        return "Sorry, I couldn't calculate that."


# --------------------------------------------------------------------------- #
# flip_coin
# --------------------------------------------------------------------------- #
@tool(
    name="flip_coin",
    description="Flip a coin and return heads or tails. Use when the user asks to flip a coin or make a 50/50 choice.",
    parameters={"type": "object", "properties": {}},
)
def flip_coin():
    try:
        return f"It's {random.choice(['heads', 'tails'])}."
    except Exception as e:
        log.error("flip_coin failed: %s", e)
        return "Sorry, I couldn't flip the coin."


# --------------------------------------------------------------------------- #
# roll_dice
# --------------------------------------------------------------------------- #
@tool(
    name="roll_dice",
    description=(
        "Roll a single die and return the result. Defaults to a 6-sided die; "
        "pass 'sides' for other dice like 20. Use when the user asks to roll a die."
    ),
    parameters={
        "type": "object",
        "properties": {
            "sides": {
                "type": "integer",
                "description": "Number of sides on the die (default 6). Must be at least 2.",
            }
        },
    },
)
def roll_dice(sides=6):
    try:
        try:
            sides = int(sides)
        except (TypeError, ValueError):
            sides = 6
        if sides < 2:
            return "A die needs at least 2 sides."
        if sides > 1000:
            return "That die has way too many sides for me to roll."
        result = random.randint(1, sides)
        return f"I rolled a {result} on a {sides}-sided die."
    except Exception as e:
        log.error("roll_dice failed: %s", e)
        return "Sorry, I couldn't roll the dice."
