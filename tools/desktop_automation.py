"""Desktop automation tools for NEXUS v5 (Windows).

Exposes keyboard, mouse and window-management actions to the LLM via the
``@tool`` decorator. Built on ``pyautogui`` (keyboard/mouse) and
``pygetwindow`` (window control). Every tool returns a short, voice-friendly
string and never lets an exception escape.

pyautogui's fail-safe (slamming the mouse into a screen corner aborts) is left
enabled, and the resulting ``FailSafeException`` is caught and reported in a
friendly way so an accidental trigger does not crash the assistant.
"""
from __future__ import annotations

from core.registry import tool
from core.context import ctx  # noqa: F401  (available to tools by contract)
from core.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lazy imports of the heavy/optional GUI backends.
# ---------------------------------------------------------------------------
def _pyautogui():
    """Import and configure pyautogui on demand. Raises if unavailable."""
    import pyautogui  # type: ignore

    # Keep the corner fail-safe ON (move mouse to a corner to abort), and add a
    # tiny pause between calls so target apps can keep up.
    pyautogui.FAILSAFE = True
    if not getattr(pyautogui, "PAUSE", None):
        pyautogui.PAUSE = 0.05
    return pyautogui


def _pygetwindow():
    """Import pygetwindow on demand. Raises if unavailable."""
    import pygetwindow as gw  # type: ignore

    return gw


def _is_failsafe(exc: Exception) -> bool:
    """True if ``exc`` is pyautogui's FailSafeException (without importing it)."""
    return type(exc).__name__ == "FailSafeException"


# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------
@tool(
    name="type_text",
    description=(
        "Type the given text at the current cursor/focus position, as if typed "
        "on the keyboard. Use for filling fields, writing notes, etc."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to type out on the keyboard.",
            }
        },
        "required": ["text"],
    },
)
def type_text(text):
    try:
        if text is None or str(text) == "":
            return "There was no text to type."
        pyautogui = _pyautogui()
        pyautogui.typewrite(str(text), interval=0.01)
        log.info("Typed %d characters.", len(str(text)))
        return "Typed it out."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("type_text aborted by fail-safe.")
            return "Typing was cancelled by the safety corner."
        log.error("type_text failed: %s", e)
        return "Sorry, I couldn't type that."


@tool(
    name="press_hotkey",
    description=(
        "Press a keyboard shortcut or single key. Combine keys with '+', e.g. "
        "'ctrl+c', 'ctrl+shift+esc', 'alt+f4', 'win+d', or just 'enter'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "keys": {
                "type": "string",
                "description": "Key combo joined by '+', e.g. 'ctrl+c' or 'enter'.",
            }
        },
        "required": ["keys"],
    },
)
def press_hotkey(keys):
    try:
        if not keys or not str(keys).strip():
            return "No keys were given to press."
        pyautogui = _pyautogui()
        parts = [k.strip().lower() for k in str(keys).replace(" ", "").split("+") if k.strip()]
        if not parts:
            return "No keys were given to press."
        if len(parts) == 1:
            pyautogui.press(parts[0])
        else:
            pyautogui.hotkey(*parts)
        log.info("Pressed hotkey: %s", "+".join(parts))
        return f"Pressed {' plus '.join(parts)}."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("press_hotkey aborted by fail-safe.")
            return "The shortcut was cancelled by the safety corner."
        log.error("press_hotkey failed: %s", e)
        return "Sorry, I couldn't press that shortcut."


# ---------------------------------------------------------------------------
# Mouse
# ---------------------------------------------------------------------------
@tool(
    name="mouse_move",
    description="Move the mouse pointer to the given screen coordinates (x, y).",
    parameters={
        "type": "object",
        "properties": {
            "x": {"type": "integer", "description": "Target X coordinate in pixels."},
            "y": {"type": "integer", "description": "Target Y coordinate in pixels."},
        },
        "required": ["x", "y"],
    },
)
def mouse_move(x, y):
    try:
        pyautogui = _pyautogui()
        px, py = int(x), int(y)
        pyautogui.moveTo(px, py, duration=0.15)
        log.info("Moved mouse to (%d, %d).", px, py)
        return f"Moved the mouse to {px}, {py}."
    except (TypeError, ValueError):
        return "Those don't look like valid coordinates."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("mouse_move aborted by fail-safe.")
            return "The move was cancelled by the safety corner."
        log.error("mouse_move failed: %s", e)
        return "Sorry, I couldn't move the mouse."


@tool(
    name="mouse_click",
    description=(
        "Click the mouse. Optionally specify which button ('left', 'right', "
        "'middle') and screen coordinates; omit x/y to click at the current "
        "pointer position."
    ),
    parameters={
        "type": "object",
        "properties": {
            "button": {
                "type": "string",
                "description": "Which mouse button to click.",
                "enum": ["left", "right", "middle"],
            },
            "x": {"type": "integer", "description": "Optional X coordinate in pixels."},
            "y": {"type": "integer", "description": "Optional Y coordinate in pixels."},
        },
        "required": [],
    },
)
def mouse_click(button="left", x=None, y=None):
    try:
        pyautogui = _pyautogui()
        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            btn = "left"
        if x is not None and y is not None:
            px, py = int(x), int(y)
            pyautogui.click(x=px, y=py, button=btn)
            log.info("%s-clicked at (%d, %d).", btn, px, py)
            return f"{btn.capitalize()} clicked at {px}, {py}."
        pyautogui.click(button=btn)
        log.info("%s-clicked at current position.", btn)
        return f"{btn.capitalize()} clicked."
    except (TypeError, ValueError):
        return "Those don't look like valid coordinates."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("mouse_click aborted by fail-safe.")
            return "The click was cancelled by the safety corner."
        log.error("mouse_click failed: %s", e)
        return "Sorry, I couldn't click."


@tool(
    name="scroll",
    description=(
        "Scroll the mouse wheel. Positive amount scrolls up, negative scrolls "
        "down. A typical step is around 300 to 500."
    ),
    parameters={
        "type": "object",
        "properties": {
            "amount": {
                "type": "integer",
                "description": "Scroll clicks; positive = up, negative = down.",
            }
        },
        "required": ["amount"],
    },
)
def scroll(amount):
    try:
        pyautogui = _pyautogui()
        amt = int(amount)
        pyautogui.scroll(amt)
        direction = "up" if amt >= 0 else "down"
        log.info("Scrolled %s by %d.", direction, abs(amt))
        return f"Scrolled {direction}."
    except (TypeError, ValueError):
        return "That isn't a valid scroll amount."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("scroll aborted by fail-safe.")
            return "Scrolling was cancelled by the safety corner."
        log.error("scroll failed: %s", e)
        return "Sorry, I couldn't scroll."


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def _active_window():
    """Return the active window object or None (never raises)."""
    try:
        gw = _pygetwindow()
        win = gw.getActiveWindow()
        return win
    except Exception as e:  # noqa: BLE001
        log.debug("Could not get active window: %s", e)
        return None


@tool(
    name="get_active_window",
    description="Report the title of the currently focused (active) window.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_active_window():
    try:
        win = _active_window()
        if win is None:
            return "I couldn't tell which window is active."
        title = (getattr(win, "title", "") or "").strip()
        if not title:
            return "The active window has no title."
        log.info("Active window: %s", title)
        return f"The active window is {title}."
    except Exception as e:  # noqa: BLE001
        log.error("get_active_window failed: %s", e)
        return "Sorry, I couldn't read the active window."


@tool(
    name="window_action",
    description=(
        "Control the currently active window: minimize, maximize, restore, or "
        "close it."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "What to do with the active window.",
                "enum": ["minimize", "maximize", "restore", "close"],
            }
        },
        "required": ["action"],
    },
)
def window_action(action):
    try:
        act = str(action or "").strip().lower()
        if act not in ("minimize", "maximize", "restore", "close"):
            return "I can minimize, maximize, restore, or close a window."
        win = _active_window()
        if win is None:
            return "I couldn't find an active window to control."
        title = (getattr(win, "title", "") or "that window").strip() or "that window"
        if act == "minimize":
            win.minimize()
            spoken = "Minimized"
        elif act == "maximize":
            win.maximize()
            spoken = "Maximized"
        elif act == "restore":
            win.restore()
            spoken = "Restored"
        else:  # close
            win.close()
            spoken = "Closed"
        log.info("%s window: %s", spoken, title)
        return f"{spoken} {title}."
    except Exception as e:  # noqa: BLE001
        log.error("window_action failed: %s", e)
        return "Sorry, I couldn't do that to the window."


@tool(
    name="alt_tab",
    description="Switch to the next window, like pressing Alt+Tab.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def alt_tab():
    try:
        pyautogui = _pyautogui()
        # Hold Alt while tapping Tab so Windows performs the switch.
        pyautogui.keyDown("alt")
        try:
            pyautogui.press("tab")
        finally:
            pyautogui.keyUp("alt")
        log.info("Performed Alt+Tab.")
        return "Switched windows."
    except Exception as e:  # noqa: BLE001
        if _is_failsafe(e):
            log.warning("alt_tab aborted by fail-safe.")
            try:
                _pyautogui().keyUp("alt")
            except Exception:
                pass
            return "Switching was cancelled by the safety corner."
        log.error("alt_tab failed: %s", e)
        try:
            _pyautogui().keyUp("alt")
        except Exception:
            pass
        return "Sorry, I couldn't switch windows."
