"""Vision / screen-awareness tools for NEXUS v5 (Windows).

Gives NEXUS eyes on the desktop:

* ``take_screenshot``  - grab the screen with Pillow ImageGrab and save it under
  ``data/screenshots/``.
* ``read_screen_text`` - OCR the current screen with pytesseract (Tesseract).
* ``describe_screen``  - screenshot the screen, then ask the vision LLM about it.
* ``find_on_screen``   - OCR the screen and report whether some text is visible
  (and roughly where).

External, optional dependencies (handled gracefully when missing):
    * Pillow  (``pip install Pillow``)            -> screen capture.
    * pytesseract (``pip install pytesseract``)    -> OCR Python wrapper.
    * The Tesseract-OCR *binary* itself            -> the actual OCR engine.

Every public function is a registered ``@tool``: it takes keyword args matching
its JSON-Schema, returns a short voice-friendly string and never raises.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import shutil
import time
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _screens_dir() -> Path:
    """Return (and create) the directory where screenshots are stored."""
    base = None
    try:
        if ctx.settings is not None:
            base = ctx.settings.DATA_DIR
    except Exception:
        base = None
    if base is None:
        # Fall back to <project root>/data relative to this file.
        base = Path(__file__).resolve().parent.parent / "data"
    target = Path(base) / "screenshots"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.warning("Could not create screenshots dir %s: %s", target, e)
    return target


def _grab_image():
    """Capture the full screen and return a PIL.Image.

    Raises a friendly RuntimeError if Pillow / ImageGrab is unavailable.
    """
    try:
        from PIL import ImageGrab  # type: ignore
    except Exception as e:  # pragma: no cover - import guard
        raise RuntimeError(
            "Pillow is not installed; run 'pip install Pillow' to enable screen capture."
        ) from e

    try:
        # all_screens captures every monitor on Windows where supported.
        try:
            img = ImageGrab.grab(all_screens=True)
        except TypeError:
            # Older Pillow without the all_screens kwarg.
            img = ImageGrab.grab()
    except Exception as e:
        raise RuntimeError("screen capture failed: %s" % e) from e

    if img is None:
        raise RuntimeError("screen capture returned no image.")
    return img


def _capture_to(path: Path) -> Path:
    """Grab the screen and save it to ``path`` (PNG). Returns the saved path."""
    img = _grab_image()
    try:
        img.save(str(path))
    except Exception as e:
        raise RuntimeError("could not save screenshot: %s" % e) from e
    return path


def _resolve_save_path(save_path: str | None) -> Path:
    """Turn an optional user-supplied path into a concrete .png Path."""
    if save_path and str(save_path).strip():
        p = Path(str(save_path).strip()).expanduser()
        if not p.is_absolute():
            p = _screens_dir() / p.name
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            p = p.with_suffix(".png")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return _screens_dir() / f"screenshot_{stamp}.png"


def _find_tesseract() -> str | None:
    """Locate the Tesseract binary, configuring pytesseract if found.

    Returns the resolved path, or ``None`` if Tesseract cannot be found.
    """
    try:
        import pytesseract  # type: ignore
    except Exception:
        return None

    # 1) Already configured / on PATH?
    try:
        configured = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
        if configured and configured != "tesseract" and os.path.isfile(configured):
            return configured
    except Exception:
        pass

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    # 2) Common Windows install locations.
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(os.path.join(local, "Programs", "Tesseract-OCR", "tesseract.exe"))
    for cand in candidates:
        try:
            if cand and os.path.isfile(cand):
                pytesseract.pytesseract.tesseract_cmd = cand
                return cand
        except Exception:
            continue
    return None


_TESSERACT_HELP = (
    "I can't read the screen because Tesseract OCR isn't installed. "
    "Install it from the UB-Mannheim Tesseract build, then I'll be able to read text."
)


def _ocr_screen():
    """OCR the current screen.

    Returns a tuple ``(text, data)`` where ``text`` is the plain extracted string
    and ``data`` is the pytesseract word-box dict (or ``None`` if unavailable).
    Raises RuntimeError with a friendly message when OCR cannot run.
    """
    try:
        import pytesseract  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "pytesseract is not installed; run 'pip install pytesseract'."
        ) from e

    if _find_tesseract() is None:
        raise RuntimeError(_TESSERACT_HELP)

    img = _grab_image()
    try:
        text = pytesseract.image_to_string(img)
    except Exception as e:
        msg = str(e).lower()
        if "tesseract" in msg and ("not installed" in msg or "not in your path" in msg):
            raise RuntimeError(_TESSERACT_HELP) from e
        raise RuntimeError("OCR failed: %s" % e) from e

    data = None
    try:
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    except Exception:
        data = None
    return text or "", data


def _vision_read(question: str) -> str | None:
    """Capture the screen and ask the vision LLM about it.

    Used both by ``describe_screen`` and as the OCR fallback for
    ``read_screen_text`` / ``find_on_screen`` when Tesseract isn't installed.
    Returns the model's answer, or ``None`` if vision is unavailable/failed.
    """
    if getattr(ctx, "router", None) is None:
        return None
    try:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        shot = _screens_dir() / f"vision_{stamp}.png"
        img = _grab_image()
        # A raw multi-monitor capture can be enormous (e.g. 3840x1080); sending
        # that to a vision model causes huge payloads + read timeouts and very
        # slow local inference. Downscale to a sane max edge - text stays legible
        # while cloud calls drop from ~30s+ to a few seconds.
        try:
            img.thumbnail((1600, 1600))
        except Exception:
            pass
        img.save(str(shot))
    except Exception as e:  # noqa: BLE001
        log.error("vision capture failed: %s", e)
        return None
    try:
        resp = ctx.router.chat(
            messages=[{"role": "user", "content": question}],
            want_vision=True,
            images=[str(shot)],
            task="normal",
            max_tokens=1024,
        )
    except Exception as e:  # noqa: BLE001
        log.error("vision router call failed: %s", e)
        return None
    content = resp.get("content") if isinstance(resp, dict) else resp
    content = (str(content).strip() if content else "")
    return content or None


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="take_screenshot",
    description=(
        "Capture a screenshot of the current screen and save it to disk. "
        "Optionally pass a file name or path to control where it is saved; "
        "otherwise a timestamped PNG is stored in the data folder."
    ),
    parameters={
        "type": "object",
        "properties": {
            "save_path": {
                "type": "string",
                "description": "Optional file name or full path to save the PNG to.",
            }
        },
        "required": [],
    },
)
def take_screenshot(save_path=None):
    try:
        path = _resolve_save_path(save_path)
        _capture_to(path)
        # Remember it as the latest file so the Telegram bridge auto-sends the
        # screenshot image to the phone ("send my screen" works from mobile).
        try:
            ctx.last_file = str(path)
        except Exception:  # noqa: BLE001
            pass
        log.info("Screenshot saved to %s", path)
        return f"Screenshot captured ({path.name})."
    except RuntimeError as e:
        log.error("take_screenshot failed: %s", e)
        return f"Sorry, I couldn't take a screenshot. {e}"
    except Exception as e:
        log.error("take_screenshot failed: %s", e)
        return "Sorry, I couldn't take a screenshot."


@tool(
    name="webcam_photo",
    description=(
        "Take a photo from the laptop's webcam/camera and save it (auto-sent to "
        "the phone over Telegram). Use for 'webcam photo', 'take a picture from my "
        "camera', 'who is at my desk', or a remote check / security snapshot."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def webcam_photo():
    cap = None
    try:
        try:
            import cv2
        except Exception:  # noqa: BLE001
            return "I can't use the camera (OpenCV isn't installed)."
        # CAP_DSHOW is faster/more reliable on Windows.
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        except Exception:  # noqa: BLE001
            cap = cv2.VideoCapture(0)
        if not cap or not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap or not cap.isOpened():
            return "I couldn't open the webcam (no camera, or it's in use by another app)."
        frame = None
        for _ in range(10):  # warm up: first frames are often black/dark
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
            time.sleep(0.06)
        if frame is None:
            return "The webcam didn't return an image."
        from utils.helpers import nexus_dir  # lazy
        out = nexus_dir("Inbox") / ("webcam_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg")
        cv2.imwrite(str(out), frame)
        try:
            ctx.last_file = str(out)   # auto-send to phone
        except Exception:  # noqa: BLE001
            pass
        log.info("webcam photo saved %s", out)
        return f"📸 Webcam photo captured ({out.name})."
    except Exception as e:  # noqa: BLE001
        log.error("webcam_photo failed: %s", e)
        return "Sorry, I couldn't take a webcam photo."
    finally:
        try:
            if cap is not None:
                cap.release()
        except Exception:  # noqa: BLE001
            pass


@tool(
    name="read_screen_text",
    description=(
        "Read and return the text currently visible on the screen. Uses fast "
        "Tesseract OCR when available, and automatically falls back to the "
        "vision AI model otherwise. Useful for reading on-screen content aloud "
        "or extracting text ('screen padho', 'screen pe kya likha hai')."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def read_screen_text():
    # Preferred: fast, exact OCR via Tesseract.
    try:
        text, _ = _ocr_screen()
        cleaned = " ".join(text.split())
        if cleaned:
            preview = cleaned if len(cleaned) <= 600 else cleaned[:600].rstrip() + "..."
            log.info("read_screen_text: %d chars OCR'd", len(cleaned))
            return f"Here's what's on the screen: {preview}"
        # OCR ran but found nothing - try the vision model before giving up.
    except RuntimeError as e:
        # Tesseract/pytesseract missing - fall back to the vision LLM instead
        # of failing. This lets NEXUS read the screen with no extra install.
        log.warning("OCR unavailable (%s); falling back to vision model.", e)
    except Exception as e:  # noqa: BLE001
        log.warning("OCR error (%s); falling back to vision model.", e)

    answer = _vision_read(
        "Read and transcribe ALL the text visible on this screen, exactly as it "
        "appears, preserving line order. Output only the transcribed text."
    )
    if answer:
        log.info("read_screen_text via vision model (%d chars)", len(answer))
        preview = answer if len(answer) <= 700 else answer[:700].rstrip() + "..."
        return f"Here's what's on the screen: {preview}"
    return ("I couldn't read the screen - OCR isn't installed and the vision "
            "model is unavailable right now.")


@tool(
    name="describe_screen",
    description=(
        "Look at the current screen and describe what is shown, or answer a "
        "question about it. Takes a screenshot and asks the vision AI model. "
        "Use this for 'what's on my screen', 'what does this error say', "
        "'screen dekho', 'meri screen pe kya hai', 'ye error kya hai', etc. "
        "Answer in the user's language."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": (
                    "What to ask about the screen, e.g. 'what is shown' or "
                    "'what does this error mean'. Defaults to a general description."
                ),
            }
        },
        "required": [],
    },
)
def describe_screen(question=None):
    try:
        q = (question or "").strip() or "Describe what is currently shown on my screen."
        if ctx.router is None:
            return "Sorry, the vision model isn't available right now."
        answer = _vision_read(q)
        if not answer:
            return "I looked at the screen but couldn't describe it right now."
        log.info("describe_screen answered (%d chars)", len(answer))
        return answer
    except Exception as e:  # noqa: BLE001
        log.error("describe_screen failed: %s", e)
        return "Sorry, I couldn't describe the screen."


@tool(
    name="find_on_screen",
    description=(
        "Check whether some text is currently visible on the screen and report "
        "roughly where it is. Uses Tesseract OCR when available, otherwise falls "
        "back to the vision AI model."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The word or phrase to look for on the screen.",
            }
        },
        "required": ["text"],
    },
)
def find_on_screen(text):
    try:
        needle = (text or "").strip()
        if not needle:
            return "Please tell me what text to look for on the screen."

        try:
            full_text, data = _ocr_screen()
        except RuntimeError as e:
            # OCR unavailable - ask the vision model a yes/no instead of failing.
            log.warning("OCR unavailable (%s); using vision model for find.", e)
            ans = _vision_read(
                f"Is the text \"{needle}\" visible anywhere on this screen? "
                "Answer 'YES' or 'NO' first, then in a few words say where it is."
            )
            if not ans:
                return (f"I couldn't check for '{needle}' - OCR isn't installed "
                        "and the vision model is unavailable right now.")
            if ans.strip().lower().startswith("y") or "yes" in ans.lower()[:6]:
                return f"Yes, I can see '{needle}' on the screen. {ans.strip()}"
            return f"I couldn't find '{needle}' on the screen."

        # Try to locate a bounding box from the per-word OCR data.
        location = None
        if isinstance(data, dict) and data.get("text"):
            needle_low = needle.lower()
            words = data.get("text", [])
            lefts = data.get("left", [])
            tops = data.get("top", [])
            widths = data.get("width", [])
            heights = data.get("height", [])
            for i, word in enumerate(words):
                w = (word or "").strip().lower()
                if not w:
                    continue
                if needle_low in w or w in needle_low:
                    try:
                        cx = int(lefts[i]) + int(widths[i]) // 2
                        cy = int(tops[i]) + int(heights[i]) // 2
                        location = (cx, cy)
                    except Exception:
                        location = None
                    break

        # Fall back to a substring search over the whole OCR text.
        found = location is not None
        if not found:
            haystack = re.sub(r"\s+", " ", full_text).lower()
            found = needle.lower() in haystack

        if not found:
            log.info("find_on_screen: '%s' not found", needle)
            return f"I couldn't find '{needle}' on the screen."

        if location is not None:
            x, y = location
            log.info("find_on_screen: '%s' at (%d, %d)", needle, x, y)
            return f"Yes, I found '{needle}' on screen near position {x}, {y}."
        log.info("find_on_screen: '%s' found (no position)", needle)
        return f"Yes, I can see '{needle}' on the screen."
    except RuntimeError as e:
        log.error("find_on_screen failed: %s", e)
        return str(e)
    except Exception as e:
        log.error("find_on_screen failed: %s", e)
        return "Sorry, I couldn't search the screen."
