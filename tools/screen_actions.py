"""One-phrase screen actions for NEXUS v5 (light "computer use").

`click_text` locates on-screen text via OCR word-boxes and clicks its center —
so "us button pe click karo jispe Submit likha hai" works without the user
giving pixel coordinates. Builds on tools/vision's OCR and tools/desktop's
mouse, both already installed and working on this machine.
"""
from __future__ import annotations

from core.registry import tool
from core.context import ctx  # noqa: F401
from core.logger import get_logger

log = get_logger(__name__)


@tool(
    name="click_text",
    description=(
        "Find visible on-screen text and click it (or double-click). Use when "
        "the user wants to press/open something identified by its label rather "
        "than coordinates — 'Submit button dabao', 'click on Settings', 'us link "
        "pe click karo jispe Downloads likha hai', 'open the File menu'. Pass the "
        "visible text to look for."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "the on-screen text to click"},
            "double": {"type": "boolean", "description": "double-click instead of single"},
        },
        "required": ["text"],
    },
)
def click_text(text, double=False):
    try:
        needle = (text or "").strip()
        if not needle:
            return "Kis text pe click karun? Bताओ."

        from tools.vision import _ocr_screen

        try:
            _full, data = _ocr_screen()
        except RuntimeError as e:
            return (f"Screen padhne ke liye OCR chahiye jo abhi available nahi: {e}")
        if not data or not data.get("text"):
            return "Screen pe text nahi mila (ya OCR khaali laut aaya)."

        words = data["text"]
        n = len(words)
        target_l = needle.lower()
        tokens = target_l.split()

        # Try a contiguous multi-word match first, then a single-word contains.
        best = None
        for i in range(n):
            w = str(words[i]).strip()
            if not w:
                continue
            # multi-word phrase starting at i
            if len(tokens) > 1:
                joined = " ".join(str(words[j]).strip().lower()
                                  for j in range(i, min(n, i + len(tokens))))
                if joined == target_l:
                    xs = [data["left"][j] for j in range(i, i + len(tokens))]
                    rs = [data["left"][j] + data["width"][j] for j in range(i, i + len(tokens))]
                    ys = [data["top"][j] + data["height"][j] // 2 for j in range(i, i + len(tokens))]
                    best = ((min(xs) + max(rs)) // 2, sum(ys) // len(ys), int(data.get("conf", [0])[i] or 0))
                    break
            if target_l in w.lower():
                cx = data["left"][i] + data["width"][i] // 2
                cy = data["top"][i] + data["height"][i] // 2
                conf = 0
                try:
                    conf = int(float(data["conf"][i]))
                except Exception:
                    pass
                if best is None or conf > best[2]:
                    best = (cx, cy, conf)

        if best is None:
            return f"'{needle}' screen pe kahin nahi dikha. Zoom/scroll karke dobara bolo."

        cx, cy, _conf = best
        from tools.desktop_automation import _pyautogui

        pg = _pyautogui()
        if double:
            pg.doubleClick(x=cx, y=cy)
            act = "Double-clicked"
        else:
            pg.click(x=cx, y=cy)
            act = "Clicked"
        log.info("click_text '%s' at (%d,%d)", needle, cx, cy)
        return f"{act} '{needle}' ({cx}, {cy})."
    except Exception as e:  # noqa: BLE001
        log.error("click_text failed: %s", e)
        return "Sorry, us text pe click nahi kar paya."
