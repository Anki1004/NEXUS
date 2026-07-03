"""Text-to-image generation for NEXUS v5.

Exposes a single voice-friendly tool, ``generate_image``, that turns a text
prompt into a PNG using the HuggingFace Inference API and the FLUX.1-schnell
model (``black-forest-labs/FLUX.1-schnell``).

Design notes
------------
* Networking uses ``requests`` only (already a project dependency).
* API keys are read from ``settings.HUGGINGFACE_API_KEYS`` (a CSV in .env) and
  tried in rotation, so a single throttled/expired key does not kill the call.
* Saved images land under ``data/generated_images/`` with a timestamped name,
  and the file is optionally opened with the OS default viewer.
* All heavy/optional imports (PIL) are done lazily inside the function so a
  missing dependency only disables this one tool and never breaks startup.
* The tool catches its own exceptions and always returns a short
  spoken-friendly string; it never raises.
"""
from __future__ import annotations

import datetime as _dt
import io
import os
import re
import subprocess
import time
from pathlib import Path

import requests

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# HuggingFace serverless Inference API endpoint for the FLUX schnell model.
_MODEL_ID = "black-forest-labs/FLUX.1-schnell"
_API_URL = f"https://api-inference.huggingface.co/models/{_MODEL_ID}"

# FLUX is a heavy model; allow it time to wake the endpoint from cold start.
_TIMEOUT = 120  # seconds for a single HTTP request


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _api_keys() -> list[str]:
    """Return the list of HuggingFace API keys, or [] if none configured."""
    try:
        keys = ctx.settings.HUGGINGFACE_API_KEYS
        if keys:
            return [str(k).strip() for k in keys if str(k).strip()]
    except Exception:
        # ctx.settings may be unset very early; fall back to the singleton.
        pass
    try:
        from config.settings import settings as _s
        keys = _s.HUGGINGFACE_API_KEYS
        return [str(k).strip() for k in keys if str(k).strip()]
    except Exception:
        return []


def _images_dir() -> Path:
    """Resolve (and create) the data/generated_images/ output directory."""
    base = None
    try:
        if ctx.settings is not None:
            base = ctx.settings.DATA_DIR
    except Exception:
        base = None
    if base is None:
        # Fall back to <project root>/data relative to this file.
        base = Path(__file__).resolve().parent.parent / "data"
    target = Path(base) / "generated_images"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.warning("Could not create generated_images dir %s: %s", target, e)
    return target


def _slugify(text: str, max_len: int = 40) -> str:
    """Turn a prompt into a short, filesystem-safe slug for the file name."""
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text:
        text = "image"
    return text[:max_len].strip("_") or "image"


def _resolve_save_path(save_path, prompt: str) -> Path:
    """Turn an optional user-supplied path into a concrete .png Path."""
    if save_path and str(save_path).strip():
        p = Path(str(save_path).strip()).expanduser()
        if not p.is_absolute():
            p = _images_dir() / p.name
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            p = p.with_suffix(".png")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return _images_dir() / f"{_slugify(prompt)}_{stamp}.png"


def _open_file(path: Path) -> None:
    """Best-effort open of the saved image with the OS default viewer."""
    try:
        import os
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
        return
    except Exception as e:
        log.debug("os.startfile failed for %s: %s", path, e)
    try:
        import webbrowser
        webbrowser.open(path.as_uri())
    except Exception as e:
        log.debug("webbrowser open failed for %s: %s", path, e)


def _save_png(image_bytes: bytes, path: Path) -> Path:
    """Save raw image bytes as a PNG at ``path``.

    Prefers Pillow (re-encodes to guarantee a valid PNG); falls back to writing
    the raw bytes straight to disk if Pillow is unavailable.
    """
    try:
        from PIL import Image  # type: ignore
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        img.save(str(path), format="PNG")
        return path
    except Exception as e:
        # Pillow missing or could not decode; persist the raw bytes as-is.
        log.debug("Pillow save failed (%s); writing raw bytes.", e)
        path.write_bytes(image_bytes)
        return path


# --------------------------------------------------------------------------- #
# Tool
# --------------------------------------------------------------------------- #
@tool(
    name="generate_image",
    description=(
        "Generate an image from a text prompt using the FLUX text-to-image "
        "model and save it as a PNG. Use this when the user asks to create, "
        "draw, paint, or imagine a picture. Returns the saved file path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "What to draw, e.g. 'a red fox in a snowy forest at sunset, "
                    "cinematic lighting'. Be descriptive for best results."
                ),
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path to save the PNG. If omitted, a "
                    "timestamped file is saved under data/generated_images/."
                ),
            },
        },
        "required": ["prompt"],
    },
)
def generate_image(prompt, save_path=None):
    try:
        prompt = (prompt or "").strip()
        if not prompt:
            return "Tell me what you'd like me to generate an image of."

        keys = _api_keys()
        if not keys:
            return (
                "Image generation isn't set up yet. Add a HuggingFace API key "
                "to your .env as HUGGINGFACE_API_KEYS to enable it."
            )

        target = _resolve_save_path(save_path, prompt)
        payload = {
            "inputs": prompt,
            # schnell is a few-step model; keep options conservative & valid.
            "options": {"wait_for_model": True, "use_cache": False},
        }

        last_error = "unknown error"
        for index, key in enumerate(keys, start=1):
            headers = {
                "Authorization": f"Bearer {key}",
                "Accept": "image/png",
            }
            try:
                resp = requests.post(
                    _API_URL,
                    headers=headers,
                    json=payload,
                    timeout=_TIMEOUT,
                )
            except requests.exceptions.Timeout:
                last_error = "the image service timed out"
                log.warning("generate_image: key %d timed out", index)
                continue
            except requests.exceptions.RequestException as e:
                last_error = "a network error occurred"
                log.warning("generate_image: key %d network error: %s", index, e)
                continue

            ctype = (resp.headers.get("content-type") or "").lower()

            # Success: an image came back.
            if resp.status_code == 200 and ctype.startswith("image/"):
                saved = _save_png(resp.content, target)
                _open_file(saved)
                log.info("generate_image saved %s", saved)
                return f"Here's your image. I saved it to {saved}."

            # Auth problems: try the next key.
            if resp.status_code in (401, 403):
                last_error = "an API key was rejected"
                log.warning("generate_image: key %d unauthorized (%d)", index, resp.status_code)
                continue

            # Rate limited / quota: rotate to the next key.
            if resp.status_code == 429:
                last_error = "the image service is rate-limited"
                log.warning("generate_image: key %d rate-limited", index)
                continue

            # Model still loading even after wait_for_model: surface est. time.
            if resp.status_code == 503:
                est = ""
                try:
                    est = str((resp.json() or {}).get("estimated_time", "")).strip()
                except Exception:
                    est = ""
                last_error = "the image model is warming up"
                log.warning("generate_image: key %d model loading (eta %s)", index, est or "?")
                continue

            # Anything else (e.g. a JSON error body): record and try next key.
            detail = ""
            try:
                detail = str((resp.json() or {}).get("error", "")).strip()
            except Exception:
                detail = (resp.text or "").strip()[:200]
            last_error = detail or f"HTTP {resp.status_code}"
            log.warning(
                "generate_image: key %d failed (%d): %s",
                index, resp.status_code, last_error,
            )

        return f"Sorry, I couldn't generate the image right now ({last_error})."
    except Exception as e:  # noqa: BLE001 - tools must never raise
        log.error("generate_image failed: %s", e)
        return "Sorry, something went wrong while generating the image."


# --------------------------------------------------------------------------- #
# generate_image_chatgpt  (DALL-E via the user's Chrome ChatGPT login)
# --------------------------------------------------------------------------- #
_CHATGPT_PROFILE = os.getenv("CHATGPT_CHROME_PROFILE", "Profile 1")  # Chrome profile dir with a ChatGPT login
# All image work happens in ONE persistent ChatGPT chat the user named "NEXUS",
# so history/context stays in one place. (A fresh new chat centres its composer;
# this existing chat keeps the composer pinned at the bottom.) Set your own
# chat's URL via CHATGPT_CHAT_URL in .env; the default opens a fresh chat.
_CHATGPT_CHAT_URL = os.getenv("CHATGPT_CHAT_URL", "https://chatgpt.com/")
_CHATGPT_CHAT_TITLE = "NEXUS"    # the chat's name -> the Chrome window title
_CHATGPT_URL = _CHATGPT_CHAT_URL  # both generate + edit use the NEXUS chat


def _chrome_window_handles() -> set:
    """Visible top-level Chrome window handles (with a non-empty title)."""
    res = set()
    try:
        import win32gui
        def _cb(h, _):
            try:
                if (win32gui.IsWindowVisible(h)
                        and (win32gui.GetClassName(h) or "").startswith("Chrome_WidgetWin")
                        and (win32gui.GetWindowText(h) or "").strip()):
                    res.add(h)
            except Exception:  # noqa: BLE001
                pass
        win32gui.EnumWindows(_cb, None)
    except Exception:  # noqa: BLE001
        pass
    return res


def _is_chrome_foreground() -> bool:
    """True if the current foreground window is a Chrome window."""
    try:
        import win32gui
        h = win32gui.GetForegroundWindow()
        return (win32gui.GetClassName(h) or "").startswith("Chrome_WidgetWin")
    except Exception:  # noqa: BLE001
        return False


def _force_foreground(hwnd) -> bool:
    """Reliably bring `hwnd` to the FOREGROUND and maximize it, defeating Windows'
    focus-stealing lock (which otherwise makes SetForegroundWindow a no-op when the
    caller isn't already the foreground process — the exact reason keystrokes leaked
    into VS Code). Uses AttachThreadInput + a minimize/restore fallback. Returns
    True only if `hwnd` actually ended up foreground."""
    try:
        import win32gui
        import win32con
    except Exception:  # noqa: BLE001
        return False
    try:
        import ctypes
        # Let our process change the foreground window.
        try:
            ctypes.windll.user32.SystemParametersInfoW(0x2001, 0, 0, 0)  # SPI_SETFOREGROUNDLOCKTIMEOUT=0
        except Exception:  # noqa: BLE001
            pass
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

        attached = []
        try:
            import win32api
            import win32process
            cur = win32api.GetCurrentThreadId()
            fg = win32gui.GetForegroundWindow()
            fg_t = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
            tgt_t = win32process.GetWindowThreadProcessId(hwnd)[0]
            for t in {fg_t, tgt_t}:
                if t and t != cur:
                    try:
                        if win32process.AttachThreadInput(cur, t, True):
                            attached.append(t)
                    except Exception:  # noqa: BLE001
                        pass
            try:
                win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
                try:
                    win32gui.SetActiveWindow(hwnd)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                for t in attached:
                    try:
                        win32process.AttachThreadInput(cur, t, False)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001 - win32api/process missing: best effort
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:  # noqa: BLE001
                pass

        time.sleep(0.5)
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        # Fallback: minimize then maximize usually grabs the foreground.
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
            time.sleep(0.25)
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
            time.sleep(0.5)
        except Exception:  # noqa: BLE001
            pass
        return win32gui.GetForegroundWindow() == hwnd
    except Exception as e:  # noqa: BLE001
        log.debug("force foreground failed: %s", e)
        return False


def _open_chatgpt_window(chrome: str, url: str, load_wait: int = 9):
    """Open `url` in a NEW Chrome window (NEXUS profile) and FORCE exactly THAT
    window to the foreground + maximize it. Identifies the window by the
    before/after handle diff (immune to title collisions: the NEXUS HUD and a chat
    named 'NEXUS' share titles). Returns the hwnd ONLY if it is verified foreground
    (so callers never type into the wrong app); otherwise None."""
    before = _chrome_window_handles()
    try:
        subprocess.Popen(
            [chrome, f"--profile-directory={_CHATGPT_PROFILE}", "--new-window", url],
            creationflags=(0x08000000 if os.name == "nt" else 0),
        )
    except Exception as e:  # noqa: BLE001
        log.error("could not launch chrome: %s", e)
        return None
    # Poll for the new window (its title is empty until the page starts loading).
    h = None
    for _ in range(max(6, int(load_wait)) + 8):
        time.sleep(1)
        new = list(_chrome_window_handles() - before)
        if new:
            h = new[0]
            break
    if h is None:
        log.warning("no new Chrome window detected for ChatGPT")
        return None
    time.sleep(2)  # let the page finish loading + auto-focus the composer
    if _force_foreground(h):
        return h
    # one more attempt
    if _force_foreground(h):
        return h
    log.warning("could not bring the ChatGPT window to the foreground")
    return None


def _bring_chrome_front(title_hint: str = "ChatGPT") -> bool:
    """Bring the right Chrome window to the foreground AND maximize it, so the
    composer is at a predictable screen position and our keystrokes land in it.
    A NAMED chat's window title is the chat name (e.g. "NEXUS"), NOT "ChatGPT",
    so match by Chrome window class and rank by title hint. Returns True if found."""
    try:
        import win32gui
        import win32con
    except Exception:  # noqa: BLE001
        return False
    try:
        hint = (title_hint or "").lower()
        cands = []   # (score, hwnd)

        def _cb(h, _):
            try:
                if not win32gui.IsWindowVisible(h):
                    return
                if not (win32gui.GetClassName(h) or "").startswith("Chrome_WidgetWin"):
                    return
                t = (win32gui.GetWindowText(h) or "").lower()
                if not t:
                    return
                score = (3 if hint and hint in t else
                         2 if "chatgpt" in t else
                         1 if "chrome" in t else 0)
                if score:
                    cands.append((score, h))
            except Exception:  # noqa: BLE001
                pass
        win32gui.EnumWindows(_cb, None)
        if not cands:
            return False
        cands.sort(reverse=True)            # best title match first
        h = cands[0][1]
        win32gui.ShowWindow(h, win32con.SW_MAXIMIZE)  # un-minimize + maximize + activate
        try:
            win32gui.SetForegroundWindow(h)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.6)
        return True
    except Exception as e:  # noqa: BLE001
        log.debug("bring chrome front failed: %s", e)
        return False


def _imdiff(a, b) -> float:
    """Normalized 0..1 average per-channel difference between two PIL images
    (downscaled). ~0 = identical, larger = bigger change (e.g. a lightbox opened)."""
    try:
        a2 = a.convert("RGB").resize((48, 48))
        b2 = b.convert("RGB").resize((48, 48))
        pa, pb = list(a2.getdata()), list(b2.getdata())
        s = 0
        for x, y in zip(pa, pb):
            s += abs(x[0] - y[0]) + abs(x[1] - y[1]) + abs(x[2] - y[2])
        return s / (len(pa) * 3 * 255)
    except Exception:  # noqa: BLE001
        return 0.0


def _wait_for_render(max_s: int, min_s: int = 10, eps: float = 0.01, step: float = 2.0) -> bool:
    """Poll the screen until ChatGPT's image stops changing (render finished),
    instead of waiting a blind fixed duration that routinely captures a half-
    rendered image or the loading shimmer.

    Always honor a short minimum wait first so the poll doesn't latch onto the
    pre-render idle screen, then snapshot every ``step`` seconds and stop once the
    frame-to-frame diff stays below ``eps`` for 2 consecutive checks. ``max_s`` is
    an upper bound. Returns True if stabilization was actually reached (render
    looks done), False if it timed out (may still be rendering)."""
    try:
        from tools.vision import _grab_image
    except Exception as e:  # noqa: BLE001
        log.debug("render-poll unavailable (%s); falling back to fixed wait.", e)
        time.sleep(max_s)
        return False
    min_s = max(0, min(min_s, max_s))
    time.sleep(min_s)
    waited = float(min_s)
    try:
        prev = _grab_image()
    except Exception as e:  # noqa: BLE001
        log.debug("render-poll initial grab failed: %s", e)
        if waited < max_s:
            time.sleep(max_s - waited)
        return False
    stable = 0
    while waited < max_s:
        time.sleep(step)
        waited += step
        try:
            cur = _grab_image()
        except Exception as e:  # noqa: BLE001
            log.debug("render-poll grab failed: %s", e)
            continue
        if _imdiff(prev, cur) < eps:
            stable += 1
            if stable >= 2:
                return True
        else:
            stable = 0
        prev = cur
    return False


def _grab_result_image(prefix: str):
    """Capture the freshly-produced image as cleanly as possible: click the latest
    image to open ChatGPT's full-screen LIGHTBOX (a big, clutter-free view), and if
    that actually opened (detected via a before/after diff) crop off the thin top/
    bottom bars and use that. Otherwise fall back to the plain chat screenshot.
    Returns the saved path, or None if screen capture is impossible."""
    from tools.vision import _grab_image
    from utils.helpers import nexus_dir
    out = nexus_dir("Inbox") / (prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".png")
    try:
        chat = _grab_image()           # plain chat view (guaranteed fallback)
    except Exception as e:  # noqa: BLE001
        log.warning("result capture failed: %s", e)
        return None
    final = chat
    try:
        import pyautogui
        pyautogui.FAILSAFE = False
        w, h = pyautogui.size()
        # The newest image sits just above the composer; click it to open the lightbox.
        pyautogui.click(w // 2, int(h * 0.60)); time.sleep(1.8)
        light = _grab_image()
        if _imdiff(chat, light) > 0.08:    # the view changed a lot -> lightbox is open
            W, H = light.size
            final = light.crop((0, int(H * 0.075), W, int(H * 0.90)))  # trim top/bottom bars
            pyautogui.press("esc"); time.sleep(0.3)                    # close the lightbox
    except Exception as e:  # noqa: BLE001
        log.debug("lightbox capture skipped: %s", e)
        final = chat
    try:
        final.save(str(out))
    except Exception as e:  # noqa: BLE001
        log.warning("could not save result image: %s", e)
        return None
    return out


def _craft_image_prompt(request: str) -> str:
    """Turn a casual request into one rich image prompt via the image-director
    skill (Claude CLI) -> NEXUS LLM -> passthrough."""
    instr = (
        "Use your image-director skill. Turn the request below into ONE single, "
        "vivid, descriptive image-generation prompt for ChatGPT/DALL-E (subject, "
        "setting, style/medium, composition, lighting, colour, mood, camera/lens "
        "if photoreal, and aspect ratio if implied). Output ONLY the prompt text "
        "as one paragraph - no preamble, no quotes, no options.\n\n"
        f"Request: {request}"
    )
    # 1) Claude CLI (skill-aware) - best quality.
    try:
        from tools.web_search import _claude_exe
        claude = _claude_exe()
        if claude:
            r = subprocess.run(
                [claude, "-p", instr],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=120,
                creationflags=(0x08000000 if os.name == "nt" else 0),
            )
            out = (r.stdout or "").strip()
            if len(out) >= 25:
                return out
    except Exception as e:  # noqa: BLE001
        log.debug("claude prompt-craft failed: %s", e)
    # 2) NEXUS's own LLM router.
    try:
        router = getattr(ctx, "router", None)
        if router is not None:
            res = router.chat(
                [
                    {"role": "system", "content":
                     "You are an expert image-prompt director. Output ONLY one "
                     "vivid, detailed image-generation prompt as a single paragraph."},
                    {"role": "user", "content": request},
                ],
                task="complex", max_tokens=400, temperature=0.8,
            )
            out = ((res or {}).get("content") or "").strip()
            if len(out) >= 25:
                return out
    except Exception as e:  # noqa: BLE001
        log.debug("router prompt-craft failed: %s", e)
    # 3) Fallback: use the request as-is.
    return request


@tool(
    name="generate_image_chatgpt",
    description=(
        "Generate an image with ChatGPT (DALL-E) using the user's logged-in Chrome "
        "profile. NEXUS first crafts a great prompt with its "
        "image-director skill, opens ChatGPT in that profile, submits the prompt, "
        "waits for the image, then captures it and sends it to the phone. This is "
        "the PREFERRED tool for ANY request to make/generate/create/draw an image, "
        "picture, photo, art, illustration, logo, poster, wallpaper, or icon. Note: "
        "it drives the on-screen browser, so the laptop screen is used while it runs."
    ),
    parameters={
        "type": "object",
        "properties": {
            "request": {
                "type": "string",
                "description": "What the user wants pictured (their words are fine; "
                               "NEXUS will enrich it). E.g. 'a cyberpunk city'.",
            },
            "wait_seconds": {
                "type": "integer",
                "description": "How long to wait for ChatGPT to render before "
                               "capturing (default 55).",
            },
        },
        "required": ["request"],
    },
)
def generate_image_chatgpt(request, wait_seconds=55):
    try:
        req = (request or "").strip()
        if not req:
            return "What image should I create?"

        prompt = _craft_image_prompt(req)
        log.info("ChatGPT image prompt: %s", prompt[:160])

        from tools.browser import _chrome_exe
        chrome = _chrome_exe()
        if not chrome:
            return "I couldn't find Google Chrome to open ChatGPT."

        # Open the persistent "NEXUS" chat in a new window and foreground exactly it.
        _open_chatgpt_window(chrome, _CHATGPT_URL, load_wait=9)

        try:
            import pyautogui
            import pyperclip
            pyautogui.FAILSAFE = False
        except Exception:  # noqa: BLE001
            return ("I opened ChatGPT but can't type automatically (pyautogui/"
                    "pyperclip missing). Paste this prompt yourself:\n\n" + prompt)

        # ChatGPT AUTO-FOCUSES its composer on load — do NOT click it (a stray click
        # lands just below the box and UN-focuses it, which is why nothing pasted).
        # Just clear any leftover draft, then type.
        try:
            pyautogui.hotkey("ctrl", "a"); time.sleep(0.15)
            pyautogui.press("delete"); time.sleep(0.2)
        except Exception:  # noqa: BLE001
            pass
        message = "Create a detailed, high-quality image: " + prompt
        try:
            pyperclip.copy(message); time.sleep(0.3)
            pyautogui.hotkey("ctrl", "v"); time.sleep(0.7)
        except Exception:  # noqa: BLE001
            pyautogui.typewrite(message, interval=0.01)
        time.sleep(0.4)
        pyautogui.press("enter")

        # Wait for the image to render, then capture it (clean lightbox if possible).
        try:
            wait_s = int(wait_seconds or 55)
        except Exception:  # noqa: BLE001
            wait_s = 55
        wait_s = max(20, min(120, wait_s))
        # Poll for the render to settle (up to wait_s) instead of a blind sleep, so
        # we don't capture a half-rendered image / loading shimmer.
        settled = _wait_for_render(wait_s)

        out = _grab_result_image("gpt_image_")
        if out is None:
            return ("ChatGPT created the image on the laptop, but I couldn't grab the "
                    "screen to send it. Say 'send my screen' to fetch it.")
        try:
            ctx.last_file = str(out)   # auto-sent to the phone by the Telegram bridge
        except Exception:  # noqa: BLE001
            pass
        log.info("ChatGPT image captured -> %s (settled=%s)", out, settled)
        if settled:
            return (
                "🖼️ I asked ChatGPT to create the image and captured the finished "
                f"result (prompt: \"{prompt[:90]}…\"). Sending it to your phone."
            )
        return (
            "🖼️ I asked ChatGPT to create the image "
            f"(prompt: \"{prompt[:90]}…\") and grabbed the screen, but it may still "
            "have been rendering. Sending what I have — say 'send my screen' again in "
            "a few seconds for the finished image."
        )
    except Exception as e:  # noqa: BLE001
        log.error("generate_image_chatgpt failed: %s", e)
        return "Sorry, I couldn't run the ChatGPT image flow."


# --------------------------------------------------------------------------- #
# edit_image_chatgpt  (edit an uploaded image with ChatGPT/DALL-E)
# --------------------------------------------------------------------------- #
def _copy_image_to_clipboard(path: str) -> bool:
    """Put an image file on the Windows clipboard as CF_DIB so it can be pasted
    (Ctrl+V) into the ChatGPT composer. Returns True on success."""
    try:
        from PIL import Image
        import win32clipboard
        import win32con
    except Exception as e:  # noqa: BLE001
        log.debug("clipboard image deps missing: %s", e)
        return False
    try:
        img = Image.open(path)
        img.load()                     # force-decode now (catch truncated/corrupt early)
        try:
            img.seek(0)                # multi-frame (GIF): take the first frame
        except Exception:  # noqa: BLE001
            pass
        # Flatten any transparency onto WHITE (convert('RGB') alone composites onto
        # black, which would blacken transparent PNG/WEBP/GIF regions).
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        elif img.mode != "RGB":        # CF_DIB is a 24-bit BMP body
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "BMP")
        data = buf.getvalue()[14:]     # BMP bytes minus the 14-byte file header = DIB
        buf.close()
        # OpenClipboard can fail transiently when another app holds the clipboard.
        opened = False
        for _ in range(4):
            try:
                win32clipboard.OpenClipboard()
                opened = True
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.25)
        if not opened:
            return False
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32con.CF_DIB, data)
        finally:
            win32clipboard.CloseClipboard()  # always close (a leaked handle blocks all apps)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("_copy_image_to_clipboard failed: %s", e)
        return False


def _craft_edit_instruction(instruction: str) -> str:
    """Make ONE clear, faithful, concise edit instruction (translate Hinglish,
    don't add unrequested changes). Claude CLI -> NEXUS LLM -> passthrough."""
    req = (instruction or "").strip()
    instr = (
        "Rewrite the user's image-EDIT request below as ONE clear, concise "
        "instruction telling ChatGPT how to edit the ATTACHED image. Stay faithful "
        "and minimal — do NOT add changes they didn't ask for. Translate any "
        "Hindi/Hinglish to English. Output ONLY the instruction, one sentence, no "
        "preamble.\n\nRequest: " + req
    )
    try:
        from tools.web_search import _claude_exe
        claude = _claude_exe()
        if claude:
            r = subprocess.run(
                [claude, "-p", instr],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=90,
                creationflags=(0x08000000 if os.name == "nt" else 0),
            )
            out = (r.stdout or "").strip()
            if 8 <= len(out) <= 600:
                return out
    except Exception as e:  # noqa: BLE001
        log.debug("claude edit-craft failed: %s", e)
    try:
        router = getattr(ctx, "router", None)
        if router is not None:
            res = router.chat(
                [
                    {"role": "system", "content":
                     "You rewrite casual image-edit requests into one clear, faithful, "
                     "concise English instruction. Output ONLY the instruction."},
                    {"role": "user", "content": req},
                ],
                task="normal", max_tokens=120, temperature=0.4,
            )
            out = ((res or {}).get("content") or "").strip()
            if 8 <= len(out) <= 600:
                return out
    except Exception as e:  # noqa: BLE001
        log.debug("router edit-craft failed: %s", e)
    return req[:600]


@tool(
    name="edit_image_chatgpt",
    description=(
        "Edit an EXISTING image with ChatGPT (DALL-E) using the user's logged-in "
        "Chrome profile: it pastes the image into ChatGPT, tells it "
        "what to change, waits, captures the result, and sends it to the phone. Use "
        "this whenever the user uploads/attaches a photo and asks to edit, change, "
        "fix, restyle, cartoonify, enhance, remove the background, add/remove "
        "something, or otherwise modify it. If image_path is omitted, the most "
        "recently uploaded image is used."
    ),
    parameters={
        "type": "object",
        "properties": {
            "instruction": {
                "type": "string",
                "description": "What to change about the image (the user's words are "
                               "fine, e.g. 'make it a cartoon' / 'remove the background').",
            },
            "image_path": {
                "type": "string",
                "description": "Path to the image to edit. Omit to use the most "
                               "recently uploaded image.",
            },
            "wait_seconds": {
                "type": "integer",
                "description": "How long to wait for ChatGPT to render (default 55).",
            },
        },
        "required": ["instruction"],
    },
)
def edit_image_chatgpt(instruction, image_path=None, wait_seconds=55):
    try:
        src = (image_path or "").strip()
        if not src:
            src = getattr(ctx, "last_upload", None) or getattr(ctx, "last_file", None) or ""
        if not src or not os.path.isfile(src):
            return ("I don't have the image to edit. Send me the photo (you can add "
                    "the edit as a caption), then I'll do it.")
        if (os.path.splitext(src)[1].lower()
                not in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")):
            return "That file isn't an image I can edit. Send me a photo."

        ask = (instruction or "").strip()
        if not ask:
            return "What should I change in the image?"
        edit = _craft_edit_instruction(ask)
        log.info("ChatGPT image edit: %s | src=%s", edit[:140], os.path.basename(src))

        from tools.browser import _chrome_exe
        chrome = _chrome_exe()
        if not chrome:
            return "I couldn't find Google Chrome to open ChatGPT."

        # Open the persistent "NEXUS" chat in a new window and foreground exactly it.
        _open_chatgpt_window(chrome, _CHATGPT_URL, load_wait=9)

        try:
            import pyautogui
            import pyperclip
            pyautogui.FAILSAFE = False
        except Exception:  # noqa: BLE001
            return ("I opened ChatGPT but can't automate typing (pyautogui/pyperclip "
                    "missing). Edit asked: " + edit)

        # ChatGPT AUTO-FOCUSES its composer on load — do NOT click it (a stray click
        # lands just below the box and UN-focuses it, which is why nothing pasted).
        # Just clear any leftover draft, then attach.
        try:
            pyautogui.hotkey("ctrl", "a"); time.sleep(0.15)
            pyautogui.press("delete"); time.sleep(0.2)
        except Exception:  # noqa: BLE001
            pass

        # 1) Attach the image: clipboard (CF_DIB) -> Ctrl+V. If we can't attach it,
        #    DON'T silently send a text-only "edit this image" (ChatGPT would make a
        #    brand-new image and we'd falsely claim success) -> fail honestly.
        if not _copy_image_to_clipboard(src):
            return ("I couldn't attach your image to ChatGPT (the clipboard was "
                    "blocked or the image format wasn't supported). Try re-sending "
                    "the photo.")
        try:
            pyautogui.hotkey("ctrl", "v")
        except Exception as e:  # noqa: BLE001
            log.warning("image paste failed: %s", e)
            return "I couldn't paste your image into ChatGPT. Try re-sending it."
        # The pasted image uploads to OpenAI ASYNC; give it time to finish before we
        # add the instruction and press Enter (else it sends with no attachment).
        time.sleep(6.0)

        # 2) Type the edit instruction, then send.
        message = "Edit this image: " + edit
        try:
            pyperclip.copy(message); time.sleep(0.3)
            pyautogui.hotkey("ctrl", "v"); time.sleep(0.7)
        except Exception:  # noqa: BLE001
            pyautogui.typewrite(message, interval=0.01)
        time.sleep(0.5)
        pyautogui.press("enter")

        # 3) Wait for render, capture the screen, hand back to the phone.
        try:
            wait_s = int(wait_seconds or 55)
        except Exception:  # noqa: BLE001
            wait_s = 55
        wait_s = max(20, min(120, wait_s))
        # Poll for the render to settle (up to wait_s) instead of a blind sleep, so
        # we don't capture a half-rendered image / loading shimmer.
        settled = _wait_for_render(wait_s)

        out = _grab_result_image("gpt_edit_")
        if out is None:
            return ("ChatGPT edited your image on the laptop, but I couldn't grab the "
                    "screen to send it. Say 'send my screen' to fetch it.")
        try:
            # Point BOTH at the result so a follow-up "edit it again" chains on it.
            ctx.last_file = str(out)   # auto-sent to the phone by the Telegram bridge
            ctx.last_upload = str(out)
        except Exception:  # noqa: BLE001
            pass
        log.info("ChatGPT edit captured -> %s (settled=%s)", out, settled)
        if settled:
            return (
                "🎨 I gave ChatGPT your image and the edit "
                f"(\"{edit[:80]}…\") and captured the finished result. Sending it to "
                "your phone."
            )
        return (
            "🎨 I gave ChatGPT your image and the edit "
            f"(\"{edit[:80]}…\") and grabbed the screen, but it may still have been "
            "rendering. Sending what I have — say 'send my screen' again in a few "
            "seconds for the finished image."
        )
    except Exception as e:  # noqa: BLE001
        log.error("edit_image_chatgpt failed: %s", e)
        return "Sorry, I couldn't run the ChatGPT image-edit flow."
