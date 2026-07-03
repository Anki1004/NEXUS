"""Headless-Chrome HTML renderer for NEXUS v5.

A tiny, reusable bridge that turns rich HTML/CSS into pixel-perfect output by
driving a headless Google Chrome:

* ``html_to_pdf(html, out_path)`` - print an HTML string to a (print-optimized)
  PDF via Chrome's ``--print-to-pdf``.
* ``html_to_png(html, out_path, width, height)`` - screenshot an HTML string to
  a PNG at a fixed window size via Chrome's ``--screenshot``.

This is what lets NEXUS produce BEAUTIFUL PDFs and slide PNGs: an LLM writes the
HTML, Chrome makes it look exactly as designed.

Design notes
------------
* Stdlib + ``subprocess`` only. No third-party dependencies.
* ``chrome_path()`` locates ``chrome.exe`` (verified install path first, then
  common fallbacks) and caches the result.
* Every public function is wrapped in try/except and returns a plain ``bool`` -
  it NEVER raises - so callers can cleanly fall back to another renderer.
* HTML is written to a unique temp ``.html`` file (UTF-8) and referenced via a
  ``file:///`` URL with forward slashes, as Chrome requires.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from core.logger import get_logger

log = get_logger(__name__)

# Hard cap so a wedged Chrome can never hang a tool call.
_TIMEOUT = 60

# Chrome's parent ("launcher") process often returns rc 0 *before* the renderer
# child has finished writing the output file, so we poll for the file to appear
# for a short window after the process exits.
_FILE_WAIT_SECS = 25
_FILE_POLL_SECS = 0.25

# Cached chrome.exe path once located ("" means "looked, found nothing").
_chrome_cache: str | None = None


# --------------------------------------------------------------------------- #
# Chrome discovery
# --------------------------------------------------------------------------- #
def _candidate_paths() -> list[str]:
    """Build the ordered list of places chrome.exe might live."""
    candidates: list[str] = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    # Per-user install location.
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(
            os.path.join(local, "Google", "Chrome", "Application", "chrome.exe")
        )
    # Honour explicit env overrides if the user set one.
    for env_key in ("CHROME_PATH", "GOOGLE_CHROME_BIN"):
        val = os.environ.get(env_key)
        if val:
            candidates.insert(0, val)
    # Chromium / Edge (Chromium-based) as last-ditch fallbacks - both support
    # the same --headless --print-to-pdf / --screenshot flags.
    candidates += [
        r"C:\Program Files\Chromium\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    return candidates


def chrome_path() -> str | None:
    """Locate ``chrome.exe`` (cached). Returns the path or None if not found."""
    global _chrome_cache
    if _chrome_cache is not None:
        return _chrome_cache or None

    found = ""
    for path in _candidate_paths():
        try:
            if path and os.path.isfile(path):
                found = path
                break
        except Exception:  # noqa: BLE001
            continue

    if not found:
        # Last resort: maybe chrome is on PATH.
        try:
            import shutil

            which = shutil.which("chrome") or shutil.which("chrome.exe")
            if which:
                found = which
        except Exception:  # noqa: BLE001
            pass

    _chrome_cache = found
    if found:
        log.debug("Chrome located at %s", found)
    else:
        log.warning("Chrome not found - HTML rendering unavailable.")
    return found or None


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _write_temp_html(html: str) -> Path | None:
    """Write ``html`` to a unique temp .html file (UTF-8). Returns its Path."""
    try:
        tmp_dir = Path(tempfile.gettempdir()) / "nexus_render"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / f"render_{uuid.uuid4().hex}.html"
        path.write_text(html or "", encoding="utf-8")
        return path
    except Exception as e:  # noqa: BLE001
        log.error("could not write temp HTML: %s", e)
        return None


def _file_url(path: Path) -> str:
    """Build a Chrome-friendly file:/// URL with forward slashes."""
    return "file:///" + str(path.resolve()).replace("\\", "/")


def _run_chrome(args: list[str]) -> bool:
    """Run Chrome headless with the given trailing args. Returns success bool."""
    chrome = chrome_path()
    if not chrome:
        return False
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
    ] + args
    try:
        # CREATE_NO_WINDOW (0x08000000) keeps a console from flashing.
        creationflags = 0
        if os.name == "nt":
            creationflags = 0x08000000
        proc = subprocess.run(
            cmd,
            timeout=_TIMEOUT,
            capture_output=True,
            creationflags=creationflags,
        )
        if proc.returncode != 0:
            log.warning(
                "Chrome exited %s: %s",
                proc.returncode,
                (proc.stderr or b"")[:300].decode("utf-8", "replace"),
            )
        # Propagate the real exit status; _wait_for_file remains a second gate.
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        log.error("Chrome render timed out after %ss", _TIMEOUT)
        return False
    except Exception as e:  # noqa: BLE001
        log.error("Chrome render failed: %s", e)
        return False


def _nonempty_file(path: str) -> bool:
    """True if ``path`` exists and is a non-empty file."""
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except Exception:  # noqa: BLE001
        return False


def _wait_for_file(path: str, timeout: float = _FILE_WAIT_SECS) -> bool:
    """Poll until ``path`` exists, is non-empty, and has a stable size.

    Headless Chrome's launcher process returns before the renderer child has
    flushed the output to disk, so we wait for the file to appear and stop
    growing before trusting it.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    last_size = -1
    while time.monotonic() < deadline:
        try:
            if os.path.isfile(path):
                size = os.path.getsize(path)
                if size > 0 and size == last_size:
                    return True  # stable, non-empty
                last_size = size
        except Exception:  # noqa: BLE001
            pass
        time.sleep(_FILE_POLL_SECS)
    return _nonempty_file(path)


def _cleanup(path: Path | None) -> None:
    """Best-effort delete of a temp file."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# Public renderers
# --------------------------------------------------------------------------- #
def html_to_pdf(html: str, out_path: str) -> bool:
    """Render an HTML string to a PDF at ``out_path`` using headless Chrome.

    Returns True only if the PDF was created and is non-empty. Never raises.
    """
    tmp = None
    try:
        if not chrome_path():
            return False
        tmp = _write_temp_html(html)
        if tmp is None:
            return False
        try:
            out_parent = os.path.dirname(os.path.abspath(out_path))
            if out_parent:
                os.makedirs(out_parent, exist_ok=True)
        except Exception:  # noqa: BLE001
            pass
        # Remove a stale target so we can trust the existence check afterwards.
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:  # noqa: BLE001
            pass
        ok = _run_chrome(
            [
                "--no-pdf-header-footer",
                "--virtual-time-budget=15000",  # let web fonts / remote assets load
                f"--print-to-pdf={os.path.abspath(out_path)}",
                _file_url(tmp),
            ]
        )
        if ok and _wait_for_file(out_path):
            log.info("html_to_pdf wrote %s", out_path)
            return True
        log.warning("html_to_pdf produced no usable PDF at %s", out_path)
        return False
    except Exception as e:  # noqa: BLE001
        log.error("html_to_pdf failed: %s", e)
        return False
    finally:
        _cleanup(tmp)


def screenshot_url(url: str, out_path: str, width: int = 1280, height: int = 900) -> bool:
    """Screenshot an existing URL or local file to a PNG (relative assets resolve).

    Unlike ``html_to_png`` (which renders an HTML string), this points Chrome at a
    real ``file:///...`` path or ``http(s)://`` URL, so a built site's CSS/JS/images
    load correctly. Returns True only if a non-empty PNG was produced. Never raises.
    """
    try:
        if not chrome_path() or not url:
            return False
        try:
            width = max(64, int(width)); height = max(64, int(height))
        except (TypeError, ValueError):
            width, height = 1280, 900
        if "://" not in url:  # treat as a local path
            url = _file_url(Path(url))
        try:
            out_parent = os.path.dirname(os.path.abspath(out_path))
            if out_parent:
                os.makedirs(out_parent, exist_ok=True)
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:  # noqa: BLE001
            pass
        ok = _run_chrome([
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--virtual-time-budget=15000",
            f"--screenshot={os.path.abspath(out_path)}",
            f"--window-size={width},{height}",
            url,
        ])
        if ok and _wait_for_file(out_path):
            log.info("screenshot_url wrote %s", out_path)
            return True
        return False
    except Exception as e:  # noqa: BLE001
        log.error("screenshot_url failed: %s", e)
        return False


def html_to_png(html: str, out_path: str, width: int = 1280, height: int = 720) -> bool:
    """Render an HTML string to a PNG screenshot at ``width`` x ``height``.

    Returns True only if the PNG was created and is non-empty. Never raises.
    """
    tmp = None
    try:
        if not chrome_path():
            return False
        try:
            width = max(64, int(width))
            height = max(64, int(height))
        except (TypeError, ValueError):
            width, height = 1280, 720
        tmp = _write_temp_html(html)
        if tmp is None:
            return False
        try:
            out_parent = os.path.dirname(os.path.abspath(out_path))
            if out_parent:
                os.makedirs(out_parent, exist_ok=True)
        except Exception:  # noqa: BLE001
            pass
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:  # noqa: BLE001
            pass
        ok = _run_chrome(
            [
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--virtual-time-budget=15000",  # let web fonts / remote assets load
                f"--screenshot={os.path.abspath(out_path)}",
                f"--window-size={width},{height}",
                _file_url(tmp),
            ]
        )
        if ok and _wait_for_file(out_path):
            log.info("html_to_png wrote %s (%dx%d)", out_path, width, height)
            return True
        log.warning("html_to_png produced no usable PNG at %s", out_path)
        return False
    except Exception as e:  # noqa: BLE001
        log.error("html_to_png failed: %s", e)
        return False
    finally:
        _cleanup(tmp)
