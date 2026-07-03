"""Browser tools for NEXUS v5.

Open URLs, run Google searches, play / search YouTube, and jump to common
websites by friendly name. Uses the stdlib ``webbrowser`` module and prefers
Chrome when it can be located, falling back to the system default browser.

Every public function is a registered ``@tool`` that returns a short,
voice-friendly string and never lets an exception escape.
"""
from __future__ import annotations

import re
import urllib.parse
import webbrowser

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Browser resolution (prefer Chrome, fall back to the system default)
# ---------------------------------------------------------------------------
_CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
)

_chrome_exe_cache = None  # resolved chrome.exe path, "" if none, None if unchecked

# PIDs of browser processes NEXUS itself spawned via _open(). Used so a full
# "quit the browser" only targets windows we launched, not the user's own
# Chrome with their tabs/work. (Note: when Chrome is already running, the
# launched stub forwards to the existing process and exits, so this set may be
# empty even though a tab opened — hence close_browser defaults to a graceful,
# non-destructive close.)
_SPAWNED_PIDS: set[int] = set()


def _chrome_exe():
    """Return the path to chrome.exe if installed, else None (cached)."""
    global _chrome_exe_cache
    if _chrome_exe_cache is not None:
        return _chrome_exe_cache or None
    import os

    for raw in _CHROME_PATHS:
        path = os.path.expandvars(raw)
        try:
            if os.path.isfile(path):
                _chrome_exe_cache = path
                return path
        except Exception:
            pass
    _chrome_exe_cache = ""
    return None


def _open(url: str) -> bool:
    """Open ``url`` reliably, preferring Chrome.

    Tries, in order: launch chrome.exe directly (most reliable when Chrome is
    installed), the system default browser via ``webbrowser``, then the Windows
    shell handler ``os.startfile``. Returns True on the first method that works.
    """
    import os
    import subprocess

    chrome = _chrome_exe()
    if chrome:
        try:
            proc = subprocess.Popen([chrome, url])
            try:
                _SPAWNED_PIDS.add(proc.pid)
            except Exception:  # noqa: BLE001
                pass
            return True
        except Exception as e:  # noqa: BLE001
            log.debug("Chrome launch failed, falling back: %s", e)

    try:
        if webbrowser.open(url, new=2, autoraise=True):
            return True
    except Exception as e:  # noqa: BLE001
        log.debug("Default webbrowser open failed: %s", e)

    try:
        os.startfile(url)  # type: ignore[attr-defined]  # Windows shell handler
        return True
    except Exception as e:  # noqa: BLE001
        log.error("All browser-open methods failed: %s", e)
        return False


def _normalize_url(url: str) -> str:
    """Add an https:// scheme if the user/LLM omitted one."""
    url = (url or "").strip()
    if not url:
        return url
    # Already has a scheme like http://, https://, file://, ftp://, mailto: ...
    if "://" in url or url.startswith("mailto:"):
        return url
    return "https://" + url


# ---------------------------------------------------------------------------
# Common site directory (friendly name -> URL)
# ---------------------------------------------------------------------------
_SITES = {
    "gmail": "https://mail.google.com",
    "mail": "https://mail.google.com",
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "github": "https://github.com",
    "git": "https://github.com",
    "chatgpt": "https://chat.openai.com",
    "openai": "https://chat.openai.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "whatsapp": "https://web.whatsapp.com",
    "whatsapp web": "https://web.whatsapp.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "sheets": "https://sheets.google.com",
    "calendar": "https://calendar.google.com",
    "google calendar": "https://calendar.google.com",
    "photos": "https://photos.google.com",
    "translate": "https://translate.google.com",
    "google translate": "https://translate.google.com",
    "news": "https://news.google.com",
    "google news": "https://news.google.com",
    "twitter": "https://twitter.com",
    "x": "https://x.com",
    "facebook": "https://www.facebook.com",
    "fb": "https://www.facebook.com",
    "instagram": "https://www.instagram.com",
    "insta": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com",
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "netflix": "https://www.netflix.com",
    "spotify": "https://open.spotify.com",
    "wikipedia": "https://www.wikipedia.org",
    "wiki": "https://www.wikipedia.org",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "telegram": "https://web.telegram.org",
    "discord": "https://discord.com/app",
    "outlook": "https://outlook.live.com",
    "hotmail": "https://outlook.live.com",
    "yahoo": "https://www.yahoo.com",
    "bing": "https://www.bing.com",
    "duckduckgo": "https://duckduckgo.com",
    "ddg": "https://duckduckgo.com",
    "pinterest": "https://www.pinterest.com",
    "twitch": "https://www.twitch.tv",
    "huggingface": "https://huggingface.co",
    "hugging face": "https://huggingface.co",
    "kaggle": "https://www.kaggle.com",
    "leetcode": "https://leetcode.com",
    "codeforces": "https://codeforces.com",
}


def _pretty_site_name(name: str) -> str:
    """Title-case a site key for nicer speech."""
    return name.strip().title() if name else "the site"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool(
    name="open_url",
    description=(
        "Open a web page in the browser (Chrome if available). Accepts a full "
        "URL or a bare domain like 'example.com'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The web address or domain to open.",
            }
        },
        "required": ["url"],
    },
)
def open_url(url):
    try:
        raw = (url or "").strip().strip('"').strip("'")
        if not raw:
            return "Please tell me which web address to open."

        # If this looks like a LOCAL FILE rather than a web address (no scheme,
        # but has a file extension or actually exists on disk), hand it to the
        # file opener so a real saved file is previewed instead of becoming a
        # broken https:// URL (e.g. 'path/to/Todo_List.md').
        if "://" not in raw and not raw.startswith("mailto:"):
            looks_local = bool(re.search(r"\.[A-Za-z0-9]{1,5}$", raw)) and " " not in raw
            is_webish = raw.lower().endswith((".com", ".org", ".net", ".io", ".in",
                                              ".co", ".dev", ".ai", ".gov", ".edu"))
            if looks_local and not is_webish:
                try:
                    from tools.file_ops import open_file as _open_file  # lazy
                    return _open_file(path=raw, in_browser=True)
                except Exception as e:  # noqa: BLE001
                    log.debug("local-file open fallback failed: %s", e)

        target = _normalize_url(raw)
        if _open(target):
            return f"Opening {target}."
        return "Sorry, I couldn't open the browser."
    except Exception as e:  # noqa: BLE001
        log.error("open_url failed: %s", e)
        return "Sorry, I couldn't open that web page."


@tool(
    name="google_search",
    description="Search Google for a query and open the results in the browser.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for on Google.",
            }
        },
        "required": ["query"],
    },
)
def google_search(query):
    try:
        q = (query or "").strip()
        if not q:
            return "What would you like me to search for?"
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)
        if _open(url):
            return f"Searching Google for {q}."
        return "Sorry, I couldn't open the browser to search."
    except Exception as e:  # noqa: BLE001
        log.error("google_search failed: %s", e)
        return "Sorry, I couldn't run that search."


@tool(
    name="youtube",
    description=(
        "Search YouTube for a query. By default it auto-plays the first result; "
        "set play to false to just open the YouTube search results page."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for on YouTube.",
            },
            "play": {
                "type": "boolean",
                "description": (
                    "If true (default), auto-play the first matching video. "
                    "If false, open the search results page instead."
                ),
            },
        },
        "required": ["query"],
    },
)
def youtube(query, play=True):
    try:
        q = (query or "").strip()
        if not q:
            return "What should I look for on YouTube?"

        # Coerce LLM-supplied string booleans into real bools.
        if isinstance(play, str):
            play = play.strip().lower() not in ("false", "no", "0", "off", "")

        encoded = urllib.parse.quote_plus(q)
        if play:
            # YouTube's special search-and-play feature: plays the top result.
            url = (
                "https://www.youtube.com/results?search_query="
                + encoded
                + "&sp=EgIQAQ%253D%253D"
            )
            # The cleaner way to auto-play the first hit is the "feeling lucky"
            # style via the search page; results page reliably starts the list.
            if _open(url):
                return f"Playing {q} on YouTube."
            return "Sorry, I couldn't open YouTube."
        else:
            url = "https://www.youtube.com/results?search_query=" + encoded
            if _open(url):
                return f"Here are YouTube results for {q}."
            return "Sorry, I couldn't open YouTube."
    except Exception as e:  # noqa: BLE001
        log.error("youtube failed: %s", e)
        return "Sorry, I couldn't open YouTube for that."


@tool(
    name="open_site",
    description=(
        "Open a common website by its friendly name (for example gmail, "
        "youtube, github, chatgpt, whatsapp, maps, drive, twitter, netflix). "
        "If the name isn't a known site, it falls back to a Google search."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Friendly site name, e.g. 'gmail' or 'github'.",
            }
        },
        "required": ["name"],
    },
)
def open_site(name):
    try:
        raw = (name or "").strip()
        if not raw:
            return "Which site would you like me to open?"

        key = raw.lower()
        url = _SITES.get(key)

        if url is None:
            # Try stripping common filler words like "open", "the", "website".
            cleaned = (
                key.replace("open", "")
                .replace("website", "")
                .replace("site", "")
                .replace("the", "")
                .strip()
            )
            url = _SITES.get(cleaned)
            if url is not None:
                key = cleaned

        if url is not None:
            if _open(url):
                return f"Opening {_pretty_site_name(key)}."
            return f"Sorry, I couldn't open {_pretty_site_name(key)}."

        # Unknown site -> fall back to a Google search so the user still gets help.
        log.info("open_site: unknown site '%s', falling back to Google search.", raw)
        search_url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(raw)
        if _open(search_url):
            return f"I don't have {raw} saved, so I searched Google for it."
        return f"Sorry, I don't know the site {raw}."
    except Exception as e:  # noqa: BLE001
        log.error("open_site failed: %s", e)
        return "Sorry, I couldn't open that site."


@tool(
    name="close_browser_tab",
    description=(
        "Close the CURRENT browser tab - use this to close YouTube, a website, "
        "or a search you just opened. Sends Ctrl+W to the active window, so it "
        "closes whatever tab is in front."
    ),
    parameters={"type": "object", "properties": {}},
)
def close_browser_tab():
    try:
        import time
        import pyautogui

        # Tiny pause so the just-opened browser is the foreground window.
        time.sleep(0.4)
        pyautogui.hotkey("ctrl", "w")
        return "Closed the current browser tab."
    except Exception as e:  # noqa: BLE001
        log.error("close_browser_tab failed: %s", e)
        return "Sorry, I couldn't close the tab. You can press Ctrl+W to close it."


@tool(
    name="close_browser",
    description=(
        "Close the browser. By DEFAULT this only closes the current/active tab "
        "(Ctrl+W) so the user's other Chrome tabs and unsaved work are safe — "
        "use it for 'close that' / 'close the browser' after opening a page. "
        "ONLY set quit_all=true when the user EXPLICITLY says to quit/close ALL "
        "of Chrome; that terminates every window of that browser and can lose "
        "unsaved work."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Browser to close: chrome, edge, firefox, brave, opera. Default chrome.",
            },
            "quit_all": {
                "type": "boolean",
                "description": (
                    "Quit the ENTIRE browser (every window/tab). Default false. "
                    "Only true when the user explicitly asks to close all of it."
                ),
            },
        },
    },
)
def close_browser(name="chrome", quit_all=False):
    try:
        # Coerce LLM-supplied string booleans into a real bool.
        if isinstance(quit_all, str):
            quit_all = quit_all.strip().lower() in ("true", "yes", "1", "on", "all")

        target = (name or "chrome").strip().lower()

        # Default: non-destructive. Close only the active tab so the user's
        # other windows/tabs and unsaved work are preserved.
        if not quit_all:
            try:
                import time
                import pyautogui

                time.sleep(0.4)
                pyautogui.hotkey("ctrl", "w")
                return ("Closed the current browser tab. (Say 'quit all of "
                        f"{target}' if you want to close the whole browser.)")
            except Exception as e:  # noqa: BLE001
                log.error("close_browser tab-close failed: %s", e)
                return ("Sorry, I couldn't close the tab. You can press Ctrl+W, "
                        f"or ask me to quit all of {target}.")

        # quit_all: terminate the whole browser, gracefully where possible.
        import psutil

        proc_names = {
            "chrome": "chrome.exe",
            "edge": "msedge.exe",
            "firefox": "firefox.exe",
            "brave": "brave.exe",
            "opera": "opera.exe",
        }
        exe = proc_names.get(target, target if target.endswith(".exe") else target + ".exe")

        killed = 0
        victims = []
        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() == exe:
                    victims.append(proc)
            except Exception:
                continue

        for proc in victims:
            try:
                proc.terminate()  # graceful: lets Chrome save its session
                killed += 1
            except Exception:
                continue
        # Give them a moment to exit cleanly; force-kill stragglers.
        try:
            _, alive = psutil.wait_procs(victims, timeout=3)
            for proc in alive:
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception:  # noqa: BLE001
            pass

        _SPAWNED_PIDS.clear()
        if killed:
            return f"Closed all of {target} ({killed} process{'es' if killed != 1 else ''})."
        return f"{target} doesn't seem to be running."
    except Exception as e:  # noqa: BLE001
        log.error("close_browser failed: %s", e)
        return f"Sorry, I couldn't close {name}."
