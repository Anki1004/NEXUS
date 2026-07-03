"""Web (browser) automation tools for NEXUS v5.

Drives a real, controllable Chrome browser with Selenium so NEXUS can open
pages, click things, fill in forms, read visible text, take screenshots and run
JavaScript on the user's behalf.

The tools exposed are:

* ``web_open``       - launch (or reuse) a controlled Chrome and navigate to a URL.
* ``web_click``      - click an element found by link text, button text or a CSS
                       selector.
* ``web_type``       - type text into an input found by a CSS selector.
* ``web_extract``    - return the visible text of the page (or one selector).
* ``web_screenshot`` - save a PNG screenshot of the current page.
* ``web_run_js``     - execute arbitrary JavaScript in the page and report the
                       returned value.
* ``web_close``      - close the controlled browser and free resources.

Design notes (per the NEXUS tool contract):

* Selenium is imported lazily INSIDE the functions, so a machine without
  Selenium / Chrome still starts NEXUS fine - those tools just return a short,
  friendly "needs setup" message instead of crashing.
* Selenium Manager (bundled with Selenium 4.6+) auto-resolves the matching
  chromedriver, so no manual driver download is required.
* A single Chrome session is kept alive at module level (``_driver``) between
  tool calls, so a sequence of voice commands (open -> type -> click -> extract)
  all act on the same page.
* Every tool wraps its work in try/except and returns a short spoken-friendly
  string; nothing ever raises out of a tool.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import time
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Module-level browser session state
# --------------------------------------------------------------------------- #
# The live Selenium WebDriver (or None when no browser is open). Guarded by a
# lock so concurrent voice/tool threads don't race on creation/teardown.
_driver = None
_lock = threading.RLock()

# How long (seconds) to wait when locating elements / loading pages.
_WAIT = 12
_PAGE_LOAD_TIMEOUT = 30
# Try a persistent automation profile (keeps logins) first, then fall back to a
# fresh one if it's locked/unusable.
_PERSIST_PROFILE = True

# A friendly message used whenever Selenium or Chrome cannot be used.
_SETUP_MSG = (
    "Web automation needs setup. Please install Selenium with "
    "'pip install selenium' and make sure Google Chrome is installed. "
    "Selenium will fetch the matching driver automatically."
)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _normalise_url(url) -> str:
    """Add a scheme to a bare URL so Chrome navigates instead of searching."""
    u = str(url or "").strip()
    if not u:
        return ""
    low = u.lower()
    if low.startswith(("http://", "https://", "file://", "about:", "data:")):
        return u
    # Treat anything else as an http(s) host/path.
    return "https://" + u


def _screens_dir() -> Path:
    """Return (and create) the directory where page screenshots are stored."""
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


def _resolve_save_path(save_path) -> Path:
    """Turn an optional user-supplied path into a concrete .png Path."""
    if save_path and str(save_path).strip():
        p = Path(str(save_path).strip()).expanduser()
        if not p.is_absolute():
            p = _screens_dir() / p.name
        if p.suffix.lower() not in (".png",):
            p = p.with_suffix(".png")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return _screens_dir() / f"webpage_{stamp}.png"


def _build_driver():
    """Create a fresh controlled Chrome WebDriver.

    Lazily imports Selenium so a missing dependency only affects these tools.
    Raises ``_SetupError`` with a friendly message when Selenium/Chrome are not
    usable, and ``RuntimeError`` for other startup failures.
    """
    try:
        from selenium import webdriver  # type: ignore
        from selenium.webdriver.chrome.options import Options  # type: ignore
    except Exception as e:  # pragma: no cover - import guard
        raise _SetupError(_SETUP_MSG) from e

    def _make_options(persist: bool):
        o = Options()
        # A clean, automation-friendly Chrome that still shows a real window so the
        # user can watch NEXUS work. Add common flags for stability on Windows.
        o.add_argument("--start-maximized")
        o.add_argument("--no-first-run")
        o.add_argument("--no-default-browser-check")
        o.add_argument("--disable-popup-blocking")
        o.add_argument("--disable-infobars")
        o.add_argument("--disable-notifications")
        o.add_argument("--disable-dev-shm-usage")
        o.add_argument("--no-sandbox")
        # NOTE: do NOT add the excludeSwitches/useAutomationExtension experimental
        # options — recent Chrome exits immediately ("Chrome instance exited") with
        # them, which silently broke ALL web automation.
        # Persist logins across runs in a DEDICATED automation profile (separate
        # from the user's real Chrome) so sites like LeetCode / Google stay logged
        # in: log in once on the laptop, then the agent works later (even from the
        # phone). If that profile is locked/unusable, we retry with a fresh one.
        if persist:
            try:
                o.add_argument(f"--user-data-dir={_agent_profile_dir()}")
            except Exception:  # noqa: BLE001
                pass
        return o

    driver = None
    last_err = None
    for persist in (_PERSIST_PROFILE, False):  # try persistent profile, then fresh
        try:
            driver = webdriver.Chrome(options=_make_options(persist))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e).lower()
            if "cannot find chrome binary" in msg or "no chrome binary" in msg:
                raise _SetupError(
                    "I couldn't find Google Chrome on this machine. Please install "
                    "Chrome to use web automation."
                ) from e
            log.warning("Chrome start failed (persist=%s): %s", persist, str(e)[:160])
    if driver is None:
        raise RuntimeError(str(last_err))

    try:
        driver.set_page_load_timeout(_PAGE_LOAD_TIMEOUT)
    except Exception:
        pass
    return driver


def _driver_alive(driver) -> bool:
    """Best-effort check that an existing driver session is still usable."""
    if driver is None:
        return False
    try:
        # Touching a property forces a round-trip to the browser.
        _ = driver.current_url
        return True
    except Exception:
        return False


def _get_driver(create: bool = False):
    """Return the live driver, optionally creating one.

    With ``create=False`` returns the existing live driver or ``None``.
    With ``create=True`` (re)builds a session if needed and returns it.
    May raise ``_SetupError`` / ``RuntimeError`` only when ``create`` is True.
    """
    global _driver
    with _lock:
        if _driver_alive(_driver):
            return _driver
        # Existing handle is dead; drop it.
        if _driver is not None:
            try:
                _driver.quit()
            except Exception:
                pass
            _driver = None
        if not create:
            return None
        _driver = _build_driver()
        return _driver


def _quit_driver() -> bool:
    """Close the live driver if any. Returns True if one was actually closed."""
    global _driver
    with _lock:
        if _driver is None:
            return False
        try:
            _driver.quit()
        except Exception as e:
            log.debug("Driver quit raised (ignored): %s", e)
        finally:
            _driver = None
        return True


class _SetupError(Exception):
    """Internal: raised when Selenium/Chrome are missing or unusable."""


def _truncate(text: str, limit: int = 1200) -> str:
    """Trim long page text to a spoken-friendly length."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _looks_like_selector(value: str) -> bool:
    """Heuristic: does this string look like a CSS selector rather than text?"""
    v = value.strip()
    if not v:
        return False
    # Common CSS selector signals.
    if v[0] in "#.[" or v.startswith("*"):
        return True
    selector_tokens = (">", "[", "]", "::", ":nth", ":not(")
    if any(tok in v for tok in selector_tokens):
        return True
    # Tag-style like "input", "button", "a.btn", "div#main" with no spaces.
    if " " not in v and any(c in v for c in ".#") :
        return True
    return False


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="web_open",
    description=(
        "Open a controlled Chrome browser and navigate to a web page (URL). "
        "Reuses the same browser window for later web automation steps. Use this "
        "first before clicking, typing, extracting text or running JavaScript."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": (
                    "The page to open, e.g. 'https://google.com' or 'github.com'. "
                    "A scheme is added automatically if missing."
                ),
            }
        },
        "required": ["url"],
    },
)
def web_open(url=None):
    try:
        target = _normalise_url(url)
        if not target:
            return "Please tell me which web page to open."

        try:
            driver = _get_driver(create=True)
        except _SetupError as se:
            return str(se)

        try:
            driver.get(target)
        except Exception as e:
            # A page-load timeout still leaves a partially loaded page usable.
            if "timeout" in str(e).lower():
                log.warning("web_open page load timed out: %s", target)
            else:
                raise

        try:
            title = (driver.title or "").strip()
        except Exception:
            title = ""

        if title:
            return f"Opened {title}."
        return f"Opened the page at {target}."
    except Exception as e:
        log.error("web_open failed: %s", e)
        return "Sorry, I couldn't open that web page."


@tool(
    name="web_click",
    description=(
        "Click an element in the open browser. You can target it by visible link "
        "text or button text (e.g. 'Sign in'), or by a CSS selector (e.g. "
        "'#submit' or 'button.primary'). Open a page with web_open first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text_or_selector": {
                "type": "string",
                "description": (
                    "The visible text of a link/button, OR a CSS selector for the "
                    "element to click."
                ),
            }
        },
        "required": ["text_or_selector"],
    },
)
def web_click(text_or_selector=None):
    try:
        query = str(text_or_selector or "").strip()
        if not query:
            return "Please tell me what to click."

        driver = _get_driver(create=False)
        if driver is None:
            return "No browser is open. Say open a web page first."

        from selenium.webdriver.common.by import By  # type: ignore
        from selenium.webdriver.support.ui import WebDriverWait  # type: ignore
        from selenium.webdriver.support import expected_conditions as EC  # type: ignore
        from selenium.common.exceptions import (  # type: ignore
            TimeoutException,
            NoSuchElementException,
        )

        wait = WebDriverWait(driver, _WAIT)
        element = None
        label = query

        # Build an ordered list of location strategies to try.
        strategies = []
        if _looks_like_selector(query):
            strategies.append((By.CSS_SELECTOR, query))
        # Always also try text-based matches (covers links, buttons, etc.).
        strategies.append((By.LINK_TEXT, query))
        strategies.append((By.PARTIAL_LINK_TEXT, query))
        # XPath: any element whose normalized visible text contains the query,
        # plus buttons/inputs whose value attribute matches.
        safe = query.replace('"', '\\"')
        xpath = (
            f"//*[self::a or self::button or self::input or self::span or "
            f"self::div or self::label][contains(normalize-space(.), \"{safe}\") "
            f"or @value=\"{safe}\" or @aria-label=\"{safe}\"]"
        )
        strategies.append((By.XPATH, xpath))
        # As a last resort, treat the whole thing as a CSS selector.
        if not _looks_like_selector(query):
            strategies.append((By.CSS_SELECTOR, query))

        for by, sel in strategies:
            try:
                element = wait.until(EC.element_to_be_clickable((by, sel)))
                if element is not None:
                    break
            except (TimeoutException, NoSuchElementException, Exception):
                element = None
                continue

        if element is None:
            return f"I couldn't find anything to click for '{label}'."

        # Prefer the element's own text as the spoken label when available.
        try:
            txt = (element.text or "").strip()
            if txt:
                label = txt
        except Exception:
            pass

        try:
            element.click()
        except Exception:
            # Fall back to a JS click when the element is obscured/overlapped.
            driver.execute_script("arguments[0].click();", element)

        short = label if len(label) <= 60 else label[:57] + "..."
        return f"Clicked '{short}'."
    except Exception as e:
        log.error("web_click failed: %s", e)
        return "Sorry, I couldn't click that."


@tool(
    name="web_type",
    description=(
        "Type text into an input field in the open browser, found by a CSS "
        "selector (e.g. 'input[name=q]' or '#search'). Optionally press Enter "
        "afterward to submit. Open a page with web_open first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "selector": {
                "type": "string",
                "description": "CSS selector for the input/textarea to type into.",
            },
            "text": {
                "type": "string",
                "description": "The text to type into the field.",
            },
            "submit": {
                "type": "boolean",
                "description": "If true, press Enter after typing (default false).",
            },
        },
        "required": ["selector", "text"],
    },
)
def web_type(selector=None, text=None, submit=False):
    try:
        sel = str(selector or "").strip()
        if not sel:
            return "Please tell me which field to type into."
        value = "" if text is None else str(text)

        driver = _get_driver(create=False)
        if driver is None:
            return "No browser is open. Say open a web page first."

        from selenium.webdriver.common.by import By  # type: ignore
        from selenium.webdriver.common.keys import Keys  # type: ignore
        from selenium.webdriver.support.ui import WebDriverWait  # type: ignore
        from selenium.webdriver.support import expected_conditions as EC  # type: ignore
        from selenium.common.exceptions import TimeoutException  # type: ignore

        wait = WebDriverWait(driver, _WAIT)
        try:
            element = wait.until(
                EC.presence_of_element_located((By.CSS_SELECTOR, sel))
            )
        except TimeoutException:
            return f"I couldn't find an input matching '{sel}'."

        try:
            element.clear()
        except Exception:
            # Some fields (contenteditable, custom widgets) reject clear().
            pass

        element.send_keys(value)

        want_submit = bool(submit) and str(submit).lower() not in ("false", "0", "no")
        if want_submit:
            try:
                element.send_keys(Keys.RETURN)
            except Exception:
                pass
            return "Typed the text and pressed Enter."

        return "Typed the text into the field."
    except Exception as e:
        log.error("web_type failed: %s", e)
        return "Sorry, I couldn't type into that field."


@tool(
    name="web_extract",
    description=(
        "Read visible text from the currently open web page. With no selector it "
        "returns the page's main visible text; with a CSS selector it returns the "
        "text of the first matching element. Open a page with web_open first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "selector": {
                "type": "string",
                "description": (
                    "Optional CSS selector. If omitted, the whole page's visible "
                    "text is returned."
                ),
            }
        },
        "required": [],
    },
)
def web_extract(selector=None):
    try:
        driver = _get_driver(create=False)
        if driver is None:
            return "No browser is open. Say open a web page first."

        from selenium.webdriver.common.by import By  # type: ignore
        from selenium.common.exceptions import NoSuchElementException  # type: ignore

        sel = str(selector or "").strip()
        if sel:
            try:
                element = driver.find_element(By.CSS_SELECTOR, sel)
            except NoSuchElementException:
                return f"I couldn't find anything matching '{sel}' on the page."
            text = ""
            try:
                text = element.text or ""
            except Exception:
                text = ""
            if not text.strip():
                # Fall back to the textContent attribute for hidden/odd nodes.
                try:
                    text = element.get_attribute("textContent") or ""
                except Exception:
                    text = ""
            text = text.strip()
            if not text:
                return f"The element '{sel}' has no visible text."
            return _truncate(text)

        # Whole-page text via the body element.
        text = ""
        try:
            body = driver.find_element(By.TAG_NAME, "body")
            text = body.text or ""
        except Exception:
            text = ""
        if not text.strip():
            try:
                text = driver.execute_script(
                    "return document.body ? document.body.innerText : '';"
                ) or ""
            except Exception:
                text = ""
        text = text.strip()
        if not text:
            return "The page doesn't seem to have any readable text."
        return _truncate(text)
    except Exception as e:
        log.error("web_extract failed: %s", e)
        return "Sorry, I couldn't read the page text."


@tool(
    name="web_screenshot",
    description=(
        "Take a screenshot of the currently open web page and save it as a PNG. "
        "Optionally provide a save path; otherwise it's saved under the data "
        "screenshots folder. Open a page with web_open first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path for the PNG. If omitted, a timestamped "
                    "file is saved in the screenshots folder."
                ),
            }
        },
        "required": [],
    },
)
def web_screenshot(save_path=None):
    try:
        driver = _get_driver(create=False)
        if driver is None:
            return "No browser is open. Say open a web page first."

        path = _resolve_save_path(save_path)
        ok = False
        try:
            ok = bool(driver.save_screenshot(str(path)))
        except Exception as e:
            log.error("web_screenshot save failed: %s", e)
            ok = False

        if not ok or not path.exists():
            return "Sorry, I couldn't save the screenshot."
        return f"Saved a screenshot of the page to {path}."
    except Exception as e:
        log.error("web_screenshot failed: %s", e)
        return "Sorry, I couldn't take a screenshot of the page."


@tool(
    name="web_run_js",
    description=(
        "Run JavaScript in the currently open web page and report the value it "
        "returns. Use 'return ...' in the script to get a value back. Open a page "
        "with web_open first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "script": {
                "type": "string",
                "description": (
                    "JavaScript to execute, e.g. 'return document.title;' or "
                    "'window.scrollTo(0, document.body.scrollHeight);'."
                ),
            }
        },
        "required": ["script"],
    },
)
def web_run_js(script=None):
    try:
        code = str(script or "").strip()
        if not code:
            return "Please give me some JavaScript to run."

        driver = _get_driver(create=False)
        if driver is None:
            return "No browser is open. Say open a web page first."

        try:
            result = driver.execute_script(code)
        except Exception as e:
            log.error("web_run_js execution failed: %s", e)
            return f"The JavaScript failed: {e}"

        if result is None:
            return "Ran the JavaScript. It didn't return a value."
        return f"Ran the JavaScript. Result: {_truncate(str(result), 600)}"
    except Exception as e:
        log.error("web_run_js failed: %s", e)
        return "Sorry, I couldn't run that JavaScript."


@tool(
    name="web_close",
    description=(
        "Close the controlled Chrome browser opened for web automation and free "
        "its resources."
    ),
    parameters={"type": "object", "properties": {}},
)
def web_close():
    try:
        closed = _quit_driver()
        if closed:
            return "Closed the browser."
        return "There's no browser open to close."
    except Exception as e:
        log.error("web_close failed: %s", e)
        return "Sorry, I couldn't close the browser."


# --------------------------------------------------------------------------- #
# Autonomous browser AGENT  (perceive -> reason -> act -> repeat)
# --------------------------------------------------------------------------- #
def _agent_profile_dir() -> str:
    """A dedicated, persistent Chrome profile for automation (keeps logins)."""
    base = None
    try:
        if ctx.settings is not None:
            base = ctx.settings.DATA_DIR
    except Exception:  # noqa: BLE001
        base = None
    if base is None:
        base = Path(__file__).resolve().parent.parent / "data"
    d = Path(base) / "agent_chrome"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        pass
    return str(d)


# JS that numbers every visible interactive element and tags it with an index,
# returning a compact list the LLM can choose from.
_PERCEIVE_JS = r"""
const els = Array.from(document.querySelectorAll(
  'a,button,input,textarea,select,[role=button],[role=link],[role=checkbox],[role=radio],[onclick],[contenteditable=true]'));
const out = [];
for (const e of els) {
  const r = e.getBoundingClientRect();
  const vis = r.width > 1 && r.height > 1 && r.bottom > 0 && r.top < (window.innerHeight + 600);
  if (!vis) continue;
  const t = (e.innerText || e.value || e.placeholder || e.getAttribute('aria-label') || e.name || '').trim().replace(/\s+/g,' ').slice(0,90);
  e.setAttribute('data-nexus-idx', out.length);
  out.push({n: out.length, tag: e.tagName.toLowerCase(), type: (e.type||''), text: t});
}
return JSON.stringify(out);
"""


def _agent_decide(goal, url, page_text, elements, history):
    """Ask the LLM for the next action as JSON. Returns a dict."""
    router = getattr(ctx, "router", None)
    if router is None:
        return {"action": "done", "reason": "no reasoning model available"}
    sys_p = (
        "You are a careful web-browsing AGENT controlling a real browser to achieve a "
        "GOAL. Each turn you see the current URL, the visible page text, and a numbered "
        "list of interactive ELEMENTS. Decide the SINGLE next action. Respond with ONLY "
        "JSON (no prose): {\"action\":\"click|type|scroll|navigate|wait|done\","
        "\"n\":<element number for click/type>,\"text\":\"<text to type, or URL to "
        "navigate>\",\"reason\":\"<one short sentence>\"}. Use 'click' on the element "
        "number that moves toward the goal; 'type' to fill an input (give n + text); "
        "'scroll' to see more; 'navigate' with a URL in text; 'done' when the goal is "
        "achieved or truly blocked. Prefer the most direct path. Never invent element "
        "numbers that aren't listed."
    )
    hist = "\n".join(history[-6:])
    user_p = (
        f"GOAL: {goal}\n\nCURRENT URL: {url}\n\n"
        f"RECENT STEPS:\n{hist or '(none yet)'}\n\n"
        f"VISIBLE PAGE TEXT (truncated):\n{(page_text or '')[:2500]}\n\n"
        f"INTERACTIVE ELEMENTS:\n{json.dumps(elements)[:4000]}\n\n"
        "Return ONLY the JSON for the next action."
    )
    try:
        res = router.chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            task="complex", max_tokens=300, temperature=0.2,
        )
        raw = ((res or {}).get("content") or "").strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e != -1:
            return json.loads(raw[s:e + 1])
    except Exception as ex:  # noqa: BLE001
        log.debug("agent decide failed: %s", ex)
    return {"action": "scroll", "reason": "couldn't parse a decision; scrolling"}


def _agent_act(driver, action) -> str:
    """Execute one agent action. Returns a short description."""
    act = str(action.get("action") or "").lower()
    n = action.get("n")
    text = action.get("text") or ""
    try:
        if act == "click":
            driver.execute_script(
                "var e=document.querySelector('[data-nexus-idx=\"'+arguments[0]+'\"]');"
                "if(e){e.scrollIntoView({block:'center'});e.click();}", str(n))
            return f"clicked #{n}"
        if act == "type":
            driver.execute_script(
                "var e=document.querySelector('[data-nexus-idx=\"'+arguments[0]+'\"]');"
                "if(e){e.focus();e.value=arguments[1];"
                "e.dispatchEvent(new Event('input',{bubbles:true}));"
                "e.dispatchEvent(new Event('change',{bubbles:true}));}", str(n), text)
            return f"typed into #{n}"
        if act == "navigate" and text:
            driver.get(_normalise_url(text))
            return f"navigated to {text}"
        if act == "scroll":
            driver.execute_script("window.scrollBy(0, Math.round(window.innerHeight*0.85));")
            return "scrolled"
        if act == "wait":
            return "waited"
    except Exception as ex:  # noqa: BLE001
        log.debug("agent act %s failed: %s", act, ex)
        return f"{act} failed"
    return act or "no-op"


@tool(
    name="browser_agent",
    description=(
        "Autonomously DO a multi-step task in the web browser, like the Claude "
        "extension: NEXUS opens the page in its own logged-in automation browser, "
        "LOOKS at the page, decides the next action, clicks / types / scrolls, and "
        "repeats until the goal is done — then reports with screenshots to the phone. "
        "Use for 'open <url> and check it and report', 'go through this quiz/form and "
        "answer the questions', 'navigate this site and do X'. The automation browser "
        "keeps your logins (log in once on the laptop). It drives the on-screen "
        "browser, so the laptop is in use while it works. Best for browsing/checking/"
        "form-filling; very complex anti-bot sites may need tuning."
    ),
    parameters={
        "type": "object",
        "properties": {
            "goal": {"type": "string", "description": "What to accomplish in the browser."},
            "url": {"type": "string", "description": "Optional URL to start at."},
            "max_steps": {"type": "integer", "description": "Max actions before stopping (default 12)."},
        },
        "required": ["goal"],
    },
)
def browser_agent(goal, url=None, max_steps=12):
    try:
        goal = (goal or "").strip()
        if not goal:
            return "What should I do in the browser?"
        try:
            steps = max(2, min(30, int(max_steps or 12)))
        except Exception:  # noqa: BLE001
            steps = 12

        with _lock:
            driver = _get_driver(create=True)
            if driver is None:
                return _SETUP_MSG
            if url:
                try:
                    driver.get(_normalise_url(url)); time.sleep(2.5)
                except Exception as e:  # noqa: BLE001
                    log.debug("agent initial nav failed: %s", e)

            history, shots = [], []
            for i in range(1, steps + 1):
                try:
                    elements = json.loads(driver.execute_script(_PERCEIVE_JS) or "[]")
                except Exception:  # noqa: BLE001
                    elements = []
                try:
                    page_text = driver.execute_script("return document.body.innerText;") or ""
                except Exception:  # noqa: BLE001
                    page_text = ""
                try:
                    shot = _screens_dir() / f"agent_step_{i:02d}.png"
                    if driver.save_screenshot(str(shot)):
                        shots.append(shot)
                except Exception:  # noqa: BLE001
                    pass

                action = _agent_decide(goal, getattr(driver, "current_url", ""), page_text, elements, history)
                reason = str(action.get("reason") or "")[:120]
                if str(action.get("action")).lower() == "done":
                    history.append(f"{i}. done — {reason}")
                    break
                did = _agent_act(driver, action)
                history.append(f"{i}. {did} — {reason}")
                time.sleep(2.0)

        # Report: push a few screenshots + the step log to the phone.
        sent = 0
        try:
            from integrations import telegram_bot as tg
            b = tg.get_bot()
            if b and b.chat_id:
                for s in ([shots[-1]] if shots else []):
                    if b.send_photo(str(s), "browser_agent result"):
                        sent += 1
        except Exception as e:  # noqa: BLE001
            log.debug("agent photo push failed: %s", e)
        try:
            if shots:
                ctx.last_file = str(shots[-1])
        except Exception:  # noqa: BLE001
            pass
        log.info("browser_agent finished '%s' in %d step(s)", goal[:60], len(history))
        return ("🕹️ Browser agent finished:\n" + "\n".join(history[-12:]) +
                (f"\n\n(Final screenshot sent to your phone.)" if sent else
                 "\n\n(Screenshots saved in data/screenshots.)"))
    except Exception as e:  # noqa: BLE001
        log.error("browser_agent failed: %s", e)
        return "Sorry, the browser agent run failed."
