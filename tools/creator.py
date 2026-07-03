"""Creative artifact builder tools for NEXUS v5.

Three voice-friendly tools that turn a plain-language description into a real,
openable artifact on the user's Desktop, using the shared ``ctx.router`` to
generate code and Pillow to render images:

* ``build_website``     - asks the LLM for a COMPLETE single-file ``index.html``
  (inline CSS + JS, no external dependencies, modern/responsive) and writes it
  to ``<Desktop>/NEXUS_Sites/<slug>/index.html``, optionally opening it.
* ``build_desktop_app`` - asks the LLM for a COMPLETE single-file Python Tkinter
  app (stdlib only) and writes it to ``<Desktop>/NEXUS_Apps/<slug>.py``,
  optionally launching it with the project's interpreter.
* ``create_poster``     - renders a simple, robust poster PNG with Pillow (a
  colored gradient background plus a wrapped title/subtitle parsed from the
  description), saves it to the Desktop and opens it.

Every tool follows the NEXUS contract: keyword args matching its JSON-Schema
``parameters``, all work wrapped in try/except, returns a short spoken-friendly
string, and NEVER raises. Heavy/optional bits (Pillow, the router, subprocess)
are imported or accessed lazily so a problem in one tool can never break the
others or startup.
"""
from __future__ import annotations

import os
import re
import sys
import subprocess
from datetime import datetime
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _router():
    """Return the shared LLM router, or ``None`` if it isn't wired up yet."""
    router = getattr(ctx, "router", None)
    if router is None or not hasattr(router, "chat"):
        return None
    return router


def _desktop() -> Path:
    """Return the user's Desktop folder, falling back to the home dir."""
    home = Path(os.path.expanduser("~"))
    desktop = home / "Desktop"
    try:
        if desktop.is_dir():
            return desktop
    except Exception:  # noqa: BLE001
        pass
    return home


def _slugify(text: str, default: str = "untitled", max_len: int = 50) -> str:
    """Turn arbitrary text into a safe lowercase filename slug."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text or "")).strip("_").lower()
    slug = slug[:max_len].strip("_")
    return slug or default


def _name_or_desc(name, description, default: str) -> str:
    """Pick a slug source: an explicit name, else the first words of the desc."""
    if name and str(name).strip():
        return _slugify(name, default)
    # Fall back to the first handful of words of the description.
    words = re.findall(r"[A-Za-z0-9]+", str(description or ""))
    return _slugify("_".join(words[:6]), default)


# High-risk patterns that must NOT be auto-run in LLM-generated app source.
# A Tkinter app needs none of these; their presence means the reply drifted
# beyond the stdlib-GUI brief (or was prompt-injected) so we refuse to launch
# it automatically (we still write the file for the user to inspect/run).
_DANGER = re.compile(
    r"\b(os\.system|os\.popen|os\.remove|os\.unlink|subprocess|eval|exec|"
    r"compile|__import__|socket|shutil\.rmtree|requests|urllib|ctypes|pickle|"
    r"marshal)\b|open\s*\([^)]*['\"][wax]",
    re.IGNORECASE,
)


def _strip_code_fences(text: str) -> str:
    """Remove leading/trailing Markdown code fences from an LLM code reply.

    Handles ```html / ```python / ``` openers and the closing ``` and trims any
    stray prose the model may put before the first fence.
    """
    if not text:
        return ""
    s = str(text).strip()

    # If there's a fenced block anywhere, prefer the content of the first one.
    fence = re.search(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)```", s, re.DOTALL)
    if fence:
        inner = fence.group(1).strip()
        if inner:
            return inner

    # No matched pair: strip a leading opening fence line and a trailing fence.
    s = re.sub(r"^\s*```[a-zA-Z0-9_+-]*[ \t]*\n?", "", s)
    s = re.sub(r"\n?```[ \t]*$", "", s)
    return s.strip()


def _ask_router_for_code(system_prompt: str, user_prompt: str, max_tokens: int):
    """Ask the router (task='complex') for code; return stripped code or ''."""
    router = _router()
    if router is None:
        return None  # signal "no router" distinctly from "empty reply"
    try:
        reply = router.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            task="complex",
            temperature=0.5,
            max_tokens=max_tokens,
        )
    except Exception as e:  # noqa: BLE001
        log.error("creator: router.chat failed: %s", e)
        return ""
    reply = reply or {}
    content = reply.get("content") or ""
    return _strip_code_fences(content)


# --------------------------------------------------------------------------- #
# build_website  (template + structured content + real embedded images)
# --------------------------------------------------------------------------- #
# Premium dark template. __ACCENT__/__ACCENT2__ (hex, no #) and __HERO__
# (a css background value) are substituted per-site.
_SITE_CSS = """
:root{--accent:#__ACCENT__;--accent2:#__ACCENT2__}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:'Inter',system-ui,Segoe UI,sans-serif;background:#0b1020;color:#e7ecf5;line-height:1.7}
a{color:inherit;text-decoration:none}
h1,h2,h3,.brand{font-family:'Poppins',sans-serif;font-weight:700;line-height:1.15}
.wrap{max-width:1140px;margin:0 auto;padding:0 24px}
nav{position:sticky;top:0;z-index:50;backdrop-filter:blur(12px);background:rgba(11,16,32,.72);border-bottom:1px solid rgba(255,255,255,.06)}
nav .wrap{display:flex;align-items:center;justify-content:space-between;height:64px}
.brand{font-size:1.3rem;letter-spacing:.5px}
.brand span{color:var(--accent)}
nav ul{display:flex;gap:26px;list-style:none}
nav ul a{color:#aab3c7;font-size:.95rem;transition:.2s}
nav ul a:hover{color:#fff}
@media(max-width:640px){nav ul{display:none}}
.hero{position:relative;min-height:92vh;display:flex;align-items:center;overflow:hidden}
.hero::before{content:'';position:absolute;inset:0;background:linear-gradient(120deg,rgba(11,16,32,.94),rgba(11,16,32,.5)),__HERO__;background-size:cover;background-position:center}
.hero-inner{position:relative;display:grid;grid-template-columns:1.45fr .8fr;gap:40px;align-items:center;width:100%}
@media(max-width:820px){.hero-inner{grid-template-columns:1fr;text-align:center}}
.eyebrow{color:var(--accent);font-weight:600;letter-spacing:3px;text-transform:uppercase;font-size:.8rem;margin-bottom:14px}
.hero h1{font-size:clamp(2.4rem,6vw,4.3rem);margin-bottom:12px}
.hero h1 span{background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.hero .role{font-size:1.3rem;color:#c7d0e3;margin-bottom:10px;font-weight:600}
.hero .tag{font-size:1.06rem;color:#9aa6bf;max-width:560px;margin-bottom:28px}
@media(max-width:820px){.hero .tag{margin:0 auto 28px}}
.btns{display:flex;gap:14px;flex-wrap:wrap}
@media(max-width:820px){.btns{justify-content:center}}
.btn{padding:13px 28px;border-radius:40px;font-weight:600;transition:.25s}
.btn.primary{background:linear-gradient(90deg,var(--accent),var(--accent2));color:#0b1020;box-shadow:0 12px 32px -10px var(--accent)}
.btn.primary:hover{transform:translateY(-3px)}
.btn.ghost{border:1px solid rgba(255,255,255,.22);color:#e7ecf5}
.btn.ghost:hover{border-color:var(--accent);color:var(--accent)}
.avatar{justify-self:center;width:230px;height:230px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-family:'Poppins';font-weight:800;font-size:5rem;color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 24px 60px -16px var(--accent);border:6px solid rgba(255,255,255,.08)}
@media(max-width:820px){.avatar{width:140px;height:140px;font-size:3rem;margin:0 auto}}
section{padding:96px 0}
.sec-title{font-size:2.1rem;margin-bottom:10px;text-align:center}
.sec-title span{color:var(--accent)}
.lead{max-width:760px;margin:0 auto;text-align:center;color:#aab3c7;font-size:1.08rem}
.chips{display:flex;flex-wrap:wrap;gap:12px;justify-content:center;margin-top:34px}
.chip{padding:10px 20px;border-radius:30px;background:#131a2e;border:1px solid rgba(255,255,255,.07);color:#cdd5e6;font-weight:500;transition:.2s}
.chip:hover{border-color:var(--accent);color:#fff;transform:translateY(-2px)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:26px;margin-top:46px}
.card{background:#131a2e;border:1px solid rgba(255,255,255,.06);border-radius:18px;overflow:hidden;opacity:0;transform:translateY(26px);transition:opacity .6s,transform .6s,box-shadow .3s,border-color .3s}
.card.show{opacity:1;transform:none}
.card:hover{border-color:var(--accent);box-shadow:0 24px 50px -20px rgba(0,0,0,.7);transform:translateY(-6px)}
.card .ph{height:190px;background-size:cover;background-position:center}
.card .b{padding:22px}
.card h3{font-size:1.25rem;margin-bottom:8px}
.card p{color:#9aa6bf;font-size:.96rem;margin-bottom:14px}
.tags{display:flex;gap:8px;flex-wrap:wrap}
.tag-pill{font-size:.72rem;padding:5px 12px;border-radius:20px;background:rgba(255,255,255,.06);color:var(--accent);font-weight:600;letter-spacing:.4px}
.contact{max-width:620px}
form{display:grid;gap:16px;margin-top:34px}
input,textarea{width:100%;padding:15px 18px;border-radius:12px;background:#131a2e;border:1px solid rgba(255,255,255,.1);color:#e7ecf5;font-family:inherit;font-size:1rem}
input:focus,textarea:focus{outline:none;border-color:var(--accent)}
.send{padding:15px;border:0;border-radius:12px;background:linear-gradient(90deg,var(--accent),var(--accent2));color:#0b1020;font-weight:700;font-size:1rem;cursor:pointer;transition:.25s}
.send:hover{transform:translateY(-2px)}
.socials{display:flex;gap:18px;justify-content:center;margin-top:30px}
.socials a{width:50px;height:50px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:1.3rem;background:#131a2e;border:1px solid rgba(255,255,255,.08);transition:.25s}
.socials a:hover{border-color:var(--accent);transform:translateY(-4px)}
footer{text-align:center;padding:40px 0;color:#6b7488;border-top:1px solid rgba(255,255,255,.06)}
"""


def _esc(t) -> str:
    return (str(t if t is not None else "")
            .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _extract_json(text):
    """Pull the first JSON object out of an LLM reply."""
    import json
    if not text:
        return None
    s = str(text).strip()
    m = re.search(r"```[a-zA-Z0-9]*\s*(.*?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    a, b = s.find("{"), s.rfind("}")
    if a != -1 and b != -1 and b > a:
        s = s[a:b + 1]
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        return None


def _norm_hex(v, default="6C5CE7") -> str:
    s = re.sub(r"[^0-9a-fA-F]", "", str(v or ""))
    return s if len(s) == 6 else default


def _mix_hex(hexs: str, t: float = 0.4) -> str:
    """Lighten a hex colour toward white by fraction t (for the gradient pair)."""
    try:
        r = int(hexs[0:2], 16); g = int(hexs[2:4], 16); b = int(hexs[4:6], 16)
        r = int(r + (255 - r) * t); g = int(g + (255 - g) * t); b = int(b + (255 - b) * t)
        return "%02X%02X%02X" % (r, g, b)
    except Exception:  # noqa: BLE001
        return hexs


def _design_site_content(description: str) -> dict:
    """Ask the LLM to STRUCTURE the site content as JSON (not write HTML)."""
    system = (
        "You design the CONTENT for a polished single-page website. Reply with "
        "ONLY valid JSON (no prose, no code fences) of this shape:\n"
        '{"brand":"site or person name","headline":"role or short headline",'
        '"tagline":"one engaging sentence","about_heading":"About",'
        '"about":"2-3 sentence paragraph","features_heading":"Skills",'
        '"features":["short item","short item"],"cards_heading":"Projects",'
        '"cards":[{"title":"","desc":"1-2 sentences","tags":["",""],'
        '"img_query":"vivid 3-6 word image prompt"}],'
        '"contact_heading":"Get in Touch","contact_note":"one short line",'
        '"email":"you@email.com","socials":[{"label":"GitHub","icon":"\\ud83d\\udc19","url":"#"},'
        '{"label":"LinkedIn","icon":"\\ud83d\\udcbc","url":"#"}],'
        '"accent":"6-hex colour (no #) fitting the theme",'
        '"hero_query":"vivid 3-6 word image prompt for the hero background"}\n'
        "Rules: 4-6 features, 3-6 cards. Keep it professional and tasteful. Do NOT "
        "invent personal facts (no pets, fake companies, fake phone numbers or "
        "real-looking emails). Use editable placeholders for contact (email "
        "'you@email.com', every social 'url':'#'). Sample projects/items should be "
        "realistic for the topic and clearly generic. Pick an accent colour that "
        "suits the topic. Reply with ONLY the JSON."
    )
    user = f"Website request: {description}\n\nReturn ONLY the JSON."
    raw = _ask_router_for_code(system, user, max_tokens=2200)
    data = _extract_json(raw) if raw else None
    if isinstance(data, dict) and (data.get("brand") or data.get("headline")):
        return data
    # Minimal but tasteful fallback so we ALWAYS produce a good site.
    return {
        "brand": (description.split() or ["My Site"])[0].title(),
        "headline": "Welcome",
        "tagline": description[:140] or "A clean, modern website.",
        "about_heading": "About", "about": description[:400],
        "features_heading": "Highlights", "features": [],
        "cards_heading": "Showcase", "cards": [],
        "contact_heading": "Get in Touch", "contact_note": "Let's connect.",
        "email": "you@email.com",
        "socials": [{"label": "GitHub", "icon": "\U0001F419", "url": "#"}],
        "accent": "6C5CE7", "hero_query": description[:60] or "abstract gradient",
    }


def _site_html(d: dict, hero_uri, card_uris) -> str:
    """Assemble a premium dark single-page site from structured content."""
    accent = _norm_hex(d.get("accent"), "6C5CE7")
    accent2 = _mix_hex(accent, 0.42)
    brand = _esc(d.get("brand") or "Portfolio")
    initials = "".join(w[0] for w in re.findall(r"[A-Za-z0-9]+", brand)[:2]).upper() or "N"
    hero_css = (f"url('{hero_uri}')" if hero_uri
                else f"linear-gradient(135deg,#{accent},#{accent2})")

    # nav links + sections we actually have
    features = [f for f in (d.get("features") or []) if str(f).strip()][:8]
    cards = [c for c in (d.get("cards") or []) if isinstance(c, dict)][:6]
    socials = [s for s in (d.get("socials") or []) if isinstance(s, dict)][:5]

    nav = ['<li><a href="#about">About</a></li>']
    if features:
        nav.append('<li><a href="#features">' + _esc(d.get("features_heading") or "Skills") + '</a></li>')
    if cards:
        nav.append('<li><a href="#work">' + _esc(d.get("cards_heading") or "Work") + '</a></li>')
    nav.append('<li><a href="#contact">Contact</a></li>')

    chips = "".join('<span class="chip">' + _esc(f) + '</span>' for f in features)

    card_html = []
    for i, c in enumerate(cards):
        uri = card_uris[i] if i < len(card_uris) else None
        ph = (f'style="background-image:url(\'{uri}\')"' if uri
              else f'style="background:linear-gradient(135deg,#{accent},#{accent2})"')
        tags = "".join('<span class="tag-pill">' + _esc(t) + '</span>'
                       for t in (c.get("tags") or [])[:4] if str(t).strip())
        card_html.append(
            '<article class="card"><div class="ph" ' + ph + '></div>'
            '<div class="b"><h3>' + _esc(c.get("title") or "Project") + '</h3>'
            '<p>' + _esc(c.get("desc") or "") + '</p>'
            '<div class="tags">' + tags + '</div></div></article>'
        )

    social_html = "".join(
        '<a href="' + _esc(s.get("url") or "#") + '" target="_blank" rel="noopener" '
        'title="' + _esc(s.get("label") or "") + '">' + _esc(s.get("icon") or "🔗") + '</a>'
        for s in socials
    )

    features_sec = ""
    if features:
        features_sec = (
            '<section id="features"><div class="wrap">'
            '<h2 class="sec-title">' + _esc(d.get("features_heading") or "Skills") + '</h2>'
            '<div class="chips">' + chips + '</div></div></section>'
        )
    work_sec = ""
    if cards:
        work_sec = (
            '<section id="work"><div class="wrap">'
            '<h2 class="sec-title">' + _esc(d.get("cards_heading") or "Work") + '</h2>'
            '<div class="grid">' + "".join(card_html) + '</div></div></section>'
        )

    css = _SITE_CSS.replace("__ACCENT__", accent).replace("__ACCENT2__", accent2) \
                   .replace("__HERO__", hero_css)

    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>" + brand + "</title>"
        "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\">"
        "<link href=\"https://fonts.googleapis.com/css2?family=Poppins:wght@600;700;800"
        "&family=Inter:wght@400;500;600&display=swap\" rel=\"stylesheet\">"
        "<style>" + css + "</style></head><body>"
        "<nav><div class=\"wrap\"><a class=\"brand\" href=\"#\">" + brand[:1] +
        "<span>" + brand[1:] + "</span></a><ul>" + "".join(nav) + "</ul></div></nav>"
        # hero
        "<header class=\"hero\"><div class=\"wrap hero-inner\"><div>"
        "<div class=\"eyebrow\">" + _esc(d.get("headline") or "") + "</div>"
        "<h1>Hi, I'm <span>" + brand + "</span></h1>"
        "<div class=\"role\">" + _esc(d.get("headline") or "") + "</div>"
        "<p class=\"tag\">" + _esc(d.get("tagline") or "") + "</p>"
        "<div class=\"btns\"><a class=\"btn primary\" href=\"#work\">View Work</a>"
        "<a class=\"btn ghost\" href=\"#contact\">Contact</a></div></div>"
        "<div class=\"avatar\">" + initials + "</div></div></header>"
        # about
        "<section id=\"about\"><div class=\"wrap\">"
        "<h2 class=\"sec-title\">" + _esc(d.get("about_heading") or "About") + "</h2>"
        "<p class=\"lead\">" + _esc(d.get("about") or "") + "</p></div></section>"
        + features_sec + work_sec +
        # contact
        "<section id=\"contact\"><div class=\"wrap contact\">"
        "<h2 class=\"sec-title\">" + _esc(d.get("contact_heading") or "Get in Touch") + "</h2>"
        "<p class=\"lead\">" + _esc(d.get("contact_note") or "") + "</p>"
        "<form onsubmit=\"event.preventDefault();this.reset();alert('Thanks! (demo form)');\">"
        "<input type=\"text\" placeholder=\"Your name\" required>"
        "<input type=\"email\" placeholder=\"" + _esc(d.get("email") or "you@email.com") + "\" required>"
        "<textarea rows=\"4\" placeholder=\"Your message\" required></textarea>"
        "<button class=\"send\" type=\"submit\">Send Message</button></form>"
        "<div class=\"socials\">" + social_html + "</div></div></section>"
        "<footer>© " + brand + " · Built with NEXUS</footer>"
        "<script>"
        "var io=new IntersectionObserver(function(es){es.forEach(function(e){"
        "if(e.isIntersecting){e.target.classList.add('show');io.unobserve(e.target);}});},"
        "{threshold:.15});document.querySelectorAll('.card').forEach(function(c){io.observe(c);});"
        "</script></body></html>"
    )


@tool(
    name="build_website",
    description=(
        "FALLBACK only: have NEXUS itself instantly generate a single-file website "
        "(premium template + AI images) under Desktop/NEXUS_Sites/ and open it. For "
        "coding/website project requests PREFER `code_with_claude` (VS Code + Claude "
        "extension). Use this ONLY when the user explicitly wants NEXUS to make a "
        "quick site directly itself, or the Claude Code extension is unavailable."
    ),
    parameters={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "What the website should be about / contain, in "
                "plain language.",
            },
            "name": {
                "type": "string",
                "description": "Optional short name for the site folder. If "
                "omitted, a name is derived from the description.",
            },
            "open_after": {
                "type": "boolean",
                "description": "Open the finished site in the browser. Default true.",
            },
        },
        "required": ["description"],
    },
)
def build_website(description, name=None, open_after=True):
    try:
        description = (description or "").strip()
        if not description:
            return "Please tell me what the website should be about."

        if _router() is None:
            return "I can't build a website right now; my AI router isn't available."

        d = _design_site_content(description)

        # Fetch real images (hero + per-card), embedded as base64 for permanence.
        hero_uri, card_uris = None, []
        cards = [c for c in (d.get("cards") or []) if isinstance(c, dict)][:6]
        try:
            from core import visuals  # lazy
            prompts = [((d.get("hero_query") or description) +
                        ", modern abstract, cinematic, dramatic lighting", 1600, 900)]
            for c in cards:
                q = (c.get("img_query") or c.get("title") or description)
                prompts.append((str(q) + ", professional, clean", 800, 600))
            uris = visuals.fetch_many(prompts)
            if uris:
                hero_uri = uris[0]
                card_uris = uris[1:]
        except Exception as e:  # noqa: BLE001
            log.debug("build_website: image fetch failed: %s", e)

        html = _site_html(d, hero_uri, card_uris)

        slug = _name_or_desc(name, description, "website")
        site_dir = nexus_dir("Sites") / slug
        site_dir.mkdir(parents=True, exist_ok=True)
        index_path = site_dir / "index.html"
        index_path.write_text(html, encoding="utf-8")
        # Remember it so a follow-up "preview/send it" (incl. mobile preview-back)
        # finds the real file.
        try:
            ctx.last_file = str(index_path)
        except Exception:  # noqa: BLE001
            pass

        opened = False
        if open_after:
            try:
                os.startfile(str(index_path))  # type: ignore[attr-defined]
                opened = True
            except Exception as e:  # noqa: BLE001
                log.warning("build_website: could not open file: %s", e)

        tail = " I've opened it in your browser." if opened else ""
        return f"Your website '{d.get('brand') or slug}' is ready at {index_path}.{tail}"
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("build_website failed: %s", e)
        return "Sorry, I couldn't build that website."


# --------------------------------------------------------------------------- #
# build_desktop_app
# --------------------------------------------------------------------------- #
@tool(
    name="build_desktop_app",
    description=(
        "FALLBACK only: have NEXUS itself generate a single-file Python Tkinter "
        "desktop app under Desktop/NEXUS_Apps/ and optionally launch it. For coding "
        "project requests PREFER `code_with_claude` (VS Code + Claude extension). "
        "Use this ONLY when the user explicitly wants a quick standalone Tkinter app "
        "made directly by NEXUS, or the Claude Code extension is unavailable."
    ),
    parameters={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "What the desktop app should do, in plain language.",
            },
            "name": {
                "type": "string",
                "description": "Optional short name for the .py file. If omitted, "
                "a name is derived from the description.",
            },
            "run": {
                "type": "boolean",
                "description": "Launch the app after creating it. Default false.",
            },
        },
        "required": ["description"],
    },
)
def build_desktop_app(description, name=None, run=False):
    try:
        description = (description or "").strip()
        if not description:
            return "Please tell me what the app should do."

        system_prompt = (
            "You are an expert Python desktop application developer. Produce a "
            "COMPLETE, single-file Python program that builds a GUI desktop app "
            "for the request. Requirements:\n"
            "- Use ONLY the Python standard library (tkinter, tkinter.ttk, "
            "tkinter.messagebox, math, json, time, random, etc.). NO third-party "
            "packages and NO external files, downloads, or assets.\n"
            "- It must be a polished, usable, self-contained Tkinter app with a "
            "clean layout, sensible window title and size, and basic error "
            "handling.\n"
            "- It must run on Windows by simply executing the file, and must end "
            "with a standard `if __name__ == \"__main__\":` block that starts the "
            "Tk mainloop.\n"
            "- Output ONLY the raw Python source code. Do NOT include any "
            "explanation or Markdown code fences."
        )
        user_prompt = (
            f"Build a complete single-file Tkinter desktop app for this "
            f"request:\n\n{description}\n\n"
            "Return only the full Python source."
        )

        code = _ask_router_for_code(system_prompt, user_prompt, max_tokens=4000)
        if code is None:
            return "I can't build a desktop app right now; my AI router isn't available."
        if not code or ("import" not in code and "def " not in code):
            return "Sorry, I couldn't generate the app code. Please try again."

        slug = _name_or_desc(name, description, "app")
        apps_dir = nexus_dir("Apps")
        apps_dir.mkdir(parents=True, exist_ok=True)
        app_path = apps_dir / f"{slug}.py"
        app_path.write_text(code, encoding="utf-8")

        # The generated source is UNTRUSTED. Always write it, but refuse to
        # auto-launch it if it contains high-risk patterns (a Tkinter app needs
        # none of them). The file is still there for the user to open and run.
        risky = bool(_DANGER.search(code))
        safety_note = ""
        if run and risky:
            run = False
            safety_note = (" I did NOT auto-run it because it contains "
                           "potentially unsafe code — open it and run it "
                           "yourself if you trust it.")

        launched = False
        if run:
            try:
                # Non-blocking launch with the project's own interpreter.
                creationflags = 0
                if os.name == "nt":
                    # Detach so the GUI app outlives this call cleanly.
                    creationflags = getattr(subprocess, "DETACHED_PROCESS", 0)
                subprocess.Popen(
                    [sys.executable, str(app_path)],
                    cwd=str(apps_dir),
                    creationflags=creationflags,
                )
                launched = True
            except Exception as e:  # noqa: BLE001
                log.warning("build_desktop_app: could not launch app: %s", e)

        tail = " I've launched it for you." if launched else ""
        return f"Your desktop app is ready at {app_path}.{tail}{safety_note}"
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("build_desktop_app failed: %s", e)
        return "Sorry, I couldn't build that desktop app."


# --------------------------------------------------------------------------- #
# create_poster
# --------------------------------------------------------------------------- #
# A small rotating palette of pleasant background gradients (top, bottom) RGB.
_POSTER_PALETTES = [
    ((37, 38, 89), (16, 16, 48)),     # deep indigo
    ((123, 31, 62), (40, 12, 30)),    # wine
    ((13, 71, 82), (8, 35, 45)),      # teal
    ((90, 45, 12), (40, 22, 8)),      # burnt orange
    ((28, 64, 36), (12, 32, 20)),     # forest
    ((60, 24, 80), (24, 10, 40)),     # purple
]


def _load_font(size: int):
    """Load a TrueType font at ``size``, falling back to the PIL default."""
    from PIL import ImageFont  # lazy

    # Try a few common Windows fonts; fall back gracefully.
    for candidate in ("segoeuib.ttf", "arialbd.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:  # noqa: BLE001
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # noqa: BLE001
        return None


def _text_width(draw, text: str, font) -> int:
    """Measure rendered text width, tolerant of old/new Pillow APIs."""
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0]
    except Exception:  # noqa: BLE001
        try:
            return int(draw.textlength(text, font=font))
        except Exception:  # noqa: BLE001
            return len(text) * max(1, getattr(font, "size", 10) // 2)


def _wrap(draw, text: str, font, max_width: int) -> list:
    """Greedy word-wrap ``text`` to fit within ``max_width`` pixels."""
    words = str(text).split()
    if not words:
        return []
    lines, cur = [], words[0]
    for word in words[1:]:
        trial = f"{cur} {word}"
        if _text_width(draw, trial, font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _split_title_subtitle(description: str):
    """Derive a (title, subtitle) pair from the description text."""
    desc = (description or "").strip()
    # Prefer an explicit separator the user might use.
    for sep in (" - ", " — ", " : ", ": ", " | ", "\n"):
        if sep in desc:
            head, tail = desc.split(sep, 1)
            return head.strip()[:80], tail.strip()[:160]
    # Otherwise: first sentence as title, the rest as subtitle.
    parts = re.split(r"(?<=[.!?])\s+", desc, maxsplit=1)
    if len(parts) == 2 and parts[0]:
        return parts[0].strip()[:80], parts[1].strip()[:160]
    # Short text: it's all the title.
    return desc[:80] or "NEXUS Poster", ""


@tool(
    name="create_poster",
    description=(
        "Create a simple, good-looking poster image (PNG) from a description. "
        "NEXUS draws a colored gradient background with the wrapped title and "
        "subtitle text, saves it to the Desktop, and opens it. Use for requests "
        "like 'make a poster for our movie night this Friday at 8pm'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "The poster text/idea. Use ' - ' or ':' to split "
                "the headline from a subtitle if you like.",
            },
            "save_path": {
                "type": "string",
                "description": "Optional full path (including .png) to save to. "
                "Defaults to a timestamped file on the Desktop.",
            },
        },
        "required": ["description"],
    },
)
def create_poster(description, save_path=None):
    try:
        description = (description or "").strip()
        if not description:
            return "Please tell me what the poster should say."

        # Lazy import so a missing Pillow only disables this one tool.
        try:
            from PIL import Image, ImageDraw
        except Exception as e:  # noqa: BLE001
            log.error("create_poster: Pillow unavailable: %s", e)
            return "I can't make posters right now; the image library isn't available."

        W, H = 1080, 1350  # portrait poster (4:5)
        margin = 90

        # Pick a palette deterministically from the text so it's stable-ish.
        palette = _POSTER_PALETTES[sum(map(ord, description)) % len(_POSTER_PALETTES)]
        top, bottom = palette

        # Vertical gradient background.
        img = Image.new("RGB", (W, H), top)
        draw = ImageDraw.Draw(img)
        for y in range(H):
            t = y / max(1, H - 1)
            r = int(top[0] + (bottom[0] - top[0]) * t)
            g = int(top[1] + (bottom[1] - top[1]) * t)
            b = int(top[2] + (bottom[2] - top[2]) * t)
            draw.line([(0, y), (W, y)], fill=(r, g, b))

        # A subtle accent bar near the top.
        draw.rectangle([margin, margin, margin + 140, margin + 14],
                       fill=(255, 255, 255))

        title, subtitle = _split_title_subtitle(description)
        max_text_w = W - 2 * margin

        # Title: shrink the font until it wraps into at most ~5 lines.
        title_font = None
        title_lines = []
        for size in (130, 112, 96, 80, 66, 54, 44):
            f = _load_font(size)
            if f is None:
                continue
            lines = _wrap(draw, title, f, max_text_w)
            if len(lines) <= 5:
                title_font, title_lines = f, lines
                break
        if title_font is None:
            title_font = _load_font(48) or ImageDraw.ImageDraw(img).getfont()
            title_lines = _wrap(draw, title, title_font, max_text_w) or [title]

        sub_font = _load_font(46)
        sub_lines = _wrap(draw, subtitle, sub_font, max_text_w) if subtitle else []

        # Compute total text block height to center it vertically.
        def _line_h(font, sample="Ag"):
            try:
                bb = draw.textbbox((0, 0), sample, font=font)
                return (bb[3] - bb[1]) + 18
            except Exception:  # noqa: BLE001
                return getattr(font, "size", 40) + 18

        title_lh = _line_h(title_font)
        sub_lh = _line_h(sub_font) if sub_lines else 0
        block_h = len(title_lines) * title_lh + (40 if sub_lines else 0) \
            + len(sub_lines) * sub_lh
        y = max(margin + 60, (H - block_h) // 2)

        # Draw the title (centered).
        for line in title_lines:
            w = _text_width(draw, line, title_font)
            draw.text(((W - w) // 2, y), line, font=title_font,
                      fill=(255, 255, 255))
            y += title_lh

        if sub_lines:
            y += 40
            for line in sub_lines:
                w = _text_width(draw, line, sub_font)
                draw.text(((W - w) // 2, y), line, font=sub_font,
                          fill=(220, 220, 230))
                y += sub_lh

        # Small footer credit.
        footer = "Made with NEXUS"
        ff = _load_font(30)
        fw = _text_width(draw, footer, ff)
        draw.text(((W - fw) // 2, H - margin), footer, font=ff,
                  fill=(180, 180, 195))

        # Resolve the output path.
        if save_path and str(save_path).strip():
            out = Path(os.path.expandvars(os.path.expanduser(str(save_path).strip())))
            if out.suffix.lower() != ".png":
                out = out.with_suffix(".png")
            out.parent.mkdir(parents=True, exist_ok=True)
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            slug = _slugify(title, "poster", 30)
            out = nexus_dir("Posters") / f"NEXUS_Poster_{slug}_{stamp}.png"

        img.save(str(out), "PNG")

        opened = False
        try:
            os.startfile(str(out))  # type: ignore[attr-defined]
            opened = True
        except Exception as e:  # noqa: BLE001
            log.warning("create_poster: could not open file: %s", e)

        tail = " I've opened it for you." if opened else ""
        return f"Your poster is saved at {out}.{tail}"
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("create_poster failed: %s", e)
        return "Sorry, I couldn't create that poster."
