"""Document creation & reading tools for NEXUS v5.

A self-contained "office" toolkit that lets NEXUS author and read the common
desktop document formats:

* ``create_pdf``         - render markdown/plain text to a PDF (reportlab).
* ``read_pdf``           - extract text + page count from a PDF (pypdf).
* ``create_word``        - build a .docx with headings/bullets (python-docx).
* ``create_excel``       - build a .xlsx sheet from rows/dicts/CSV (openpyxl).
* ``create_powerpoint``  - build a .pptx deck from a slide spec (python-pptx).
* ``read_document``      - read .pdf / .docx / .txt / .md and return the text.

Design notes
------------
* Every heavy/optional library (reportlab, pypdf, python-docx, openpyxl,
  python-pptx, markdown) is imported LAZILY inside the function that needs it,
  so a missing dependency only disables that one tool and never breaks startup.
* The default save directory is the user's Desktop
  (``~/Desktop``); if that does not exist we fall back to ``data/documents/``
  under the project data dir.
* After a file is created it is opened with ``os.startfile`` (best-effort,
  guarded) and the absolute path is returned to the caller.
* Every tool follows the NEXUS tool contract: keyword args matching its
  JSON-Schema ``properties``, all work wrapped in try/except, returns a short
  spoken-friendly string, and NEVER raises.
"""
from __future__ import annotations

import csv
import io
import os
import re
from datetime import datetime
from pathlib import Path

from core.registry import tool
from core.context import ctx  # noqa: F401  (part of the tool contract)
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)

# Cap how much text we return / read aloud so a huge document doesn't flood the
# voice channel or context window.
_MAX_READ_CHARS = 1500


# --------------------------------------------------------------------------- #
# Path / filesystem helpers
# --------------------------------------------------------------------------- #
def _desktop_dir() -> Path | None:
    """Return the user's Desktop directory if it exists, else None."""
    try:
        desktop = Path(os.path.expanduser("~")) / "Desktop"
        if desktop.is_dir():
            return desktop
    except Exception:
        pass
    return None


def _fallback_dir() -> Path:
    """Resolve (and create) the ``data/documents`` fallback directory."""
    base = None
    try:
        if ctx.settings is not None:
            base = ctx.settings.DATA_DIR  # type: ignore[union-attr]
    except Exception:
        base = None
    if base is None:
        try:
            from config.settings import settings as _s
            base = _s.DATA_DIR
        except Exception:
            base = Path(__file__).resolve().parent.parent / "data"
    target = Path(base) / "documents"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.warning("Could not create documents dir %s: %s", target, e)
    return target


def _default_dir() -> Path:
    """Default save directory: Desktop\\NEXUS\\Documents (organized, not scattered)."""
    try:
        return nexus_dir("Documents")
    except Exception:  # noqa: BLE001
        return _desktop_dir() or _fallback_dir()


def _slugify(text: str, max_len: int = 50) -> str:
    """Turn a title into a short, filesystem-safe slug for the file name."""
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text:
        text = "document"
    return text[:max_len].strip("_") or "document"


def _resolve_save_path(save_path, title: str, suffix: str) -> Path:
    """Turn an optional user-supplied path into a concrete typed Path.

    * If ``save_path`` is given and absolute, it is used (suffix normalised).
    * If given but relative, only its file name is used, placed in the default
      save directory.
    * If omitted, a ``<slug>_<timestamp><suffix>`` name is created in the
      default save directory.
    """
    suffix = suffix if suffix.startswith(".") else "." + suffix
    if save_path and str(save_path).strip():
        p = Path(str(save_path).strip()).expanduser()
        if not p.is_absolute():
            p = _default_dir() / p.name
        if p.suffix.lower() != suffix.lower():
            p = p.with_suffix(suffix)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _default_dir() / f"{_slugify(title)}_{stamp}{suffix}"


def _open_file(path: Path) -> None:
    """Best-effort open of a saved file with the OS default application."""
    # Remember it as the most-recently-produced file so a follow-up like
    # "send that PDF to Mom" / "open it" can find the real path.
    try:
        from core.context import ctx
        ctx.last_file = str(path)
    except Exception:
        pass
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
        return
    except Exception as e:
        log.debug("os.startfile failed for %s: %s", path, e)
    try:
        import webbrowser
        webbrowser.open(path.as_uri())
    except Exception as e:
        log.debug("webbrowser open failed for %s: %s", path, e)


def _clip(text, limit: int = _MAX_READ_CHARS) -> str:
    """Trim an overly long string for spoken/contextual return."""
    text = "" if text is None else str(text)
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ...[truncated]"


# --------------------------------------------------------------------------- #
# Content parsing helpers
# --------------------------------------------------------------------------- #
def _md_to_blocks(content: str) -> list[tuple[str, str]]:
    """Parse markdown/plain text into a flat list of (kind, text) blocks.

    ``kind`` is one of: ``h1``, ``h2``, ``h3``, ``bullet``, ``para``. This is a
    deliberately small, dependency-free parser that handles the common cases
    (ATX headings ``#``/``##``/``###`` and ``-``/``*``/``+`` bullets). When the
    optional ``markdown`` library is available we still use this line-based pass
    because it gives us clean structure for reportlab/docx flowables; ``markdown``
    is only used opportunistically to strip inline emphasis markers.
    """
    content = content or ""
    # Opportunistically use the markdown lib to normalise inline emphasis to
    # plain text-ish HTML, then strip tags. If it's missing, we just keep the
    # raw line text (which is already perfectly readable).
    blocks: list[tuple[str, str]] = []
    for raw in content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            blocks.append(("blank", ""))
            continue
        # Headings (### before ## before #).
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = min(len(m.group(1)), 3)
            blocks.append((f"h{level}", _strip_inline(m.group(2).strip())))
            continue
        # Bullets: -, *, + followed by space.
        m = re.match(r"^[-*+]\s+(.*)$", stripped)
        if m:
            blocks.append(("bullet", _strip_inline(m.group(1).strip())))
            continue
        # Numbered list items: "1. text" -> treat as bullet.
        m = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if m:
            blocks.append(("bullet", _strip_inline(m.group(1).strip())))
            continue
        blocks.append(("para", _strip_inline(stripped)))
    return blocks


def _strip_inline(text: str) -> str:
    """Strip common inline markdown emphasis markers for plain rendering."""
    if not text:
        return ""
    # Bold/italic markers and inline code backticks.
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    # Links: [label](url) -> label (url)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1 (\2)", text)
    return text


def _xml_escape(text: str) -> str:
    """Escape a string for use inside a reportlab Paragraph (mini-XML)."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _html_escape(text) -> str:
    """Escape a string for safe insertion into HTML text content/attributes."""
    return (
        str("" if text is None else text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# --------------------------------------------------------------------------- #
# LLM / HTML rendering helpers (for the BEAUTIFUL Chrome-rendered documents)
# --------------------------------------------------------------------------- #
def _strip_code_fences(text: str) -> str:
    """Remove a leading/trailing ``` ... ``` fence (and any language tag)."""
    if not text:
        return ""
    t = text.strip()
    if t.startswith("```"):
        # Drop the opening fence line (``` or ```html / ```json etc.).
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1 :]
        else:
            t = t[3:]
        # Drop a trailing fence.
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _extract_first_json(text: str):
    """Best-effort: parse JSON from an LLM reply (handles fences / stray text)."""
    import json

    if not text:
        return None
    cleaned = _strip_code_fences(text)
    # Try a straight parse first.
    for candidate in (cleaned, text):
        try:
            return json.loads(candidate)
        except Exception:  # noqa: BLE001
            pass
    # Fall back to slicing out the outermost {...} object.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            return json.loads(snippet)
        except Exception:  # noqa: BLE001
            return None
    return None


def _router_chat(messages: list[dict], *, max_tokens: int = 4000,
                 temperature: float = 0.6) -> str:
    """Call ctx.router.chat for a 'complex' task and return the content string.

    Returns '' on any failure (missing router, provider error, empty reply).
    """
    router = getattr(ctx, "router", None)
    if router is None:
        return ""
    try:
        result = router.chat(
            messages=messages,
            task="complex",
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("router.chat failed: %s", e)
        return ""
    content = (result or {}).get("content") or ""
    return content.strip()


def _md_to_html(content: str) -> str:
    """Convert markdown/plain text to a clean HTML fragment (no LLM needed).

    Dependency-free: reuses ``_md_to_blocks`` for structure and only adds inline
    bold/italic/code/link formatting. Used as the body for the offline HTML
    fallback path so we still get a structured, styled document.
    """
    def _inline(text: str) -> str:
        # Escape first, then re-introduce a small set of safe inline tags.
        out = _html_escape(text)
        out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
        out = re.sub(r"__(.+?)__", r"<strong>\1</strong>", out)
        out = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", out)
        out = re.sub(r"`(.+?)`", r"<code>\1</code>", out)
        out = re.sub(
            r"\[(.+?)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', out
        )
        return out

    # Re-parse raw (not stripped) so inline emphasis survives for _inline().
    parts: list[str] = []
    pending: list[str] = []

    def _flush():
        if pending:
            items = "".join(f"<li>{_inline(b)}</li>" for b in pending)
            parts.append(f"<ul>{items}</ul>")
            pending.clear()

    for raw in (content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw.strip()
        if not stripped:
            _flush()
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            _flush()
            level = min(len(m.group(1)), 4)
            parts.append(f"<h{level}>{_inline(m.group(2).strip())}</h{level}>")
            continue
        m = re.match(r"^[-*+]\s+(.*)$", stripped)
        if m:
            pending.append(m.group(1).strip())
            continue
        m = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if m:
            pending.append(m.group(1).strip())
            continue
        _flush()
        parts.append(f"<p>{_inline(stripped)}</p>")
    _flush()
    return "\n".join(parts) or "<p></p>"


def _fallback_pdf_html(title: str, content: str) -> str:
    """Build a self-contained, nicely styled A4 HTML doc WITHOUT the LLM."""
    body = _md_to_html(content)
    today = datetime.now().strftime("%d %B %Y")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 22mm 20mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
         color: #1f2933; line-height: 1.6; font-size: 11.5pt; margin: 0; }}
  .cover {{ border-left: 10px solid #2C5F2D; padding: 28px 0 26px 26px;
            margin-bottom: 34px; }}
  .cover h1 {{ font-family: Georgia, 'Times New Roman', serif; font-size: 30pt;
               color: #1d3a1e; margin: 0 0 10px; line-height: 1.15; }}
  .cover .meta {{ color: #6b7280; font-size: 10.5pt; letter-spacing: .5px;
                  text-transform: uppercase; }}
  h1, h2, h3, h4 {{ font-family: Georgia, 'Times New Roman', serif;
                    color: #1d3a1e; line-height: 1.25; }}
  h2 {{ font-size: 17pt; margin: 26px 0 8px; }}
  h3 {{ font-size: 13.5pt; margin: 20px 0 6px; color: #2C5F2D; }}
  h4 {{ font-size: 12pt; margin: 16px 0 4px; }}
  p {{ margin: 0 0 11px; }}
  ul {{ margin: 0 0 12px; padding-left: 22px; }}
  li {{ margin: 0 0 5px; }}
  a {{ color: #2C5F2D; }}
  code {{ background: #eef2ec; padding: 1px 5px; border-radius: 4px;
          font-family: Consolas, monospace; font-size: 10pt; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th, td {{ border: 1px solid #d6dbd2; padding: 7px 10px; text-align: left;
            font-size: 10.5pt; }}
  th {{ background: #2C5F2D; color: #fff; }}
  tr:nth-child(even) td {{ background: #f5f7f3; }}
</style></head>
<body>
  <div class="cover">
    <h1>{_html_escape(title)}</h1>
    <div class="meta">{today}</div>
  </div>
  {body}
</body></html>"""


# --------------------------------------------------------------------------- #
# Tabular data parsing (for create_excel)
# --------------------------------------------------------------------------- #
def _parse_table(data) -> list[list]:
    """Coerce ``data`` into a list-of-rows (header row first) for openpyxl.

    Accepts:
    * a list of dicts -> header = union of keys (first-seen order).
    * a list of lists/tuples -> used as-is (each becomes a row).
    * a list of scalars -> single-column rows.
    * a CSV/TSV string -> sniffed and parsed.
    * a dict -> two columns: Key / Value.
    """
    if data is None:
        return []

    # Dict -> Key/Value table.
    if isinstance(data, dict):
        rows: list[list] = [["Key", "Value"]]
        for k, v in data.items():
            rows.append([k, v])
        return rows

    # String -> CSV / TSV.
    if isinstance(data, str):
        return _parse_delimited(data)

    # Some kind of sequence.
    if isinstance(data, (list, tuple)):
        seq = list(data)
        if not seq:
            return []
        # List of dicts.
        if all(isinstance(r, dict) for r in seq):
            headers: list = []
            for r in seq:
                for k in r.keys():
                    if k not in headers:
                        headers.append(k)
            rows = [list(headers)]
            for r in seq:
                rows.append([r.get(h, "") for h in headers])
            return rows
        # List of lists/tuples.
        if all(isinstance(r, (list, tuple)) for r in seq):
            return [list(r) for r in seq]
        # List of scalars -> single column.
        return [[r] for r in seq]

    # Anything else -> single cell.
    return [[data]]


def _parse_delimited(text: str) -> list[list]:
    """Parse a CSV or TSV string into rows, sniffing the delimiter."""
    text = (text or "").strip("\n")
    if not text:
        return []
    sample = text[:2048]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        delimiter = dialect.delimiter
    except Exception:
        # Heuristic fallback: tabs beat commas if there are clearly more.
        if sample.count("\t") > sample.count(","):
            delimiter = "\t"
    rows: list[list] = []
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        for r in reader:
            rows.append(list(r))
    except Exception:
        # Last-ditch: split lines on the delimiter manually.
        for line in text.split("\n"):
            rows.append(line.split(delimiter))
    return rows


# --------------------------------------------------------------------------- #
# Slide spec parsing (for create_powerpoint)
# --------------------------------------------------------------------------- #
def _parse_slides(slides) -> list[dict]:
    """Coerce a slide spec into a list of {title, bullets} dicts.

    Accepts:
    * a list of dicts ({title, bullets}) -> normalised.
    * a list of strings -> each becomes a slide title (no bullets).
    * a text spec: a slide title line, then ``- bullet`` lines beneath it;
      blank lines or a new non-bullet line start a new slide.
    """
    if not slides:
        return []

    # List input.
    if isinstance(slides, (list, tuple)):
        out: list[dict] = []
        for s in slides:
            if isinstance(s, dict):
                title = str(s.get("title") or s.get("heading") or "").strip()
                bullets = s.get("bullets") or s.get("points") or s.get("content") or []
                if isinstance(bullets, str):
                    bullets = [b.strip() for b in bullets.split("\n") if b.strip()]
                bullets = [_strip_inline(str(b).strip()) for b in bullets if str(b).strip()]
                out.append({"title": title or "Slide", "bullets": bullets})
            elif isinstance(s, str):
                out.append({"title": _strip_inline(s.strip()) or "Slide", "bullets": []})
            else:
                out.append({"title": str(s), "bullets": []})
        return out

    # Text spec.
    if isinstance(slides, str):
        return _parse_slides_text(slides)

    return []


def _parse_slides_text(text: str) -> list[dict]:
    """Parse a plain-text slide spec into {title, bullets} dicts."""
    out: list[dict] = []
    current: dict | None = None
    for raw in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw.strip()
        if not stripped:
            continue
        m_bullet = re.match(r"^[-*+]\s+(.*)$", stripped)
        m_head = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m_bullet:
            if current is None:
                current = {"title": "Slide", "bullets": []}
            current["bullets"].append(_strip_inline(m_bullet.group(1).strip()))
        else:
            # A heading line or any non-bullet line starts a new slide.
            title = m_head.group(2).strip() if m_head else stripped
            if current is not None:
                out.append(current)
            current = {"title": _strip_inline(title) or "Slide", "bullets": []}
    if current is not None:
        out.append(current)
    return out


# --------------------------------------------------------------------------- #
# Reading helpers
# --------------------------------------------------------------------------- #
def _read_pdf_text(path: Path) -> tuple[str, int]:
    """Extract all text from a PDF using pypdf. Returns (text, page_count)."""
    from pypdf import PdfReader  # lazy

    reader = PdfReader(str(path))
    pages = reader.pages
    chunks: list[str] = []
    for page in pages:
        try:
            chunks.append(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            log.debug("pypdf page extract failed: %s", e)
    return "\n".join(chunks).strip(), len(pages)


def _read_docx_text(path: Path) -> str:
    """Extract paragraph + table text from a .docx using python-docx."""
    import docx  # lazy

    document = docx.Document(str(path))
    parts: list[str] = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            line = " | ".join(c for c in cells if c)
            if line:
                parts.append(line)
    return "\n".join(parts).strip()


# --------------------------------------------------------------------------- #
# Tools: creation
# --------------------------------------------------------------------------- #
@tool(
    name="create_pdf",
    description=(
        "Create a PDF document from a title and body text. The body may be "
        "markdown or plain text: headings (#, ##, ###) and bullet lines (- ) are "
        "rendered nicely. Saves to the Desktop by default, opens the file, and "
        "returns the saved path. Use when the user asks to make/write/export a PDF."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Document title, shown at the top and used to name the file.",
            },
            "content": {
                "type": "string",
                "description": "Body text in markdown or plain text.",
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path. If omitted, a timestamped .pdf is saved "
                    "to the Desktop (or data/documents)."
                ),
            },
        },
        "required": ["title", "content"],
    },
)
def create_pdf(title, content, save_path=None):
    try:
        title = (title or "").strip() or "Document"
        content = content or ""

        target = _resolve_save_path(save_path, title, ".pdf")

        # ---- Preferred path: LLM-designed HTML rendered by headless Chrome ----
        try:
            if _render_beautiful_pdf(title, content, target):
                _open_file(target)
                log.info("create_pdf (beautiful) saved %s", target)
                return f"I created the PDF '{title}' and saved it to {target}."
        except Exception as e:  # noqa: BLE001 - fall back to reportlab below
            log.warning("beautiful PDF path failed, using reportlab: %s", e)

        # ---- Fallback path: classic reportlab flowables --------------------
        return _create_pdf_reportlab(title, content, target)
    except Exception as e:  # noqa: BLE001
        log.error("create_pdf failed: %s", e)
        return "Sorry, I couldn't create that PDF."


def _render_beautiful_pdf(title: str, content: str, target: Path) -> bool:
    """Build a designed magazine-style PDF: LLM structures the content, a fixed
    gorgeous template + a topic hero image + web fonts make it beautiful.

    Returns True only when a non-empty PDF was produced via Chrome.
    """
    from core import render  # lazy

    if render.chrome_path() is None:
        return False

    data = _design_pdf_content(title, content) or _pdf_struct_from_markdown(title, content)
    accent = _norm_hex(data.get("accent"), "0E7C86")
    hero_query = (data.get("hero_query") or title).strip()

    hero_uri = None
    try:
        from core import visuals  # lazy
        hero_uri = visuals.fetch_image_data_uri(
            f"{hero_query}, editorial magazine cover photo, cinematic, dramatic lighting",
            1240, 760,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("hero image fetch failed: %s", e)

    html = _pdf_html(title, data.get("subtitle", ""), accent, hero_uri, data.get("sections", []))
    return render.html_to_pdf(html, str(target))


def _design_pdf_content(title: str, content: str) -> dict | None:
    """Ask the LLM to STRUCTURE the content (not design HTML) as JSON."""
    system = (
        "You structure content for a beautifully designed PDF report. Reply with "
        "ONLY valid JSON (no prose, no code fences):\n"
        '{"subtitle":"a short tagline","accent":"6-hex color (no #) fitting the topic",'
        '"hero_query":"a vivid 3-6 word image search phrase for the cover photo",'
        '"sections":[{"heading":"Section Title","body":"1-3 short prose paragraphs",'
        '"points":["short point","short point"],"stat":{"value":"80%","label":"what it means"}}]}\n'
        "Rules: 4-7 sections, each substantial. 'body' is plain prose (no markdown), "
        "2-4 informative sentences with CONCRETE specifics (numbers, prices, specs, "
        "dates, names) - not vague filler. 'points' optional (max 5, short, concrete). "
        "'stat' optional - include ONLY for a genuinely striking number. "
        "IMPORTANT: if the topic is a LIST/RANKING/COMPARISON (e.g. 'best/top N X', "
        "'compare X'), give EACH item its OWN section: the heading is the item's "
        "name and the body gives its key specs, price and why it stands out (use "
        "'points' for the spec bullets). Don't just list names in one section. "
        "Pick an accent color that suits the topic (not generic blue unless apt). "
        "Stay faithful to the given content; do not invent facts. Reply with ONLY the JSON."
    )
    user = (f"Title: {title}\n\nContent:\n{content}\n\nProduce a thorough, detailed "
            "report (cover every item/point in the content). Return ONLY the JSON.")
    raw = _router_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=6000, temperature=0.5,
    )
    data = _extract_first_json(raw)
    if isinstance(data, dict) and isinstance(data.get("sections"), list) and data["sections"]:
        return data
    return None


def _pdf_struct_from_markdown(title: str, content: str) -> dict:
    """Dependency-free fallback: turn markdown into the structured section shape."""
    sections: list[dict] = []
    cur = {"heading": "Overview", "body": "", "points": []}
    paras: list[str] = []

    def _flush():
        cur["body"] = "\n\n".join(paras).strip()
        if cur["body"] or cur["points"]:
            sections.append({"heading": cur["heading"], "body": cur["body"],
                             "points": list(cur["points"])})
        paras.clear()

    for kind, text in _md_to_blocks(content):
        if kind in ("h1", "h2", "h3"):
            _flush()
            cur = {"heading": text, "body": "", "points": []}
        elif kind == "bullet":
            cur["points"].append(text)
        elif kind == "para":
            paras.append(text)
    _flush()
    if not sections:
        sections = [{"heading": "Overview", "body": content.strip(), "points": []}]
    return {"subtitle": "", "accent": "0E7C86", "hero_query": title, "sections": sections}


def _pdf_html(title: str, subtitle: str, accent: str, hero_uri, sections: list) -> str:
    """Assemble the final magazine-style HTML (fixed template, web fonts, hero)."""
    today = datetime.now().strftime("%d %B %Y")
    accent_hex = "#" + accent
    # Cover background: hero image under a dark gradient, or an accent gradient.
    if hero_uri:
        cover_bg = (
            "linear-gradient(180deg, rgba(6,9,16,.55) 0%, rgba(6,9,16,.93) 92%), "
            f"url('{hero_uri}') center/cover no-repeat"
        )
    else:
        cover_bg = (
            "radial-gradient(900px 520px at 85% -6%, rgba(0,225,255,.16), transparent 60%),"
            "radial-gradient(900px 620px at -12% 106%, rgba(122,92,255,.16), transparent 60%),"
            "linear-gradient(160deg,#060912 0%,#0a1020 58%,#070b15 100%)"
        )

    secs_html = []
    for i, s in enumerate(sections, start=1):
        if not isinstance(s, dict):
            continue
        heading = _html_escape(s.get("heading") or "")
        body = s.get("body") or ""
        paras = "".join(
            f"<p>{_html_escape(p.strip())}</p>"
            for p in re.split(r"\n\s*\n", str(body)) if p.strip()
        )
        pts = s.get("points") or []
        points_html = ""
        if pts:
            lis = "".join(f"<li>{_html_escape(str(p))}</li>" for p in pts if str(p).strip())
            points_html = f'<ul class="points">{lis}</ul>'
        stat = s.get("stat") or {}
        stat_html = ""
        if isinstance(stat, dict) and stat.get("value"):
            stat_html = (
                '<div class="stat"><div class="statval">'
                f'{_html_escape(stat.get("value"))}</div>'
                f'<div class="statlabel">{_html_escape(stat.get("label") or "")}</div></div>'
            )
        secs_html.append(
            f'<section class="sec"><div class="num">{i:02d}</div>'
            f"<h2>{heading}</h2>{paras}{points_html}{stat_html}</section>"
        )
    body_html = "\n".join(secs_html)

    css = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { font-family: 'Segoe UI', 'Inter', system-ui, Arial, sans-serif;
       color: #e8eef7; line-height: 1.6; font-size: 11pt;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { background:
       linear-gradient(rgba(90,150,230,.045) 1px, transparent 1px) 0 0/26px 26px,
       linear-gradient(90deg, rgba(90,150,230,.045) 1px, transparent 1px) 0 0/26px 26px,
       radial-gradient(900px 520px at 88% -6%, rgba(0,225,255,.10), transparent 60%),
       radial-gradient(900px 620px at -12% 106%, rgba(122,92,255,.10), transparent 60%),
       linear-gradient(160deg,#060912 0%,#0a1020 58%,#070b15 100%); }
.cover { width: 210mm; height: 297mm; background: __COVERBG__; position: relative;
         color: #fff; padding: 30mm 24mm; display: flex; flex-direction: column;
         justify-content: flex-end; page-break-after: always; overflow: hidden; }
.cover .logo { position: absolute; top: 26mm; left: 24mm; width: 60px; height: 60px;
         border-radius: 16px; display: flex; align-items: center; justify-content: center;
         font-size: 32px; font-weight: 800; color: #04101a;
         background: linear-gradient(135deg,#00e1ff,#5b7bff 60%,#9b5bff);
         box-shadow: 0 0 0 1px rgba(0,225,255,.35), 0 12px 38px rgba(0,180,255,.35); }
.cover .kicker { font-size: 12pt; letter-spacing: 6px; text-transform: uppercase;
                 font-weight: 700; color: #8fe9ff; margin-bottom: 14px; }
.cover .bar { width: 84px; height: 5px; border-radius: 4px; margin-bottom: 20px;
              background: linear-gradient(90deg, __ACCENT__, #6a8cff);
              box-shadow: 0 0 18px __ACCENT__99; }
.cover h1 { font-size: 42pt; line-height: 1.08; font-weight: 800; max-width: 155mm;
            letter-spacing: .5px;
            background: linear-gradient(90deg,#ffffff,#bfe9ff 70%,#cdbcff);
            -webkit-background-clip: text; background-clip: text; color: transparent;
            text-shadow: 0 2px 30px rgba(0,0,0,.45); }
.cover .sub { font-size: 14.5pt; margin-top: 16px; max-width: 150mm; color: #c4d2e6; }
.cover .date { margin-top: 24px; font-size: 11pt; letter-spacing: 2px; color: #88a0c0; }
.content { padding: 20mm 18mm 22mm; }
.sec { position: relative; margin-bottom: 13px; padding: 15px 18px 14px; border-radius: 15px;
       page-break-inside: avoid; border-left: 3px solid __ACCENT__;
       background: linear-gradient(160deg, rgba(21,31,51,.92), rgba(11,17,31,.92));
       border-top: 1px solid rgba(120,160,220,.16);
       border-right: 1px solid rgba(120,160,220,.10);
       border-bottom: 1px solid rgba(120,160,220,.10);
       box-shadow: 0 10px 30px rgba(0,0,0,.30); }
.sec .num { display: inline-block; font-size: 9pt; font-weight: 800; letter-spacing: 1px;
            color: __ACCENT__; background: __ACCENTSOFT__; border: 1px solid __ACCENT__55;
            padding: 2px 9px; border-radius: 999px; margin-bottom: 8px; }
.sec h2 { font-size: 18pt; color: #ffffff; line-height: 1.22; margin-bottom: 8px; font-weight: 700; }
.sec p { margin-bottom: 8px; color: #c2d0e4; font-size: 11pt; }
ul.points { list-style: none; margin: 10px 0 2px; }
ul.points li { position: relative; padding-left: 24px; margin-bottom: 7px; color: #bccbe0; font-size: 10.7pt; }
ul.points li::before { content: ""; position: absolute; left: 3px; top: 7px;
        width: 9px; height: 9px; border-radius: 50%; background: __ACCENT__;
        box-shadow: 0 0 0 4px __ACCENTSOFT__; }
.stat { margin: 14px 0 4px; padding: 16px 20px; border-radius: 13px;
        background: linear-gradient(160deg, __ACCENTSOFT__, rgba(20,20,60,.18));
        border: 1px solid __ACCENT__44; }
.statval { font-size: 30pt; font-weight: 800; color: __ACCENT__; line-height: 1;
           text-shadow: 0 0 20px __ACCENT__66; }
.statlabel { font-size: 10.5pt; color: #9fb3cf; margin-top: 5px; }
"""
    css = (css.replace("__COVERBG__", cover_bg)
              .replace("__ACCENTSOFT__", accent_hex + "22")  # ~13% alpha
              .replace("__ACCENT__", accent_hex))

    sub_html = ('<div class="sub">' + _html_escape(subtitle) + "</div>") if subtitle else ""

    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<style>{css}</style></head><body>"
        f'<div class="cover"><div class="logo">N</div>'
        f'<div class="kicker">NEXUS Report</div>'
        f'<div class="bar"></div><h1>{_html_escape(title)}</h1>'
        f"{sub_html}"
        f'<div class="date">{today}</div></div>'
        f'<div class="content">{body_html}</div>'
        "</body></html>"
    )


def _create_pdf_reportlab(title: str, content: str, target: Path) -> str:
    """Original reportlab implementation, kept as a robust fallback."""
    try:
        from reportlab.lib.pagesizes import LETTER  # lazy
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib.enums import TA_LEFT
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            ListFlowable,
            ListItem,
        )
    except ImportError:
        return (
            "PDF creation needs the 'reportlab' library. Install it with "
            "pip install reportlab."
        )

    try:
        styles = getSampleStyleSheet()
        body_style = styles["BodyText"]
        body_style.spaceAfter = 6
        title_style = ParagraphStyle(
            "DocTitle", parent=styles["Title"], alignment=TA_LEFT, spaceAfter=14
        )

        doc = SimpleDocTemplate(
            str(target),
            pagesize=LETTER,
            leftMargin=0.9 * inch,
            rightMargin=0.9 * inch,
            topMargin=0.9 * inch,
            bottomMargin=0.9 * inch,
            title=title,
        )

        flowables: list = [Paragraph(_xml_escape(title), title_style)]

        blocks = _md_to_blocks(content)
        pending_bullets: list = []

        def _flush_bullets():
            if pending_bullets:
                items = [
                    ListItem(Paragraph(_xml_escape(b), body_style))
                    for b in pending_bullets
                ]
                flowables.append(
                    ListFlowable(items, bulletType="bullet", leftIndent=18)
                )
                flowables.append(Spacer(1, 6))
                pending_bullets.clear()

        for kind, text in blocks:
            if kind == "bullet":
                pending_bullets.append(text)
                continue
            _flush_bullets()
            if kind == "blank":
                flowables.append(Spacer(1, 6))
            elif kind in ("h1", "h2", "h3"):
                level = {"h1": "Heading1", "h2": "Heading2", "h3": "Heading3"}[kind]
                flowables.append(Paragraph(_xml_escape(text), styles[level]))
            else:  # para
                flowables.append(Paragraph(_xml_escape(text), body_style))
        _flush_bullets()

        if len(flowables) == 1:  # title only -> add a placeholder line
            flowables.append(Paragraph("&nbsp;", body_style))

        doc.build(flowables)
        _open_file(target)
        log.info("create_pdf saved %s", target)
        return f"I created the PDF '{title}' and saved it to {target}."
    except Exception as e:  # noqa: BLE001
        log.error("create_pdf failed: %s", e)
        return "Sorry, I couldn't create that PDF."


@tool(
    name="create_word",
    description=(
        "Create a Microsoft Word (.docx) document from a title and body text. "
        "Lines starting with # or ## become headings and lines starting with "
        "'- ' become bullet points. Saves to the Desktop by default, opens the "
        "file, and returns the saved path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Document title (also used to name the file).",
            },
            "content": {
                "type": "string",
                "description": "Body text in markdown or plain text.",
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path. If omitted, a timestamped .docx is saved "
                    "to the Desktop (or data/documents)."
                ),
            },
        },
        "required": ["title", "content"],
    },
)
def create_word(title, content, save_path=None):
    try:
        title = (title or "").strip() or "Document"
        content = content or ""

        try:
            import docx  # lazy
        except ImportError:
            return (
                "Word document creation needs the 'python-docx' library. Install "
                "it with pip install python-docx."
            )

        target = _resolve_save_path(save_path, title, ".docx")

        document = docx.Document()
        document.add_heading(title, level=0)

        for kind, text in _md_to_blocks(content):
            if kind == "blank":
                continue
            if kind == "h1":
                document.add_heading(text, level=1)
            elif kind == "h2":
                document.add_heading(text, level=2)
            elif kind == "h3":
                document.add_heading(text, level=3)
            elif kind == "bullet":
                try:
                    document.add_paragraph(text, style="List Bullet")
                except Exception:
                    document.add_paragraph(f"• {text}")
            else:  # para
                document.add_paragraph(text)

        document.save(str(target))
        _open_file(target)
        log.info("create_word saved %s", target)
        return f"I created the Word document '{title}' and saved it to {target}."
    except Exception as e:  # noqa: BLE001
        log.error("create_word failed: %s", e)
        return "Sorry, I couldn't create that Word document."


@tool(
    name="create_excel",
    description=(
        "Create a Microsoft Excel (.xlsx) spreadsheet from tabular data. 'data' "
        "may be a list of rows, a list of dictionaries (keys become the header "
        "row), or a CSV/TSV string. The first row is styled as a bold header. "
        "Saves to the Desktop by default, opens the file, and returns the path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Spreadsheet title / sheet name (also names the file).",
            },
            "data": {
                "description": (
                    "Tabular data: a list of rows, a list of dicts, a CSV/TSV "
                    "string, or a dict. Required."
                ),
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path. If omitted, a timestamped .xlsx is saved "
                    "to the Desktop (or data/documents)."
                ),
            },
        },
        "required": ["title", "data"],
    },
)
def create_excel(title, data, save_path=None):
    try:
        title = (title or "").strip() or "Spreadsheet"

        try:
            import openpyxl  # lazy
            from openpyxl.styles import Font
        except ImportError:
            return (
                "Excel creation needs the 'openpyxl' library. Install it with "
                "pip install openpyxl."
            )

        rows = _parse_table(data)
        if not rows:
            return "I need some data to put in the spreadsheet."

        target = _resolve_save_path(save_path, title, ".xlsx")

        wb = openpyxl.Workbook()
        ws = wb.active
        # Sheet names cap at 31 chars and forbid some characters.
        sheet_name = re.sub(r"[\\/?*\[\]:]", " ", title)[:31].strip() or "Sheet1"
        ws.title = sheet_name

        for r_idx, row in enumerate(rows, start=1):
            for c_idx, value in enumerate(row, start=1):
                # openpyxl rejects some types (lists/dicts); coerce to str.
                if isinstance(value, (list, tuple, dict)):
                    value = str(value)
                cell = ws.cell(row=r_idx, column=c_idx, value=value)
                if r_idx == 1:
                    cell.font = Font(bold=True)

        # Auto-size columns based on content width (bounded).
        try:
            for col_cells in ws.columns:
                width = 8
                col_letter = col_cells[0].column_letter
                for cell in col_cells:
                    val = cell.value
                    if val is not None:
                        width = max(width, min(len(str(val)) + 2, 60))
                ws.column_dimensions[col_letter].width = width
        except Exception as e:  # noqa: BLE001
            log.debug("column auto-size skipped: %s", e)

        wb.save(str(target))
        _open_file(target)
        log.info("create_excel saved %s (%d rows)", target, len(rows))
        n = len(rows) - 1 if len(rows) > 1 else len(rows)
        return (
            f"I created the spreadsheet '{title}' with {n} data row(s) and saved "
            f"it to {target}."
        )
    except Exception as e:  # noqa: BLE001
        log.error("create_excel failed: %s", e)
        return "Sorry, I couldn't create that spreadsheet."


@tool(
    name="create_powerpoint",
    description=(
        "Create a Microsoft PowerPoint (.pptx) presentation. 'slides' may be a "
        "list of {title, bullets} objects, or a text spec where a line is a slide "
        "title and indented '- ' lines beneath it are its bullets. A title slide "
        "is added first. Saves to the Desktop by default, opens the file, and "
        "returns the path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Presentation title, shown on the opening title slide.",
            },
            "slides": {
                "description": (
                    "Either a list of {title, bullets} objects or a text spec "
                    "(slide title lines with '- bullet' lines beneath). Required."
                ),
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path. If omitted, a timestamped .pptx is saved "
                    "to the Desktop (or data/documents)."
                ),
            },
        },
        "required": ["title", "slides"],
    },
)
def create_powerpoint(title, slides, save_path=None):
    try:
        title = (title or "").strip() or "Presentation"

        try:
            from pptx import Presentation  # noqa: F401  (ensure dependency exists)
        except ImportError:
            return (
                "PowerPoint creation needs the 'python-pptx' library. Install it "
                "with pip install python-pptx."
            )

        target = _resolve_save_path(save_path, title, ".pptx")

        # ---- Preferred path: LLM-designed deck -> Chrome PNGs -> full-bleed pptx
        try:
            n = _render_beautiful_pptx(title, slides, target)
            if n:
                _open_file(target)
                log.info("create_powerpoint (beautiful) saved %s (%d slides)", target, n)
                return (
                    f"I created the presentation '{title}' with {n} designed "
                    f"slide(s) and saved it to {target}."
                )
        except Exception as e:  # noqa: BLE001 - fall back to themed pptx below
            log.warning("beautiful PPTX path failed, using themed fallback: %s", e)

        # ---- Fallback path: themed native python-pptx ----------------------
        return _create_powerpoint_themed(title, slides, target)
    except Exception as e:  # noqa: BLE001
        log.error("create_powerpoint failed: %s", e)
        return "Sorry, I couldn't create that presentation."


# Topic-agnostic but bold palette set (from the official pptx skill) used to seed
# the design and as a safety net if the LLM returns no/invalid palette.
_DEFAULT_PALETTES = [
    {"primary": "1E2761", "secondary": "CADCFC", "accent": "4F7BE0", "name": "Midnight"},
    {"primary": "2C5F2D", "secondary": "97BC62", "accent": "DCEFC8", "name": "Forest"},
    {"primary": "B85042", "secondary": "E7E8D1", "accent": "A7BEAE", "name": "Terracotta"},
    {"primary": "065A82", "secondary": "1C7293", "accent": "9EB3C2", "name": "Ocean"},
    {"primary": "6D2E46", "secondary": "A26769", "accent": "ECE2D0", "name": "Berry"},
]


def _design_deck(title: str, slides) -> dict | None:
    """Ask the LLM to DESIGN a deck (palette + 5-9 structured slides) as JSON."""
    # Stringify whatever the caller passed as the slide source / topic.
    if isinstance(slides, (list, tuple)):
        src = "\n".join(
            f"- {s.get('title', '')}: " + ", ".join(s.get("bullets", []) or [])
            if isinstance(s, dict) else f"- {s}"
            for s in slides
        )
    else:
        src = str(slides or "")

    system = (
        "You are an award-winning presentation designer. Design a slide deck and "
        "reply with ONLY valid JSON (no prose, no code fences) in this shape:\n"
        "{\n"
        '  "palette": {"primary":"HEX","secondary":"HEX","accent":"HEX"},\n'
        '  "slides": [\n'
        '    {"layout":"title|section|bullets|stat|two-column|grid|closing",\n'
        '     "title":"...", "subtitle":"...",\n'
        '     "bullets":["...","..."],\n'
        '     "stat":{"value":"72%","label":"..."},\n'
        '     "columns":[{"heading":"...","bullets":["..."]},{"heading":"...","bullets":["..."]}],\n'
        '     "items":[{"icon":"\\u2605","heading":"...","text":"..."}],\n'
        '     "icon":"emoji-or-unicode" }\n'
        "  ]\n"
        "}\n"
        "Rules: 6-9 slides total. Choose a bold color palette informed by the "
        "TOPIC (hex without '#', NOT generic blue unless the topic suits it). "
        "First slide layout='title', last layout='closing'. VARY layouts across "
        "the deck (mix bullets, stat, two-column, grid, section). Every content "
        "slide must have a visual element (an icon, a big stat, columns, or a "
        "grid of items). Keep titles punchy and bullets short (max ~10 words). "
        "Only include the fields a given layout needs."
    )
    user = (
        f"Presentation title: {title}\n\n"
        f"Source content / topic:\n{src}\n\n"
        "Design the deck now. Reply with ONLY the JSON."
    )
    raw = _router_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=4000,
        temperature=0.7,
    )
    data = _extract_first_json(raw)
    if not isinstance(data, dict):
        return None
    sl = data.get("slides")
    if not isinstance(sl, list) or not sl:
        return None
    return data


def _norm_hex(value, fallback: str) -> str:
    """Normalise a hex color string to 6 chars (no '#'); fall back if bad."""
    v = str(value or "").strip().lstrip("#")
    if re.fullmatch(r"[0-9A-Fa-f]{6}", v):
        return v.upper()
    if re.fullmatch(r"[0-9A-Fa-f]{3}", v):
        return "".join(c * 2 for c in v).upper()
    return fallback.upper()


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _is_dark(h: str) -> bool:
    r, g, b = _hex_to_rgb(h)
    # Perceived luminance.
    return (0.299 * r + 0.587 * g + 0.114 * b) < 140


def _rgba(hexv: str, alpha: float) -> str:
    """Return an rgba() CSS string for a hex color at the given alpha."""
    r, g, b = _hex_to_rgb(hexv)
    return f"rgba({r},{g},{b},{alpha})"


def _slide_html(spec: dict, pal: dict, index: int, total: int, img_uri=None) -> str:
    """Build a self-contained 1280x720 HTML page for one designed slide.

    Title/section/closing slides use a full topic photo behind a palette-tinted
    gradient (no more empty flat slides). Content slides are clean & light with a
    repeated motif, web fonts, and a visual element on every slide.
    """
    primary = pal["primary"]
    secondary = pal["secondary"]
    accent = pal["accent"]
    layout = (spec.get("layout") or "bullets").lower()
    title = _html_escape(spec.get("title") or "")
    subtitle = _html_escape(spec.get("subtitle") or "")
    icon = _html_escape(spec.get("icon") or "")
    is_cover = layout in ("title", "closing", "section")

    if is_cover and img_uri:
        body_bg = (
            "linear-gradient(120deg, " + _rgba(primary, 0.88) + " 0%, "
            + _rgba(primary, 0.55) + " 45%, rgba(8,11,18,0.86) 100%), "
            + f"url('{img_uri}') center/cover no-repeat"
        )
        fg = "#FFFFFF"
        muted = "rgba(255,255,255,0.85)"
    elif is_cover:
        body_bg = "linear-gradient(135deg, #" + primary + " 0%, #0b1220 100%)"
        fg = "#FFFFFF"
        muted = "rgba(255,255,255,0.82)"
    else:
        body_bg = "#FAFAF7"
        fg = "#19212B"
        muted = "#5B6470"

    def _bullets_html(items):
        lis = []
        for b in (items or []):
            lis.append(f'<li><span class="dot"></span><span>{_html_escape(b)}</span></li>')
        return f'<ul class="blts">{"".join(lis)}</ul>'

    body = ""
    if layout in ("title", "closing"):
        big = "84px" if len(spec.get("title") or "") < 42 else "62px"
        badge = f'<div class="badge">{icon}</div>' if icon else ""
        body = (
            f'<div class="hero">{badge}<h1 style="font-size:{big}">{title}</h1>'
            + (f'<p class="sub">{subtitle}</p>' if subtitle else "")
            + "</div>"
        )
    elif layout == "section":
        body = (
            f'<div class="hero"><div class="kicker">{index:02d} / {total:02d}</div>'
            f"<h1>{title}</h1>"
            + (f'<p class="sub">{subtitle}</p>' if subtitle else "")
            + "</div>"
        )
    elif layout == "stat":
        st = spec.get("stat") or {}
        value = _html_escape(st.get("value") or (spec.get("bullets") or [""])[0])
        label = _html_escape(st.get("label") or subtitle or "")
        body = (
            f"<h2>{title}</h2><div class='statwrap'><div class='stat'>{value}</div>"
            f"<div class='statlabel'>{label}</div></div>"
        )
    elif layout == "two-column":
        cols = spec.get("columns") or []
        if len(cols) < 2 and spec.get("bullets"):
            half = max(1, len(spec["bullets"]) // 2)
            cols = [{"heading": "", "bullets": spec["bullets"][:half]},
                    {"heading": "", "bullets": spec["bullets"][half:]}]
        cells = ""
        for c in cols[:2]:
            head = _html_escape(c.get("heading") or "")
            cells += ('<div class="col">'
                      + (f'<div class="colhead">{head}</div>' if head else "")
                      + _bullets_html(c.get("bullets")) + "</div>")
        body = f"<h2>{title}</h2><div class='cols'>{cells}</div>"
    elif layout == "grid":
        items = spec.get("items") or [
            {"icon": "●", "heading": b, "text": ""} for b in (spec.get("bullets") or [])
        ]
        cards = ""
        for it in items[:6]:
            gi = _html_escape(it.get("icon") or icon or "◆")
            gh = _html_escape(it.get("heading") or "")
            gt = _html_escape(it.get("text") or "")
            cards += ('<div class="card"><div class="cardicon">' + gi + "</div>"
                      + f'<div class="cardhead">{gh}</div>'
                      + (f'<div class="cardtext">{gt}</div>' if gt else "") + "</div>")
        body = f"<h2>{title}</h2><div class='grid'>{cards}</div>"
    else:  # bullets: text left, a topic photo (or gradient) right
        if img_uri:
            panel = f'<div class="sideimg" style="background-image:url(\'{img_uri}\')"></div>'
        else:
            panel = f'<div class="iconpanel">{icon or "◆"}</div>'
        body = (f"<h2>{title}</h2><div class='bullrow'>"
                f"<div class='bullcol'>{_bullets_html(spec.get('bullets'))}</div>"
                f"{panel}</div>")

    css = """
* { margin:0; padding:0; box-sizing:border-box; }
html,body { width:1280px; height:720px; overflow:hidden; }
body { font-family:'Inter','Segoe UI',Roboto,Helvetica,Arial,sans-serif;
       background:__BODYBG__; color:__FG__; position:relative; }
.frame { position:absolute; inset:0; padding:70px 80px; display:flex;
         flex-direction:column; justify-content:center; }
.motif { position:absolute; top:0; right:0; width:240px; height:12px; background:__ACCENT__; }
.motif2 { position:absolute; bottom:0; left:0; width:12px; height:160px; background:__ACCENT__; }
.pagenum { position:absolute; bottom:30px; right:42px; font-size:14px; color:__MUTED__; letter-spacing:2px; }
h1 { font-family:'Poppins','Segoe UI',sans-serif; line-height:1.07; font-size:74px; font-weight:800; letter-spacing:-1px; }
h2 { font-family:'Poppins','Segoe UI',sans-serif; font-size:48px; font-weight:800; line-height:1.1; margin-bottom:34px; color:__FG__; letter-spacing:-.5px; }
.hero .badge { width:92px; height:92px; border-radius:24px; background:__ACCENT__; color:#fff;
               font-size:46px; display:flex; align-items:center; justify-content:center; margin-bottom:30px;
               box-shadow:0 14px 40px rgba(0,0,0,.3); }
.hero .sub { font-size:25px; color:__MUTED__; margin-top:24px; max-width:920px; line-height:1.5; font-weight:500; }
.kicker { font-size:20px; letter-spacing:5px; color:#fff; text-transform:uppercase; margin-bottom:18px;
          font-weight:700; background:__ACCENT__; display:inline-block; padding:7px 16px; border-radius:6px; }
ul.blts { list-style:none; }
ul.blts li { display:flex; align-items:flex-start; gap:18px; font-size:25px; line-height:1.45; margin-bottom:22px; color:__FG__; font-weight:500; }
ul.blts li .dot { flex:0 0 auto; width:13px; height:13px; border-radius:50%; margin-top:10px; background:__ACCENT__; box-shadow:0 0 0 5px __ACCENTSOFT__; }
.statwrap { margin-top:4px; }
.stat { font-size:170px; font-weight:800; line-height:.95; font-family:'Poppins',sans-serif; color:__PRIMARY__; letter-spacing:-3px; }
.statlabel { font-size:27px; color:__MUTED__; margin-top:18px; max-width:860px; line-height:1.4; font-weight:500; }
.cols { display:flex; gap:56px; }
.col { flex:1; background:#fff; border-radius:20px; padding:34px; box-shadow:0 14px 40px rgba(0,0,0,.06); }
.colhead { font-size:27px; font-weight:700; margin-bottom:20px; color:__PRIMARY__; font-family:'Poppins',sans-serif; }
.bullrow { display:flex; gap:54px; align-items:center; }
.bullcol { flex:1.5; }
.sideimg { flex:1; height:420px; border-radius:24px; background-size:cover; background-position:center;
           box-shadow:0 18px 50px rgba(0,0,0,.18); }
.iconpanel { flex:1; height:380px; border-radius:24px; display:flex; align-items:center; justify-content:center;
             font-size:150px; color:#fff; background:linear-gradient(135deg,__PRIMARY__,__ACCENT__); }
.grid { display:grid; grid-template-columns:1fr 1fr 1fr; gap:28px; }
.card { background:#fff; border-radius:20px; padding:30px; box-shadow:0 14px 40px rgba(0,0,0,.07); border-top:5px solid __ACCENT__; }
.cardicon { width:62px; height:62px; border-radius:16px; font-size:30px; display:flex; align-items:center; justify-content:center;
            margin-bottom:18px; color:#fff; background:linear-gradient(135deg,__PRIMARY__,__ACCENT__); }
.cardhead { font-size:23px; font-weight:700; color:__FG__; margin-bottom:9px; line-height:1.2; font-family:'Poppins',sans-serif; }
.cardtext { font-size:17px; color:__MUTED__; line-height:1.45; }
"""
    css = (css.replace("__BODYBG__", body_bg)
              .replace("__FG__", fg)
              .replace("__MUTED__", muted)
              .replace("__ACCENTSOFT__", _rgba(accent, 0.25))
              .replace("__ACCENT__", "#" + accent)
              .replace("__PRIMARY__", "#" + primary))

    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">'
        f"<style>{css}</style></head><body>"
        '<div class="motif"></div><div class="motif2"></div>'
        f'<div class="frame">{body}</div>'
        f'<div class="pagenum">{index} / {total}</div>'
        "</body></html>"
    )


def _render_beautiful_pptx(title: str, slides, target: Path) -> int:
    """Design a deck, fetch topic images, render each slide via Chrome -> 16:9 pptx.

    Returns the number of slides on success, or 0 to fall back to themed pptx.
    """
    from core import render  # lazy

    if render.chrome_path() is None:
        return 0

    deck = _design_deck(title, slides)
    if not deck:
        return 0

    raw_pal = deck.get("palette") or {}
    base = _DEFAULT_PALETTES[abs(hash(title)) % len(_DEFAULT_PALETTES)]
    pal = {
        "primary": _norm_hex(raw_pal.get("primary"), base["primary"]),
        "secondary": _norm_hex(raw_pal.get("secondary"), base["secondary"]),
        "accent": _norm_hex(raw_pal.get("accent"), base["accent"]),
    }
    spec_slides = [s for s in deck.get("slides", []) if isinstance(s, dict)]
    if not spec_slides:
        return 0
    if not spec_slides[0].get("title"):
        spec_slides[0]["title"] = title

    # Fetch topic images for cover-type and bullet slides (in parallel).
    img_map: dict = {}
    try:
        from core import visuals  # lazy
        want = []  # (slide_idx, (prompt, w, h))
        for i, spec in enumerate(spec_slides):
            lay = (spec.get("layout") or "bullets").lower()
            st = spec.get("title") or title
            if lay in ("title", "closing", "section"):
                want.append((i, (f"{st}, {title}, cinematic atmospheric background, high detail", 1280, 720)))
            elif lay == "bullets":
                want.append((i, (f"{st}, {title}, clean editorial photograph", 820, 1000)))
        if want:
            uris = visuals.fetch_many([p for (_i, p) in want])
            for (idx, _p), uri in zip(want, uris):
                if uri:
                    img_map[idx] = uri
    except Exception as e:  # noqa: BLE001
        log.debug("slide image fetch skipped: %s", e)

    from pptx import Presentation  # lazy
    from pptx.util import Inches

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    tmp_dir = Path(__file__).resolve().parent.parent / "data" / "tmp_slides"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        tmp_dir = Path(target).parent

    total = len(spec_slides)
    pngs: list[str] = []
    made = 0
    for i, spec in enumerate(spec_slides, start=1):
        html = _slide_html(spec, pal, i, total, img_map.get(i - 1))
        png = tmp_dir / f"slide_{i:02d}_{datetime.now().strftime('%H%M%S%f')}.png"
        if render.html_to_png(html, str(png), 1280, 720):
            slide = prs.slides.add_slide(blank)
            slide.shapes.add_picture(str(png), 0, 0, width=prs.slide_width, height=prs.slide_height)
            pngs.append(str(png))
            made += 1

    if made == 0:
        return 0

    prs.save(str(target))
    for p in pngs:
        try:
            os.remove(p)
        except Exception:  # noqa: BLE001
            pass
    return made


def _create_powerpoint_themed(title: str, slides, target: Path) -> str:
    """Themed native python-pptx fallback (colored backgrounds + title + bullets)."""
    try:
        from pptx import Presentation  # lazy
        from pptx.util import Pt, Inches
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
    except ImportError:
        return (
            "PowerPoint creation needs the 'python-pptx' library. Install it "
            "with pip install python-pptx."
        )

    try:
        parsed = _parse_slides(slides)
        if not parsed:
            return "I need some slide content to build the presentation."

        base = _DEFAULT_PALETTES[abs(hash(title)) % len(_DEFAULT_PALETTES)]
        primary = RGBColor(*_hex_to_rgb(base["primary"]))
        accent = RGBColor(*_hex_to_rgb(base["accent"]))
        white = RGBColor(0xFF, 0xFF, 0xFF)
        dark = RGBColor(0x1A, 0x1F, 0x26)

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        blank = prs.slide_layouts[6]

        def _fill(slide, rgb):
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = rgb

        def _textbox(slide, left, top, width, height):
            tb = slide.shapes.add_textbox(
                Inches(left), Inches(top), Inches(width), Inches(height)
            )
            return tb.text_frame

        # Title slide (dark).
        s = prs.slides.add_slide(blank)
        _fill(s, primary)
        tf = _textbox(s, 0.8, 2.6, 11.7, 2.4)
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = title
        run.font.size = Pt(54)
        run.font.bold = True
        run.font.color.rgb = white
        sub = tf.add_paragraph()
        r2 = sub.add_run()
        r2.text = datetime.now().strftime("%B %d, %Y")
        r2.font.size = Pt(20)
        r2.font.color.rgb = accent

        # Content slides (light).
        for spec in parsed:
            s = prs.slides.add_slide(blank)
            _fill(s, white)
            # Title.
            tf = _textbox(s, 0.7, 0.5, 12.0, 1.2)
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = spec.get("title") or "Slide"
            run.font.size = Pt(38)
            run.font.bold = True
            run.font.color.rgb = primary
            # Bullets.
            bullets = spec.get("bullets") or []
            if bullets:
                bf = _textbox(s, 0.9, 2.0, 11.5, 4.8)
                for i, b in enumerate(bullets):
                    para = bf.paragraphs[0] if i == 0 else bf.add_paragraph()
                    para.alignment = PP_ALIGN.LEFT
                    run = para.add_run()
                    run.text = "•  " + str(b)
                    run.font.size = Pt(20)
                    run.font.color.rgb = dark
                    para.space_after = Pt(10)

        prs.save(str(target))
        _open_file(target)
        log.info(
            "create_powerpoint (themed) saved %s (%d content slides)",
            target, len(parsed),
        )
        return (
            f"I created the presentation '{title}' with {len(parsed)} content "
            f"slide(s) and saved it to {target}."
        )
    except Exception as e:  # noqa: BLE001
        log.error("create_powerpoint themed fallback failed: %s", e)
        return "Sorry, I couldn't create that presentation."


# --------------------------------------------------------------------------- #
# Tools: reading
# --------------------------------------------------------------------------- #
@tool(
    name="read_pdf",
    description=(
        "Read a PDF file and return a short readable summary of its text (about "
        "the first 1500 characters) along with the page count. Use when the user "
        "wants to know what's inside a PDF."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Full path to the .pdf file to read.",
            }
        },
        "required": ["path"],
    },
)
def read_pdf(path):
    try:
        if not path or not str(path).strip():
            return "Please tell me which PDF file to read."
        p = Path(str(path).strip().strip('"')).expanduser()
        if not p.exists():
            return f"I couldn't find a file at {p}."
        if p.suffix.lower() != ".pdf":
            return f"That doesn't look like a PDF file ({p.name})."

        try:
            text, pages = _read_pdf_text(p)
        except ImportError:
            return (
                "Reading PDFs needs the 'pypdf' library. Install it with "
                "pip install pypdf."
            )

        if not text:
            return (
                f"The PDF '{p.name}' has {pages} page(s), but I couldn't extract "
                "any text from it (it may be scanned images)."
            )
        summary = _clip(text)
        return (
            f"'{p.name}' has {pages} page(s). Here's the start of it:\n\n{summary}"
        )
    except Exception as e:  # noqa: BLE001
        log.error("read_pdf failed: %s", e)
        return "Sorry, I couldn't read that PDF."


@tool(
    name="read_document",
    description=(
        "Read a document and return its text. Supports PDF (.pdf), Word (.docx), "
        "and plain text/markdown (.txt, .md). The text is truncated for long "
        "files. Use when the user asks what a document says or to summarize one."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Full path to the .pdf, .docx, .txt, or .md file.",
            }
        },
        "required": ["path"],
    },
)
def read_document(path):
    try:
        if not path or not str(path).strip():
            return "Please tell me which document to read."
        p = Path(str(path).strip().strip('"')).expanduser()
        if not p.exists():
            return f"I couldn't find a file at {p}."

        suffix = p.suffix.lower()

        if suffix == ".pdf":
            try:
                text, pages = _read_pdf_text(p)
            except ImportError:
                return (
                    "Reading PDFs needs the 'pypdf' library. Install it with "
                    "pip install pypdf."
                )
            if not text:
                return (
                    f"'{p.name}' has {pages} page(s) but no extractable text "
                    "(it may be scanned)."
                )
            return f"'{p.name}' ({pages} page(s)):\n\n{_clip(text)}"

        if suffix == ".docx":
            try:
                text = _read_docx_text(p)
            except ImportError:
                return (
                    "Reading Word files needs the 'python-docx' library. Install "
                    "it with pip install python-docx."
                )
            if not text:
                return f"'{p.name}' appears to be empty."
            return f"'{p.name}':\n\n{_clip(text)}"

        if suffix in (".txt", ".md", ".markdown", ".text", ".log", ".csv"):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except Exception as e:  # noqa: BLE001
                log.error("read_document text read failed: %s", e)
                return f"Sorry, I couldn't read {p.name}."
            if not text.strip():
                return f"'{p.name}' appears to be empty."
            return f"'{p.name}':\n\n{_clip(text)}"

        # Unknown extension: try reading as plain text as a last resort.
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                return f"'{p.name}' (read as text):\n\n{_clip(text)}"
        except Exception:
            pass
        return (
            f"I can't read '{p.name}'. I support PDF, Word (.docx), and text/"
            "markdown files."
        )
    except Exception as e:  # noqa: BLE001
        log.error("read_document failed: %s", e)
        return "Sorry, I couldn't read that document."
