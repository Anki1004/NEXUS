"""Notion tools for NEXUS v5.

Talks to the Notion REST API (https://api.notion.com) using only ``requests``
and the integration token stored in ``settings.NOTION_TOKEN``. No SDK and no
new pip dependencies are required.

Exposed voice-friendly tools:

* ``notion_search``          - search pages and databases by keyword.
* ``notion_read_page``       - read a page's text by id, URL, or title query.
* ``notion_create_page``     - create a new page under a parent page (by id or
                               title) with an optional text body.
* ``notion_list_databases``  - list the databases the integration can see.

Every function follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps all work in try/except and returns a short, spoken-friendly string,
    * never raises.

The Notion token is read lazily at call time (never at import) so a missing
token only produces a friendly "needs setup" message rather than breaking
startup. ``requests`` is imported lazily inside the functions for the same
reason.
"""
from __future__ import annotations

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# Notion REST endpoints and the API version this module is written against.
_API_BASE = "https://api.notion.com/v1"
_NOTION_VERSION = "2022-06-28"

_TIMEOUT = 15  # seconds for any single HTTP request

# Friendly message shown whenever the integration token is missing.
_SETUP_MSG = (
    "Notion isn't set up yet. Create an internal integration at "
    "notion.so/my-integrations, share a page or database with it, then add "
    "NOTION_TOKEN to your .env file."
)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _token() -> str:
    """Return the Notion integration token, or '' if not configured."""
    try:
        tok = ctx.settings.get("NOTION_TOKEN", "")
        if tok and str(tok).strip():
            return str(tok).strip()
    except Exception:
        # ctx.settings may be unset very early; fall back to the singleton.
        pass
    try:
        from config.settings import settings as _s
        tok = _s.get("NOTION_TOKEN", "")
        return str(tok).strip() if tok else ""
    except Exception:
        return ""


def _headers(token: str) -> dict:
    """Standard auth + version headers for every Notion request."""
    return {
        "Authorization": f"Bearer {token}",
        "Notion-Version": _NOTION_VERSION,
        "Content-Type": "application/json",
    }


def _request(method: str, path: str, token: str, json_body=None):
    """Make a Notion API request and return (data, error_message).

    Exactly one of the two is meaningful: on success ``data`` is the parsed
    JSON dict and ``error`` is None; on failure ``data`` is None and ``error``
    is a short spoken-friendly string.
    """
    import requests

    url = f"{_API_BASE}{path}"
    try:
        resp = requests.request(
            method,
            url,
            headers=_headers(token),
            json=json_body,
            timeout=_TIMEOUT,
        )
    except requests.exceptions.Timeout:
        log.error("Notion request timed out: %s %s", method, path)
        return None, "Sorry, Notion took too long to respond. Please try again."
    except Exception as e:  # noqa: BLE001
        log.error("Notion request error: %s %s: %s", method, path, e)
        return None, "Sorry, I couldn't reach Notion right now."

    if resp.status_code == 401:
        return None, (
            "Notion rejected the token. Please check that NOTION_TOKEN in your "
            ".env file is correct."
        )
    if resp.status_code == 403:
        return None, (
            "Notion denied access. Make sure the page or database is shared "
            "with your integration."
        )
    if resp.status_code == 404:
        return None, "Sorry, I couldn't find that in Notion."
    if resp.status_code == 429:
        return None, "Notion is rate-limiting requests. Please try again shortly."

    if not resp.ok:
        # Surface Notion's own error message when it's available.
        msg = ""
        try:
            msg = (resp.json() or {}).get("message", "")
        except Exception:
            msg = ""
        log.error("Notion API %s %s -> %s: %s", method, path, resp.status_code, msg)
        return None, "Sorry, Notion returned an error. Please try again."

    try:
        return resp.json(), None
    except Exception as e:  # noqa: BLE001
        log.error("Notion returned bad JSON: %s", e)
        return None, "Sorry, I got an unexpected response from Notion."


def _plain_text(rich: list) -> str:
    """Flatten a Notion ``rich_text`` array into a plain string."""
    parts = []
    for span in rich or []:
        if not isinstance(span, dict):
            continue
        txt = span.get("plain_text")
        if txt is None:
            txt = (span.get("text") or {}).get("content", "")
        if txt:
            parts.append(txt)
    return "".join(parts).strip()


def _title_of(obj: dict) -> str:
    """Best-effort title for a page or database object."""
    if not isinstance(obj, dict):
        return ""

    # Databases expose a top-level "title" rich_text array.
    top_title = obj.get("title")
    if isinstance(top_title, list):
        text = _plain_text(top_title)
        if text:
            return text

    # Pages keep the title inside a "title"-typed property.
    props = obj.get("properties") or {}
    for prop in props.values():
        if isinstance(prop, dict) and prop.get("type") == "title":
            text = _plain_text(prop.get("title") or [])
            if text:
                return text

    return "Untitled"


def _extract_id(text: str) -> str:
    """Pull a 32-hex Notion id out of a raw id or a Notion URL.

    Returns the hyphenated UUID form Notion expects, or '' if no id is found.
    """
    import re

    if not text:
        return ""
    candidate = str(text).strip()

    # A bare hyphenated UUID is already fine.
    uuid_re = re.compile(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    )
    m = uuid_re.search(candidate)
    if m:
        return m.group(0).lower()

    # Otherwise look for a run of 32 hex chars (e.g. inside a URL) and hyphenate.
    m = re.search(r"[0-9a-fA-F]{32}", candidate)
    if m:
        h = m.group(0).lower()
        return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    return ""


def _search(token: str, query: str, filter_type=None):
    """Call the Notion search endpoint; returns (results_list, error_message)."""
    body: dict = {"page_size": 10}
    if query:
        body["query"] = query
    if filter_type in ("page", "database"):
        body["filter"] = {"property": "object", "value": filter_type}

    data, err = _request("POST", "/search", token, json_body=body)
    if err:
        return None, err
    return (data or {}).get("results", []) or [], None


def _read_block_text(token: str, page_id: str, max_blocks: int = 40) -> str:
    """Fetch a page's child blocks and flatten the readable ones to text."""
    data, err = _request(
        "GET",
        f"/blocks/{page_id}/children?page_size={max_blocks}",
        token,
    )
    if err or not data:
        return ""

    lines: list[str] = []
    # Block types whose content lives in a same-named dict with a rich_text array.
    text_types = (
        "paragraph",
        "heading_1",
        "heading_2",
        "heading_3",
        "bulleted_list_item",
        "numbered_list_item",
        "to_do",
        "quote",
        "callout",
        "toggle",
    )
    for block in data.get("results", []) or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in text_types:
            text = _plain_text((block.get(btype) or {}).get("rich_text") or [])
            if text:
                lines.append(text)
    return "\n".join(lines).strip()


def _shorten(text: str, limit: int = 600) -> str:
    """Trim long text to a spoken-friendly length."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="notion_search",
    description=(
        "Search your Notion workspace for pages and databases matching a "
        "keyword and list the top matches."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keyword(s) to search for in page and database titles.",
            }
        },
        "required": ["query"],
    },
)
def notion_search(query=None):
    try:
        token = _token()
        if not token:
            return _SETUP_MSG

        q = (str(query).strip() if query is not None else "")
        if not q:
            return "What would you like me to search for in Notion?"

        results, err = _search(token, q)
        if err:
            return err
        if not results:
            return f"I couldn't find anything in Notion matching '{q}'."

        lines = []
        for item in results[:5]:
            if not isinstance(item, dict):
                continue
            kind = "database" if item.get("object") == "database" else "page"
            title = _title_of(item)
            lines.append(f"{title} ({kind})")

        if not lines:
            return f"I couldn't find anything in Notion matching '{q}'."

        count = len(lines)
        header = f"Found {count} Notion result{'s' if count != 1 else ''} for '{q}': "
        return header + "; ".join(lines) + "."
    except Exception as e:  # noqa: BLE001
        log.error("notion_search failed: %s", e)
        return "Sorry, I couldn't search Notion right now."


@tool(
    name="notion_read_page",
    description=(
        "Read the text content of a Notion page. Accepts a page id, a Notion "
        "URL, or a title to search for; reads the best match."
    ),
    parameters={
        "type": "object",
        "properties": {
            "page_id_or_query": {
                "type": "string",
                "description": (
                    "A Notion page id, a Notion page URL, or words from the "
                    "page title to search for."
                ),
            }
        },
        "required": ["page_id_or_query"],
    },
)
def notion_read_page(page_id_or_query=None):
    try:
        token = _token()
        if not token:
            return _SETUP_MSG

        raw = (str(page_id_or_query).strip() if page_id_or_query is not None else "")
        if not raw:
            return "Which Notion page would you like me to read?"

        page_id = _extract_id(raw)
        title = ""

        # No explicit id given: search by title and use the top page hit.
        if not page_id:
            results, err = _search(token, raw, filter_type="page")
            if err:
                return err
            page = next(
                (r for r in results if isinstance(r, dict) and r.get("object") == "page"),
                None,
            )
            if page is None:
                return f"I couldn't find a Notion page matching '{raw}'."
            page_id = page.get("id", "")
            title = _title_of(page)
            page_id = _extract_id(page_id) or page_id

        # Fetch page metadata for the title (when we came in via an explicit id).
        if not title:
            meta, err = _request("GET", f"/pages/{page_id}", token)
            if err:
                return err
            title = _title_of(meta or {})

        body = _read_block_text(token, page_id)
        if not body:
            return f"The Notion page '{title}' has no readable text content."

        return f"From the Notion page '{title}': {_shorten(body)}"
    except Exception as e:  # noqa: BLE001
        log.error("notion_read_page failed: %s", e)
        return "Sorry, I couldn't read that Notion page right now."


@tool(
    name="notion_create_page",
    description=(
        "Create a new Notion page under a parent page, with a title and optional "
        "text body. The parent can be given as a page id, a Notion URL, or the "
        "title of an existing page to nest the new page under."
    ),
    parameters={
        "type": "object",
        "properties": {
            "parent_id_or_title": {
                "type": "string",
                "description": (
                    "The parent page: a page id, a Notion URL, or the title of "
                    "an existing page to create this page inside."
                ),
            },
            "title": {
                "type": "string",
                "description": "The title for the new page.",
            },
            "content": {
                "type": "string",
                "description": (
                    "Optional body text for the page. Newlines become separate "
                    "paragraphs."
                ),
            },
        },
        "required": ["parent_id_or_title", "title"],
    },
)
def notion_create_page(parent_id_or_title=None, title=None, content=None):
    try:
        token = _token()
        if not token:
            return _SETUP_MSG

        new_title = (str(title).strip() if title is not None else "")
        if not new_title:
            return "What should I title the new Notion page?"

        parent_raw = (
            str(parent_id_or_title).strip() if parent_id_or_title is not None else ""
        )
        if not parent_raw:
            return (
                "Which Notion page should the new page go under? Give me a page "
                "id, URL, or the title of an existing page."
            )

        # Resolve the parent page id (explicit id/URL, else search by title).
        parent_id = _extract_id(parent_raw)
        if not parent_id:
            results, err = _search(token, parent_raw, filter_type="page")
            if err:
                return err
            parent = next(
                (r for r in results if isinstance(r, dict) and r.get("object") == "page"),
                None,
            )
            if parent is None:
                return (
                    f"I couldn't find a Notion page called '{parent_raw}' to "
                    "create the new page under."
                )
            parent_id = _extract_id(parent.get("id", "")) or parent.get("id", "")

        body: dict = {
            "parent": {"page_id": parent_id},
            "properties": {
                "title": {
                    "title": [{"type": "text", "text": {"content": new_title[:2000]}}]
                }
            },
        }

        # Turn the optional content into paragraph blocks (one per non-empty line).
        text = (str(content).strip() if content is not None else "")
        if text:
            children = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                children.append(
                    {
                        "object": "block",
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [
                                {"type": "text", "text": {"content": line[:2000]}}
                            ]
                        },
                    }
                )
            if children:
                body["children"] = children[:100]

        data, err = _request("POST", "/pages", token, json_body=body)
        if err:
            return err

        url = (data or {}).get("url", "")
        if url:
            return f"Created the Notion page '{new_title}'. You can find it at {url}"
        return f"Created the Notion page '{new_title}'."
    except Exception as e:  # noqa: BLE001
        log.error("notion_create_page failed: %s", e)
        return "Sorry, I couldn't create that Notion page right now."


@tool(
    name="notion_list_databases",
    description=(
        "List the Notion databases that your integration can access, by name."
    ),
    parameters={"type": "object", "properties": {}},
)
def notion_list_databases():
    try:
        token = _token()
        if not token:
            return _SETUP_MSG

        results, err = _search(token, "", filter_type="database")
        if err:
            return err

        names = []
        for item in results or []:
            if isinstance(item, dict) and item.get("object") == "database":
                names.append(_title_of(item))

        if not names:
            return (
                "I couldn't find any Notion databases. Make sure you've shared "
                "at least one database with your integration."
            )

        shown = names[:8]
        count = len(names)
        listing = "; ".join(shown)
        if count > len(shown):
            return f"You have {count} Notion databases, including: {listing}."
        return f"Your Notion databases: {listing}."
    except Exception as e:  # noqa: BLE001
        log.error("notion_list_databases failed: %s", e)
        return "Sorry, I couldn't list your Notion databases right now."
