"""Notes tools for NEXUS v5.

A tiny, dependency-free markdown note-taking system. Notes live as individual
``.md`` files under ``data/notes/`` (one file per note, named by a slug derived
from the title). Each saved note carries a small timestamp header so notes are
human-readable on disk.

Exposes six voice-friendly tools:

* ``save_note``   - create or overwrite a note with a title and body.
* ``read_note``   - read back a note's contents by title.
* ``list_notes``  - list the titles of all saved notes.
* ``append_note`` - add more text to an existing note (creating it if needed).
* ``delete_note`` - remove a note by title.
* ``search_notes``- find notes whose title or body contains a query string.

Everything here is pure standard library (``pathlib`` etc.). Every tool follows
the NEXUS tool contract: it takes keyword args matching its JSON-Schema
``properties``, wraps its work in try/except, returns a short spoken-friendly
string, and NEVER raises.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from core.registry import tool
from core.context import ctx  # noqa: F401  (part of the tool contract)
from core.logger import get_logger

log = get_logger(__name__)

# Marker line written just under the title header to record the timestamp.
_SAVED_PREFIX = "_Saved:"
_UPDATED_PREFIX = "_Updated:"

# Cap how much text we read back aloud so a huge note doesn't flood the voice.
_MAX_SPOKEN_CHARS = 1500


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _notes_dir() -> Path:
    """Return the ``data/notes`` directory, creating it if needed.

    Resolves the data directory from settings when available, otherwise falls
    back to a path relative to this file's project root, so the tool works even
    if ``ctx``/``settings`` are not fully wired yet.
    """
    base = None
    try:
        base = ctx.settings.DATA_DIR  # type: ignore[union-attr]
    except Exception:
        base = None
    if base is None:
        try:
            from config.settings import settings as _s
            base = _s.DATA_DIR
        except Exception:
            base = None
    if base is None:
        # Last-resort fallback: <project_root>/data, project root is two
        # levels up from this file (tools/notes.py -> tools -> root).
        base = Path(__file__).resolve().parent.parent / "data"

    notes = Path(base) / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    return notes


def _slugify(title: str) -> str:
    """Turn a human title into a safe, lowercase filename stem.

    Keeps ASCII letters/digits, collapses everything else into single hyphens,
    and trims to a sane length. Returns ``""`` if nothing usable remains.
    """
    text = (title or "").strip().lower()
    # Replace any run of non-alphanumeric characters with a single hyphen.
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    # Keep filenames reasonable for Windows.
    return text[:80]


def _note_path(title: str) -> Path | None:
    """Return the file path for ``title``'s slug, or ``None`` if title is empty."""
    slug = _slugify(title)
    if not slug:
        return None
    return _notes_dir() / f"{slug}.md"


def _title_from_file(path: Path) -> str:
    """Extract the display title from a note file (its ``# `` heading).

    Falls back to a de-slugged version of the filename if no heading is found.
    """
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("# "):
                    return stripped[2:].strip()
    except Exception:
        pass
    # Fall back to a readable form of the filename stem.
    return path.stem.replace("-", " ").strip().title()


def _body_only(text: str) -> str:
    """Strip the leading title heading + timestamp header from a note body.

    Used so reading/searching focuses on the actual content the user wrote.
    """
    lines = text.splitlines()
    out: list[str] = []
    skipping_header = True
    for line in lines:
        stripped = line.strip()
        if skipping_header:
            if (
                not stripped
                or stripped.startswith("# ")
                or stripped.startswith(_SAVED_PREFIX)
                or stripped.startswith(_UPDATED_PREFIX)
            ):
                continue
            skipping_header = False
        out.append(line)
    return "\n".join(out).strip()


def _now_stamp() -> str:
    """Return a human-readable local timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _render(title: str, body: str) -> str:
    """Build the full markdown file contents for a fresh note."""
    body = (body or "").strip()
    return f"# {title}\n{_SAVED_PREFIX} {_now_stamp()}_\n\n{body}\n"


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="save_note",
    description=(
        "Save a note as a markdown file. Provide a short title and the note "
        "content. If a note with the same title already exists it is overwritten."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short title for the note, e.g. 'Shopping list'.",
            },
            "content": {
                "type": "string",
                "description": "The body text of the note.",
            },
        },
        "required": ["title", "content"],
    },
)
def save_note(title=None, content=None):
    try:
        title = (str(title).strip() if title is not None else "")
        if not title:
            return "Please tell me a title for the note."
        path = _note_path(title)
        if path is None:
            return "That title can't be used for a note. Please try a different one."

        body = "" if content is None else str(content)
        existed = path.exists()
        path.write_text(_render(title, body), encoding="utf-8")

        if existed:
            return f"Updated the note titled {title}."
        return f"Saved the note titled {title}."
    except Exception as e:
        log.error("save_note failed: %s", e)
        return "Sorry, I couldn't save that note."


@tool(
    name="read_note",
    description="Read back the contents of a saved note by its title.",
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "The title of the note to read.",
            },
        },
        "required": ["title"],
    },
)
def read_note(title=None):
    try:
        title = (str(title).strip() if title is not None else "")
        if not title:
            return "Please tell me which note to read."
        path = _note_path(title)
        if path is None or not path.exists():
            return f"I couldn't find a note titled {title}."

        raw = path.read_text(encoding="utf-8")
        display_title = _title_from_file(path)
        body = _body_only(raw)
        if not body:
            return f"The note {display_title} is empty."

        if len(body) > _MAX_SPOKEN_CHARS:
            body = body[:_MAX_SPOKEN_CHARS].rstrip() + " ... (truncated)"
        return f"Note {display_title}: {body}"
    except Exception as e:
        log.error("read_note failed: %s", e)
        return "Sorry, I couldn't read that note."


@tool(
    name="list_notes",
    description="List the titles of all saved notes.",
    parameters={"type": "object", "properties": {}},
)
def list_notes():
    try:
        notes_dir = _notes_dir()
        files = sorted(
            notes_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        titles = [_title_from_file(p) for p in files]
        titles = [t for t in titles if t]
        if not titles:
            return "You don't have any notes yet."

        count = len(titles)
        # Keep the spoken list short; mention the count if there are many.
        shown = titles[:20]
        joined = ", ".join(shown)
        if count == 1:
            return f"You have 1 note: {joined}."
        if count > len(shown):
            return (
                f"You have {count} notes. The most recent are: {joined}."
            )
        return f"You have {count} notes: {joined}."
    except Exception as e:
        log.error("list_notes failed: %s", e)
        return "Sorry, I couldn't list your notes."


@tool(
    name="append_note",
    description=(
        "Append text to an existing note. If no note with that title exists, a "
        "new note is created with the given content."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "The title of the note to append to.",
            },
            "content": {
                "type": "string",
                "description": "The text to add to the note.",
            },
        },
        "required": ["title", "content"],
    },
)
def append_note(title=None, content=None):
    try:
        title = (str(title).strip() if title is not None else "")
        if not title:
            return "Please tell me which note to add to."
        addition = "" if content is None else str(content).strip()
        if not addition:
            return "Please tell me what text to add to the note."

        path = _note_path(title)
        if path is None:
            return "That title can't be used for a note. Please try a different one."

        if not path.exists():
            # No such note yet: create it with the provided content.
            path.write_text(_render(title, addition), encoding="utf-8")
            return f"There was no note titled {title}, so I created one."

        existing = path.read_text(encoding="utf-8").rstrip("\n")
        updated = (
            f"{existing}\n\n{_UPDATED_PREFIX} {_now_stamp()}_\n{addition}\n"
        )
        path.write_text(updated, encoding="utf-8")
        display_title = _title_from_file(path)
        return f"Added to the note titled {display_title}."
    except Exception as e:
        log.error("append_note failed: %s", e)
        return "Sorry, I couldn't add to that note."


@tool(
    name="delete_note",
    description="Delete a saved note by its title.",
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "The title of the note to delete.",
            },
        },
        "required": ["title"],
    },
)
def delete_note(title=None):
    try:
        title = (str(title).strip() if title is not None else "")
        if not title:
            return "Please tell me which note to delete."
        path = _note_path(title)
        if path is None or not path.exists():
            return f"I couldn't find a note titled {title} to delete."

        display_title = _title_from_file(path)
        path.unlink()
        return f"Deleted the note titled {display_title}."
    except Exception as e:
        log.error("delete_note failed: %s", e)
        return "Sorry, I couldn't delete that note."


@tool(
    name="search_notes",
    description=(
        "Search all notes for a word or phrase. Returns the titles of notes "
        "whose title or content contains the query."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The word or phrase to search for.",
            },
        },
        "required": ["query"],
    },
)
def search_notes(query=None):
    try:
        query = (str(query).strip() if query is not None else "")
        if not query:
            return "Please tell me what to search for in your notes."
        needle = query.lower()

        notes_dir = _notes_dir()
        files = sorted(
            notes_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        matches: list[str] = []
        for path in files:
            try:
                raw = path.read_text(encoding="utf-8")
            except Exception:
                continue
            display_title = _title_from_file(path)
            if needle in display_title.lower() or needle in raw.lower():
                matches.append(display_title)

        if not matches:
            return f"No notes mention {query}."

        shown = matches[:20]
        joined = ", ".join(shown)
        count = len(matches)
        if count == 1:
            return f"One note mentions {query}: {joined}."
        if count > len(shown):
            return f"{count} notes mention {query}. For example: {joined}."
        return f"{count} notes mention {query}: {joined}."
    except Exception as e:
        log.error("search_notes failed: %s", e)
        return "Sorry, I couldn't search your notes."
