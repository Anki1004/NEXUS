"""Contact-book tools for NEXUS v5.

Manage the WhatsApp / phone contact book stored at ``data/contacts.json`` - a
flat JSON object mapping a person's name to a phone number, e.g.::

    {
      "Mom": "+919812345678",
      "Rahul": "9876543210"
    }

These tools are the *write* side of the contact book; the WhatsApp tools
(``tools/whatsapp.py``) are the *read* side and resolve names to numbers via the
shared live ``ctx.contacts`` dict. To keep the two in sync this module always:

* mutates ``ctx.contacts`` IN PLACE (clear + update) so the very same dict object
  loaded at startup stays referenced everywhere, and
* persists the change to ``data/contacts.json`` and reloads from that file,

so any contact added/removed/updated here is immediately visible to the WhatsApp
tools without a restart.

Tools (every one is voice-friendly and NEVER raises):
* ``add_contact``    - save or overwrite a contact (name -> number).
* ``update_contact`` - alias for ``add_contact``.
* ``list_contacts``  - list saved contacts (numbers masked to the last 4 digits).
* ``remove_contact`` - delete a contact by fuzzy name match.

Storage uses ``utils.helpers.load_json`` / ``save_json`` against
``settings.DATA_DIR / "contacts.json"``. There are no heavy dependencies here, so
nothing needs lazy-importing for that reason; the only non-stdlib pieces are the
local ``core``/``utils`` modules and ``config.settings`` (resolved lazily for the
data dir so a settings hiccup can only disable one tool, not break import).
"""
from __future__ import annotations

from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger
from utils.helpers import load_json, save_json

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Storage helpers
# --------------------------------------------------------------------------- #
def _data_dir() -> Path:
    """Return the project data dir (settings.DATA_DIR), with safe fallbacks."""
    try:
        if getattr(ctx, "settings", None) is not None:
            d = ctx.settings.get("DATA_DIR", None)
            if d:
                return Path(d)
    except Exception:  # noqa: BLE001 - never let config break a tool
        pass
    try:
        from config.settings import settings as _s

        return Path(_s.DATA_DIR)
    except Exception:  # noqa: BLE001
        # Last resort: a "data" dir next to the project root (two levels up).
        return Path(__file__).resolve().parent.parent / "data"


def _contacts_path() -> Path:
    return _data_dir() / "contacts.json"


def _load_book() -> dict:
    """Load the contact book from disk as a clean {name: number} str->str dict."""
    raw = load_json(_contacts_path(), {})
    if not isinstance(raw, dict):
        return {}
    book: dict[str, str] = {}
    for k, v in raw.items():
        name = str(k).strip()
        if name:
            book[name] = str(v)
    return book


def _sync_ctx(book: dict) -> None:
    """Refresh the LIVE ``ctx.contacts`` dict in place from ``book``.

    Clearing and updating (rather than reassigning) keeps the same dict object
    that the WhatsApp tools captured at startup, so they see the change at once.
    """
    live = getattr(ctx, "contacts", None)
    if isinstance(live, dict):
        live.clear()
        live.update(book)
    else:
        # ctx.contacts was never set up; create it so callers still work.
        ctx.contacts = dict(book)


def _persist(book: dict) -> bool:
    """Write the book to disk, then reload it back into ``ctx.contacts``.

    Reloading from the file (rather than trusting the in-memory copy) means
    ``ctx.contacts`` always mirrors exactly what's on disk, so the WhatsApp tools
    read the persisted truth.
    """
    ok = save_json(_contacts_path(), book)
    # Reload from disk so ctx mirrors the persisted file (falls back to the
    # in-memory book if the read somehow comes back empty/garbled).
    reloaded = _load_book()
    _sync_ctx(reloaded if reloaded else book)
    return ok


def _normalize_name(name: str) -> str:
    """Title-case a contact name for use as the canonical key.

    Collapses internal whitespace so "  john   doe " -> "John Doe".
    """
    cleaned = " ".join(str(name).split())
    return cleaned.title()


def _mask_number(number: str) -> str:
    """Mask a phone number to its last 4 digits, e.g. '+919812345678' -> '...5678'."""
    digits = "".join(ch for ch in str(number) if ch.isdigit())
    if not digits:
        return "no number"
    if len(digits) <= 4:
        return digits
    return "..." + digits[-4:]


def _find_key(book: dict, query: str):
    """Fuzzy-find an existing contact key matching ``query``.

    Order: exact, case-insensitive exact, then case-insensitive substring (either
    direction). Returns the matching key, or ``None``.
    """
    if not query:
        return None
    q = str(query).strip()
    if q in book:
        return q
    ql = q.lower()
    # Case-insensitive exact.
    for key in book:
        if str(key).strip().lower() == ql:
            return key
    # Substring either direction (so "mom" matches "Mom (home)").
    for key in book:
        kl = str(key).strip().lower()
        if ql and (ql in kl or kl in ql):
            return key
    return None


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="add_contact",
    description=(
        "Save a phone/WhatsApp contact to the address book so it can be used by "
        "name later (e.g. 'message Mom on WhatsApp'). Adds a new contact or "
        "overwrites the number if the name already exists. The name is stored "
        "title-cased; the number is kept exactly as given."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The contact's name, e.g. 'Mom' or 'Rahul Sharma'.",
            },
            "number": {
                "type": "string",
                "description": (
                    "The phone number, with or without country code, e.g. "
                    "'+919812345678' or '9876543210'."
                ),
            },
        },
        "required": ["name", "number"],
    },
)
def add_contact(name, number):
    try:
        if not name or not str(name).strip():
            return "What's the contact's name?"
        if number is None or not str(number).strip():
            return f"What's {str(name).strip()}'s phone number?"

        key = _normalize_name(name)
        if not key:
            return "That doesn't look like a valid contact name."
        value = str(number).strip()

        book = _load_book()
        existing = _find_key(book, key)
        overwrote = False
        if existing is not None and existing != key:
            # A differently-cased / fuzzy duplicate exists: drop it so we don't
            # keep two entries for the same person.
            del book[existing]
            overwrote = True
        elif existing == key:
            overwrote = True

        book[key] = value
        ok = _persist(book)

        masked = _mask_number(value)
        if not ok:
            return (
                f"I updated {key} ({masked}) in memory, but couldn't save the "
                "contacts file to disk."
            )
        if overwrote:
            log.info("Updated contact: %s", key)
            return f"Updated {key}'s number to {masked}."
        log.info("Added contact: %s", key)
        return f"Saved {key} ({masked}) to your contacts."
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("add_contact failed: %s", e)
        return "Sorry, I couldn't save that contact."


@tool(
    name="update_contact",
    description=(
        "Update an existing contact's phone number (alias for add_contact). If "
        "the contact doesn't exist yet it will be created."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The contact's name to update.",
            },
            "number": {
                "type": "string",
                "description": "The new phone number.",
            },
        },
        "required": ["name", "number"],
    },
)
def update_contact(name, number):
    # Alias for add_contact (save/overwrite by name).
    return add_contact(name, number)


@tool(
    name="list_contacts",
    description=(
        "List the saved phone/WhatsApp contacts by name, with each number masked "
        "to its last 4 digits for privacy. Use this to check who is in the "
        "address book."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def list_contacts():
    try:
        book = _load_book()
        # Keep ctx in sync with disk on a read too (cheap, and self-healing).
        _sync_ctx(book)

        if not book:
            return (
                "You don't have any contacts saved yet. Add one by telling me "
                "something like: save Mom's number as +91 98123 45678."
            )

        names = sorted(book.keys(), key=lambda s: s.lower())
        parts = [f"{name} ({_mask_number(book[name])})" for name in names]
        count = len(parts)
        noun = "contact" if count == 1 else "contacts"
        return f"You have {count} {noun}: " + ", ".join(parts) + "."
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("list_contacts failed: %s", e)
        return "Sorry, I couldn't read your contacts right now."


@tool(
    name="remove_contact",
    description=(
        "Delete a saved phone/WhatsApp contact by name. Matching is fuzzy and "
        "case-insensitive (e.g. 'mom' matches 'Mom (home)')."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The name of the contact to remove.",
            }
        },
        "required": ["name"],
    },
)
def remove_contact(name):
    try:
        if not name or not str(name).strip():
            return "Who would you like me to remove from your contacts?"

        book = _load_book()
        if not book:
            return "You don't have any contacts saved yet."

        key = _find_key(book, name)
        if key is None:
            return f"I couldn't find a contact matching '{str(name).strip()}'."

        removed_number = book.get(key, "")
        del book[key]
        ok = _persist(book)

        masked = _mask_number(removed_number)
        if not ok:
            return (
                f"I removed {key} from memory, but couldn't save the contacts "
                "file to disk."
            )
        log.info("Removed contact: %s", key)
        return f"Removed {key} ({masked}) from your contacts."
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("remove_contact failed: %s", e)
        return "Sorry, I couldn't remove that contact."
