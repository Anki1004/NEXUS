"""Gmail tools for NEXUS v5.

Exposes voice-friendly tools backed by the official Gmail REST API (via the
``google-api-python-client`` stack):

* ``read_emails``   - summarise the latest / matching messages in the inbox.
* ``search_emails`` - search the mailbox with a Gmail query and summarise hits.
* ``send_email``    - compose and send a plain-text email.
* ``draft_email``   - save a plain-text email as a draft (does not send).

Authentication uses OAuth 2.0 (installed-app flow):
    * the OAuth *client secret* is read from ``data/google_credentials.json``
      (download it from the Google Cloud Console, "Desktop app" credentials),
    * the resulting user token is cached at ``data/google_token.json`` and is
      refreshed automatically on later runs.

The first time a Gmail tool runs it opens a browser window so the user can
grant access; after that the cached token is reused silently.

Every tool follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps work in try/except and returns a short, spoken-friendly string,
    * never raises.

All heavy / optional third-party imports (googleapiclient, google_auth_oauthlib,
google.oauth2, ...) are done lazily inside the functions so that a missing
dependency only disables Gmail and never breaks NEXUS startup.

Required pip packages:
    google-api-python-client google-auth-oauthlib google-auth-httplib2
"""
from __future__ import annotations

import base64
import os
from email.mime.text import MIMEText

from core.registry import tool
from core.context import ctx  # noqa: F401  (available for future use / contract)
from core.logger import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# Gmail read + send scopes. ``gmail.modify`` covers reading and composing
# drafts; ``gmail.send`` covers sending. Both are needed for the full toolset.
_SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
]

# Project root is two levels up from this file (tools/ -> project root).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")

_CREDENTIALS_PATH = os.path.join(_DATA_DIR, "google_credentials.json")
_TOKEN_PATH = os.path.join(_DATA_DIR, "google_token.json")

# Friendly message shown whenever the OAuth client secret is missing.
_SETUP_MSG = (
    "Gmail isn't set up yet. Please create OAuth credentials in the Google "
    "Cloud Console: enable the Gmail API, create a 'Desktop app' OAuth client, "
    "download the client secret JSON, and save it as "
    "data\\google_credentials.json in the NEXUS folder. Then ask me again and "
    "I'll open a browser once to connect your account."
)

_MAX_BODY_CHARS = 20000  # safety cap when decoding message bodies


# --------------------------------------------------------------------------- #
# Auth + service helpers
# --------------------------------------------------------------------------- #
def _get_service():
    """Build and return an authorised Gmail API service object.

    Returns either the service, or a *string* setup/error message that the
    caller should return verbatim to the user. Callers must therefore check
    ``isinstance(result, str)`` before using it.
    """
    if not os.path.exists(_CREDENTIALS_PATH):
        return _SETUP_MSG

    # Lazy imports: only needed when a Gmail tool actually runs.
    try:
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except Exception as e:  # noqa: BLE001
        log.error("Gmail libraries missing: %s", e)
        return (
            "Gmail support isn't installed. Please run: pip install "
            "google-api-python-client google-auth-oauthlib google-auth-httplib2"
        )

    creds = None

    # Reuse a cached token if we have one.
    if os.path.exists(_TOKEN_PATH):
        try:
            creds = Credentials.from_authorized_user_file(_TOKEN_PATH, _SCOPES)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load cached Gmail token: %s", e)
            creds = None

    # Refresh or run the OAuth flow as needed.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:  # noqa: BLE001
                log.warning("Gmail token refresh failed, re-authorising: %s", e)
                creds = None
        if not creds or not creds.valid:
            try:
                flow = InstalledAppFlow.from_client_secrets_file(
                    _CREDENTIALS_PATH, _SCOPES
                )
                # port=0 lets the OS pick a free localhost port for the
                # redirect; this opens the consent screen in a browser once.
                creds = flow.run_local_server(port=0)
            except Exception as e:  # noqa: BLE001
                log.error("Gmail OAuth flow failed: %s", e)
                return (
                    "I couldn't complete the Gmail sign-in. Please make sure "
                    "data\\google_credentials.json is a valid 'Desktop app' "
                    "OAuth client and try again."
                )
        # Persist the (new or refreshed) token for next time.
        try:
            os.makedirs(_DATA_DIR, exist_ok=True)
            with open(_TOKEN_PATH, "w", encoding="utf-8") as fh:
                fh.write(creds.to_json())
        except Exception as e:  # noqa: BLE001
            log.warning("Could not cache Gmail token: %s", e)

    try:
        return build("gmail", "v1", credentials=creds, cache_discovery=False)
    except Exception as e:  # noqa: BLE001
        log.error("Could not build Gmail service: %s", e)
        return "Sorry, I couldn't connect to Gmail right now."


def _header(headers, name: str) -> str:
    """Return the value of an email header (case-insensitive) or ''."""
    target = name.lower()
    for h in headers or []:
        if (h.get("name") or "").lower() == target:
            return h.get("value") or ""
    return ""


def _shorten(text: str, limit: int = 140) -> str:
    """Collapse whitespace and clip ``text`` to ``limit`` characters."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _summarise_message(service, msg_id: str) -> str:
    """Return a one-line 'From - Subject (snippet)' summary for a message."""
    msg = (
        service.users()
        .messages()
        .get(
            userId="me",
            id=msg_id,
            format="metadata",
            metadataHeaders=["From", "Subject"],
        )
        .execute()
    )
    headers = (msg.get("payload") or {}).get("headers") or []
    sender = _header(headers, "From") or "Unknown sender"
    # Prefer a friendly display name over the raw "Name <addr>" form.
    if "<" in sender:
        sender = sender.split("<", 1)[0].strip().strip('"') or sender
    subject = _header(headers, "Subject") or "(no subject)"
    snippet = _shorten(msg.get("snippet") or "", 100)
    line = f"{sender}: {subject}"
    if snippet:
        line += f" - {snippet}"
    return line


def _list_and_summarise(service, query: str, max_results: int, intro: str) -> str:
    """List messages matching ``query`` and return a numbered summary string."""
    try:
        max_results = int(max_results)
    except (TypeError, ValueError):
        max_results = 5
    max_results = max(1, min(max_results, 15))

    params = {"userId": "me", "maxResults": max_results}
    if query and str(query).strip():
        params["q"] = str(query).strip()

    resp = service.users().messages().list(**params).execute()
    messages = resp.get("messages") or []
    if not messages:
        return "I didn't find any matching emails."

    lines = []
    for i, m in enumerate(messages, start=1):
        try:
            lines.append(f"{i}. {_summarise_message(service, m['id'])}")
        except Exception as e:  # noqa: BLE001
            log.warning("Could not summarise message %s: %s", m.get("id"), e)

    if not lines:
        return "I found some emails but couldn't read them."

    count = len(lines)
    header = intro.format(count=count, plural="" if count == 1 else "s")
    return header + " " + " | ".join(lines)


def _build_raw_message(to: str, subject: str, body: str) -> str:
    """Return a base64url-encoded RFC-2822 message for the Gmail API."""
    mime = MIMEText(body or "", _charset="utf-8")
    mime["To"] = to
    mime["Subject"] = subject or ""
    raw = base64.urlsafe_b64encode(mime.as_bytes()).decode("ascii")
    return raw


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="read_emails",
    description=(
        "Read and summarise the latest emails in the inbox, optionally filtered "
        "by a Gmail search query (e.g. 'is:unread', 'from:boss@x.com'). Returns "
        "a short list of sender, subject and a snippet for each message."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Optional Gmail search query to filter messages. Leave empty "
                    "to read the most recent inbox messages."
                ),
            },
            "max_results": {
                "type": "integer",
                "description": "How many emails to summarise (1-15). Defaults to 5.",
            },
        },
        "required": [],
    },
)
def read_emails(query=None, max_results=5):
    try:
        service = _get_service()
        if isinstance(service, str):
            return service  # setup or error message

        # Default to inbox when no query is supplied.
        q = query if (query and str(query).strip()) else "in:inbox"
        return _list_and_summarise(
            service,
            q,
            max_results,
            intro="Here are your {count} latest email{plural}:",
        )
    except Exception as e:  # noqa: BLE001
        log.error("read_emails failed: %s", e)
        return "Sorry, I couldn't read your emails right now."


@tool(
    name="search_emails",
    description=(
        "Search the Gmail mailbox using a Gmail search query and summarise the "
        "matching messages. Supports the full Gmail query syntax such as "
        "'from:', 'subject:', 'is:unread', 'has:attachment', 'after:2024/01/01'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The Gmail search query, e.g. 'from:amazon subject:order' "
                    "or 'is:unread newer_than:2d'."
                ),
            },
            "max_results": {
                "type": "integer",
                "description": "How many matches to summarise (1-15). Defaults to 5.",
            },
        },
        "required": ["query"],
    },
)
def search_emails(query=None, max_results=5):
    try:
        if not query or not str(query).strip():
            return "What would you like me to search your email for?"

        service = _get_service()
        if isinstance(service, str):
            return service  # setup or error message

        return _list_and_summarise(
            service,
            str(query).strip(),
            max_results,
            intro="I found {count} matching email{plural}:",
        )
    except Exception as e:  # noqa: BLE001
        log.error("search_emails failed: %s", e)
        return "Sorry, I couldn't search your emails right now."


@tool(
    name="send_email",
    description=(
        "Compose and send a plain-text email immediately from the connected "
        "Gmail account. Provide the recipient address, a subject and the body."
    ),
    parameters={
        "type": "object",
        "properties": {
            "to": {
                "type": "string",
                "description": "Recipient email address.",
            },
            "subject": {
                "type": "string",
                "description": "Subject line of the email.",
            },
            "body": {
                "type": "string",
                "description": "Plain-text body of the email.",
            },
        },
        "required": ["to", "subject", "body"],
    },
)
def send_email(to=None, subject=None, body=None):
    try:
        if not to or not str(to).strip():
            return "Who should I send the email to?"
        to = str(to).strip()

        service = _get_service()
        if isinstance(service, str):
            return service  # setup or error message

        raw = _build_raw_message(to, subject or "", body or "")
        service.users().messages().send(
            userId="me", body={"raw": raw}
        ).execute()

        subj = (subject or "").strip()
        if subj:
            return f"Email sent to {to} with subject '{_shorten(subj, 60)}'."
        return f"Email sent to {to}."
    except Exception as e:  # noqa: BLE001
        log.error("send_email failed: %s", e)
        return "Sorry, I couldn't send that email."


@tool(
    name="draft_email",
    description=(
        "Compose a plain-text email and save it as a draft in Gmail WITHOUT "
        "sending it. Useful for preparing a message to review and send later."
    ),
    parameters={
        "type": "object",
        "properties": {
            "to": {
                "type": "string",
                "description": "Recipient email address.",
            },
            "subject": {
                "type": "string",
                "description": "Subject line of the draft.",
            },
            "body": {
                "type": "string",
                "description": "Plain-text body of the draft.",
            },
        },
        "required": ["to", "subject", "body"],
    },
)
def draft_email(to=None, subject=None, body=None):
    try:
        if not to or not str(to).strip():
            return "Who should the draft be addressed to?"
        to = str(to).strip()

        service = _get_service()
        if isinstance(service, str):
            return service  # setup or error message

        raw = _build_raw_message(to, subject or "", body or "")
        service.users().drafts().create(
            userId="me", body={"message": {"raw": raw}}
        ).execute()

        subj = (subject or "").strip()
        if subj:
            return f"Draft saved for {to} with subject '{_shorten(subj, 60)}'."
        return f"Draft saved for {to}."
    except Exception as e:  # noqa: BLE001
        log.error("draft_email failed: %s", e)
        return "Sorry, I couldn't save that draft."
