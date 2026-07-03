"""File operation tools for NEXUS v5 (Windows-friendly).

Exposes a family of filesystem tools to the LLM via the ``@tool`` decorator:
create / read / write / append / delete files, make / move / copy folders,
search for files, organize a folder by file type, open a path in Explorer, and
list a directory.

Every tool returns a short, voice-friendly string and never raises - all work
is wrapped in try/except and failures are logged and reported gracefully.

Path resolution (``_resolve``):
- ``~`` expands to the user home.
- Absolute paths are used as-is.
- A bare name (no directory separators) is looked up against the common user
  folders Desktop / Downloads / Documents: an existing match wins, otherwise it
  defaults to the Desktop so newly created items land somewhere obvious.
- Relative paths with separators resolve against the user home.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from core.registry import tool
from core.context import ctx  # noqa: F401 - part of the tool contract / available to authors
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_HOME = Path.home()

# Common user folders a bare name may live in (Desktop is the create default).
_USER_DIRS = [
    _HOME / "Desktop",
    _HOME / "Downloads",
    _HOME / "Documents",
]

# Extension -> category subfolder used by organize_folder().
_CATEGORIES: dict[str, str] = {
    # Images
    ".jpg": "Images", ".jpeg": "Images", ".png": "Images", ".gif": "Images",
    ".bmp": "Images", ".tiff": "Images", ".tif": "Images", ".webp": "Images",
    ".svg": "Images", ".heic": "Images", ".ico": "Images", ".raw": "Images",
    # Videos
    ".mp4": "Videos", ".mkv": "Videos", ".mov": "Videos", ".avi": "Videos",
    ".wmv": "Videos", ".flv": "Videos", ".webm": "Videos", ".m4v": "Videos",
    ".mpeg": "Videos", ".mpg": "Videos", ".3gp": "Videos",
    # Audio
    ".mp3": "Audio", ".wav": "Audio", ".flac": "Audio", ".aac": "Audio",
    ".ogg": "Audio", ".m4a": "Audio", ".wma": "Audio", ".opus": "Audio",
    ".mid": "Audio", ".midi": "Audio",
    # Documents
    ".pdf": "Documents", ".doc": "Documents", ".docx": "Documents",
    ".txt": "Documents", ".rtf": "Documents", ".odt": "Documents",
    ".md": "Documents", ".tex": "Documents", ".epub": "Documents",
    ".pages": "Documents",
    # Spreadsheets
    ".xls": "Spreadsheets", ".xlsx": "Spreadsheets", ".csv": "Spreadsheets",
    ".ods": "Spreadsheets", ".tsv": "Spreadsheets",
    # Presentations
    ".ppt": "Presentations", ".pptx": "Presentations", ".odp": "Presentations",
    ".key": "Presentations",
    # Archives
    ".zip": "Archives", ".rar": "Archives", ".7z": "Archives", ".tar": "Archives",
    ".gz": "Archives", ".bz2": "Archives", ".xz": "Archives", ".iso": "Archives",
    # Programs / installers
    ".exe": "Programs", ".msi": "Programs", ".bat": "Programs", ".cmd": "Programs",
    ".apk": "Programs", ".jar": "Programs",
    # Code
    ".py": "Code", ".js": "Code", ".ts": "Code", ".html": "Code", ".htm": "Code",
    ".css": "Code", ".json": "Code", ".xml": "Code", ".c": "Code", ".cpp": "Code",
    ".h": "Code", ".java": "Code", ".cs": "Code", ".go": "Code", ".rs": "Code",
    ".rb": "Code", ".php": "Code", ".sh": "Code", ".sql": "Code", ".yml": "Code",
    ".yaml": "Code", ".ipynb": "Code",
}


def _resolve(path: str) -> Path:
    """Resolve a user-supplied path string to an absolute ``Path``.

    See the module docstring for the resolution rules.
    """
    if path is None:
        raise ValueError("No path was provided.")
    raw = str(path).strip().strip('"').strip("'")
    if not raw:
        raise ValueError("No path was provided.")

    # Expand ~ and environment variables (e.g. %USERPROFILE%).
    expanded = os.path.expandvars(os.path.expanduser(raw))
    p = Path(expanded)

    # Absolute path: use as-is.
    if p.is_absolute():
        return p

    # Does it contain a directory separator? If so it's a relative path.
    has_sep = ("/" in raw) or ("\\" in raw)
    if has_sep:
        return (_HOME / p).resolve()

    # Bare name: try to find it in common user folders.
    for base in _USER_DIRS:
        candidate = base / raw
        if candidate.exists():
            return candidate

    # Not found anywhere: default location is the Desktop.
    return _USER_DIRS[0] / raw


# Extra folders NEXUS itself writes into, searched when resolving a file to OPEN
# (so "preview the todo list" finds it even if the LLM passes a wrong path).
def _nexus_dirs() -> list[Path]:
    out = [_HOME / "Desktop", _HOME / "Downloads", _HOME / "Documents"]
    nx = _HOME / "Desktop" / "NEXUS"            # the organized output folder
    out.append(nx)
    for sub in ("Projects", "Sites", "Apps", "Research", "Documents",
                "Posters", "Inbox"):
        out.append(nx / sub)
    # legacy scattered locations (older files that haven't been moved)
    for sub in ("NEXUS_Research", "NEXUS_Projects", "NEXUS_Sites", "NEXUS_Apps"):
        out.append(_HOME / "Desktop" / sub)
    return out


class _Ambiguous(Exception):
    """Raised when a bare name for a destructive op matches >1 candidate."""


def _resolve_strict(path: str) -> Path:
    """Resolve a path for a DESTRUCTIVE op (delete) without silent guessing.

    A bare name (no separators, not absolute) must match exactly ONE existing
    file/folder across the common user dirs. If it matches several, refuse and
    ask the user to give the full path instead of picking one arbitrarily.
    Anything else (separators / absolute / not found) falls back to ``_resolve``
    so behaviour is unchanged for explicit paths.
    """
    raw = str(path or "").strip().strip('"').strip("'")
    expanded = os.path.expandvars(os.path.expanduser(raw)) if raw else raw
    has_sep = ("/" in raw) or ("\\" in raw)
    if raw and not has_sep and not Path(expanded).is_absolute():
        hits = [b / raw for b in _USER_DIRS if (b / raw).exists()]
        if len(hits) > 1:
            opts = " or ".join(str(h) for h in hits)
            raise _Ambiguous(
                f"I found more than one '{raw}': {opts}. "
                "Tell me the full path of the one to delete."
            )
        if hits:
            return hits[0]
    return _resolve(path)


def _resolve_existing(path: str) -> Path | None:
    """Resolve a path to an EXISTING file, tolerating wrong/placeholder paths.

    Order: the literal resolved path; then the BASENAME searched across the
    common user + NEXUS folders (handles LLM placeholders like
    'path/to/Todo_List.md'); then a shallow glob on the Desktop. Returns the
    first existing match, or ``None`` if nothing is found.
    """
    try:
        direct = _resolve(path)
        if direct.exists():
            return direct
    except Exception:
        direct = None

    raw = str(path or "").strip().strip('"').strip("'")
    name = os.path.basename(raw.replace("\\", "/")).strip()
    if not name:
        return None

    for base in _nexus_dirs():
        cand = base / name
        try:
            if cand.exists():
                return cand
        except Exception:
            continue

    # Case-insensitive shallow search on the Desktop (newest match wins).
    try:
        matches = [p for p in (_HOME / "Desktop").glob("*")
                   if p.is_file() and p.name.lower() == name.lower()]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime)
    except Exception:
        pass
    return None


def _track_last_file(target: Path) -> None:
    """Remember the most recently created/saved file on the shared context, so
    a follow-up 'open/preview it' can find the real path without guessing."""
    try:
        from core.context import ctx
        ctx.last_file = str(target)
    except Exception:
        pass


def _short(path: Path) -> str:
    """A short, speakable label for a path (just its final name)."""
    name = path.name or str(path)
    return name


def _human_size(num: int) -> str:
    """Human-readable byte size."""
    size = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #

@tool(
    name="create_file",
    description=(
        "Create a new text file with the given content. If the file already "
        "exists it is overwritten. A bare filename is created on the Desktop."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path or filename to create."},
            "content": {"type": "string", "description": "Text content to write into the file."},
        },
        "required": ["path"],
    },
)
def create_file(path, content=""):
    try:
        target = _resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content if content is not None else "", encoding="utf-8")
        _track_last_file(target)
        # Return the FULL path so a follow-up "open/preview it" uses the real
        # location instead of guessing.
        return f"Created file {target.name} at {target}."
    except Exception as e:
        log.error("create_file failed: %s", e)
        return "Sorry, I couldn't create that file."


@tool(
    name="read_file",
    description=(
        "Read and return the text content of a file. Long files are truncated "
        "for a spoken reply."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path or filename to read."},
        },
        "required": ["path"],
    },
)
def read_file(path):
    try:
        target = _resolve(path)
        if not target.exists():
            return f"I couldn't find {_short(target)}."
        if target.is_dir():
            return f"{_short(target)} is a folder, not a file."
        text = target.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            return f"{_short(target)} is empty."
        limit = 2000
        if len(text) > limit:
            return f"{_short(target)} (showing first {limit} characters):\n" + text[:limit]
        return text
    except Exception as e:
        log.error("read_file failed: %s", e)
        return "Sorry, I couldn't read that file."


@tool(
    name="write_file",
    description=(
        "Write text to a file, replacing any existing content. Creates the file "
        "(and parent folders) if needed. A bare filename writes to the Desktop."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path or filename to write."},
            "content": {"type": "string", "description": "Text content to write."},
        },
        "required": ["path", "content"],
    },
)
def write_file(path, content=""):
    try:
        target = _resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content if content is not None else "", encoding="utf-8")
        _track_last_file(target)
        return f"Wrote to {target.name} at {target}."
    except Exception as e:
        log.error("write_file failed: %s", e)
        return "Sorry, I couldn't write that file."


@tool(
    name="append_file",
    description=(
        "Append text to the end of a file. Creates the file if it does not exist."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path or filename to append to."},
            "content": {"type": "string", "description": "Text content to append."},
        },
        "required": ["path", "content"],
    },
)
def append_file(path, content=""):
    try:
        target = _resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(content if content is not None else "")
        _track_last_file(target)
        return f"Appended to {target.name} at {target}."
    except Exception as e:
        log.error("append_file failed: %s", e)
        return "Sorry, I couldn't append to that file."


def _md_text_to_preview_html(title: str, text: str) -> str:
    """Wrap markdown/plain text in a clean, readable HTML preview page."""
    try:
        from tools.documents import _md_to_html, _html_escape  # lazy
        body = _md_to_html(text or "")
        safe_title = _html_escape(title)
    except Exception:
        import html as _html
        safe_title = _html.escape(title)
        body = "<pre>" + _html.escape(text or "") + "</pre>"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{safe_title}</title><style>"
        "body{font-family:'Segoe UI',Roboto,Arial,sans-serif;max-width:820px;"
        "margin:40px auto;padding:0 24px;line-height:1.7;color:#1f2933;}"
        "h1,h2,h3{color:#0F2A43;line-height:1.25;}h1{border-bottom:2px solid #1C6E8C;"
        "padding-bottom:8px;}code{background:#eef3f6;padding:2px 6px;border-radius:4px;}"
        "ul{padding-left:22px;}li{margin:4px 0;}a{color:#1C6E8C;}"
        "pre{background:#f4f7f9;padding:14px;border-radius:8px;overflow:auto;}"
        f"</style></head><body><h1>{safe_title}</h1>{body}</body></html>"
    )


@tool(
    name="open_file",
    description=(
        "Open or PREVIEW a file the user refers to (e.g. 'open the todo list', "
        "'preview that file in Chrome'). Resolves the real saved location even if "
        "given a rough/partial name, and falls back to the most recently created "
        "file. Markdown/text files are rendered into a clean page and shown in the "
        "browser; other files open with their default app. Pass no path to open "
        "the last file NEXUS created."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File name or path to open. Optional - omit to open "
                "the most recently created/saved file.",
            },
            "in_browser": {
                "type": "boolean",
                "description": "If true, preview the file in the web browser "
                "(default true for text/markdown/html, false otherwise).",
            },
        },
        "required": [],
    },
)
def open_file(path=None, in_browser=None):
    try:
        target = None
        if path and str(path).strip():
            target = _resolve_existing(path)
        if target is None:
            # Fall back to the most recently created/saved file.
            try:
                from core.context import ctx
                if getattr(ctx, "last_file", None):
                    cand = Path(ctx.last_file)
                    if cand.exists():
                        target = cand
            except Exception:
                pass
        if target is None:
            return ("I couldn't find that file. Tell me the exact name, or create "
                    "it first and I'll open it.")

        suffix = target.suffix.lower()
        text_like = suffix in (".md", ".markdown", ".txt", ".log", ".csv", ".json",
                               ".py", ".js", ".html", ".htm", ".xml", ".yml", ".yaml")
        want_browser = in_browser if isinstance(in_browser, bool) else text_like

        # For HTML, open directly. For markdown/text, render a clean preview page.
        if want_browser and suffix in (".html", ".htm"):
            url = target.resolve().as_uri()
        elif want_browser and text_like:
            try:
                raw = target.read_text(encoding="utf-8", errors="replace")
            except Exception:
                raw = ""
            html = _md_text_to_preview_html(target.stem.replace("_", " "), raw)
            preview = target.with_name(f"_preview_{target.stem}.html")
            preview.write_text(html, encoding="utf-8")
            url = preview.resolve().as_uri()
        else:
            want_browser = False
            url = None

        if want_browser and url:
            try:
                from tools.browser import _open as _browser_open  # lazy
                ok = _browser_open(url)
            except Exception:
                import webbrowser
                ok = webbrowser.open(url, new=2)
            if ok:
                return f"Opening {target.name} in your browser."

        # Non-browser path: hand to the OS default application.
        os.startfile(str(target))  # type: ignore[attr-defined]
        return f"Opening {target.name}."
    except Exception as e:  # noqa: BLE001
        log.error("open_file failed: %s", e)
        return "Sorry, I couldn't open that file."


@tool(
    name="delete_path",
    description=(
        "Delete a file or an entire folder (and its contents). Use with care - "
        "this is permanent."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File or folder path to delete."},
        },
        "required": ["path"],
    },
)
def delete_path(path):
    try:
        try:
            target = _resolve_strict(path)
        except _Ambiguous as amb:
            return str(amb)
        if not target.exists():
            return f"I couldn't find {_short(target)} to delete."

        # Never wipe a top-level user folder (Desktop/Downloads/Documents) or
        # the home dir itself — that would be catastrophic, irreversible loss.
        try:
            resolved = target.resolve()
        except Exception:  # noqa: BLE001
            resolved = target
        protected = {p.resolve() for p in _USER_DIRS} | {_HOME.resolve()}
        if resolved in protected:
            return (f"I won't delete the top-level folder {target}. "
                    "Pick a specific file or subfolder.")

        # Record the ABSOLUTE path actually being removed before doing it.
        log.info("delete_path removing %s", resolved)
        if target.is_dir():
            shutil.rmtree(target)
            return f"Deleted the folder {target}."
        target.unlink()
        return f"Deleted {target}."
    except Exception as e:
        log.error("delete_path failed: %s", e)
        return "Sorry, I couldn't delete that."


@tool(
    name="make_folder",
    description=(
        "Create a new folder (including any missing parent folders). A bare name "
        "is created on the Desktop."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Folder path or name to create."},
        },
        "required": ["path"],
    },
)
def make_folder(path):
    try:
        target = _resolve(path)
        if target.exists():
            return f"The folder {_short(target)} already exists."
        target.mkdir(parents=True, exist_ok=True)
        return f"Created the folder {_short(target)}."
    except Exception as e:
        log.error("make_folder failed: %s", e)
        return "Sorry, I couldn't create that folder."


@tool(
    name="move_path",
    description=(
        "Move or rename a file or folder from a source path to a destination "
        "path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Source file or folder path."},
            "dst": {"type": "string", "description": "Destination path or folder."},
        },
        "required": ["src", "dst"],
    },
)
def move_path(src, dst):
    try:
        source = _resolve(src)
        if not source.exists():
            return f"I couldn't find {_short(source)} to move."
        dest = _resolve(dst)
        # If destination is an existing folder, move into it keeping the name.
        if dest.is_dir():
            dest = dest / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))
        return f"Moved {_short(source)} to {_short(dest)}."
    except Exception as e:
        log.error("move_path failed: %s", e)
        return "Sorry, I couldn't move that."


@tool(
    name="copy_path",
    description=(
        "Copy a file or folder from a source path to a destination path. Folders "
        "are copied recursively."
    ),
    parameters={
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Source file or folder path."},
            "dst": {"type": "string", "description": "Destination path or folder."},
        },
        "required": ["src", "dst"],
    },
)
def copy_path(src, dst):
    try:
        source = _resolve(src)
        if not source.exists():
            return f"I couldn't find {_short(source)} to copy."
        dest = _resolve(dst)
        if source.is_dir():
            if dest.is_dir():
                dest = dest / source.name
            shutil.copytree(source, dest, dirs_exist_ok=True)
            return f"Copied the folder {_short(source)} to {_short(dest)}."
        if dest.is_dir():
            dest = dest / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        return f"Copied {_short(source)} to {_short(dest)}."
    except Exception as e:
        log.error("copy_path failed: %s", e)
        return "Sorry, I couldn't copy that."


@tool(
    name="search_files",
    description=(
        "LIST files/folders whose name contains the query (a text list of names "
        "only — it does NOT open or send anything). If the user wants to RECEIVE a "
        "file on their phone, use send_to_phone instead. Searches Desktop, "
        "Downloads and Documents by default."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text to match in file/folder names."},
            "root": {
                "type": "string",
                "description": "Folder to search in. Omit to search the common user folders.",
            },
        },
        "required": ["query"],
    },
)
def search_files(query, root=None):
    try:
        q = str(query or "").strip().lower()
        if not q:
            return "Please tell me what to search for."

        if root:
            roots = [_resolve(root)]
        else:
            roots = _search_roots()

        if not roots:
            return "I couldn't find a folder to search in."

        max_results = 25
        max_scanned = 50000
        matches: list[Path] = []
        scanned = 0
        capped = False  # True only when results were genuinely limited.

        for base in roots:
            if capped:
                break
            if not base.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                for name in list(dirnames) + filenames:
                    scanned += 1
                    if q in name.lower():
                        matches.append(Path(dirpath) / name)
                        if len(matches) >= max_results:
                            capped = True
                            break
                    if scanned >= max_scanned:
                        capped = True
                        break
                if capped:
                    break

        if not matches:
            return f"I didn't find anything matching '{query}'."

        count = len(matches)
        names = ", ".join(_short(m) for m in matches[:10])
        # Only say "+" / "and more" when results were actually truncated.
        suffix = "+" if capped else ""
        more = " and more" if (capped or count > 10) else ""
        plural = "match" if count == 1 else "matches"
        return f"Found {count}{suffix} {plural}: {names}{more}."
    except Exception as e:
        log.error("search_files failed: %s", e)
        return "Sorry, I couldn't complete the search."


_IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")


def _norm(s: str) -> str:
    """Lowercase + treat spaces/underscores/hyphens/dots as one separator, so
    'best laptops' matches 'best_laptops_2026'."""
    return re.sub(r"[\s_\-.]+", " ", str(s or "").lower()).strip()


def _search_roots() -> list[Path]:
    """Folders to scan when finding a file to send — the common user folders
    PLUS OneDrive-redirected variants and Pictures/Videos (Windows often puts the
    real Desktop/Documents under OneDrive)."""
    h = _HOME
    cands = [h / "Desktop", h / "Downloads", h / "Documents",
             h / "OneDrive" / "Desktop", h / "OneDrive" / "Documents",
             h / "OneDrive" / "Downloads", h / "Pictures", h / "Videos", h / "Music"]
    out, seen = [], set()
    for c in cands:
        try:
            if c.exists() and str(c).lower() not in seen:
                seen.add(str(c).lower()); out.append(c)
        except Exception:  # noqa: BLE001
            pass
    return out


def _score_match(name: str, qn: str) -> int:
    """Rank how well a file/folder name matches the (normalized) query ``qn``."""
    n = _norm(name)
    stem = _norm(os.path.splitext(name)[0])
    if not qn:
        return 0
    if n == qn or stem == qn:
        return 100
    if n.startswith(qn) or stem.startswith(qn):
        return 70
    if qn in n:
        return 50
    toks = [t for t in qn.split() if t]
    if toks and all(t in n for t in toks):   # all query words present
        return 40
    return 0


def _find_target(query: str):
    """Find the best matching file/folder on the laptop for ``query``.

    Tries an exact resolve first, then a recursive search across the common user
    folders. Returns (best_path, total_matches) or (None, 0).
    """
    q = str(query or "").strip().strip('"').strip("'")
    if not q:
        return None, 0
    # 1) direct/exact resolve (handles 'report.pdf', full paths, NEXUS dirs).
    direct = _resolve_existing(query)
    if direct is not None:
        return direct, 1
    # 2) recursive ranked search (space/underscore-insensitive).
    qn = _norm(q)
    roots = _search_roots()
    scanned = 0
    scored: list[tuple[int, float, Path]] = []
    for base in roots:
        for dirpath, dirnames, filenames in os.walk(base):
            # skip noisy/huge dirs
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in ("node_modules", "__pycache__",
                                                ".git", ".venv", "appdata")]
            for nm in list(dirnames) + filenames:
                scanned += 1
                s = _score_match(nm, qn)
                if s:
                    p = Path(dirpath) / nm
                    try:
                        mtime = p.stat().st_mtime
                    except Exception:  # noqa: BLE001
                        mtime = 0
                    scored.append((s, mtime, p))
                if scanned >= 200000:
                    break
            if scanned >= 200000:
                break
    if not scored:
        return None, 0
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return scored[0][2], len(scored)


def _search_hint(query: str) -> str:
    """When an exact-ish match fails, suggest a few loosely-related names so the
    user can pick. Matches on any single query token (>=3 chars)."""
    toks = [t for t in _norm(query).split() if len(t) >= 3]
    if not toks:
        return ""
    found: list[str] = []
    scanned = 0
    for base in _search_roots():
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in ("node_modules", "__pycache__",
                                                ".git", ".venv", "appdata")]
            for nm in list(dirnames) + filenames:
                scanned += 1
                nn = _norm(nm)
                if any(t in nn for t in toks):
                    found.append(nm)
                    if len(found) >= 6:
                        break
            if len(found) >= 8 or scanned >= 120000:
                break
        if len(found) >= 8 or scanned >= 120000:
            break
    if not found:
        return " Tell me the exact name and I'll grab it."
    return " Did you mean: " + ", ".join(found[:6]) + "?"


def _zip_folder(folder: Path) -> str | None:
    """Zip a folder (skip junk dirs) into NEXUS_Inbox for sending. Returns path."""
    import zipfile
    skip = {"node_modules", "__pycache__", ".git", ".venv", "dist", "build"}
    try:
        out = nexus_dir("Inbox") / f"{folder.name}.zip"
        n = 0
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in folder.rglob("*"):
                if f.is_file() and not any(s in f.parts for s in skip):
                    zf.write(f, f.relative_to(folder)); n += 1
        return str(out) if (n and out.stat().st_size > 0) else None
    except Exception as e:  # noqa: BLE001
        log.warning("zip folder failed: %s", e)
        return None


@tool(
    name="send_to_phone",
    description=(
        "PREFERRED for 'send/give/get ME a file or folder' requests: finds a file "
        "or folder on this laptop by name and actually SENDS it to the user's phone "
        "over Telegram. Use this (NOT search_files, which only lists names) whenever "
        "the user wants to RECEIVE a file on their phone — 'send me my resume', "
        "'find report.pdf and send it to me', 'mujhe wo folder/file bhej do', 'wo "
        "pdf mobile pe bhejo'. Folders are zipped; images sent as photos; else a "
        "document."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Name (or part of the name) of the file/folder to "
                "find and send, e.g. 'resume', 'budget.xlsx', 'cafe_landing'.",
            },
        },
        "required": ["query"],
    },
)
def send_to_phone(query):
    try:
        if not query or not str(query).strip():
            return "What file or folder should I find and send?"
        log.info("send_to_phone: searching for %r", query)
        target, n = _find_target(query)
        if target is None:
            log.info("send_to_phone: no match for %r", query)
            hint = _search_hint(query)
            return (f"I couldn't find anything named '{query}' on your laptop "
                    f"(searched Desktop, Downloads and Documents).{hint}")
        log.info("send_to_phone: matched %s (of %d) for %r", target, n, query)

        try:
            from integrations import telegram_bot as tg
        except Exception:  # noqa: BLE001
            return "The mobile (Telegram) bridge isn't available right now."

        extra = f" (best of {n} matches)" if n > 1 else ""

        # Folder -> zip it.
        if target.is_dir():
            z = _zip_folder(target)
            if not z:
                return f"I found the folder {target.name} but couldn't zip it to send."
            ok = tg.send_document(z, f"📦 {target.name} (folder){extra}")
            return (f"Sent the folder {target.name} to your phone as a zip{extra}."
                    if ok else
                    f"I found {target.name} but couldn't send it — is the mobile bridge running?")

        # File: too big for Telegram's bot limit?
        try:
            size_mb = target.stat().st_size / (1024 * 1024)
        except Exception:  # noqa: BLE001
            size_mb = 0
        if size_mb > 49:
            return (f"'{target.name}' is {size_mb:.0f} MB — too big to send over "
                    "Telegram (limit ~50 MB).")

        is_img = target.suffix.lower() in _IMG_EXTS
        ok = (tg.send_photo(str(target), f"🖼️ {target.name}{extra}") if is_img
              else tg.send_document(str(target), f"📄 {target.name}{extra}"))
        if ok:
            return f"Sent {target.name} to your phone{extra}."
        return (f"I found {target.name} but couldn't send it to your phone — make "
                "sure the mobile bridge is running.")
    except Exception as e:  # noqa: BLE001
        log.error("send_to_phone failed: %s", e)
        return "Sorry, I couldn't find and send that."


@tool(
    name="organize_folder",
    description=(
        "Tidy a folder by sorting its loose files into category subfolders "
        "(Images, Videos, Audio, Documents, Spreadsheets, Presentations, "
        "Archives, Programs, Code, Other) based on file type. Defaults to the "
        "Downloads folder."
    ),
    parameters={
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Folder to organize. Omit to organize Downloads.",
            },
        },
        "required": [],
    },
)
def organize_folder(folder=None):
    try:
        if folder:
            base = _resolve(folder)
        else:
            base = _HOME / "Downloads"

        if not base.exists() or not base.is_dir():
            return f"I couldn't find the folder {_short(base)}."

        moved = 0
        category_dirs = set(_CATEGORIES.values()) | {"Other"}

        for entry in list(base.iterdir()):
            try:
                # Skip subfolders (including our own category folders) and hidden files.
                if entry.is_dir():
                    continue
                if entry.name.startswith("."):
                    continue
                ext = entry.suffix.lower()
                category = _CATEGORIES.get(ext, "Other")
                # Don't try to sort a file that is already inside a category name match.
                dest_dir = base / category
                dest_dir.mkdir(exist_ok=True)
                dest = dest_dir / entry.name
                # Avoid clobbering: add a numeric suffix if needed.
                if dest.exists():
                    stem, suffix = entry.stem, entry.suffix
                    n = 1
                    while dest.exists():
                        dest = dest_dir / f"{stem} ({n}){suffix}"
                        n += 1
                shutil.move(str(entry), str(dest))
                moved += 1
            except Exception as inner:  # one bad file shouldn't stop the rest
                log.warning("organize_folder skipped %s: %s", entry, inner)
                continue

        # Clean up empty category folders we may have created.
        for cat in category_dirs:
            d = base / cat
            try:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
            except Exception:
                pass

        if moved == 0:
            return f"There was nothing to organize in {_short(base)}."
        plural = "file" if moved == 1 else "files"
        return f"Organized {moved} {plural} in {_short(base)} by type."
    except Exception as e:
        log.error("organize_folder failed: %s", e)
        return "Sorry, I couldn't organize that folder."


@tool(
    name="open_in_explorer",
    description=(
        "Open a file or folder in Windows File Explorer. If it's a file, its "
        "containing folder is opened with the file selected."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File or folder path to reveal."},
        },
        "required": ["path"],
    },
)
def open_in_explorer(path):
    try:
        target = _resolve(path)
        if not target.exists():
            return f"I couldn't find {_short(target)}."
        if target.is_dir():
            os.startfile(str(target))  # type: ignore[attr-defined]
            return f"Opened {_short(target)} in Explorer."
        # Select the file inside its folder.
        subprocess.Popen(["explorer", "/select,", str(target)])
        return f"Showing {_short(target)} in Explorer."
    except Exception as e:
        log.error("open_in_explorer failed: %s", e)
        # Fallback: try to open the parent folder.
        try:
            target = _resolve(path)
            os.startfile(str(target.parent))  # type: ignore[attr-defined]
            return f"Opened the folder for {_short(target)}."
        except Exception:
            return "Sorry, I couldn't open that in Explorer."


@tool(
    name="list_dir",
    description=(
        "List the contents of a folder (subfolders and files). Defaults to the "
        "Desktop when no path is given."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Folder path to list. Omit for the Desktop.",
            },
        },
        "required": [],
    },
)
def list_dir(path=None):
    try:
        target = _resolve(path) if path else (_HOME / "Desktop")
        if not target.exists():
            return f"I couldn't find {_short(target)}."
        if not target.is_dir():
            size = _human_size(target.stat().st_size)
            return f"{_short(target)} is a file ({size}), not a folder."

        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        if not entries:
            return f"{_short(target)} is empty."

        folders = [e.name for e in entries if e.is_dir()]
        files = [e.name for e in entries if e.is_file()]

        parts: list[str] = []
        if folders:
            shown = ", ".join(folders[:15])
            extra = f" (+{len(folders) - 15} more)" if len(folders) > 15 else ""
            parts.append(f"{len(folders)} folders: {shown}{extra}")
        if files:
            shown = ", ".join(files[:15])
            extra = f" (+{len(files) - 15} more)" if len(files) > 15 else ""
            parts.append(f"{len(files)} files: {shown}{extra}")

        return f"In {_short(target)} - " + "; ".join(parts) + "."
    except Exception as e:
        log.error("list_dir failed: %s", e)
        return "Sorry, I couldn't list that folder."
