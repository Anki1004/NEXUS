"""Claude/Anthropic *skills* discovery and indexing for NEXUS v5.

A "skill" here is a Claude Skill living on disk as a ``SKILL.md`` file with YAML
frontmatter (``name`` / ``description``) plus free-form markdown guidance. This
module finds every such file under a couple of well-known roots, parses out the
name + description, caches the result to ``data/skills_index.json``, and offers
small helpers to load the index, pick the best skill for a task, and read a
skill's body.

Two roots are scanned:

* ``~/.claude/skills``                  - the user's core skills, laid out as
  ``<root>/<name>/SKILL.md``.
* ``~/.claude/plugins/marketplaces``    - plugin skills nested arbitrarily deep
  as ``.../skills/<name>/SKILL.md``.

To keep this resilient we just walk both roots recursively looking for any
``SKILL.md`` (case-insensitive), so either layout - and any future one - is
handled by the same code path.

Nothing here is on the hot path of the assistant; it's pure standard library
(``pathlib`` / ``re`` / ``json``) so it has no third-party dependencies and can
never break startup. Heavier optional parsers (PyYAML) are imported lazily and
only used if present - a tiny hand-rolled frontmatter parser is the fallback.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from core.logger import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
# Where to look for SKILL.md files. The first holds the user's core skills as
# <root>/<name>/SKILL.md; the second nests plugin skills deeper, as
# .../skills/<name>/SKILL.md. We scan both recursively.
# Derive from the current user's home dir so discovery works on any account and
# the shareable zip carries no hard-coded username. An optional env override
# (os.pathsep-separated paths) is prepended for non-default layouts, e.g.
# NEXUS_SKILL_ROOTS="C:\\a;D:\\b".
_HOME = Path.home()
SKILL_ROOTS = [
    str(_HOME / ".claude" / "skills"),
    str(_HOME / ".claude" / "plugins" / "marketplaces"),
]
_extra = os.environ.get("NEXUS_SKILL_ROOTS", "").strip()
if _extra:
    SKILL_ROOTS = [p for p in _extra.split(os.pathsep) if p.strip()] + SKILL_ROOTS

# Cap how much of a SKILL.md body we ever hand back so a giant guide can't blow
# the LLM context window.
_MAX_SKILL_CHARS = 5000

# Tokens that carry no discriminating signal when scoring a task against a skill.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "my", "me", "i", "is", "are", "be", "do", "does", "can", "you", "please",
    "this", "that", "it", "as", "at", "by", "from", "into", "use", "using",
    "make", "create", "want", "need", "get", "some", "any", "all", "new",
    "skill", "skills", "help", "about", "how", "what", "when", "where",
    # Generic build/work verbs that carry little discriminating signal and
    # otherwise let a skill named "build-..." win for unrelated build tasks.
    "build", "made", "making", "generate", "generating", "do", "doing",
}


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def _data_dir() -> Path:
    """Return the NEXUS ``data`` directory, creating it if needed.

    Resolves from settings when available, else falls back to ``<root>/data``
    (project root is one level up from this ``core`` package).
    """
    base = None
    try:
        from core.context import ctx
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
        base = Path(__file__).resolve().parent.parent / "data"
    d = Path(base)
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return d


def _index_path() -> Path:
    return _data_dir() / "skills_index.json"


# --------------------------------------------------------------------------- #
# Frontmatter parsing
# --------------------------------------------------------------------------- #
def _split_frontmatter(text: str):
    """Return (frontmatter_str, body_str) for a SKILL.md.

    Frontmatter is the block between a leading ``---`` line and the next
    ``---`` line. If there is no such block, returns ("", text).
    """
    if not text:
        return "", ""
    # Normalise newlines and look for a leading '---'.
    stripped = text.lstrip("﻿")  # drop any BOM
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return "", text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            front = "\n".join(lines[1:i])
            body = "\n".join(lines[i + 1:])
            return front, body
    # No closing fence - treat the whole thing as body.
    return "", text


def _parse_frontmatter(front: str) -> dict:
    """Parse simple ``key: value`` YAML frontmatter into a dict.

    Tries PyYAML if available (handles quoting / multiline cleanly); otherwise
    falls back to a tolerant line-based parser good enough for ``name`` and
    ``description``.
    """
    front = front or ""
    if not front.strip():
        return {}

    # Prefer PyYAML when present.
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(front)
        if isinstance(data, dict):
            return {str(k).lower(): v for k, v in data.items()}
    except Exception:
        pass

    # Hand-rolled fallback: ``key: value`` per line, supporting a trailing
    # backslash / blank-continuation for folded descriptions.
    result: dict = {}
    current_key = None
    for raw in front.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        m = re.match(r"^([A-Za-z0-9_\-]+)\s*:\s*(.*)$", line)
        if m and not line.startswith((" ", "\t")):
            key = m.group(1).strip().lower()
            val = m.group(2).strip()
            val = val.strip("\"'")
            result[key] = val
            current_key = key
        elif current_key is not None:
            # Continuation of the previous value (indented / folded text).
            extra = line.strip().strip("\"'")
            if extra:
                result[current_key] = (str(result.get(current_key, "")) + " " + extra).strip()
    return result


def _first_heading(body: str) -> str:
    """Return the first markdown ``# heading`` text in ``body``, or ''."""
    for line in (body or "").splitlines():
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()
    return ""


def _parse_skill_file(path: Path):
    """Parse one SKILL.md into {"name","description","path"} or None on failure."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        log.debug("Could not read skill file %s: %s", path, e)
        return None

    front, body = _split_frontmatter(text)
    meta = _parse_frontmatter(front)

    # Folder name is the canonical fallback for the skill's name.
    folder_name = path.parent.name

    name = str(meta.get("name") or "").strip() or folder_name or path.stem
    description = str(meta.get("description") or "").strip()
    if not description:
        description = _first_heading(body) or "(no description)"

    # Keep descriptions to a sane single-line length for the index.
    description = " ".join(description.split())
    if len(description) > 600:
        description = description[:600].rstrip() + "..."

    return {
        "name": name,
        "description": description,
        "path": str(path),
    }


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #
def _iter_skill_files():
    """Yield every ``SKILL.md`` Path under the configured roots (recursively)."""
    seen_paths = set()
    for root in SKILL_ROOTS:
        try:
            root_path = Path(root)
        except Exception:
            continue
        if not root_path.exists():
            log.debug("Skill root does not exist: %s", root)
            continue
        try:
            # Case-insensitive match on the filename (Windows is already
            # case-insensitive, but be explicit for portability).
            for p in root_path.rglob("*"):
                try:
                    if p.is_file() and p.name.lower() == "skill.md":
                        rp = str(p.resolve())
                        if rp not in seen_paths:
                            seen_paths.add(rp)
                            yield p
                except Exception:
                    continue
        except Exception as e:  # noqa: BLE001
            log.warning("Failed scanning skill root %s: %s", root, e)


def index_skills() -> list[dict]:
    """Scan every SKILL.md, build the index, persist it, and return it.

    Returns a list of ``{"name","description","path"}`` dicts, de-duplicated by
    (case-insensitive) name - the first occurrence wins. Always writes the
    result to ``data/skills_index.json``.
    """
    skills: list[dict] = []
    by_name: dict[str, dict] = {}

    for path in _iter_skill_files():
        entry = _parse_skill_file(path)
        if not entry:
            continue
        key = entry["name"].strip().lower()
        if not key:
            continue
        if key in by_name:
            continue  # de-dupe by name; keep the first one found
        by_name[key] = entry
        skills.append(entry)

    skills.sort(key=lambda e: e["name"].lower())

    # Persist (best-effort; never fatal).
    try:
        from utils.helpers import save_json
        save_json(_index_path(), skills)
    except Exception:
        try:
            import json
            _index_path().write_text(
                json.dumps(skills, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:  # noqa: BLE001
            log.warning("Could not write skills index: %s", e)

    log.info("Indexed %d skill(s) from %d root(s).", len(skills), len(SKILL_ROOTS))
    return skills


def load_index() -> list[dict]:
    """Return the skills index, building it first if the cache is missing/empty."""
    data = None
    try:
        from utils.helpers import load_json
        data = load_json(_index_path(), None)
    except Exception:
        try:
            import json
            p = _index_path()
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = None

    if isinstance(data, list) and data:
        # Filter to well-formed entries only.
        clean = [
            e for e in data
            if isinstance(e, dict) and e.get("name") and e.get("path")
        ]
        if clean:
            return clean

    # Missing or empty - build it now.
    return index_skills()


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric word tokens, stopwords removed."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _score(task_tokens, name: str, description: str) -> float:
    """Score how well a skill matches the task tokens (higher = better)."""
    if not task_tokens:
        return 0.0
    name_tokens = set(_tokenize(name))
    desc_tokens = set(_tokenize(description))
    task_set = set(task_tokens)

    score = 0.0
    # Name overlaps are worth more than description overlaps.
    score += 3.0 * len(task_set & name_tokens)
    score += 1.0 * len(task_set & desc_tokens)

    # Reward a verbatim appearance of a *specific* skill name in the task. Only
    # for names long enough to be meaningful, so a short generic name can't
    # accidentally match a substring of the task.
    name_l = (name or "").strip().lower()
    if len(name_l) > 4:
        joined = " ".join(task_tokens)
        if name_l in joined or name_l.replace("-", " ") in joined:
            score += 4.0

    return score


def find_best(task: str):
    """Return the best-matching skill dict for ``task``, or None if none score.

    Scoring is simple case-insensitive keyword overlap between the task words
    and each skill's name + description (name matches weighted higher).
    """
    task = (task or "").strip()
    if not task:
        return None
    try:
        index = load_index()
    except Exception as e:  # noqa: BLE001
        log.error("find_best: could not load index: %s", e)
        return None
    if not index:
        return None

    task_tokens = _tokenize(task)
    if not task_tokens:
        return None

    best, best_score = None, 0.0
    for entry in index:
        try:
            s = _score(task_tokens, entry.get("name", ""), entry.get("description", ""))
        except Exception:
            s = 0.0
        if s > best_score:
            best, best_score = entry, s

    if best is not None and best_score > 0:
        log.debug("find_best('%s') -> %s (score %.1f)", task, best.get("name"), best_score)
        return best
    return None


# --------------------------------------------------------------------------- #
# Reading a skill body
# --------------------------------------------------------------------------- #
def read_skill(path) -> str:
    """Return the SKILL.md text at ``path``, truncated to ~5000 chars.

    Never raises: returns '' if the file can't be read.
    """
    try:
        p = Path(path)
        if not p.exists():
            return ""
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        log.warning("read_skill(%s) failed: %s", path, e)
        return ""
    if len(text) > _MAX_SKILL_CHARS:
        text = text[:_MAX_SKILL_CHARS].rstrip() + "\n...[truncated]"
    return text
