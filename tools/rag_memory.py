"""Local semantic search / RAG tools for NEXUS v5.

Builds a tiny, dependency-light "second brain" entirely on the user's machine:

* ``index_folder``      - read text-like files in a folder, chunk them, embed
                          each chunk with the local Ollama ``nomic-embed-text``
                          model, and persist the index to
                          ``data/vectors/<name>.json``.
* ``ingest_codebase``   - same as ``index_folder`` but tuned for source trees
                          (skips junk dirs, prefers code extensions).
* ``smart_file_search`` - embed a query and return the most semantically
                          similar chunks (file + snippet) via cosine similarity.
* ``consult_oracle``    - retrieve the top chunks for a question, then ask the
                          NEXUS LLM router to answer grounded in those chunks.

Embeddings come from the local Ollama server:
``POST {OLLAMA_HOST}/api/embeddings {"model": "nomic-embed-text", "prompt": text}``
which returns ``{"embedding": [...]}``. ``OLLAMA_HOST`` defaults to
``http://localhost:11434``.

All heavy / optional third-party imports (``requests``, ``numpy``) happen lazily
INSIDE the functions so a missing dependency or a stopped Ollama server only
disables this one module and never breaks NEXUS startup. Every tool catches its
own exceptions and returns a short, spoken-friendly string; nothing ever raises
out of a tool.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# Embedding model served by Ollama.
_EMBED_MODEL = "nomic-embed-text"

# Networking + chunking knobs.
_HTTP_TIMEOUT = 60        # seconds for any single embeddings request
_CHUNK_CHARS = 800        # target characters per chunk
_CHUNK_OVERLAP = 120      # characters of overlap between consecutive chunks
_MAX_FILE_BYTES = 2_000_000   # skip files larger than this (binary/huge logs)
_MAX_CHUNKS = 6000        # safety cap on chunks per index
_DEFAULT_TOP_K = 5        # default number of matches to return

# Extensions we know how to read as plain text.
_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst",
    ".py", ".pyw", ".json", ".jsonl",
    ".csv", ".tsv", ".log", ".ini", ".cfg",
    ".yaml", ".yml", ".toml", ".env",
    ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css",
    ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs",
    ".sh", ".bat", ".ps1", ".sql", ".xml",
}

# Code-only extensions used to tune ``ingest_codebase``.
_CODE_EXTS = {
    ".py", ".pyw", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h",
    ".cpp", ".hpp", ".cs", ".go", ".rs", ".sh", ".bat", ".ps1", ".sql",
    ".html", ".htm", ".css", ".json", ".yaml", ".yml", ".toml",
}

# Directories we never descend into (noise / huge / irrelevant).
_SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "node_modules", ".idea", ".vscode", "dist", "build", ".mypy_cache",
    ".pytest_cache", "site-packages", "_archive_v4.8", ".next", "target",
    "logs", "vectors",
}


# --------------------------------------------------------------------------- #
# Path / store helpers
# --------------------------------------------------------------------------- #
def _vectors_dir() -> Path:
    """Return (and create) the ``data/vectors`` directory."""
    try:
        base = Path(ctx.settings.DATA_DIR)
    except Exception:
        try:
            from config.settings import settings as _s
            base = Path(_s.DATA_DIR)
        except Exception:
            base = Path(__file__).resolve().parent.parent / "data"
    vdir = base / "vectors"
    try:
        vdir.mkdir(parents=True, exist_ok=True)
    except Exception as e:  # noqa: BLE001
        log.error("Could not create vectors dir %s: %s", vdir, e)
    return vdir


def _ollama_host() -> str:
    """Return the configured Ollama base URL (no trailing slash)."""
    host = ""
    try:
        host = (ctx.settings.get("OLLAMA_HOST", "") or "").strip()
    except Exception:
        host = ""
    if not host:
        try:
            from config.settings import settings as _s
            host = (_s.OLLAMA_HOST or "").strip()
        except Exception:
            host = ""
    return (host or "http://localhost:11434").rstrip("/")


def _safe_name(name) -> str:
    """Normalise an index name into a safe filename stem."""
    raw = str(name or "").strip()
    if not raw:
        return "default"
    keep = []
    for ch in raw:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    cleaned = "".join(keep).strip("._") or "default"
    return cleaned[:80]


def _index_path(name: str) -> Path:
    return _vectors_dir() / f"{_safe_name(name)}.json"


def _name_from_folder(folder: Path) -> str:
    """Derive a default index name from a folder path."""
    try:
        stem = folder.resolve().name
    except Exception:
        stem = str(folder)
    return _safe_name(stem or "index")


def _load_index(name: str) -> dict | None:
    """Load an index JSON, or None if missing/corrupt."""
    path = _index_path(name)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("chunks"), list):
            return data
        log.warning("Index %s has an unexpected shape; ignoring.", path)
        return None
    except Exception as e:  # noqa: BLE001
        log.error("Failed to read index %s: %s", path, e)
        return None


def _save_index(name: str, data: dict) -> None:
    """Persist an index JSON atomically (best effort)."""
    path = _index_path(name)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Reading / chunking
# --------------------------------------------------------------------------- #
def _read_text_file(path: Path) -> str:
    """Read a text file defensively; return '' on any problem."""
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            log.debug("Skipping large file: %s", path)
            return ""
    except Exception:
        return ""
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=enc, errors="strict") as fh:
                return fh.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception as e:  # noqa: BLE001
            log.debug("Could not read %s: %s", path, e)
            return ""
    # Last resort: lossy decode.
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except Exception:
        return ""


def _chunk_text(text: str) -> list[str]:
    """Split text into ~``_CHUNK_CHARS`` chunks with a little overlap.

    Prefers to break on paragraph / line boundaries so chunks stay coherent,
    but always makes forward progress so very long unbroken text still chunks.
    """
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= _CHUNK_CHARS:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    step = max(1, _CHUNK_CHARS - _CHUNK_OVERLAP)
    while start < n:
        end = min(start + _CHUNK_CHARS, n)
        window = text[start:end]
        # Try to end on a natural boundary within the back third of the window.
        if end < n:
            floor = int(len(window) * 0.6)
            cut = -1
            for sep in ("\n\n", "\n", ". ", "; ", ", ", " "):
                idx = window.rfind(sep)
                if idx >= floor:
                    cut = idx + len(sep)
                    break
            if cut > 0:
                window = window[:cut]
                end = start + cut
        piece = window.strip()
        if piece:
            chunks.append(piece)
        if end <= start:
            end = min(start + _CHUNK_CHARS, n)
        start = max(end - _CHUNK_OVERLAP, start + step) if end < n else n
        if len(chunks) >= _MAX_CHUNKS:
            log.warning("Hit max chunk cap (%d); truncating.", _MAX_CHUNKS)
            break
    return chunks


def _iter_files(folder: Path, exts: set[str]):
    """Yield candidate files under ``folder`` whose extension is in ``exts``."""
    for root, dirs, files in os.walk(folder):
        # Prune skip dirs in-place so os.walk never descends into them.
        dirs[:] = [d for d in dirs if d.lower() not in _SKIP_DIRS and not d.startswith(".")]
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in exts:
                yield Path(root) / fname


# --------------------------------------------------------------------------- #
# Embeddings (Ollama)
# --------------------------------------------------------------------------- #
def _embed_one(requests, host: str, text: str) -> list[float] | None:
    """Embed a single string via Ollama; return None on failure."""
    try:
        resp = requests.post(
            f"{host}/api/embeddings",
            json={"model": _EMBED_MODEL, "prompt": text},
            timeout=_HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        emb = resp.json().get("embedding")
        if isinstance(emb, list) and emb:
            return emb
        log.warning("Ollama returned an empty embedding.")
        return None
    except Exception as e:  # noqa: BLE001
        log.error("Embedding request failed: %s", e)
        return None


def _embed_many(texts: list[str]):
    """Embed a list of strings.

    Returns ``(embeddings, ok)`` where ``embeddings`` is a list aligned with
    ``texts`` (failed items are None) and ``ok`` is the count that succeeded.
    On a hard failure (no requests / Ollama unreachable on the very first call)
    returns ``(None, 0)`` so callers can emit a clear "needs setup" message.
    """
    try:
        import requests  # lazy: optional dep
    except Exception:
        return None, 0

    host = _ollama_host()
    embeddings: list = []
    ok = 0
    for i, text in enumerate(texts):
        emb = _embed_one(requests, host, text)
        if emb is None and i == 0 and ok == 0:
            # First call failed outright -> treat as Ollama unreachable.
            return None, 0
        if emb is not None:
            ok += 1
        embeddings.append(emb)
    return embeddings, ok


def _needs_setup_message() -> str:
    return (
        "Semantic memory needs the local Ollama server running with the "
        "nomic-embed-text model. Start Ollama and run: ollama pull nomic-embed-text."
    )


# --------------------------------------------------------------------------- #
# Similarity (numpy)
# --------------------------------------------------------------------------- #
def _search_index(index: dict, query: str, top_k: int):
    """Return a list of (score, chunk_dict) for the top matches.

    Returns the string ``"__needs_setup__"`` if embeddings are unavailable.
    """
    chunks = index.get("chunks") or []
    if not chunks:
        return []

    q_embs, ok = _embed_many([query])
    if q_embs is None or ok == 0 or not q_embs or q_embs[0] is None:
        return "__needs_setup__"

    try:
        import numpy as np  # lazy: present in the venv
    except Exception:
        return "__needs_setup__"

    q = np.asarray(q_embs[0], dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return []
    q = q / q_norm

    mat_rows = []
    keep = []
    dim = q.shape[0]
    for ch in chunks:
        emb = ch.get("embedding")
        if isinstance(emb, list) and len(emb) == dim:
            mat_rows.append(emb)
            keep.append(ch)
    if not mat_rows:
        return []

    mat = np.asarray(mat_rows, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0.0] = 1.0
    mat = mat / norms[:, None]
    scores = mat @ q  # cosine similarity (both sides L2-normalised)

    k = max(1, min(int(top_k), len(keep)))
    # argpartition for the top-k, then sort just those.
    top_idx = np.argpartition(-scores, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return [(float(scores[i]), keep[i]) for i in top_idx]


def _snippet(text: str, limit: int = 220) -> str:
    """One-line, trimmed snippet of a chunk for spoken / displayed output."""
    flat = " ".join((text or "").split())
    if len(flat) > limit:
        flat = flat[:limit].rstrip() + "..."
    return flat


# --------------------------------------------------------------------------- #
# Indexing core (shared by index_folder / ingest_codebase)
# --------------------------------------------------------------------------- #
def _do_index(folder, name, exts, label) -> str:
    """Read, chunk, embed and persist every matching file under ``folder``."""
    if not folder or not str(folder).strip():
        return "Please tell me which folder to index."
    base = Path(str(folder).strip()).expanduser()
    if not base.exists() or not base.is_dir():
        return f"I couldn't find the folder '{folder}'."

    idx_name = _safe_name(name) if name else _name_from_folder(base)

    files = list(_iter_files(base, exts))
    if not files:
        return f"No readable {label} files found in '{base.name}'."

    records: list[dict] = []
    skipped = 0
    for fpath in files:
        text = _read_text_file(fpath)
        if not text.strip():
            skipped += 1
            continue
        try:
            rel = str(fpath.relative_to(base))
        except Exception:
            rel = str(fpath)
        for piece in _chunk_text(text):
            records.append({"file": rel, "path": str(fpath), "text": piece})
            if len(records) >= _MAX_CHUNKS:
                break
        if len(records) >= _MAX_CHUNKS:
            break

    if not records:
        return f"There was nothing to index in '{base.name}'."

    embeddings, ok = _embed_many([r["text"] for r in records])
    if embeddings is None or ok == 0:
        return _needs_setup_message()

    indexed = 0
    chunks: list[dict] = []
    for rec, emb in zip(records, embeddings):
        if emb is None:
            continue
        rec["embedding"] = emb
        chunks.append(rec)
        indexed += 1

    if indexed == 0:
        return _needs_setup_message()

    data = {
        "name": idx_name,
        "model": _EMBED_MODEL,
        "root": str(base.resolve()),
        "kind": label,
        "files": len(files),
        "chunks": chunks,
    }
    try:
        _save_index(idx_name, data)
    except Exception as e:  # noqa: BLE001
        log.error("Failed to save index '%s': %s", idx_name, e)
        return "I embedded everything but couldn't save the index to disk."

    file_count = len({c["file"] for c in chunks})
    return (
        f"Indexed {indexed} chunks from {file_count} {label} files into memory "
        f"'{idx_name}'. You can now search it semantically."
    )


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="index_folder",
    description=(
        "Build a local semantic search index over the text files in a folder "
        "(.txt, .md, .py, .json and similar). Reads and chunks each file, "
        "embeds it with the local Ollama nomic-embed-text model, and saves the "
        "index so you can later search it by meaning with smart_file_search."
    ),
    parameters={
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Absolute or relative path to the folder to index.",
            },
            "name": {
                "type": "string",
                "description": (
                    "Optional name for this index. Defaults to the folder name. "
                    "Reuse the same name to query it later."
                ),
            },
        },
        "required": ["folder"],
    },
)
def index_folder(folder=None, name=None):
    try:
        return _do_index(folder, name, _TEXT_EXTS, "text")
    except Exception as e:  # noqa: BLE001
        log.error("index_folder failed: %s", e)
        return "Sorry, I couldn't index that folder right now."


@tool(
    name="ingest_codebase",
    description=(
        "Index a source code folder for semantic search, tuned for code: it "
        "walks the tree, skips junk directories like node_modules and .git, and "
        "embeds source files so you can ask about the code by meaning. Same "
        "underlying index as index_folder."
    ),
    parameters={
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Path to the root of the codebase to ingest.",
            },
            "name": {
                "type": "string",
                "description": (
                    "Optional index name. Defaults to the folder name. Reuse it "
                    "to query the same codebase later."
                ),
            },
        },
        "required": ["folder"],
    },
)
def ingest_codebase(folder=None, name=None):
    try:
        return _do_index(folder, name, _CODE_EXTS, "code")
    except Exception as e:  # noqa: BLE001
        log.error("ingest_codebase failed: %s", e)
        return "Sorry, I couldn't ingest that codebase right now."


@tool(
    name="smart_file_search",
    description=(
        "Semantically search a previously built index for content matching a "
        "natural-language query and return the best-matching files with a short "
        "snippet from each. Build the index first with index_folder or "
        "ingest_codebase."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for, in plain language.",
            },
            "name": {
                "type": "string",
                "description": (
                    "Optional index name to search. Defaults to the only index "
                    "if just one exists."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": "How many matches to return (1-10). Defaults to 5.",
            },
        },
        "required": ["query"],
    },
)
def smart_file_search(query=None, name=None, top_k=_DEFAULT_TOP_K):
    try:
        if not query or not str(query).strip():
            return "What would you like me to search for?"
        query = str(query).strip()

        idx_name = _resolve_index_name(name)
        if idx_name is None:
            return _no_index_message(name)

        index = _load_index(idx_name)
        if index is None:
            return _no_index_message(name)

        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            top_k = _DEFAULT_TOP_K
        top_k = max(1, min(top_k, 10))

        results = _search_index(index, query, top_k)
        if results == "__needs_setup__":
            return _needs_setup_message()
        if not results:
            return f"I found nothing matching that in memory '{idx_name}'."

        lines = [f"Top matches in '{idx_name}':"]
        for rank, (score, ch) in enumerate(results, start=1):
            lines.append(
                f"{rank}. {ch.get('file', '?')} ({score:.2f}): "
                f"{_snippet(ch.get('text', ''))}"
            )
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        log.error("smart_file_search failed: %s", e)
        return "Sorry, I couldn't run that search right now."


@tool(
    name="consult_oracle",
    description=(
        "Answer a question using your local indexed knowledge: retrieves the "
        "most relevant chunks from a semantic index and has NEXUS compose an "
        "answer grounded strictly in that retrieved context (retrieval-augmented "
        "generation). Build the index first with index_folder or ingest_codebase."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to answer from indexed knowledge.",
            },
            "name": {
                "type": "string",
                "description": (
                    "Optional index name to consult. Defaults to the only index "
                    "if just one exists."
                ),
            },
        },
        "required": ["question"],
    },
)
def consult_oracle(question=None, name=None):
    try:
        if not question or not str(question).strip():
            return "What would you like to ask?"
        question = str(question).strip()

        idx_name = _resolve_index_name(name)
        if idx_name is None:
            return _no_index_message(name)

        index = _load_index(idx_name)
        if index is None:
            return _no_index_message(name)

        results = _search_index(index, question, _DEFAULT_TOP_K)
        if results == "__needs_setup__":
            return _needs_setup_message()
        if not results:
            return f"I couldn't find anything relevant in memory '{idx_name}'."

        # Assemble a compact, labelled context block for the model.
        context_parts = []
        for i, (_score, ch) in enumerate(results, start=1):
            context_parts.append(
                f"[Source {i}: {ch.get('file', '?')}]\n{ch.get('text', '').strip()}"
            )
        context = "\n\n".join(context_parts)

        if ctx.router is None:
            # Degrade gracefully: just hand back the retrieved snippets.
            return (
                "My reasoning engine is offline, but here is what I found:\n"
                + "\n".join(
                    f"- {ch.get('file', '?')}: {_snippet(ch.get('text', ''))}"
                    for _s, ch in results
                )
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are NEXUS. Answer the user's question using ONLY the "
                    "provided context. If the answer is not in the context, say "
                    "you don't have that information. Be concise and cite the "
                    "source file names you used."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]

        reply = ctx.router.chat(messages, task="complex", temperature=0.3, max_tokens=700)
        answer = (reply or {}).get("content") if isinstance(reply, dict) else None
        if not answer or not str(answer).strip():
            return (
                "I retrieved relevant notes but couldn't compose an answer. "
                "Here is the top match: "
                + _snippet(results[0][1].get("text", ""))
            )
        return str(answer).strip()
    except Exception as e:  # noqa: BLE001
        log.error("consult_oracle failed: %s", e)
        return "Sorry, I couldn't consult the knowledge base right now."


# --------------------------------------------------------------------------- #
# Index-name resolution helpers (used by the query tools)
# --------------------------------------------------------------------------- #
def _list_index_names() -> list[str]:
    """Return the stems of all saved indexes."""
    try:
        return sorted(p.stem for p in _vectors_dir().glob("*.json"))
    except Exception:
        return []


def _resolve_index_name(name) -> str | None:
    """Resolve the index to use.

    * If ``name`` is given and exists, use it.
    * If exactly one index exists, default to it.
    * Otherwise return None (caller emits guidance).
    """
    if name and str(name).strip():
        candidate = _safe_name(name)
        if _index_path(candidate).exists():
            return candidate
        return None
    names = _list_index_names()
    if len(names) == 1:
        return names[0]
    return None


def _no_index_message(requested) -> str:
    names = _list_index_names()
    if requested and str(requested).strip():
        if names:
            return (
                f"I don't have a memory called '{requested}'. "
                f"Available: {', '.join(names)}."
            )
        return (
            f"I don't have a memory called '{requested}' yet. "
            "Index a folder first with index_folder."
        )
    if not names:
        return (
            "I don't have any indexed memory yet. Use index_folder or "
            "ingest_codebase to build one first."
        )
    return (
        "I have multiple memories: "
        + ", ".join(names)
        + ". Please tell me which one to use."
    )
