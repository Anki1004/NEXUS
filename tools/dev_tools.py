"""Developer tools for NEXUS v5.

Voice-friendly helpers for a software-developer workflow on Windows:

* ``open_in_ide``   - open a file or folder in Visual Studio Code.
* ``open_project``  - find a project under the usual dev folders and open it
                      in VS Code.
* ``generate_code`` - ask the LLM router to write code from a description and
                      (optionally) save it to disk.
* ``git_status``    - report ``git status`` for a repository.
* ``git_commit``    - stage everything and commit a repository with a message.

VS Code is located by trying the ``code`` launcher on PATH, then a handful of
common install locations, and finally falling back to ``os.startfile`` so the
target still opens in its default app if VS Code is not installed. Git work
shells out to the ``git`` binary via ``subprocess``.

Every tool catches its own exceptions and returns a short spoken-friendly
string; nothing ever raises out of a tool. No third-party dependencies are
required - all heavy/optional imports happen lazily inside the functions.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# How long to wait on a git subprocess before giving up (seconds).
_GIT_TIMEOUT = 30

# Folders (relative to the user's home) where projects usually live. Order
# matters: earlier entries win when the same project name appears twice.
_DEV_ROOTS = (
    "Desktop",
    "Documents",
    "source\\repos",
    "source",
    "repos",
    "Projects",
    "projects",
    "Documents\\GitHub",
    "GitHub",
    "dev",
    "Desktop\\code",
    "Code",
)

# File extensions we are willing to treat as a "project file" match.
_PROJECT_FILE_HINTS = (
    ".py", ".js", ".ts", ".html", ".css", ".java", ".c", ".cpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".ipynb", ".md", ".json",
)

# Maps a spoken/short language name to a sensible default file extension.
_LANG_EXT = {
    "python": ".py", "py": ".py",
    "javascript": ".js", "js": ".js", "node": ".js",
    "typescript": ".ts", "ts": ".ts",
    "html": ".html", "css": ".css",
    "java": ".java",
    "c": ".c", "cpp": ".cpp", "c++": ".cpp",
    "csharp": ".cs", "c#": ".cs", "cs": ".cs",
    "go": ".go", "golang": ".go",
    "rust": ".rs", "rs": ".rs",
    "ruby": ".rb", "rb": ".rb",
    "php": ".php",
    "bash": ".sh", "shell": ".sh", "sh": ".sh",
    "powershell": ".ps1", "ps1": ".ps1",
    "sql": ".sql",
    "json": ".json", "yaml": ".yaml", "yml": ".yml",
    "markdown": ".md", "md": ".md",
    "text": ".txt", "plaintext": ".txt",
}

# Fenced-code language hints we strip when unwrapping LLM output.
_FENCE_LANGS = (
    "python", "py", "javascript", "js", "typescript", "ts", "html", "css",
    "java", "cpp", "c++", "c", "csharp", "cs", "go", "rust", "rs", "ruby",
    "rb", "php", "bash", "shell", "sh", "powershell", "ps1", "sql", "json",
    "yaml", "yml", "markdown", "md", "text", "",
)


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _vscode_command() -> list[str] | None:
    """Return a command list that launches VS Code, or ``None`` if not found.

    Tries the ``code`` launcher on PATH first, then a set of common install
    locations for both the system-wide and per-user installers.
    """
    # 1) On PATH (the normal case once VS Code's installer adds it).
    for name in ("code", "code.cmd", "code-insiders", "code-insiders.cmd"):
        found = shutil.which(name)
        if found:
            return [found]

    # 2) Common install locations (Windows). VS Code's CLI lives in bin\code.cmd.
    home = Path.home()
    local = os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get(
        "ProgramFiles(x86)", r"C:\Program Files (x86)"
    )
    candidates = [
        Path(local) / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd",
        Path(local) / "Programs" / "Microsoft VS Code" / "Code.exe",
        Path(program_files) / "Microsoft VS Code" / "bin" / "code.cmd",
        Path(program_files) / "Microsoft VS Code" / "Code.exe",
        Path(program_files_x86) / "Microsoft VS Code" / "bin" / "code.cmd",
        Path(program_files_x86) / "Microsoft VS Code" / "Code.exe",
        Path(local)
        / "Programs"
        / "Microsoft VS Code Insiders"
        / "bin"
        / "code-insiders.cmd",
    ]
    for cand in candidates:
        try:
            if cand.is_file():
                return [str(cand)]
        except OSError:
            continue
    return None


def _launch_in_vscode(target: Path) -> bool:
    """Open ``target`` in VS Code. Returns True on success, False otherwise.

    Falls back to ``os.startfile`` (the Windows default handler) if the VS Code
    launcher cannot be located, so the file/folder still opens somehow.
    """
    cmd = _vscode_command()
    if cmd is not None:
        try:
            # Detached so NEXUS does not block on the editor process.
            subprocess.Popen(
                cmd + [str(target)],
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("VS Code launch failed (%s); falling back.", e)

    # Fallback: let Windows open it with whatever is associated.
    try:
        os.startfile(str(target))  # type: ignore[attr-defined]  # Windows-only
        return True
    except Exception as e:  # noqa: BLE001
        log.error("os.startfile fallback failed for %s: %s", target, e)
        return False


def _expand(path_str: str) -> Path:
    """Expand user (~) and environment variables, return an absolute Path."""
    expanded = os.path.expandvars(os.path.expanduser(str(path_str).strip()))
    return Path(expanded)


def _dev_roots() -> list[Path]:
    """Return the existing developer-folder roots to search for projects."""
    home = Path.home()
    roots: list[Path] = []
    seen: set[str] = set()
    for rel in _DEV_ROOTS:
        candidate = home / rel
        try:
            if candidate.is_dir():
                key = str(candidate).lower()
                if key not in seen:
                    seen.add(key)
                    roots.append(candidate)
        except OSError:
            continue
    return roots


def _resolve_project(name_or_path: str):
    """Resolve a project name to a Path under the dev roots.

    Returns ``None`` when nothing matches. An absolute/existing path is
    returned as-is. Otherwise the dev roots are scanned for a directory whose
    name matches (exactly first, then case-insensitively, then a loose prefix),
    and finally for a single matching file.
    """
    raw = str(name_or_path).strip().strip('"').strip("'")
    if not raw:
        return None

    # 1) Already a usable path?
    direct = _expand(raw)
    try:
        if direct.exists():
            return direct
    except OSError:
        pass

    target = raw.lower()
    roots = _dev_roots()

    # 2) Exact (case-insensitive) directory name directly under a root.
    for root in roots:
        cand = root / raw
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue

    # 3) Scan one level deep for a directory whose name matches/starts-with.
    prefix_match = None
    for root in roots:
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            low = entry.name.lower()
            if low == target:
                return Path(entry.path)
            if prefix_match is None and low.startswith(target):
                prefix_match = Path(entry.path)
    if prefix_match is not None:
        return prefix_match

    # 4) Last resort: a file directly under a root whose stem matches.
    for root in roots:
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            stem = os.path.splitext(entry.name)[0].lower()
            ext = os.path.splitext(entry.name)[1].lower()
            if stem == target and ext in _PROJECT_FILE_HINTS:
                return Path(entry.path)
    return None


def _strip_code_fences(text: str) -> str:
    """Remove a single surrounding Markdown code fence, if present."""
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    # Drop the opening fence line (which may carry a language hint).
    first = lines[0].strip().lstrip("`").strip().lower()
    if first in _FENCE_LANGS:
        lines = lines[1:]
    else:
        lines = lines[1:]
    # Drop the closing fence if it exists.
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _ext_for_language(language: str) -> str:
    """Best-effort file extension for a spoken/short language name."""
    key = str(language or "").strip().lower().lstrip(".")
    return _LANG_EXT.get(key, ".txt")


def _run_git(repo: Path, args: list[str]):
    """Run a git command in ``repo``. Returns (ok, stdout, stderr).

    Never raises: timeouts and a missing git binary are reported via the tuple.
    """
    git_exe = shutil.which("git")
    if not git_exe:
        return (False, "", "__no_git__")
    try:
        proc = subprocess.run(
            [git_exe] + args,
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
        )
        return (proc.returncode == 0, proc.stdout or "", proc.stderr or "")
    except subprocess.TimeoutExpired:
        return (False, "", "__timeout__")
    except Exception as e:  # noqa: BLE001
        return (False, "", str(e))


def _is_git_repo(repo: Path) -> bool:
    """True if ``repo`` is inside a git working tree."""
    ok, out, _ = _run_git(repo, ["rev-parse", "--is-inside-work-tree"])
    return ok and out.strip().lower() == "true"


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="open_in_ide",
    description=(
        "Open a file or folder in Visual Studio Code. Use this to open a path "
        "the user names directly in the editor. Falls back to the default "
        "Windows app if VS Code is not installed."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or ~-relative path to a file or folder.",
            }
        },
        "required": ["path"],
    },
)
def open_in_ide(path=None):
    try:
        if not path or not str(path).strip():
            return "Tell me which file or folder you'd like me to open."

        target = _expand(str(path))
        if not target.exists():
            return f"I couldn't find that path: {target}."

        if _launch_in_vscode(target):
            kind = "folder" if target.is_dir() else "file"
            return f"Opened the {kind} {target.name} in the editor."
        return (
            "I couldn't open that. Visual Studio Code may not be installed."
        )
    except Exception as e:  # noqa: BLE001
        log.error("open_in_ide failed: %s", e)
        return "Sorry, I couldn't open that in the editor."


@tool(
    name="open_project",
    description=(
        "Find a coding project by name under the usual developer folders "
        "(Desktop, Documents, source/repos, GitHub) and open it in Visual "
        "Studio Code. You can also pass a full path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name_or_path": {
                "type": "string",
                "description": (
                    "Project name (e.g. 'nexus') or a full folder path."
                ),
            }
        },
        "required": ["name_or_path"],
    },
)
def open_project(name_or_path=None):
    try:
        if not name_or_path or not str(name_or_path).strip():
            return "Which project should I open?"

        target = _resolve_project(str(name_or_path))
        if target is None:
            return (
                f"I couldn't find a project called '{name_or_path}' in your "
                "usual dev folders."
            )

        if _launch_in_vscode(target):
            return f"Opening the project {target.name} in the editor."
        return (
            f"I found {target.name} but couldn't open it. Visual Studio Code "
            "may not be installed."
        )
    except Exception as e:  # noqa: BLE001
        log.error("open_project failed: %s", e)
        return "Sorry, I couldn't open that project."


@tool(
    name="generate_code",
    description=(
        "Generate source code from a plain-English description using the AI "
        "model, and optionally save it to a file. Returns a short summary."
    ),
    parameters={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "What the code should do.",
            },
            "language": {
                "type": "string",
                "description": (
                    "Target language, e.g. 'python', 'javascript'. Optional; "
                    "defaults to python."
                ),
            },
            "save_path": {
                "type": "string",
                "description": (
                    "Optional file path to write the generated code to. If "
                    "omitted, the code is only returned in the summary."
                ),
            },
        },
        "required": ["description"],
    },
)
def generate_code(description=None, language=None, save_path=None):
    try:
        if not description or not str(description).strip():
            return "Tell me what the code should do."

        lang = (str(language).strip() if language else "") or "python"

        router = getattr(ctx, "router", None)
        if router is None or not hasattr(router, "chat"):
            return "The AI model isn't ready yet, so I can't generate code."

        system = (
            "You are an expert programmer. Write clean, correct, complete "
            f"{lang} code for the user's request. Output ONLY the raw code "
            "with no explanation and no Markdown fences."
        )
        user = f"Write {lang} code that does the following:\n\n{description}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        try:
            result = router.chat(
                messages,
                task="complex",
                temperature=0.3,
                max_tokens=2048,
            )
        except Exception as e:  # noqa: BLE001
            log.error("generate_code router.chat failed: %s", e)
            return "Sorry, the AI model couldn't generate the code right now."

        content = (result or {}).get("content") if isinstance(result, dict) else None
        if not content or not str(content).strip():
            return "The AI model didn't return any code. Please try again."

        code = _strip_code_fences(str(content))
        if not code:
            return "The AI model returned an empty response. Please try again."

        line_count = code.count("\n") + 1

        # Optionally write it to disk.
        if save_path and str(save_path).strip():
            try:
                out_path = _expand(str(save_path))
                if not out_path.suffix:
                    out_path = out_path.with_suffix(_ext_for_language(lang))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(code, encoding="utf-8")
                return (
                    f"Generated {line_count} lines of {lang} code and saved it "
                    f"to {out_path.name}."
                )
            except Exception as e:  # noqa: BLE001
                log.error("generate_code save failed: %s", e)
                return (
                    f"I generated the {lang} code but couldn't save it to "
                    f"{save_path}."
                )

        preview = code if len(code) <= 600 else code[:600] + " ..."
        return (
            f"Generated {line_count} lines of {lang} code:\n{preview}"
        )
    except Exception as e:  # noqa: BLE001
        log.error("generate_code failed: %s", e)
        return "Sorry, I couldn't generate the code."


@tool(
    name="git_status",
    description=(
        "Report the git status of a repository: current branch and how many "
        "files are changed or untracked."
    ),
    parameters={
        "type": "object",
        "properties": {
            "repo_path": {
                "type": "string",
                "description": "Path to the git repository folder.",
            }
        },
        "required": ["repo_path"],
    },
)
def git_status(repo_path=None):
    try:
        if not repo_path or not str(repo_path).strip():
            return "Tell me which repository to check."

        repo = _resolve_project(str(repo_path)) or _expand(str(repo_path))
        if not repo.exists() or not repo.is_dir():
            return f"I couldn't find that repository folder: {repo}."

        if not shutil.which("git"):
            return "Git isn't installed or isn't on the PATH."
        if not _is_git_repo(repo):
            return f"{repo.name} doesn't look like a git repository."

        # Branch name.
        ok_b, branch_out, _ = _run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
        branch = branch_out.strip() if ok_b and branch_out.strip() else "unknown"

        ok, out, err = _run_git(repo, ["status", "--porcelain"])
        if not ok:
            if err == "__timeout__":
                return "Git took too long to respond. Please try again."
            return f"I couldn't read the git status for {repo.name}."

        lines = [ln for ln in out.splitlines() if ln.strip()]
        if not lines:
            return f"{repo.name} is on branch {branch} and the tree is clean."

        changed = sum(1 for ln in lines if not ln.startswith("??"))
        untracked = sum(1 for ln in lines if ln.startswith("??"))
        parts = []
        if changed:
            parts.append(f"{changed} changed file" + ("s" if changed != 1 else ""))
        if untracked:
            parts.append(
                f"{untracked} untracked file" + ("s" if untracked != 1 else "")
            )
        summary = " and ".join(parts) if parts else "no changes"
        return f"{repo.name} on branch {branch}: {summary}."
    except Exception as e:  # noqa: BLE001
        log.error("git_status failed: %s", e)
        return "Sorry, I couldn't check the git status."


@tool(
    name="git_commit",
    description=(
        "Stage all changes in a repository and commit them with a message. "
        "Returns a short result. Does not push."
    ),
    parameters={
        "type": "object",
        "properties": {
            "repo_path": {
                "type": "string",
                "description": "Path to the git repository folder.",
            },
            "message": {
                "type": "string",
                "description": "The commit message.",
            },
        },
        "required": ["repo_path", "message"],
    },
)
def git_commit(repo_path=None, message=None):
    try:
        if not repo_path or not str(repo_path).strip():
            return "Tell me which repository to commit."
        if not message or not str(message).strip():
            return "Please give me a commit message."

        repo = _resolve_project(str(repo_path)) or _expand(str(repo_path))
        if not repo.exists() or not repo.is_dir():
            return f"I couldn't find that repository folder: {repo}."

        if not shutil.which("git"):
            return "Git isn't installed or isn't on the PATH."
        if not _is_git_repo(repo):
            return f"{repo.name} doesn't look like a git repository."

        # Anything to commit?
        ok_s, status_out, _ = _run_git(repo, ["status", "--porcelain"])
        if ok_s and not status_out.strip():
            return f"Nothing to commit in {repo.name}; the tree is clean."

        # Stage everything.
        ok_add, _, add_err = _run_git(repo, ["add", "-A"])
        if not ok_add:
            if add_err == "__timeout__":
                return "Git took too long while staging. Please try again."
            return f"I couldn't stage the changes in {repo.name}."

        # Commit.
        ok_c, out_c, err_c = _run_git(
            repo, ["commit", "-m", str(message).strip()]
        )
        if not ok_c:
            if err_c == "__timeout__":
                return "Git took too long while committing. Please try again."
            blob = (out_c + " " + err_c).lower()
            if "nothing to commit" in blob:
                return f"Nothing to commit in {repo.name}."
            if "please tell me who you are" in blob or "user.email" in blob:
                return (
                    "Git needs your name and email configured before it can "
                    "commit. Set user.name and user.email."
                )
            return f"The commit failed in {repo.name}."

        # Short hash for confirmation.
        ok_h, hash_out, _ = _run_git(repo, ["rev-parse", "--short", "HEAD"])
        short = hash_out.strip() if ok_h and hash_out.strip() else ""
        tail = f" as {short}" if short else ""
        return f"Committed your changes in {repo.name}{tail}."
    except Exception as e:  # noqa: BLE001
        log.error("git_commit failed: %s", e)
        return "Sorry, I couldn't commit the changes."
