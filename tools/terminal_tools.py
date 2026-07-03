"""Terminal / shell tools for NEXUS v5 (Windows).

Exposes two voice- and agent-friendly tools:

    * ``run_command`` -- run a single shell command via PowerShell or cmd,
      capture stdout/stderr, truncate long output, and return a concise result.
    * ``run_python``  -- execute a short Python snippet in an isolated
      subprocess and return its captured output.

Both tools share a lightweight safety guard that refuses obviously destructive
commands (e.g. ``format``, ``rd /s`` against system locations, ``del C:\\Windows``)
unless the command clearly targets a user-owned path. The guard is intentionally
conservative: it errs toward refusing anything that looks dangerous against a
system / drive-root location rather than risking the machine.

Each function follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps work in try/except and returns a short, spoken-friendly string,
    * never raises.

No third-party dependencies are required: everything here is stdlib
(``subprocess``, ``os``, ``sys``, ``re``, ``shutil``, ``tempfile``).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

from core.registry import tool
from core.context import ctx  # noqa: F401  (available for future use / contract)
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# Hard ceiling on how much captured output we keep / return. Output longer than
# this is truncated with a clear marker so the result stays spoken-friendly and
# does not blow up the LLM context.
_MAX_OUTPUT_CHARS = 4000

# Default and maximum allowed timeouts (seconds).
_DEFAULT_TIMEOUT = 30
_MAX_TIMEOUT = 300

# Locations that must never be the target of a destructive command. Lower-cased
# for case-insensitive matching. These are the Windows system / boot areas plus
# bare drive roots.
_PROTECTED_ROOTS = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata",
    r"c:\system volume information",
    r"c:\boot",
    r"c:\recovery",
    r"\windows\system32",
    r"%systemroot%",
    r"%windir%",
    r"%programfiles%",
)

# Bare drive-root patterns like ``C:\`` , ``C:`` or ``D:\`` (whole-drive wipes).
_DRIVE_ROOT_RE = re.compile(r"^[a-z]:\\?$")

# Markers that mean "the whole filesystem / everything" (POSIX-ish but people
# paste them anyway).
_NUKE_TOKENS = ("/", "\\", "*", "*.*", ".", "./", ".\\")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _creationflags() -> int:
    """Return CREATE_NO_WINDOW on Windows so child consoles never flash up."""
    try:
        return subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    except AttributeError:  # non-Windows fallback
        return 0


def _clamp_timeout(timeout) -> int:
    """Coerce a user-supplied timeout into the sane [1, _MAX_TIMEOUT] range."""
    try:
        t = int(round(float(timeout)))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT
    if t < 1:
        return 1
    if t > _MAX_TIMEOUT:
        return _MAX_TIMEOUT
    return t


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    """Truncate ``text`` to ``limit`` chars with a clear, friendly marker."""
    if text is None:
        return ""
    text = str(text)
    if len(text) <= limit:
        return text
    head = text[:limit].rstrip()
    omitted = len(text) - limit
    return f"{head}\n... [output truncated, {omitted} more characters]"


def _looks_like_user_path(text: str) -> bool:
    """True if ``text`` references a clearly user-owned, non-system location.

    A command that *only* targets such places is allowed to delete recursively.
    We look for the current user's profile, common user folders, the project
    workspace, or a temp directory.
    """
    low = text.lower()
    candidates = []

    profile = os.environ.get("USERPROFILE", "")
    if profile:
        candidates.append(profile.lower())
    candidates.append(r"c:\users")
    candidates.append("%userprofile%")
    candidates.append("%temp%")
    candidates.append("%tmp%")

    temp = (os.environ.get("TEMP") or os.environ.get("TMP") or "").lower()
    if temp:
        candidates.append(temp)

    # The project workspace itself is fair game.
    try:
        base = str(getattr(ctx.settings, "BASE_DIR", "")).lower()
        if base:
            candidates.append(base)
    except Exception:
        pass

    for c in candidates:
        if c and c in low:
            return True
    return False


def _targets_protected_location(text: str) -> bool:
    """True if the command appears to target a protected system location."""
    low = text.lower()

    for root in _PROTECTED_ROOTS:
        if root in low:
            return True

    # Whole-drive root as a standalone token, e.g. `del C:\` or `rd /s D:\`.
    for tok in re.split(r"\s+", low):
        tok = tok.strip('"').strip("'")
        if _DRIVE_ROOT_RE.match(tok):
            return True
        if tok in _NUKE_TOKENS:
            return True
    return False


def _is_destructive(command: str) -> tuple[bool, str]:
    """Decide whether ``command`` is too dangerous to run.

    Returns ``(blocked, reason)``. The policy:
      * Disk-formatting / partition / volume-wipe commands are always blocked.
      * Recursive / forced delete commands (``del /s``, ``rd /s``, ``rm -rf``,
        ``Remove-Item -Recurse``) are blocked **only** when they target a
        protected system location or a bare drive root -- i.e. the dangerous
        case. The same command pointed at a clear user path is allowed.
      * A few "wreck the OS" patterns (bcdedit delete, diskpart clean,
        cipher /w, fork bombs) are always blocked.
    """
    if not command or not command.strip():
        return False, ""

    low = command.lower()

    # 1) Always-block: formatting / partitioning / volume destruction.
    always = (
        r"\bformat\b",            # format c: , format.com, format-volume
        r"\bdiskpart\b",          # interactive partition tool
        r"\bclean\b.*\bdisk\b",   # diskpart "clean"
        r"format-volume",
        r"clear-disk",
        r"remove-partition",
        r"\bmkfs",                # someone running unix-ish in a posix shell
        r"\bbcdedit\b.*\bdelete", # delete boot entries
        r"cipher\s+/w",           # secure-wipe free space
        r"\bvssadmin\b.*delete",  # delete shadow copies (ransomware-style)
        r"wmic\s+.*\bdelete\b",
        r":\(\)\s*\{",            # bash fork bomb  :(){ :|:& };:
        r"\bdd\b\s+if=.*of=/dev",
    )
    for pat in always:
        if re.search(pat, low):
            return True, "that command can destroy disks or the operating system"

    # 2) Recursive / forced deletes -- dangerous only against protected targets.
    recursive_delete = (
        r"\bdel\b.*\s/s\b",
        r"\bdel\b.*\s/q\b",
        r"\berase\b.*\s/s\b",
        r"\brd\b.*\s/s\b",
        r"\brmdir\b.*\s/s\b",
        r"\brm\b\s+.*-[a-z]*r[a-z]*\b",          # rm -r / rm -rf / rm -fr
        r"remove-item\b.*-recurse",
        r"remove-item\b.*-force",
        r"\bri\b.*-recurse",                      # Remove-Item alias
    )
    is_recursive_delete = any(re.search(p, low) for p in recursive_delete)
    if is_recursive_delete:
        if _targets_protected_location(command):
            return True, "that would recursively delete a protected system location"
        if not _looks_like_user_path(command):
            # Recursive delete with no clearly user-owned target -> refuse.
            return True, (
                "that is a recursive delete that doesn't clearly point at one of "
                "your own folders"
            )

    # 3) Plain (non-recursive) delete aimed straight at a protected root.
    if re.search(r"\b(del|erase|rd|rmdir|remove-item|ri)\b", low):
        if _targets_protected_location(command) and not _looks_like_user_path(command):
            return True, "that targets a protected system location"

    return False, ""


def _build_invocation(command: str, shell: str) -> list[str]:
    """Build the argv used to run ``command`` under the chosen shell."""
    sh = (shell or "powershell").strip().lower()
    if sh in ("cmd", "cmd.exe", "command", "bat", "batch"):
        comspec = os.environ.get("ComSpec") or "cmd.exe"
        return [comspec, "/d", "/c", command]

    # Default: PowerShell. Prefer Windows PowerShell; fall back to pwsh.
    ps = shutil.which("powershell") or shutil.which("pwsh") or "powershell"
    return [
        ps,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy", "Bypass",
        "-Command", command,
    ]


def _summarize_result(proc: subprocess.CompletedProcess) -> str:
    """Turn a completed process into a concise, spoken-friendly string."""
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    rc = proc.returncode

    if rc == 0:
        if out:
            return f"Done (exit 0).\n{_truncate(out)}"
        if err:
            # Some tools write informational text to stderr even on success.
            return f"Done (exit 0).\n{_truncate(err)}"
        return "Done. The command finished with no output."

    # Non-zero exit: lead with the error stream, then any stdout.
    body = err or out or "(no output)"
    extra = ""
    if err and out:
        extra = f"\nstdout:\n{_truncate(out, 1500)}"
    return f"The command failed (exit {rc}).\n{_truncate(body)}{extra}"


# --------------------------------------------------------------------------- #
# run_command
# --------------------------------------------------------------------------- #
@tool(
    name="run_command",
    description=(
        "Run a single shell command on this Windows PC and return its output. "
        "Choose shell 'powershell' (default) or 'cmd'. Output is captured and "
        "truncated if very long. Obviously destructive commands (formatting a "
        "drive, recursively deleting system folders, wiping a disk) are refused "
        "for safety unless they clearly target one of the user's own folders. "
        "Use this for quick diagnostics, file listings, git, pip, ipconfig, etc."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The exact shell command line to execute.",
            },
            "shell": {
                "type": "string",
                "enum": ["powershell", "cmd"],
                "description": "Which shell to run the command in (default powershell).",
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Seconds to wait before giving up (default 30, max 300)."
                ),
            },
        },
        "required": ["command"],
    },
)
def run_command(command, shell="powershell", timeout=_DEFAULT_TIMEOUT):
    try:
        if not command or not str(command).strip():
            return "Please give me a command to run."
        command = str(command).strip()

        blocked, reason = _is_destructive(command)
        if blocked:
            log.warning("run_command refused destructive command: %s", command)
            return (
                f"I won't run that command because {reason}. "
                "If you really mean it, point it at a specific folder inside your "
                "user profile."
            )

        timeout_s = _clamp_timeout(timeout)
        argv = _build_invocation(command, shell)
        sh_name = "cmd" if argv[0].lower().endswith("cmd.exe") else "powershell"
        log.info("run_command (%s, %ss): %s", sh_name, timeout_s, command)

        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                creationflags=_creationflags(),
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError:
            return (
                f"I couldn't find the {sh_name} shell on this system to run that."
            )
        except subprocess.TimeoutExpired:
            log.warning("run_command timed out after %ss: %s", timeout_s, command)
            return (
                f"The command was still running after {timeout_s} seconds, so I "
                "stopped it."
            )

        return _summarize_result(proc)
    except Exception as e:  # noqa: BLE001 - tools must never raise
        log.error("run_command failed: %s", e)
        return "Sorry, I couldn't run that command."


# --------------------------------------------------------------------------- #
# run_python
# --------------------------------------------------------------------------- #
@tool(
    name="run_python",
    description=(
        "Execute a short Python code snippet in an isolated subprocess (using "
        "the same Python that runs NEXUS) and return whatever it prints, plus "
        "any error traceback. Good for quick calculations, string work, or "
        "trying out standard-library code. Print the values you want to see."
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "The Python source code to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Seconds to wait before giving up (default 30, max 300)."
                ),
            },
        },
        "required": ["code"],
    },
)
def run_python(code, timeout=_DEFAULT_TIMEOUT):
    tmp_path = None
    try:
        if not code or not str(code).strip():
            return "Please give me some Python code to run."
        code = str(code)

        python_exe = sys.executable or shutil.which("python") or "python"
        if not python_exe:
            return "I couldn't find a Python interpreter to run that snippet."

        timeout_s = _clamp_timeout(timeout)

        # Write the snippet to a temp file so multi-line code and quoting are
        # handled cleanly, then run it with `python -I` (isolated mode).
        fd, tmp_path = tempfile.mkstemp(
            prefix="nexus_snippet_", suffix=".py", text=True
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(code)
        except Exception:
            try:
                os.close(fd)
            except Exception:
                pass
            raise

        log.info("run_python (%ss): %d chars", timeout_s, len(code))

        try:
            proc = subprocess.run(
                [python_exe, "-I", "-X", "utf8", tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                creationflags=_creationflags(),
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            log.warning("run_python timed out after %ss", timeout_s)
            return (
                f"The Python code was still running after {timeout_s} seconds, "
                "so I stopped it."
            )

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode == 0:
            if out:
                return _truncate(out)
            if err:
                return f"Ran with no printed output, but there were warnings:\n{_truncate(err)}"
            return "The code ran successfully with no output. Remember to print() what you want to see."

        # Error path: surface the traceback, with any partial stdout first.
        parts = []
        if out:
            parts.append(f"Output before the error:\n{_truncate(out, 1500)}")
        parts.append(f"The code raised an error:\n{_truncate(err or '(no traceback)')}")
        return "\n".join(parts)
    except Exception as e:  # noqa: BLE001 - tools must never raise
        log.error("run_python failed: %s", e)
        return "Sorry, I couldn't run that Python code."
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
