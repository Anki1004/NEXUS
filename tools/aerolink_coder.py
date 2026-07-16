"""AeroLink-powered repo coding tasks for NEXUS v5.

The user's flow (usually via Telegram): paste a GitHub repo link + describe the
changes + say "aerolink api use karo" -> NEXUS clones the repo, runs Claude
Code CLI THROUGH the AeroLink gateway (Anthropic-compatible proxy), makes the
changes, runs the project's checks, fixes what breaks, and reports a summary.

Safety: mirrors code_agent's rule — remote/phone triggers never get arbitrary
command execution; verification commands are limited to a scoped allowlist
(py_compile / pytest / npm test / npm run build / node --check).
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

_VERIFY_PROTOCOL = (
    "\n\nVERIFICATION PROTOCOL (mandatory):\n"
    "1. After making the changes, find the project's checks: Python -> py_compile "
    "each changed file and run pytest if a tests/ dir exists; Node -> npm test or "
    "npm run build if package.json defines them; plain HTML/JS -> node --check on "
    "changed .js files.\n"
    "2. Run those checks, READ the errors, fix them yourself, and re-run until "
    "clean. Do not stop at the first failure.\n"
    "3. Finish with a short report: files changed (bullet list), checks run and "
    "their result, and anything you deliberately did not touch."
)

_ALLOWED_BASH = (
    "Bash(python -m py_compile:*) Bash(python -m pytest:*) Bash(pytest:*) "
    "Bash(npm test:*) Bash(npm run build:*) Bash(node --check:*) "
    "Bash(git diff:*) Bash(git status:*)"
)


def _claude_cli():
    from tools.code_agent import _claude_cli as f

    return f()


def _cli(claude: str, folder, env: dict, prompt: str) -> str:
    """One short Claude Code session in the workspace."""
    cnw = 0x08000000 if os.name == "nt" else 0
    # Pin the model AND the working directory explicitly: in headless -p mode
    # this gateway model otherwise invents paths like /tmp instead of using cwd.
    model = env.get("ANTHROPIC_MODEL", "")
    scoped = (f"Your working directory is: {folder}\n"
              f"Create/edit ALL files INSIDE that exact directory (use paths "
              f"relative to it). Do not use /tmp or any other location.\n\n" + prompt)
    cmd = [claude]
    if model:
        cmd += ["--model", model]
    cmd += [
        "-p", scoped,
        "--permission-mode", "acceptEdits",
        "--allowedTools", "Write Edit MultiEdit Read Glob Grep LS " + _ALLOWED_BASH,
        "--add-dir", str(folder),
    ]
    try:
        r = subprocess.run(cmd, cwd=str(folder), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600,
                           creationflags=cnw, env=env)
        return (r.stdout or "").strip()
    except subprocess.TimeoutExpired:
        return "(session timed out)"


def _run_checks(folder) -> tuple:
    """Deterministic project checks. Returns (ok, combined_output)."""
    import glob as _g

    cnw = 0x08000000 if os.name == "nt" else 0
    out, ok = [], True

    def run(args, timeout=420):
        nonlocal ok
        try:
            r = subprocess.run(args, cwd=str(folder), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout,
                               creationflags=cnw, shell=isinstance(args, str))
            if r.returncode != 0:
                ok = False
            out.append("$ " + (args if isinstance(args, str) else " ".join(args[:6]))
                       + "\n" + ((r.stdout or "") + (r.stderr or ""))[-1500:])
        except Exception as e:  # noqa: BLE001
            ok = False
            out.append(f"$ {args}: {e}")

    py_files = [f for f in _g.glob(str(folder) + "/**/*.py", recursive=True)
                if ".git" not in f and "node_modules" not in f][:80]
    if py_files:
        run(["python", "-m", "py_compile", *py_files])
        if os.path.isdir(os.path.join(str(folder), "tests")):
            run(["python", "-m", "pytest", "-q", "--no-header", "-x"])
    if os.path.isfile(os.path.join(str(folder), "package.json")):
        try:
            import json as _json

            with open(os.path.join(str(folder), "package.json"), encoding="utf-8") as fh:
                scripts = _json.load(fh).get("scripts", {})
        except Exception:  # noqa: BLE001
            scripts = {}
        if "build" in scripts:
            run("npm run build", timeout=600)
        elif "test" in scripts and "no test specified" not in str(scripts.get("test")):
            run("npm test", timeout=600)
    js = [f for f in _g.glob(str(folder) + "/*.js") if "min." not in f][:20]
    for f in js:
        run(["node", "--check", f])
    return ok, "\n".join(out)


def _git_changes(folder) -> str:
    cnw = 0x08000000 if os.name == "nt" else 0
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=str(folder),
                           capture_output=True, text=True, timeout=30, creationflags=cnw)
        return "\n".join((r.stdout or "").strip().splitlines()[:25])
    except Exception:  # noqa: BLE001
        return ""


def _workspaces() -> Path:
    base = Path(str(getattr(ctx.settings, "DATA_DIR", "data"))) / "workspaces"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _clone(repo_url: str) -> Path | None:
    url = repo_url.strip().rstrip("/")
    m = re.search(r"github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?$", url)
    name = (m.group(2) if m else re.sub(r"[^\w.-]+", "-", url.split("/")[-1])) or "repo"
    dest = _workspaces() / f"{name}-{time.strftime('%m%d-%H%M%S')}"
    cnw = 0x08000000 if os.name == "nt" else 0
    r = subprocess.run(
        ["git", "clone", "--depth", "1", url if url.endswith(".git") or not m else url + ".git", str(dest)],
        capture_output=True, text=True, timeout=300, creationflags=cnw,
    )
    if r.returncode != 0:
        log.error("clone failed: %s", (r.stderr or "")[:300])
        return None
    return dest


@tool(
    name="repo_task",
    description=(
        "Do a COMPLETE coding task on a GitHub repository or local project folder: "
        "clone the repo, implement the requested changes, run the project's checks "
        "(compile/tests/build), fix any errors found, and return a summary. Use "
        "whenever the user gives a repo link/path plus change instructions — e.g. "
        "'is repo me ye changes karo', 'fix the bug in this repository', 'aerolink "
        "api use karke ye feature banao'. use_aerolink=true routes the coding "
        "model through the AeroLink gateway (default true when the user mentions "
        "aerolink)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "repo": {"type": "string",
                     "description": "GitHub URL (https://github.com/user/repo) or an existing local folder path"},
            "instructions": {"type": "string", "description": "what to change/build/fix, verbatim from the user"},
            "use_aerolink": {"type": "boolean",
                             "description": "route the model through the AeroLink gateway (default true)"},
        },
        "required": ["repo", "instructions"],
    },
)
def repo_task(repo, instructions, use_aerolink=True):
    try:
        claude = _claude_cli()
        if not claude:
            return "Claude Code CLI nahi mila — coding task nahi chala sakta."

        repo = str(repo or "").strip()
        if repo.startswith("http"):
            folder = _clone(repo)
            if folder is None:
                return f"Repo clone nahi ho paya: {repo}. Link sahi hai? Private repo ho to access nahi hai."
        elif os.path.isdir(repo):
            folder = Path(repo)
        else:
            return f"'{repo}' na URL hai na existing folder."

        env = os.environ.copy()
        engine = "default"
        if use_aerolink:
            key = getattr(ctx.settings, "AEROLINK_API_KEY", "")
            base = getattr(ctx.settings, "AEROLINK_BASE_URL", "")
            model = getattr(ctx.settings, "AEROLINK_MODEL", "") or "claude-sonnet-5"
            if key and base:
                env["ANTHROPIC_BASE_URL"] = base
                # Bearer auth: the gateway rejects the CLI's own login token,
                # and ANTHROPIC_API_KEY alone loses to the logged-in session.
                env["ANTHROPIC_AUTH_TOKEN"] = key
                env["ANTHROPIC_MODEL"] = model
                env["ANTHROPIC_SMALL_FAST_MODEL"] = "claude-haiku-4-5-20251001"
                engine = f"aerolink:{model}"
            else:
                log.warning("AeroLink requested but not configured; using default engine.")

        log.info("repo_task [%s]: %s | folder=%s", engine, str(instructions)[:80], folder)
        # Short session 1: make the changes. Gateway-side autocompact noise can
        # garble the CLI's own summary, so we never rely on it — ground truth
        # below is the git diff + deterministic checks.
        _cli(claude, folder, env,
             str(instructions or "").strip()
             + "\n\nKeep your replies terse. Make the changes; no long explanations.")

        # NEXUS verifies deterministically, and hands failures back to a
        # FRESH session to fix — up to 3 rounds.
        ok, checks = True, ""
        for round_no in range(1, 4):
            ok, checks = _run_checks(folder)
            if ok:
                break
            log.info("repo_task: checks failed (round %d); asking for fixes.", round_no)
            _cli(claude, folder, env,
                 "The project checks failed with this output — find the cause and FIX it:"
                 "\n\n" + checks[-3000:] + "\n\nKeep replies terse.")
        if not ok:
            ok, checks = _run_checks(folder)

        changed = _git_changes(folder)
        ctx.last_file = str(folder)
        status = "sab checks pass" if ok else "kuch checks ab bhi fail hain"
        return (f"[{engine}] Task done — {status}.\nWorkspace: {folder}\n"
                f"Changed files:\n{changed or '(git ne koi change report nahi kiya)'}\n"
                f"Checks:\n{(checks or 'no applicable checks found')[-600:]}")
    except Exception as e:  # noqa: BLE001
        log.error("repo_task failed: %s", e)
        return "Sorry, coding task chalate waqt dikkat aa gayi."
