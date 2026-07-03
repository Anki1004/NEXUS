"""Autonomous coding agent for NEXUS v5 — works like a real dev, not a snippet box.

Given a task ("build me a X"), it plans a project, writes ALL the files, installs
dependencies, RUNS it, and if it errors it reads the traceback, fixes the code,
and re-runs — iterating until it works (or it gives up after a few rounds). Then
it opens the project in VS Code. This mirrors how a coding assistant actually
works: plan -> write -> run -> fix -> repeat.

Tools:
* ``build_project(task, run=True, open_ide=True)`` - plan + scaffold + self-heal a whole project.
* ``fix_code(path, error="")``                     - read a file, fix the bug, rewrite (and re-run if runnable).

All work is sandboxed to a project folder under <Desktop>/NEXUS_Projects/. Heavy
deps are lazy-imported; the tools never raise and return a spoken-friendly summary.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)

_RUN_TIMEOUT = 90
_SETUP_TIMEOUT = 240
_MAX_HEAL_ROUNDS = 3
_ERROR_MARKERS = ("traceback (most recent call last)", "syntaxerror", "modulenotfounderror",
                  "importerror", "nameerror", "typeerror", "indentationerror",
                  "error:", "exception", "cannot find module", "is not defined")
# Obvious destructive patterns we refuse to run even if a model suggests them.
_BLOCKED = ("rm -rf /", "rmdir /s", "format ", "del /f /s /q c:", "shutdown", "mkfs",
            ":(){", "deltree", "rd /s /q c:")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _projects_dir() -> Path:
    # All code projects live under Desktop\NEXUS\Projects (organized, not scattered).
    return nexus_dir("Projects")


def _slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:n].strip("_") or "project")


def _router():
    return getattr(ctx, "router", None)


def _chat(messages, max_tokens=3000, temperature=0.3) -> str:
    r = _router()
    if r is None:
        return ""
    try:
        out = r.chat(messages=messages, task="complex",
                     temperature=temperature, max_tokens=max_tokens)
        return ((out or {}).get("content") or "").strip()
    except Exception as e:  # noqa: BLE001
        log.warning("code_agent chat failed: %s", e)
        return ""


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        nl = t.find("\n")
        t = t[nl + 1:] if nl != -1 else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _json_from(text: str):
    t = _strip_fences(text)
    for cand in (t, text):
        try:
            return json.loads(cand)
        except Exception:  # noqa: BLE001
            pass
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e != -1 and e > s:
        try:
            return json.loads(t[s:e + 1])
        except Exception:  # noqa: BLE001
            return None
    return None


def _safe_cmd(cmd: str) -> bool:
    low = (cmd or "").lower()
    return not any(b in low for b in _BLOCKED)


def _run(cmd, workspace: Path, timeout=_RUN_TIMEOUT):
    """Run a shell command inside the workspace. Returns (rc, combined_output)."""
    if not cmd or not _safe_cmd(str(cmd)):
        return 1, f"(refused to run unsafe command: {cmd})"
    try:
        creationflags = 0x08000000 if os.name == "nt" else 0
        proc = subprocess.run(
            str(cmd), shell=True, cwd=str(workspace), capture_output=True,
            text=True, timeout=timeout, creationflags=creationflags,
        )
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode, out.strip()
    except subprocess.TimeoutExpired:
        return 1, f"(command timed out after {timeout}s)"
    except Exception as e:  # noqa: BLE001
        return 1, f"(failed to run: {e})"


def _looks_failed(rc: int, output: str) -> bool:
    if rc != 0:
        return True
    low = (output or "").lower()
    return any(m in low for m in _ERROR_MARKERS)


def _plan_project(task: str) -> dict | None:
    system = (
        "You are a senior software engineer planning a small project. Reply with "
        "ONLY valid JSON (no prose, no code fences):\n"
        '{"name":"short-project-name","language":"python|node|html|...",'
        '"summary":"one line","files":[{"path":"relative/path","purpose":"..."}],'
        '"setup_commands":["pip install ..."],"run_command":"python main.py",'
        '"entry":"main.py"}\n'
        "Rules: keep it minimal but complete and RUNNABLE. Prefer a language with "
        "no/low setup (Python stdlib, or a single HTML file) unless the task needs "
        "otherwise. 'run_command' must run the program non-interactively if "
        "possible (so it can be auto-tested). Use relative paths. 'setup_commands' "
        "empty if none needed. Reply with ONLY the JSON."
    )
    data = _json_from(_chat(
        [{"role": "system", "content": system},
         {"role": "user", "content": f"Project request: {task}\n\nReturn ONLY the JSON plan."}],
        max_tokens=1500, temperature=0.3,
    ))
    if isinstance(data, dict) and isinstance(data.get("files"), list) and data["files"]:
        return data
    return None


def _gen_file(plan: dict, fpath: str, purpose: str, existing: list[str]) -> str:
    system = (
        "You are an expert programmer. Write the COMPLETE contents of ONE file in "
        "a project. Output ONLY the raw file contents - no markdown, no code "
        "fences, no commentary. Write clean, correct, working code with sensible "
        "comments."
    )
    user = (
        f"Project: {plan.get('name')} ({plan.get('language')}) - {plan.get('summary')}\n"
        f"All files in the project: {', '.join(existing)}\n"
        f"Now write the file: {fpath}\n"
        f"Its purpose: {purpose}\n\n"
        "Output ONLY the file contents."
    )
    return _strip_fences(_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=4000, temperature=0.2,
    ))


def _write(workspace: Path, rel: str, content: str) -> None:
    p = workspace / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content or "", encoding="utf-8")


def _heal(plan: dict, workspace: Path, run_cmd: str, error: str) -> bool:
    """Send the error + current files to the LLM, apply fixes. Returns True if it edited."""
    files = {}
    for spec in plan.get("files", []):
        rel = spec.get("path")
        if not rel:
            continue
        fp = workspace / rel
        if fp.is_file():
            try:
                files[rel] = fp.read_text(encoding="utf-8", errors="replace")[:6000]
            except Exception:  # noqa: BLE001
                pass
    blob = "\n\n".join(f"=== {k} ===\n{v}" for k, v in files.items())
    system = (
        "You are debugging a project that failed to run. You are given the error "
        "output and the current files. Identify the bug and return ONLY valid JSON "
        "(no fences) of the form: "
        '{"fixes":[{"path":"...","content":"FULL corrected file contents"}],'
        '"note":"what you changed"}. '
        "Include only files that need changes, each with its COMPLETE corrected contents."
    )
    user = (
        f"Run command: {run_cmd}\n\nError output:\n{error[:3000]}\n\n"
        f"Current files:\n{blob}\n\nReturn ONLY the JSON with fixes."
    )
    data = _json_from(_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=4000, temperature=0.2,
    ))
    if not isinstance(data, dict):
        return False
    fixes = data.get("fixes") or []
    edited = False
    for fx in fixes:
        if isinstance(fx, dict) and fx.get("path") and fx.get("content") is not None:
            _write(workspace, fx["path"], _strip_fences(str(fx["content"])))
            edited = True
            log.info("code_agent healed file: %s", fx["path"])
    return edited


def _open_ide(workspace: Path) -> None:
    try:
        from tools.dev_tools import open_in_ide  # reuse the IDE opener
        open_in_ide(str(workspace))
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        os.startfile(str(workspace))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="build_project",
    description=(
        "FALLBACK only: have NEXUS itself generate a whole coding project directly "
        "(plan files, write them, run, self-heal) and open it in VS Code. Prefer "
        "`code_with_claude` for coding projects; use this ONLY if the user "
        "explicitly asks NEXUS to build it directly/quickly itself, or if the Claude "
        "Code extension is unavailable."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "What to build (a project/app/script/tool)."},
            "run": {"type": "boolean", "description": "Run & self-heal after writing (default true)."},
            "open_ide": {"type": "boolean", "description": "Open the project in VS Code when done (default true)."},
        },
        "required": ["task"],
    },
)
def build_project(task, run=True, open_ide=True):
    try:
        if not task or not str(task).strip():
            return "What would you like me to build?"
        if _router() is None:
            return "I can't reach an AI model to write the code right now."

        def _b(v, d=True):
            if isinstance(v, str):
                return v.strip().lower() not in ("false", "no", "0", "off", "")
            return bool(v) if v is not None else d
        run = _b(run, True)
        open_ide = _b(open_ide, True)

        plan = _plan_project(task)
        if not plan:
            return "I couldn't plan that project. Try describing it a bit more."

        name = _slug(plan.get("name") or task)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        workspace = _projects_dir() / f"{name}_{stamp}"
        workspace.mkdir(parents=True, exist_ok=True)

        file_specs = [f for f in plan.get("files", []) if isinstance(f, dict) and f.get("path")]
        paths = [f["path"] for f in file_specs]
        for spec in file_specs:
            content = _gen_file(plan, spec["path"], spec.get("purpose", ""), paths)
            if content:
                _write(workspace, spec["path"], content)
        written = [p for p in paths if (workspace / p).is_file()]
        if not written:
            return "I planned the project but couldn't generate the files."

        # Dependency setup (best-effort, guarded).
        setup_log = []
        for cmd in (plan.get("setup_commands") or [])[:4]:
            rc, out = _run(cmd, workspace, timeout=_SETUP_TIMEOUT)
            setup_log.append((cmd, rc))

        run_cmd = plan.get("run_command") or ""
        lang = (plan.get("language") or "").lower()
        ran_ok = None
        heals = 0
        last_out = ""

        if run and run_cmd and lang not in ("html", "css"):
            rc, out = _run(run_cmd, workspace)
            last_out = out
            while _looks_failed(rc, out) and heals < _MAX_HEAL_ROUNDS:
                heals += 1
                log.info("code_agent self-heal round %d", heals)
                if not _heal(plan, workspace, run_cmd, out):
                    break
                rc, out = _run(run_cmd, workspace)
                last_out = out
            ran_ok = not _looks_failed(rc, out)

        if open_ide:
            _open_ide(workspace)

        # Build the spoken summary.
        parts = [f"I built '{plan.get('name') or name}' with {len(written)} file(s) at {workspace}."]
        if ran_ok is True:
            parts.append("It runs successfully" + (f" (after {heals} fix round(s))." if heals else "."))
        elif ran_ok is False:
            parts.append(f"It still has an issue after {heals} fix attempt(s) - opened in VS Code so you can review.")
        if open_ide:
            parts.append("Opened it in VS Code.")
        return " ".join(parts)
    except Exception as e:  # noqa: BLE001
        log.error("build_project failed: %s", e)
        return "Sorry, I couldn't build that project."


@tool(
    name="fix_code",
    description=(
        "Fix a bug in an existing code file. Reads the file, corrects the problem "
        "(optionally given an error message), writes it back, and re-runs it if "
        "it's a runnable script. Use when the user says code is broken/erroring."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Full path to the code file to fix."},
            "error": {"type": "string", "description": "Optional error message / description of the problem."},
        },
        "required": ["path"],
    },
)
def fix_code(path, error=""):
    try:
        if _router() is None:
            return "I can't reach an AI model to fix the code right now."
        p = Path(str(path).strip().strip('"')).expanduser()
        if not p.is_file():
            return f"I couldn't find a file at {p}."
        original = p.read_text(encoding="utf-8", errors="replace")

        # If no error supplied and it's a python file, run it to discover the error.
        discovered = ""
        if not error and p.suffix.lower() == ".py":
            rc, out = _run(f'"{sys.executable}" "{p.name}"', p.parent)
            if _looks_failed(rc, out):
                discovered = out

        system = (
            "You are an expert programmer fixing a bug. Output ONLY the COMPLETE "
            "corrected file contents - no markdown, no fences, no commentary."
        )
        user = (
            f"File: {p.name}\n"
            f"Problem/error: {error or discovered or '(none given - find and fix any bug)'}\n\n"
            f"Current contents:\n{original[:7000]}\n\n"
            "Output ONLY the corrected file contents."
        )
        fixed = _strip_fences(_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=4000, temperature=0.2,
        ))
        if not fixed:
            return "I couldn't generate a fix right now."
        p.write_text(fixed, encoding="utf-8")

        # Re-run python scripts to confirm.
        if p.suffix.lower() == ".py":
            rc, out = _run(f'"{sys.executable}" "{p.name}"', p.parent)
            if _looks_failed(rc, out):
                return f"I edited {p.name}, but it still reports an issue: {out[:200]}"
            return f"Fixed {p.name} - it now runs cleanly."
        return f"I updated {p.name} with a fix."
    except Exception as e:  # noqa: BLE001
        log.error("fix_code failed: %s", e)
        return "Sorry, I couldn't fix that file."


# --------------------------------------------------------------------------- #
# Orchestrate the Claude Code VS Code EXTENSION (GUI automation)
# --------------------------------------------------------------------------- #
def _vscode_exe() -> str | None:
    """Locate Code.exe (the VS Code executable) for launching/elevation."""
    cands = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs",
                     "Microsoft VS Code", "Code.exe"),
        r"C:\Program Files\Microsoft VS Code\Code.exe",
        r"C:\Program Files (x86)\Microsoft VS Code\Code.exe",
    ]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _preview_folder(folder: Path) -> str:
    """Open a sensible preview of whatever Claude Code produced in ``folder``."""
    try:
        # Prefer a web entry point.
        for name in ("index.html", "public/index.html", "dist/index.html"):
            p = folder / name
            if p.is_file():
                webbrowser.open(p.as_uri())
                return f"opened {name} in the browser"
        # Else a runnable python entry -> run and capture output.
        for name in ("main.py", "app.py", "run.py"):
            p = folder / name
            if p.is_file():
                rc, out = _run(f'"{sys.executable}" "{name}"', folder, timeout=30)
                # Also reveal the folder.
                try:
                    os.startfile(str(folder))  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    pass
                return f"ran {name}: {out[:200]}"
        # Otherwise just open the folder.
        os.startfile(str(folder))  # type: ignore[attr-defined]
        return "opened the project folder"
    except Exception as e:  # noqa: BLE001
        log.warning("preview failed: %s", e)
        return "couldn't auto-preview"


def _referenced_assets_present(folder: Path, html_text: str) -> bool:
    """True if every LOCAL asset referenced by the HTML exists and is non-empty.

    Claude often writes index.html first and its styles.css/script.js minutes
    later; previewing in that gap shows an unstyled page. So a page isn't 'done'
    until the local files it links actually exist.
    """
    refs = re.findall(r'(?:href|src)\s*=\s*["\']([^"\']+)["\']', html_text, re.I)
    for ref in refs:
        r = ref.strip()
        low = r.lower()
        # Skip external / inline / anchor / protocol refs - only local files matter.
        if (not r or low.startswith(("http://", "https://", "//", "data:", "#",
                                     "mailto:", "tel:", "javascript:"))):
            continue
        rel = r.split("?")[0].split("#")[0].lstrip("/").lstrip("./")
        if not rel:
            continue
        target = folder / rel
        try:
            if not target.is_file() or target.stat().st_size == 0:
                return False
        except Exception:  # noqa: BLE001
            return False
    return True


def _looks_complete(folder: Path, real_files: list) -> bool:
    """Heuristic: does the project look genuinely FINISHED (not a half-written
    skeleton Claude is still streaming into / waiting for permission on)?"""
    try:
        htmls = [f for f in real_files if f.suffix.lower() in (".html", ".htm")]
        if htmls:
            for h in htmls:
                try:
                    txt = h.read_text(encoding="utf-8", errors="ignore")
                except Exception:  # noqa: BLE001
                    return False
                low = txt.lower()
                # Non-trivial, has a closing tag, AND its local assets exist.
                if len(low) < 400 or ("</html>" not in low and "</body>" not in low):
                    return False
                if not _referenced_assets_present(folder, txt):
                    return False
            return True
        pys = [f for f in real_files if f.suffix.lower() == ".py"]
        if pys:
            return any(f.stat().st_size > 200 for f in pys)
        # Any other project: require some real content overall.
        return sum(f.stat().st_size for f in real_files) > 500
    except Exception:  # noqa: BLE001
        return False


def _zip_project(folder: Path) -> str | None:
    """Zip the project's real files (skip node_modules/caches/preview) for sending
    to the phone. Returns the zip path, or None."""
    import zipfile
    skip = {"node_modules", "__pycache__", ".git", ".venv", "dist", "build"}
    try:
        inbox = nexus_dir("Inbox")
        out = inbox / f"{folder.name}.zip"
        n = 0
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in folder.rglob("*"):
                if (f.is_file() and f.name != "_preview.png"
                        and not any(s in f.parts for s in skip)):
                    zf.write(f, f.relative_to(folder)); n += 1
        return str(out) if (n and out.stat().st_size > 0) else None
    except Exception as e:  # noqa: BLE001
        log.warning("zip project failed: %s", e)
        return None


def _push_to_mobile(folder: Path) -> None:
    """Send the built project's preview photo AND its files (zip) to the phone."""
    try:
        from integrations import telegram_bot as _tg
    except Exception:  # noqa: BLE001
        return
    # 1) Preview photo (screenshot a web entry point).
    try:
        htmls = [f for f in folder.rglob("*")
                 if f.suffix.lower() in (".html", ".htm") and "node_modules" not in str(f)]
        idx = folder / "index.html"
        target = idx if idx.exists() else (htmls[0] if htmls else None)
        if target is not None:
            from core import render
            shot = folder / "_preview.png"
            if render.screenshot_url(str(target), str(shot), 1280, 1600):
                log.info("mobile preview photo sent: %s",
                         _tg.send_photo(str(shot), f"📱 '{folder.name}' is ready — preview:"))
    except Exception as e:  # noqa: BLE001
        log.warning("mobile preview photo failed: %s", e)
    # 2) Project files as a zip.
    try:
        z = _zip_project(folder)
        if z:
            log.info("mobile project zip sent: %s",
                     _tg.send_document(z, f"📦 {folder.name} — project files (unzip to use)"))
    except Exception as e:  # noqa: BLE001
        log.warning("mobile project zip failed: %s", e)


def _watch_and_preview(folder: Path, max_minutes: int = 18) -> None:
    """Daemon: wait until the project is genuinely DONE, then preview + notify.

    Completion = real files exist AND look complete (closed HTML / non-trivial
    code) AND nothing has changed for a good while. The Claude Code extension
    thinks, streams and pauses for permission prompts, so we use a generous
    stability window and a minimum warm-up so we never preview a half-built
    project (the old 40s window fired mid-build).
    """
    POLL = 5
    NEED_STABLE = 20          # ~100s with zero changes before we call it done
    MIN_WARMUP_TICKS = 12     # never preview in the first ~60s

    def _run_watch():
        last_sig = None
        stable = 0
        seen = False
        ticks = int(max_minutes * 60 / POLL)
        for i in range(ticks):
            time.sleep(POLL)
            try:
                files = [f for f in folder.rglob("*") if f.is_file()
                         and "__pycache__" not in str(f) and not f.name.startswith(".")]
                sig = tuple(sorted((str(f), int(f.stat().st_mtime), f.stat().st_size)
                                   for f in files))
            except Exception:  # noqa: BLE001
                continue
            # Ignore the seed TASK.md so a lone seed file never counts as "built".
            real = [f for f in files if f.name.lower() != "task.md"]
            if real:
                seen = True
            stable = stable + 1 if (sig == last_sig and seen) else 0
            last_sig = sig
            if (seen and stable >= NEED_STABLE and i >= MIN_WARMUP_TICKS
                    and _looks_complete(folder, real)):
                break

        # Only preview if a real, complete-looking project actually appeared.
        if not seen:
            msg = (f"I didn't detect any files in '{folder.name}' yet — Claude Code "
                   "may still be working or waiting for you to approve an action in "
                   "VS Code. I'll leave it to you to preview when it's done.")
            try:
                ctx.notify(msg)
            except Exception:  # noqa: BLE001
                pass
            return

        info = _preview_folder(folder)
        try:
            ctx.notify(f"Your project '{folder.name}' looks ready — {info}.")
        except Exception:  # noqa: BLE001
            pass
        # Push the preview photo AND the project files (zip) to the phone.
        _push_to_mobile(folder)
        try:
            if getattr(ctx, "speaker", None):
                ctx.speaker.say(f"Your project {folder.name} is ready. Here's the preview.")
        except Exception:  # noqa: BLE001
            pass

    t = threading.Thread(target=_run_watch, name="nexus-code-watch", daemon=True)
    t.start()


@tool(
    name="code_with_claude",
    description=(
        "PREFERRED tool for ANY coding/software project request (website, web page, "
        "app, script, tool, game, bot, etc.). This is how the user wants coding "
        "done: NEXUS creates the project folder on the Desktop (named after the "
        "project), opens that folder in VS Code, opens the Claude Code EXTENSION via "
        "the Command Palette, types the task in for the Claude extension to build it, "
        "then watches for completion and previews the result. Use this by default for "
        "'build/make/create/code a ...' requests. NOTE: it drives the GUI - the user "
        "shouldn't touch the keyboard/mouse while it runs."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The coding task to hand to Claude Code."},
            "project_name": {"type": "string", "description": "Optional folder name for the project."},
            "folder_path": {"type": "string", "description": "Optional EXISTING folder to open and work in (e.g. one the user selected on their phone). If given, NEXUS opens THAT folder in VS Code instead of creating a new one."},
            "admin": {"type": "boolean", "description": "Open VS Code elevated/as-admin. Default FALSE - admin only works if NEXUS itself runs as administrator (a non-elevated process cannot send keystrokes to an elevated window)."},
        },
        "required": ["task"],
    },
)
def code_with_claude(task, project_name=None, admin=False, folder_path=None):
    try:
        if not task or not str(task).strip():
            return "What should Claude Code build?"

        def _b(v, d=True):
            if isinstance(v, str):
                return v.strip().lower() not in ("false", "no", "0", "off", "")
            return bool(v) if v is not None else d
        admin = _b(admin, True)

        # 1) Pick the project folder: use an EXISTING one if provided (the user
        #    selected it), otherwise create a fresh one on the Desktop.
        if folder_path and os.path.isdir(str(folder_path)):
            folder = Path(folder_path)
        else:
            name = _slug(project_name or task)
            folder = _projects_dir() / name  # under Desktop\NEXUS\Projects
            if folder.exists():
                folder = _projects_dir() / f"{name}_{datetime.now().strftime('%H%M%S')}"
            folder.mkdir(parents=True, exist_ok=True)
        # Seed the task so it's also visible in the workspace.
        try:
            (folder / "TASK.md").write_text("# Task for Claude Code\n\n" + str(task) + "\n",
                                            encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

        # 2) Open VS Code on the folder (elevated if requested).
        code_exe = _vscode_exe()
        opened = False
        if admin and code_exe:
            try:
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     f"Start-Process -FilePath '{code_exe}' "
                     f"-ArgumentList '-n','{str(folder)}' -Verb RunAs"],
                    timeout=20,
                )
                opened = True
            except Exception as e:  # noqa: BLE001
                log.warning("admin VS Code launch failed (%s); trying normal.", e)
        if not opened:
            try:
                subprocess.Popen(["code", "-n", str(folder)], shell=True)
                opened = True
            except Exception as e:  # noqa: BLE001
                log.error("VS Code launch failed: %s", e)
                return ("I created the folder but couldn't open VS Code. Make sure "
                        "VS Code is installed and on PATH.")

        # 3) Give VS Code + the Claude Code extension time to load, then drive it.
        try:
            import pyautogui
            import pyperclip
        except Exception:
            return ("I created the folder and opened VS Code, but I need pyautogui + "
                    "pyperclip to type into the Claude Code panel. Open Claude Code "
                    "(Ctrl+Esc) and paste your task from TASK.md.")

        time.sleep(15 if admin else 10)  # VS Code window + extension warm-up (UAC accept)

        # Open the Claude Code panel via the COMMAND PALETTE. (The extension's
        # Ctrl+Esc shortcut is unusable on Windows - the OS steals it for the
        # Start menu - so we invoke the real command by name instead.)
        def _palette(title):
            pyautogui.hotkey("ctrl", "shift", "p")
            time.sleep(1.1)
            pyautogui.typewrite(title, interval=0.02)
            time.sleep(0.9)
            pyautogui.press("enter")
            time.sleep(1.4)

        try:
            _palette("Claude Code: Open in Side Bar")
            _palette("Claude Code: Focus input")
            time.sleep(1.0)
            # Paste the task (reliable for long text), then submit.
            pyperclip.copy(str(task))
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.9)
            pyautogui.press("enter")
        except Exception as e:  # noqa: BLE001
            log.error("driving Claude Code panel failed: %s", e)
            return ("I opened VS Code on the folder, but couldn't auto-type into "
                    "Claude Code. Open it via Ctrl+Shift+P -> 'Claude Code: Open in "
                    "Side Bar' and paste the task from TASK.md.")

        # 4) Watch for completion and preview.
        _watch_and_preview(folder)

        return (
            f"Done: I created '{folder.name}' on the Desktop, opened it in VS Code"
            f"{' (as administrator)' if admin else ''}, opened Claude Code and sent "
            "your task. Claude Code is building it now — I'll preview it for you when "
            "it settles. (Tip: if it pauses for permission, click Allow.)"
        )
    except Exception as e:  # noqa: BLE001
        log.error("code_with_claude failed: %s", e)
        return "Sorry, I couldn't set up the Claude Code session."


# --------------------------------------------------------------------------- #
# Headless Claude Code agent (no VS Code window) - runs `claude -p` on a folder.
# --------------------------------------------------------------------------- #
def _claude_cli() -> str | None:
    """Locate the Claude Code CLI (claude.exe), or None."""
    try:
        from tools.web_search import _claude_exe  # reuse the existing locator
        return _claude_exe()
    except Exception:  # noqa: BLE001
        import shutil
        return shutil.which("claude") or shutil.which("claude.exe")


@tool(
    name="code_headless",
    description=(
        "Run Claude Code HEADLESSLY (no VS Code window) on a folder to build, fix "
        "or refactor code: the SAME engine as the Claude Code extension reads, "
        "creates and edits files autonomously in the background and returns a "
        "summary of what it did. Great for the phone / when you don't want a window "
        "open. PREFER this for coding unless the user explicitly wants it opened in "
        "VS Code (then use code_with_claude). Set full_auto=true only for a trusted "
        "LOCAL, full-autonomy run (it will also run terminal commands)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The coding task / instruction for Claude Code."},
            "folder_path": {"type": "string", "description": "Existing folder to work in. Omit to create a new project under Desktop\\NEXUS\\Projects."},
            "project_name": {"type": "string", "description": "Name for a new project folder (if folder_path is omitted)."},
            "full_auto": {"type": "boolean", "description": "Allow Claude Code to also RUN terminal commands (install/test/build). Local-only; ignored for remote/phone triggers."},
        },
        "required": ["task"],
    },
)
def code_headless(task, folder_path=None, project_name=None, full_auto=False):
    try:
        task = (task or "").strip()
        if not task:
            return "What should Claude Code build or fix?"
        claude = _claude_cli()
        if not claude:
            return ("I couldn't find the Claude Code CLI (claude.exe). Make sure "
                    "Claude Code is installed and logged in.")

        # Resolve the working folder (existing, or a fresh project dir).
        if folder_path and os.path.isdir(str(folder_path)):
            folder = Path(folder_path)
        else:
            name = _slug(project_name or task) or "project"
            folder = _projects_dir() / name
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except Exception:  # noqa: BLE001
                pass

        # Safety: never allow command-execution (full_auto) from a remote/phone
        # trigger -> that would be remote code execution. Downgrade to edit-only.
        remote = bool(getattr(ctx, "remote_request", False))
        gate_note = ""
        if full_auto and remote:
            full_auto = False
            gate_note = " (ran in safe edit-only mode — full autonomy is blocked for remote triggers)"

        perm = (["--dangerously-skip-permissions"] if full_auto
                else ["--permission-mode", "acceptEdits"])
        cmd = [claude, "-p", task, *perm, "--add-dir", str(folder)]
        cnw = 0x08000000 if os.name == "nt" else 0
        log.info("code_headless: %s | folder=%s | full_auto=%s", task[:80], folder, full_auto)
        try:
            r = subprocess.run(
                cmd, cwd=str(folder),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return (f"Claude Code is still working in {folder.name} (passed 15 min). "
                    "Check the folder — it may have finished part of the task.")
        out = (r.stdout or "").strip() or (r.stderr or "").strip()
        try:
            ctx.last_file = str(folder)  # so "send me the project" zips + sends it
        except Exception:  # noqa: BLE001
            pass
        summary = out[-1800:] if out else "Claude Code finished (no text output)."
        return (f"🤖 Claude Code worked headlessly in {folder}{gate_note}.\n\n{summary}")
    except Exception as e:  # noqa: BLE001
        log.error("code_headless failed: %s", e)
        return "Sorry, the headless Claude Code run failed."


@tool(
    name="solve_with_claude",
    description=(
        "Hand a COMPLEX task to Claude (the smartest engine) to solve the BEST way "
        "and return a CLEAN, DETAILED, error-free PDF. Optionally give an input file "
        "(e.g. an uploaded math/question paper PDF) — Claude READS it, solves every "
        "part with full step-by-step working, writes a polished document (math "
        "typeset beautifully like LaTeX via KaTeX), and NEXUS renders it to a PDF "
        "and sends it to the phone. Use for 'solve this paper', 'detailed solution "
        "PDF', 'read this and make a report/notes', 'explain this document', or any "
        "task needing real reasoning + a clean document. If no input_file is given, "
        "the most recently uploaded file is used."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "What to solve / produce (the user's request)."},
            "input_file": {"type": "string", "description": "Path to a source file (e.g. an uploaded PDF). Omit to use the most recently uploaded file."},
            "full_auto": {"type": "boolean", "description": "Let Claude also run commands (local only; ignored for remote/phone triggers)."},
        },
        "required": ["task"],
    },
)
def solve_with_claude(task, input_file=None, full_auto=False):
    try:
        task = (task or "").strip()
        if not task:
            return "What should I solve or produce?"
        claude = _claude_cli()
        if not claude:
            return ("I couldn't find the Claude Code CLI (claude.exe). Make sure "
                    "Claude Code is installed and logged in.")

        work = nexus_dir("Documents") / (
            "claude_" + (_slug(task) or "task")[:28] + "_" + datetime.now().strftime("%H%M%S"))
        try:
            work.mkdir(parents=True, exist_ok=True)
        except Exception:  # noqa: BLE001
            pass

        # Bring in the source file (explicit, else the last uploaded/produced file).
        src = (input_file or "").strip() or getattr(ctx, "last_upload", None) or getattr(ctx, "last_file", None)
        in_note = ""
        if src and os.path.isfile(str(src)):
            try:
                import shutil
                ext = (os.path.splitext(str(src))[1] or ".dat").lower()
                dst = work / ("input" + ext)
                shutil.copy2(str(src), dst)
                in_note = (f"INPUT FILE: carefully READ \"{dst.name}\" in this folder first — "
                           "it is the source (e.g. a question/math paper). ")
                # Claude reads PDF / images / text natively. Office docs (.docx/.pptx/
                # .xlsx) are binary zips it can't read directly, so extract the text.
                if ext in (".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls"):
                    try:
                        from tools.documents import read_document
                        txt = read_document(str(dst))
                        if txt and not str(txt).lower().startswith(("sorry", "i couldn't", "error")):
                            (work / "input_text.txt").write_text(str(txt), encoding="utf-8")
                            in_note = (f"INPUT: source is \"{dst.name}\"; its extracted text is in "
                                       "\"input_text.txt\" — READ that for the full content. ")
                    except Exception as ex:  # noqa: BLE001
                        log.debug("solve doc extract failed: %s", ex)
            except Exception as e:  # noqa: BLE001
                log.debug("solve input copy failed: %s", e)

        remote = bool(getattr(ctx, "remote_request", False))
        perm = (["--dangerously-skip-permissions"] if (full_auto and not remote)
                else ["--permission-mode", "acceptEdits"])

        prompt = (
            in_note + "TASK: " + task + "\n\n"
            "Deliver a COMPLETE, DETAILED, 100% ERROR-FREE result as ONE self-contained "
            "file named `output.html` (create nothing else):\n"
            "- Clean A4 print layout, comfortable margins, readable typography, a clear "
            "title and a heading for every question/section.\n"
            "- Use KaTeX for ALL mathematics so equations look like LaTeX: load katex + the "
            "auto-render extension from the jsDelivr CDN and call renderMathInElement(document.body) "
            "on DOMContentLoaded; write inline math as \\( \\) or $...$ and display math as $$...$$.\n"
            "- Cover EVERY question/part fully with complete step-by-step working and the final "
            "answer highlighted. Do NOT skip or merely summarize anything. Verify correctness.\n"
            "Only create output.html."
        )
        cnw = 0x08000000 if os.name == "nt" else 0
        log.info("solve_with_claude: %s | input=%s | full_auto=%s", task[:80], bool(src), full_auto and not remote)
        try:
            subprocess.run(
                [claude, "-p", prompt, *perm, "--add-dir", str(work)], cwd=str(work),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return ("Claude is still working on it (passed 15 min). Check "
                    "Desktop\\NEXUS\\Documents.")

        # Render Claude's output.html -> a clean PDF (Chrome waits 15s so KaTeX renders).
        from core import render
        out_pdf = work / ((_slug(task) or "solution")[:40] + ".pdf")
        made = False
        htmls = [work / "output.html"] + [p for p in sorted(work.glob("*.html"))
                                          if p.name != "output.html"]
        for h in htmls:
            if h.exists():
                try:
                    if render.html_to_pdf(h.read_text(encoding="utf-8", errors="replace"), str(out_pdf)):
                        made = True
                        break
                except Exception as e:  # noqa: BLE001
                    log.debug("render %s failed: %s", h.name, e)
        if not made:  # maybe Claude produced its own pdf
            pdfs = sorted(work.glob("*.pdf"), key=lambda p: -p.stat().st_mtime)
            if pdfs:
                out_pdf = pdfs[0]; made = True

        if made and out_pdf.exists():
            try:
                ctx.last_file = str(out_pdf)  # Telegram bridge auto-sends it
            except Exception:  # noqa: BLE001
                pass
            log.info("solve_with_claude PDF -> %s", out_pdf)
            return (f"✅ Done — Claude solved it and I built a clean PDF: {out_pdf}. "
                    "Sending it to your phone.")
        if (work / "output.html").exists():
            return ("Claude wrote the solution but I couldn't render the PDF. The HTML "
                    f"is at {work / 'output.html'}.")
        return "Claude didn't produce an output file — try rephrasing the task."
    except Exception as e:  # noqa: BLE001
        log.error("solve_with_claude failed: %s", e)
        return "Sorry, I couldn't complete that with Claude."


@tool(
    name="browser_test",
    description=(
        "Drive a real web browser and/or run automated TESTS with Claude — like the "
        "Claude extension. Give a goal such as 'open mysite.com and test the "
        "login/signup flow', 'check every link on example.com works', 'fill and "
        "submit the contact form and verify the success message', or 'run the tests "
        "in this project'. Claude WRITES and RUNS browser-automation (Selenium) / "
        "test scripts, screenshots each step, and reports PASS/FAIL; screenshots + a "
        "results summary come back to the phone. Runs LOCALLY only (it executes code)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The browser/testing goal."},
            "url": {"type": "string", "description": "Optional starting URL."},
            "folder_path": {"type": "string", "description": "Optional existing project folder to test in."},
        },
        "required": ["task"],
    },
)
def browser_test(task, url=None, folder_path=None):
    try:
        task = (task or "").strip()
        if not task:
            return "What should I test or do in the browser?"
        # Executes code (browser drivers / test runners) -> local only, never remote.
        if bool(getattr(ctx, "remote_request", False)):
            return ("Browser testing runs real code, so for safety I only do it on the "
                    "laptop — not triggered from the phone. Run it locally. (For safe "
                    "remote browsing, ask me to open a site and read/click with the web "
                    "tools instead.)")
        claude = _claude_cli()
        if not claude:
            return ("I couldn't find the Claude Code CLI (claude.exe). Make sure Claude "
                    "Code is installed and logged in.")

        if folder_path and os.path.isdir(str(folder_path)):
            folder = Path(folder_path)
        else:
            folder = _projects_dir() / ("browser_test_" + datetime.now().strftime("%H%M%S"))
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except Exception:  # noqa: BLE001
                pass

        url_note = f" Start at: {url}." if url else ""
        prompt = (
            f"TASK: {task}.{url_note}\n\n"
            "Use Selenium (it is already installed; use webdriver-manager or Selenium "
            "Manager so no manual driver download is needed) to drive a REAL Chrome "
            "browser and accomplish/verify this end to end.\n"
            "- Take a screenshot at each important step, saved in THIS folder as "
            "step_01_<desc>.png, step_02_<desc>.png, ...\n"
            "- If it is a test, check each requirement and decide PASS or FAIL with a "
            "clear reason.\n"
            "- Write a concise `results.md`: what you did, the steps, the screenshots, "
            "and an overall PASS/FAIL verdict.\n"
            "- Actually RUN your script to completion and confirm it worked; fix and "
            "re-run if it errors."
        )
        cnw = 0x08000000 if os.name == "nt" else 0
        log.info("browser_test: %s | url=%s | folder=%s", task[:80], url, folder)
        try:
            r = subprocess.run(
                [claude, "-p", prompt, "--dangerously-skip-permissions", "--add-dir", str(folder)],
                cwd=str(folder),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return f"The browser run is still going (passed 15 min). Check {folder}."

        shots = sorted(folder.glob("step_*.png")) or sorted(folder.glob("*.png"))
        res_md = folder / "results.md"
        results = (res_md.read_text(encoding="utf-8", errors="replace")
                   if res_md.exists() else (r.stdout or "").strip())
        # Push screenshots + the results to the phone.
        sent = 0
        try:
            from integrations import telegram_bot as tg
            b = tg.get_bot()
            if b and b.chat_id:
                for s in shots[:6]:
                    if b.send_photo(str(s), s.name):
                        sent += 1
        except Exception as e:  # noqa: BLE001
            log.debug("browser_test photo push failed: %s", e)
        try:
            ctx.last_file = str(shots[-1]) if shots else str(folder)
        except Exception:  # noqa: BLE001
            pass
        head = f"🧪 Browser run done in {folder.name} — {len(shots)} screenshot(s)"
        head += f", {sent} sent to your phone.\n\n" if sent else ".\n\n"
        return head + (results[:1500] if results else "Finished. Check the folder for screenshots.")
    except Exception as e:  # noqa: BLE001
        log.error("browser_test failed: %s", e)
        return "Sorry, the browser test run failed."


def _agent_shots_dir() -> Path:
    """Where the Playwright MCP drops screenshots (configured via --output-dir)."""
    try:
        base = ctx.settings.DATA_DIR if getattr(ctx, "settings", None) else None
    except Exception:  # noqa: BLE001
        base = None
    if not base:
        base = Path(__file__).resolve().parent.parent / "data"
    d = Path(base) / "agent_shots"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        pass
    return d


@tool(
    name="browse_with_claude",
    description=(
        "Let CLAUDE DRIVE a real web browser to do a multi-step task autonomously — "
        "exactly like the Claude extension. Claude navigates, reads the page, clicks, "
        "types and loops on its own (via real Playwright browser tools), then reports "
        "what it did/found (+ PASS/FAIL for checks). Use for 'open <url> and check it "
        "and report', 'go through this and answer the questions', 'log into X and do "
        "Y', 'solve the unsolved problems on my profile'. It keeps your logins (log "
        "into a site once in the automation browser). Browser-ONLY (no shell/file "
        "access) so it is safe even from the phone. This is the PREFERRED tool for any "
        "autonomous browser task."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "What to do in the browser (the goal)."},
            "url": {"type": "string", "description": "Optional URL to start at."},
        },
        "required": ["task"],
    },
)
def browse_with_claude(task=None, url=None, goal=None):
    try:
        task = (task or goal or "").strip()   # accept 'goal' as an alias for 'task'
        if not task:
            return "What should I do in the browser?"
        claude = _claude_cli()
        if not claude:
            return ("I couldn't find the Claude Code CLI (claude.exe). Make sure Claude "
                    "Code is installed and logged in.")

        url_note = f" Start at: {url}." if url else ""
        prompt = (
            f"TASK: {task}.{url_note}\n\n"
            "Use the browser tools to accomplish this END TO END on your own: navigate, "
            "read the page, click and type as needed, scroll, and loop until the goal is "
            "done. If a login wall blocks you, say so (the user logs in once in this "
            "automation browser). If it's a check/test, verify each requirement and give "
            "a clear PASS/FAIL with reasons. Take a screenshot at the end (and at key "
            "steps). Finally, report CONCISELY: what you did, what you found, and the "
            "outcome."
        )
        shots = _agent_shots_dir()
        before = set(shots.glob("*.png")) | set(shots.glob("*.jpeg"))
        cnw = 0x08000000 if os.name == "nt" else 0
        log.info("browse_with_claude: %s | url=%s", task[:90], url)
        try:
            # Browser-ONLY tools (mcp__playwright) -> no shell/file access -> safe even
            # from the phone (no --dangerously-skip-permissions needed).
            r = subprocess.run(
                [claude, "-p", prompt, "--allowedTools", "mcp__playwright"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return "Claude is still working in the browser (passed 15 min). Try again or narrow the task."
        report = (r.stdout or "").strip() or (r.stderr or "").strip()

        # Push the newest screenshot(s) Claude captured to the phone.
        new = sorted([p for p in (set(shots.glob("*.png")) | set(shots.glob("*.jpeg")))
                      if p not in before], key=lambda p: p.stat().st_mtime)
        sent = 0
        try:
            from integrations import telegram_bot as tg
            b = tg.get_bot()
            if b and b.chat_id:
                for s in new[-3:]:
                    if b.send_photo(str(s), s.name):
                        sent += 1
        except Exception as e:  # noqa: BLE001
            log.debug("browse photo push failed: %s", e)
        try:
            if new:
                ctx.last_file = str(new[-1])
        except Exception:  # noqa: BLE001
            pass
        tail = (f"\n\n({sent} screenshot(s) sent to your phone.)" if sent
                else (f"\n\n({len(new)} screenshot(s) in data/agent_shots.)" if new else ""))
        return "🌐 Claude drove the browser:\n\n" + (report[:1600] or "Done.") + tail
    except Exception as e:  # noqa: BLE001
        log.error("browse_with_claude failed: %s", e)
        return "Sorry, the Claude browser run failed."


# --------------------------------------------------------------------------- #
# Shared: hand a doc-producing task to Claude (acceptEdits = SAFE, mobile-ok) and
# render its output.html to a clean PDF. Used by analyze_data / translate_doc.
# --------------------------------------------------------------------------- #
def _claude_build_pdf(prefix_name: str, instruction: str, input_file=None):
    claude = _claude_cli()
    if not claude:
        return None, "Claude Code CLI not found (claude.exe)."
    work = nexus_dir("Documents") / (prefix_name + "_" + datetime.now().strftime("%H%M%S"))
    try:
        work.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        pass
    in_note = ""
    src = (input_file or "").strip() or getattr(ctx, "last_upload", None) or getattr(ctx, "last_file", None)
    if src and os.path.isfile(str(src)):
        try:
            import shutil
            ext = (os.path.splitext(str(src))[1] or ".dat").lower()
            dst = work / ("input" + ext)
            shutil.copy2(str(src), dst)
            in_note = f'INPUT FILE: read "{dst.name}" in this folder first. '
            if ext in (".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls"):
                try:
                    from tools.documents import read_document
                    txt = read_document(str(dst))
                    if txt and not str(txt).lower().startswith(("sorry", "i couldn't", "error")):
                        (work / "input_text.txt").write_text(str(txt), encoding="utf-8")
                        in_note = ('INPUT: the source\'s extracted text is in "input_text.txt" '
                                   "— read that for the full content. ")
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            log.debug("claude_build input copy failed: %s", e)
    cnw = 0x08000000 if os.name == "nt" else 0
    try:
        subprocess.run(
            [claude, "-p", in_note + instruction, "--permission-mode", "acceptEdits",
             "--add-dir", str(work)], cwd=str(work),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=900, creationflags=cnw,
        )
    except subprocess.TimeoutExpired:
        return None, "Claude is still working (passed 15 min)."
    from core import render
    out_pdf = work / (prefix_name + ".pdf")
    for h in [work / "output.html"] + [p for p in sorted(work.glob("*.html")) if p.name != "output.html"]:
        if h.exists():
            try:
                if render.html_to_pdf(h.read_text(encoding="utf-8", errors="replace"), str(out_pdf)):
                    return out_pdf, ""
            except Exception as e:  # noqa: BLE001
                log.debug("render %s failed: %s", h.name, e)
    pdfs = sorted(work.glob("*.pdf"), key=lambda p: -p.stat().st_mtime)
    if pdfs:
        return pdfs[0], ""
    return None, "Claude didn't produce an output file."


@tool(
    name="analyze_data",
    description=(
        "Analyze a data file (CSV / Excel) with Claude and return a clean INSIGHTS "
        "PDF with charts. Claude computes key stats, finds trends / patterns / "
        "outliers, and builds a report with bar/line/pie charts plus findings and "
        "recommendations; NEXUS renders it to a PDF and sends it to the phone. Use "
        "for 'analyze this data', 'is data ka analysis report do', 'insights from "
        "this sheet'. If no file is given, the most recently uploaded file is used."
    ),
    parameters={
        "type": "object",
        "properties": {
            "file": {"type": "string", "description": "Path to a CSV/Excel file. Omit to use the most recently uploaded file."},
            "focus": {"type": "string", "description": "Optional: what to focus the analysis on."},
        },
        "required": [],
    },
)
def analyze_data(file=None, focus=None):
    try:
        extra = f" Focus especially on: {focus}." if focus else ""
        instruction = (
            "Analyze the dataset thoroughly." + extra + " Compute the key statistics, "
            "find the main trends, patterns, correlations and outliers, and write a clear "
            "DATA INSIGHTS report as ONE self-contained file `output.html` (A4 print "
            "layout, clean typography, clear sections):\n"
            "- An executive summary, then Key Findings, then per-metric detail, then "
            "Recommendations.\n"
            "- Include CHARTS using Chart.js (load from the jsDelivr CDN; embed the data "
            "inline as JS arrays; use bar/line/pie/scatter as appropriate, with titles).\n"
            "- Be concrete with real numbers from the data; cover the whole dataset. Only "
            "create output.html."
        )
        pdf, err = _claude_build_pdf("data_analysis", instruction, file)
        if pdf is None:
            return f"Sorry, I couldn't analyze that data. {err}"
        try:
            ctx.last_file = str(pdf)
        except Exception:  # noqa: BLE001
            pass
        return f"📊 Data analysis done — clean PDF with charts ready ({pdf.name}). Sending it to your phone."
    except Exception as e:  # noqa: BLE001
        log.error("analyze_data failed: %s", e)
        return "Sorry, I couldn't analyze that data."


@tool(
    name="translate_doc",
    description=(
        "Translate a document (PDF / Word / text) into another language with Claude "
        "and return a clean PDF that keeps the structure (headings, lists, tables). "
        "Use for 'translate this to Hindi', 'is PDF ko English me karo'. If no file "
        "is given, the most recently uploaded file is used; default language Hindi."
    ),
    parameters={
        "type": "object",
        "properties": {
            "language": {"type": "string", "description": "Target language (default Hindi)."},
            "file": {"type": "string", "description": "Path to the document. Omit to use the most recently uploaded file."},
        },
        "required": [],
    },
)
def translate_doc(language=None, file=None):
    try:
        lang = (language or "Hindi").strip() or "Hindi"
        instruction = (
            f"Translate ALL of the input content into {lang}, faithfully and naturally "
            "(do not summarize or skip anything). Preserve the structure — headings, "
            "lists, tables, ordering. Write the translation as ONE self-contained file "
            "`output.html` with a clean A4 print layout and readable typography for "
            f"{lang}. Only create output.html."
        )
        pdf, err = _claude_build_pdf("translation", instruction, file)
        if pdf is None:
            return f"Sorry, I couldn't translate that. {err}"
        try:
            ctx.last_file = str(pdf)
        except Exception:  # noqa: BLE001
            pass
        return f"🌐 Translated to {lang} — clean PDF ready ({pdf.name}). Sending it to your phone."
    except Exception as e:  # noqa: BLE001
        log.error("translate_doc failed: %s", e)
        return "Sorry, I couldn't translate that document."


@tool(
    name="review_code",
    description=(
        "Have Claude REVIEW code for bugs, security issues and improvements (read-"
        "only), and return a concise prioritized report. Point it at a file or folder "
        "(or omit to use the most recently uploaded file). Use for 'review this code', "
        "'check this file for bugs', 'audit this project'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File or folder to review. Omit to use the most recently uploaded file."},
        },
        "required": [],
    },
)
def review_code(path=None):
    try:
        target = (path or "").strip() or getattr(ctx, "last_upload", None) or getattr(ctx, "last_file", None)
        if not target or not os.path.exists(str(target)):
            return "Which file or folder should I review? Upload it or give a path."
        claude = _claude_cli()
        if not claude:
            return "Claude Code CLI not found (claude.exe)."
        target = str(target)
        base = target if os.path.isdir(target) else os.path.dirname(target) or "."
        what = ("the code in this folder" if os.path.isdir(target)
                else f'the file "{os.path.basename(target)}"')
        prompt = (
            f"Review {what} for BUGS, SECURITY issues, and concrete IMPROVEMENTS "
            "(read-only — do NOT edit anything). Give a CONCISE, prioritized report: "
            "group findings as Critical / High / Medium, and for each give the problem "
            "(with file:line where possible) and a specific fix. End with a one-line "
            "overall verdict."
        )
        cnw = 0x08000000 if os.name == "nt" else 0
        log.info("review_code: %s", target)
        try:
            r = subprocess.run(
                [claude, "-p", prompt, "--allowedTools", "Read Glob Grep", "--add-dir", base],
                cwd=base, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return "Claude is still reviewing (passed 15 min) — try a smaller scope."
        report = (r.stdout or "").strip() or (r.stderr or "").strip()
        return "🔍 Code review:\n\n" + (report[:1800] or "No issues found.")
    except Exception as e:  # noqa: BLE001
        log.error("review_code failed: %s", e)
        return "Sorry, the code review failed."


@tool(
    name="screen_help",
    description=(
        "Look at the laptop screen with Claude's VISION and help: explain what's on "
        "screen, how to do something, or how to fix the visible error. Use for 'look "
        "at my screen and help', 'is error ko kaise fix karu', 'screen pe kya hai "
        "batao', 'how do I do this'. NEXUS captures the screen and Claude reads it."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "What you want help with (optional)."},
        },
        "required": [],
    },
)
def screen_help(question=None):
    try:
        q = (question or "").strip() or "What's on my screen and what should I do next?"
        claude = _claude_cli()
        if not claude:
            return "Claude Code CLI not found (claude.exe)."
        work = nexus_dir("Inbox")
        shot = work / ("screen_" + datetime.now().strftime("%H%M%S") + ".png")
        try:
            from tools.vision import _capture_to
            _capture_to(shot)
        except Exception as e:  # noqa: BLE001
            log.warning("screen_help capture failed: %s", e)
            return "I couldn't capture the screen."
        prompt = (
            f'Read the image at "{shot}" — it is the user\'s current laptop screen. '
            f"Then answer concisely and practically: {q}. Describe what's on screen and "
            "give the exact step-by-step actions to do it or fix it."
        )
        cnw = 0x08000000 if os.name == "nt" else 0
        try:
            r = subprocess.run(
                [claude, "-p", prompt, "--allowedTools", "Read", "--add-dir", str(work)],
                cwd=str(work), capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=240, creationflags=cnw,
            )
        except subprocess.TimeoutExpired:
            return "Claude took too long looking at the screen — try again."
        ans = (r.stdout or "").strip() or (r.stderr or "").strip()
        return "👁️ " + (ans[:1800] or "I looked but couldn't read the screen clearly.")
    except Exception as e:  # noqa: BLE001
        log.error("screen_help failed: %s", e)
        return "Sorry, I couldn't read the screen."
