"""Self-improvement: NEXUS reviews its OWN logs, finds what's failing, and
proposes concrete fixes — the "AI that improves itself", with a human in the
loop.

Design choice (safety): this NEVER edits NEXUS's own code automatically. It
summarizes recent failures and, on request, drafts a fix proposal (or opens a
repo_task on the NEXUS codebase in edit-only mode) that YOU review before
anything is committed/applied. Autonomy without a leash is exactly the failure
mode we don't build.
"""
from __future__ import annotations

import os
import re
from collections import Counter

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


def _log_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "logs", "nexus.log")


def _recent_lines(n: int = 4000) -> list[str]:
    p = _log_path()
    if not os.path.isfile(p):
        return []
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.readlines()[-n:]
    except Exception:  # noqa: BLE001
        return []


@tool(
    name="self_review",
    description=(
        "Review NEXUS's own recent logs to find what's failing — tool errors, "
        "provider failures, tracebacks, timeouts — and report a ranked summary "
        "with likely causes. Use when the user asks 'kya kya fail ho raha hai', "
        "'apne aap ko check karo', 'self review karo', 'kaunse tools kaam nahi "
        "kar rahe', or wants NEXUS to improve itself. Read-only — proposes, "
        "never changes code on its own."
    ),
    parameters={"type": "object", "properties": {}},
)
def self_review():
    try:
        lines = _recent_lines()
        if not lines:
            return "Abhi logs khaali hain — pehle NEXUS ko thoda use karo, phir review karunga."

        tool_fails = Counter()
        provider_fails = Counter()
        tracebacks = 0
        warn_samples: list[str] = []
        for ln in lines:
            m = re.search(r"Tool '([^']+)' failed", ln)
            if m:
                tool_fails[m.group(1)] += 1
            m = re.search(r"Error running '([^']+)'", ln)
            if m:
                tool_fails[m.group(1)] += 1
            m = re.search(r"Provider '([^']+)' failed", ln)
            if m:
                provider_fails[m.group(1)] += 1
            if "Traceback (most recent call last)" in ln:
                tracebacks += 1
            if ("[WARNING]" in ln or "[ERROR]" in ln) and len(warn_samples) < 6:
                msg = ln.split("]", 3)[-1].strip()[:140]
                if msg and msg not in warn_samples:
                    warn_samples.append(msg)

        if not (tool_fails or provider_fails or tracebacks or warn_samples):
            return "Logs saaf hain — koi tool/provider failure ya traceback nahi mila. NEXUS theek chal raha hai."

        parts = ["Self-review (recent logs):"]
        if tool_fails:
            top = ", ".join(f"{k} x{v}" for k, v in tool_fails.most_common(5))
            parts.append(f"Tool failures: {top}.")
        if provider_fails:
            top = ", ".join(f"{k} x{v}" for k, v in provider_fails.most_common(5))
            parts.append(f"Provider failures (usually rate-limit/transient): {top}.")
        if tracebacks:
            parts.append(f"{tracebacks} traceback(s) — code-level errors worth a look.")
        if warn_samples:
            parts.append("Recent warnings: " + " | ".join(warn_samples))
        parts.append("Kisi ek ko fix karwana ho to bolo 'propose fix for <tool>' — "
                     "main ek fix draft kar dunga (review ke baad hi apply hoga).")
        return " ".join(parts)
    except Exception as e:  # noqa: BLE001
        log.error("self_review failed: %s", e)
        return "Sorry, self-review karte waqt dikkat aa gayi."


@tool(
    name="propose_self_fix",
    description=(
        "Draft a fix for a NEXUS tool/module that's failing (found via "
        "self_review). This opens an EDIT-ONLY coding session on NEXUS's own "
        "repo to write a proposed fix for YOU to review — it does not auto-apply "
        "or commit. Use when the user says 'propose fix for <tool>', '<tool> ko "
        "theek karne ki koshish karo'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "target": {"type": "string",
                       "description": "the failing tool/module/behavior to fix"},
            "detail": {"type": "string",
                       "description": "optional: the error text or what goes wrong"},
        },
        "required": ["target"],
    },
)
def propose_self_fix(target, detail=""):
    try:
        target = str(target or "").strip()
        if not target:
            return "Kis tool/module ka fix draft karun?"
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            from tools.aerolink_coder import repo_task
        except Exception:  # noqa: BLE001
            return "Coding pipeline available nahi hai."
        instr = (f"Investigate and fix the issue with '{target}' in this NEXUS "
                 f"assistant codebase. {('Details: ' + detail) if detail else ''} "
                 "Make a minimal, safe fix. Do NOT commit or push — just leave the "
                 "edited files for human review. Run the relevant checks.")
        log.info("propose_self_fix: %s", target)
        # edit-only: repo_task never commits; verification runs, human reviews diff.
        return "Draft ban raha hai (edit-only, review ke liye)...\n" + repo_task(root, instr, use_aerolink=True)
    except Exception as e:  # noqa: BLE001
        log.error("propose_self_fix failed: %s", e)
        return "Sorry, fix draft karte waqt dikkat aa gayi."
