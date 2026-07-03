"""Claude *skills* tools for NEXUS v5.

These tools let NEXUS discover and actually *use* the Claude Skills installed on
this machine (the ``SKILL.md`` guides under ``~/.claude/skills`` and the plugin
marketplaces). Discovery/indexing lives in ``core.skills_registry``; this module
is the thin, voice-friendly tool layer on top of it.

Three tools are exposed:

* ``list_skills``      - a concise list of available skill names + one-liners.
* ``use_skill``        - pick a skill (by name or best match for the task), load
  its SKILL.md as guidance, then run a bounded *agentic loop* over the live tool
  registry to genuinely accomplish the task (running code, generating files,
  building docs/sites, etc.), returning a short summary of what was produced.
* ``index_skills_now`` - re-scan disk and rebuild the skills index.

The agentic loop mirrors ``tools/autonomous.py``: it hands the model the entire
tool registry (minus the skills tools themselves so it can't recurse), executes
returned ``tool_calls`` via ``registry.call``, feeds the results back, and
iterates up to a small step cap.

Everything here follows the NEXUS tool contract: keyword args matching the
JSON-Schema ``properties``, all work wrapped in try/except, a short
spoken-friendly string returned, and NEVER raises. Heavy/optional pieces are
imported lazily inside the functions.
"""
from __future__ import annotations

import json
import time

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Tuning constants
# --------------------------------------------------------------------------- #
# How many reasoning/action steps the skill agent may take.
_MAX_STEPS = 8

# Total wall-clock budget for one ``use_skill`` run (seconds).
_WALLCLOCK_BUDGET = 240.0

# Never fire an unbounded number of tools in a single step.
_MAX_TOOLS_PER_STEP = 6

# Cap how much of any single tool result we feed back into the conversation.
_MAX_RESULT_CHARS = 1500

# Cap of the SKILL.md guidance we inline into the system prompt.
_MAX_GUIDANCE_CHARS = 5000

# Tools defined in THIS module - stripped from the spec list given to the agent
# so the skill runner can't recursively invoke itself.
_SELF_TOOL_NAMES = {"list_skills", "use_skill", "index_skills_now"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _router():
    """Return the shared LLM router, or None if not wired up yet."""
    router = getattr(ctx, "router", None)
    if router is None or not hasattr(router, "chat"):
        return None
    return router


def _registry():
    """Return the live tool registry, or None on failure."""
    try:
        from core.registry import registry
        return registry
    except Exception as e:  # noqa: BLE001
        log.error("Could not import registry: %s", e)
        return None


def _tool_specs(registry, task=""):
    """Return OpenAI-style specs for every tool except the skills tools.

    When the registry supports it, the specs are narrowed to the tools most
    relevant to ``task`` via ``registry.select_specs`` (keeps the per-request
    tool count small so Groq's 128-tool cap never head-slices away the tool we
    actually need). Falls back to the full ``get_specs`` list otherwise.
    """
    try:
        if task and hasattr(registry, "select_specs"):
            specs = registry.select_specs(task) or []
        else:
            specs = registry.get_specs() or []
    except Exception as e:  # noqa: BLE001
        log.error("Could not load tool specs: %s", e)
        return []
    filtered = []
    for spec in specs:
        try:
            name = (spec.get("function") or {}).get("name", "")
        except Exception:
            name = ""
        if name in _SELF_TOOL_NAMES:
            continue
        filtered.append(spec)
    return filtered


def _call_tool(registry, name, arguments):
    """Invoke a tool by name through the registry; never raises."""
    try:
        return registry.call(name, arguments or {})
    except Exception as e:  # noqa: BLE001
        log.error("Tool dispatch for '%s' failed: %s", name, e)
        return f"Error running '{name}': {e}"


def _clip(text, limit=_MAX_RESULT_CHARS):
    """Trim an overly long string so it doesn't flood the context window."""
    text = "" if text is None else str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + " ...[truncated]"


def _fmt_args(arguments):
    """Render tool arguments compactly for logging."""
    try:
        if not arguments:
            return ""
        return json.dumps(arguments, ensure_ascii=False)[:200]
    except Exception:
        return str(arguments)[:200]


def _skill_system_prompt(skill_name, guidance, task):
    """Build the system prompt that turns the model into a skill-driven agent."""
    return (
        f"You are NEXUS, an autonomous assistant on a Windows 11 PC, and you are "
        f"now operating with the '{skill_name}' skill. A skill is an expert "
        f"playbook: the guidance below tells you HOW to do this kind of task "
        f"well. Follow it.\n\n"
        f"--- BEGIN '{skill_name}' SKILL GUIDANCE ---\n"
        f"{guidance}\n"
        f"--- END '{skill_name}' SKILL GUIDANCE ---\n\n"
        "Your job is to ACTUALLY ACCOMPLISH the user's task end to end - not just "
        "describe how. Use the tools available to you to do the real work: run "
        "code (run_python), generate or scaffold code (generate_code), read/write/"
        "move files (file operations), and produce deliverables such as PDFs, Word "
        "documents, or websites (create_pdf, create_word, build_website, etc.) "
        "whenever the task calls for them. Prefer doing over explaining.\n\n"
        "Rules:\n"
        "1. Think, then call the appropriate tool(s). Call more than one only when "
        "it clearly helps.\n"
        "2. Use each result to decide the next step. Don't repeat a successful "
        "call.\n"
        "3. When the task is done (or truly cannot be done), STOP calling tools "
        "and reply with a short, plain-language summary of WHAT YOU PRODUCED, "
        "including any file paths you created. Keep it spoken-friendly: a sentence "
        "or two, no markdown.\n"
        "4. You have a limited number of steps - be efficient.\n\n"
        f"The task is: {task}"
    )


def _summarize(skill_name, task, actions, final_text, stop_reason):
    """Produce a concise spoken-friendly summary of the skill run."""
    final_text = (final_text or "").strip()
    task_short = (task or "the task").strip()
    if len(task_short) > 120:
        task_short = task_short[:120].rstrip() + "..."

    if final_text and not actions:
        return final_text

    if not actions:
        if stop_reason == "no_router":
            return "I can't run skills right now; my AI router isn't available."
        if final_text:
            return final_text
        return (
            f"I loaded the '{skill_name}' skill but couldn't make progress on "
            f"{task_short}."
        )

    count = len(actions)
    tool_names = []
    for a in actions:
        nm = a.get("name", "?")
        if nm not in tool_names:
            tool_names.append(nm)
    used = ", ".join(tool_names[:5])
    if len(tool_names) > 5:
        used += ", and more"

    step_word = "step" if count == 1 else "steps"
    preamble = (
        f"Using the '{skill_name}' skill I worked on {task_short} in {count} "
        f"{step_word} ({used})."
    )

    if final_text:
        return f"{preamble} {final_text}"
    if stop_reason == "max_steps":
        return (
            f"{preamble} I hit my step limit before fully finishing, but here's "
            f"what I got: {actions[-1].get('result', 'see above')}"
        )
    if stop_reason == "timeout":
        return (
            f"{preamble} I ran out of time before fully finishing. Last result: "
            f"{actions[-1].get('result', 'see above')}"
        )
    return f"{preamble} Last result: {actions[-1].get('result', 'done')}"


def _available_skills_sentence(limit=20):
    """Return a short sentence listing some available skill names."""
    try:
        from core.skills_registry import load_index
        index = load_index() or []
    except Exception:
        index = []
    names = [e.get("name", "") for e in index if e.get("name")]
    if not names:
        return "I don't have any skills indexed right now."
    shown = ", ".join(names[:limit])
    extra = len(names) - limit
    if extra > 0:
        shown += f", and {extra} more"
    return f"Available skills include: {shown}."


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="list_skills",
    description=(
        "List the Claude skills available on this machine - each with a one-line "
        "description of what it's good for. Use this when the user asks what "
        "skills/capabilities are available, or before deciding which skill to use."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def list_skills():
    try:
        from core.skills_registry import load_index
        index = load_index() or []
        if not index:
            return (
                "I couldn't find any skills installed. You can add Claude skills "
                "under your .claude\\skills folder."
            )
        lines = [f"I have {len(index)} skill(s) available:"]
        for entry in index:
            name = entry.get("name", "?")
            desc = (entry.get("description") or "").strip()
            # One-line each; trim long descriptions for a readable list.
            if len(desc) > 140:
                desc = desc[:140].rstrip() + "..."
            lines.append(f"- {name}: {desc}" if desc else f"- {name}")
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        log.error("list_skills failed: %s", e)
        return "Sorry, I couldn't list the available skills right now."


@tool(
    name="use_skill",
    description=(
        "Actually accomplish a task by applying one of NEXUS's Claude skills. "
        "Give the task in plain language; optionally name a specific skill, "
        "otherwise the best-matching skill is chosen automatically. NEXUS loads "
        "that skill's expert guidance, then works the task end to end using its "
        "tools (running code, generating files, building PDFs/Word docs/websites, "
        "etc.) and returns a short summary of what it produced, including any "
        "file paths. Use this for creative or document/build tasks like 'make a "
        "PDF report', 'build a landing page', 'create a slide deck', or 'design a "
        "poster'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "The task to accomplish, in plain language.",
            },
            "skill_name": {
                "type": "string",
                "description": "Optional exact skill name to use. If omitted, the "
                "best-matching skill is selected automatically.",
            },
        },
        "required": ["task"],
    },
)
def use_skill(task, skill_name=None):
    try:
        task = (task or "").strip()
        if not task:
            return "Please tell me what task you'd like me to do with a skill."

        from core.skills_registry import load_index, find_best, read_skill

        # ---- Resolve which skill to use -------------------------------- #
        skill = None
        if skill_name and str(skill_name).strip():
            wanted = str(skill_name).strip().lower()
            index = load_index() or []
            # Exact (case-insensitive) name match first.
            for entry in index:
                if entry.get("name", "").strip().lower() == wanted:
                    skill = entry
                    break
            # Then a forgiving substring match.
            if skill is None:
                for entry in index:
                    nm = entry.get("name", "").strip().lower()
                    if wanted in nm or nm in wanted:
                        skill = entry
                        break
            if skill is None:
                # Named skill not found - fall back to best match for the task.
                skill = find_best(task)
        else:
            skill = find_best(task)

        if skill is None:
            return (
                "I couldn't find a matching skill for that. "
                + _available_skills_sentence()
            )

        name = skill.get("name", "skill")
        guidance = read_skill(skill.get("path", ""))
        if guidance and len(guidance) > _MAX_GUIDANCE_CHARS:
            guidance = guidance[:_MAX_GUIDANCE_CHARS].rstrip() + "\n...[truncated]"
        if not guidance:
            guidance = (
                f"(No detailed guidance available for the '{name}' skill; rely on "
                "your own expertise.)"
            )

        # ---- Set up the agentic loop ----------------------------------- #
        router = _router()
        if router is None:
            return "I can't run skills right now; my AI router isn't available."

        registry = _registry()
        if registry is None:
            return "I can't run skills right now; my tool registry isn't available."

        specs = _tool_specs(registry, task)
        if not specs:
            log.warning("use_skill: no tools available to the skill agent.")

        messages = [
            {"role": "system", "content": _skill_system_prompt(name, guidance, task)},
            {"role": "user", "content": task},
        ]

        actions = []
        final_text = ""
        stop_reason = "done"
        start = time.monotonic()

        for step in range(_MAX_STEPS):
            if time.monotonic() - start > _WALLCLOCK_BUDGET:
                stop_reason = "timeout"
                log.info("use_skill: wall-clock budget exceeded.")
                break

            try:
                reply = router.chat(
                    messages,
                    tools=specs or None,
                    task="complex",
                    temperature=0.4,
                    max_tokens=1500,
                )
            except Exception as e:  # noqa: BLE001
                log.error("use_skill: router.chat failed: %s", e)
                final_text = "I ran into a problem talking to my AI provider."
                stop_reason = "error"
                break

            reply = reply or {}
            content = reply.get("content")
            tool_calls = reply.get("tool_calls") or []

            # No tool calls -> final answer.
            if not tool_calls:
                final_text = (content or "").strip()
                stop_reason = "finished"
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": tool_calls,
                }
            )

            for tc in tool_calls[:_MAX_TOOLS_PER_STEP]:
                tname = tc.get("name", "")
                targs = tc.get("arguments") or {}
                call_id = tc.get("id", "") or tname

                if not tname:
                    result = "Error: tool call had no name."
                else:
                    log.info(
                        "use_skill[%s] step %d: calling %s(%s)",
                        name, step + 1, tname, _fmt_args(targs),
                    )
                    result = _call_tool(registry, tname, targs)

                actions.append(
                    {"name": tname or "?", "args": targs, "result": _clip(result, 300)}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tname,
                        "content": _clip(result),
                    }
                )

            extra = len(tool_calls) - _MAX_TOOLS_PER_STEP
            if extra > 0:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": "skipped",
                        "name": "system",
                        "content": (
                            f"{extra} additional tool call(s) were skipped this "
                            "step to stay within limits; request them again next "
                            "step if still needed."
                        ),
                    }
                )
        else:
            stop_reason = "max_steps"

        return _summarize(name, task, actions, final_text, stop_reason)
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("use_skill failed: %s", e)
        return "Sorry, I couldn't complete that with a skill."


@tool(
    name="index_skills_now",
    description=(
        "Re-scan the disk for installed Claude skills and rebuild the skills "
        "index. Use this if skills were just added or changed and aren't showing "
        "up yet. Returns how many skills were found."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def index_skills_now():
    try:
        from core.skills_registry import index_skills
        skills = index_skills() or []
        count = len(skills)
        if count == 0:
            return "I re-scanned but found no skills installed."
        sample = ", ".join(e.get("name", "?") for e in skills[:8])
        if count > 8:
            sample += ", ..."
        word = "skill" if count == 1 else "skills"
        return f"Re-indexed {count} {word}. For example: {sample}."
    except Exception as e:  # noqa: BLE001
        log.error("index_skills_now failed: %s", e)
        return "Sorry, I couldn't rebuild the skills index right now."
