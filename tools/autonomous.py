"""Autonomous agent tools for NEXUS v5.

Two voice-friendly tools that let NEXUS reason and act on its own:

* ``run_autonomous_task`` - a full agentic loop. Given a high-level goal, it
  builds a planning system prompt, hands the LLM the ENTIRE live tool registry,
  executes whatever tool calls the model returns (via ``registry.call``), feeds
  the results back, and iterates until the model produces a final answer or a
  safety cap (step count / wall-clock budget) is hit. It then returns a concise
  spoken-friendly summary of what was done and the final result.

* ``plan_task`` - a lightweight planner that just asks the LLM for a numbered
  step-by-step plan to achieve a goal, without executing anything.

Both follow the NEXUS tool contract: they take keyword args matching their
JSON-Schema ``properties``, wrap all work in try/except, return a short string,
and NEVER raise. No third-party dependencies are required (everything used here
is the shared ``ctx.router`` plus stdlib); the only "heavy" pieces are the local
``core`` modules, which are imported lazily inside the functions so a problem in
the registry/router can only disable these tools, not break startup.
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
# Hard ceiling on steps regardless of what the caller asks for, so a runaway
# model can never spin forever.
_MAX_STEPS_CEILING = 16

# Total wall-clock budget for one autonomous run (seconds). The loop stops
# starting new steps once this is exceeded.
_WALLCLOCK_BUDGET = 180.0

# Never let the model fire an unbounded number of tools in a single turn.
_MAX_TOOLS_PER_STEP = 6

# Names of the tools defined in THIS module. They are stripped from the spec
# list handed to the planner so the autonomous agent can't recursively call
# itself (which would blow the step budget instantly).
_SELF_TOOL_NAMES = {"run_autonomous_task", "plan_task"}

# Cap on how much of any single tool result we feed back into the conversation,
# to keep the context (and token cost) sane.
_MAX_RESULT_CHARS = 1500


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _router():
    """Return the shared LLM router, or ``None`` if it isn't wired up yet."""
    router = getattr(ctx, "router", None)
    if router is None or not hasattr(router, "chat"):
        return None
    return router


def _tool_specs(goal=""):
    """Return OpenAI-style specs for every registered tool except our own.

    Excludes the autonomous tools themselves so the agent loop cannot recurse
    into itself. When the registry supports it, the specs are narrowed to the
    tools most relevant to ``goal`` via ``registry.select_specs`` (keeps the
    per-request tool count small so Groq's 128-tool cap never head-slices away
    the tool we actually need). Falls back to the full ``get_specs`` list, and
    returns an empty list on any failure.
    """
    try:
        from core.registry import registry

        if goal and hasattr(registry, "select_specs"):
            specs = registry.select_specs(goal) or []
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


def _call_tool(name, arguments):
    """Invoke a tool by name through the registry; never raises."""
    try:
        from core.registry import registry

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
    """Render tool arguments compactly for the human-facing summary."""
    try:
        if not arguments:
            return ""
        return json.dumps(arguments, ensure_ascii=False)[:200]
    except Exception:
        return str(arguments)[:200]


def _planning_system_prompt(goal):
    """Build the system prompt that turns the model into an autonomous agent."""
    return (
        "You are NEXUS, an autonomous assistant running on a Windows 11 PC. "
        "You have been given a single high-level goal and a set of tools you can "
        "call to accomplish it. Work toward the goal step by step.\n\n"
        "Rules:\n"
        "1. Think about what is needed, then call the appropriate tool(s). You "
        "may call more than one tool when it clearly helps.\n"
        "2. Use the results that come back to decide the next step.\n"
        "3. Only call tools that genuinely move you toward the goal. Do not "
        "repeat a tool call that already succeeded.\n"
        "4. When the goal is achieved (or cannot be achieved), STOP calling "
        "tools and reply with a short, plain-language final answer describing "
        "the outcome. Keep it spoken-friendly: a sentence or two, no markdown.\n"
        "5. Be efficient: you have a limited number of steps.\n\n"
        f"The goal is: {goal}"
    )


def _summarize(goal, actions, final_text, stop_reason):
    """Produce a concise spoken-friendly summary of the autonomous run."""
    goal_short = (goal or "the task").strip()
    if len(goal_short) > 120:
        goal_short = goal_short[:120].rstrip() + "..."

    final_text = (final_text or "").strip()

    if not actions:
        # No tools were used at all - the model either answered directly or
        # refused. Surface whatever it said.
        if final_text:
            return final_text
        if stop_reason == "no_router":
            return "I can't run autonomous tasks right now; my AI router isn't available."
        return f"I wasn't able to make progress on {goal_short}."

    # Build a compact "did N things" preamble plus the final result.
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
    preamble = f"I worked on {goal_short} using {count} {step_word} ({used})."

    if final_text:
        return f"{preamble} {final_text}"

    if stop_reason == "max_steps":
        return (
            f"{preamble} I hit my step limit before fully finishing, but here's "
            f"what I got done: {actions[-1].get('result', 'see above')}"
        )
    if stop_reason == "timeout":
        return (
            f"{preamble} I ran out of time before fully finishing. Last result: "
            f"{actions[-1].get('result', 'see above')}"
        )
    # Loop ended without an explicit final answer; report the last result.
    return f"{preamble} Last result: {actions[-1].get('result', 'done')}"


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="run_autonomous_task",
    description=(
        "Autonomously accomplish a multi-step goal. NEXUS plans, then repeatedly "
        "calls its own tools (controlling apps, files, the web, the system, etc.) "
        "and uses the results to decide the next step, looping until the goal is "
        "done or a safety limit is reached. Use this for complex requests that "
        "need several actions chained together, e.g. 'find the weather in Delhi "
        "and if it's raining, remind me to take an umbrella'. Returns a short "
        "summary of what was done and the result."
    ),
    parameters={
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "The high-level objective to accomplish, in plain "
                "language.",
            },
            "max_steps": {
                "type": "integer",
                "description": "Maximum reasoning/action steps to take before "
                "stopping (default 8, hard-capped for safety).",
            },
        },
        "required": ["goal"],
    },
)
def run_autonomous_task(goal, max_steps=8):
    try:
        goal = (goal or "").strip()
        if not goal:
            return "Please tell me what you'd like me to accomplish."

        router = _router()
        if router is None:
            return "I can't run autonomous tasks right now; my AI router isn't available."

        # Clamp the step budget into a safe range.
        try:
            max_steps = int(max_steps)
        except (TypeError, ValueError):
            max_steps = 8
        max_steps = max(1, min(max_steps, _MAX_STEPS_CEILING))

        specs = _tool_specs(goal)
        if not specs:
            # With no tools the loop can't act; fall back to a direct answer.
            log.warning("run_autonomous_task: no tools available to the agent.")

        messages = [
            {"role": "system", "content": _planning_system_prompt(goal)},
            {"role": "user", "content": goal},
        ]

        actions = []          # list of {name, args, result} for the summary
        final_text = ""       # the model's last plain-language answer
        stop_reason = "done"  # done | max_steps | timeout | finished
        start = time.monotonic()

        for step in range(max_steps):
            # Respect the overall wall-clock budget before starting a new step.
            if time.monotonic() - start > _WALLCLOCK_BUDGET:
                stop_reason = "timeout"
                log.info("run_autonomous_task: wall-clock budget exceeded.")
                break

            try:
                reply = router.chat(
                    messages,
                    tools=specs or None,
                    task="complex",
                    temperature=0.4,
                    max_tokens=1024,
                )
            except Exception as e:  # noqa: BLE001
                log.error("run_autonomous_task: router.chat failed: %s", e)
                final_text = "I ran into a problem talking to my AI provider."
                stop_reason = "error"
                break

            reply = reply or {}
            content = reply.get("content")
            tool_calls = reply.get("tool_calls") or []

            # No tool calls -> the model is giving its final answer.
            if not tool_calls:
                final_text = (content or "").strip()
                stop_reason = "finished"
                break

            # Record the assistant turn (with its tool calls) so the follow-up
            # tool results are correctly associated by id.
            messages.append(
                {
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": tool_calls,
                }
            )

            # Execute each requested tool call (bounded per step).
            for tc in tool_calls[:_MAX_TOOLS_PER_STEP]:
                name = tc.get("name", "")
                args = tc.get("arguments") or {}
                call_id = tc.get("id", "") or name

                if not name:
                    result = "Error: tool call had no name."
                else:
                    log.info("autonomous step %d: calling %s(%s)",
                             step + 1, name, _fmt_args(args))
                    result = _call_tool(name, args)

                actions.append(
                    {"name": name or "?", "args": args, "result": _clip(result, 300)}
                )

                # Feed the tool result back into the conversation.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": _clip(result),
                    }
                )

            # If the model tried to fire more tools than we allow, note it so the
            # next turn knows the rest were skipped.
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
            # The for-loop finished without break -> we exhausted max_steps.
            stop_reason = "max_steps"

        return _summarize(goal, actions, final_text, stop_reason)
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("run_autonomous_task failed: %s", e)
        return "Sorry, I couldn't complete that autonomous task."


@tool(
    name="plan_task",
    description=(
        "Create a clear, numbered step-by-step plan for how to accomplish a goal, "
        "WITHOUT actually doing any of it. Useful when the user wants to see the "
        "approach first, or to break a big task into steps."
    ),
    parameters={
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "The objective to plan for, in plain language.",
            }
        },
        "required": ["goal"],
    },
)
def plan_task(goal):
    try:
        goal = (goal or "").strip()
        if not goal:
            return "Please tell me what you'd like a plan for."

        router = _router()
        if router is None:
            return "I can't make a plan right now; my AI router isn't available."

        messages = [
            {
                "role": "system",
                "content": (
                    "You are NEXUS, a planning assistant on a Windows 11 PC. Given "
                    "a goal, produce a concise, realistic, numbered step-by-step "
                    "plan to achieve it. Use short imperative steps (no more than "
                    "about 7). Do not perform the steps; just list them. Keep the "
                    "answer plain and spoken-friendly."
                ),
            },
            {"role": "user", "content": f"Make a step-by-step plan for: {goal}"},
        ]

        try:
            reply = router.chat(
                messages,
                task="normal",
                temperature=0.5,
                max_tokens=600,
            )
        except Exception as e:  # noqa: BLE001
            log.error("plan_task: router.chat failed: %s", e)
            return "Sorry, I couldn't reach my AI provider to build a plan."

        reply = reply or {}
        content = (reply.get("content") or "").strip()
        if not content:
            return f"Sorry, I couldn't come up with a plan for {goal}."
        return content
    except Exception as e:  # noqa: BLE001 - a tool must never raise
        log.error("plan_task failed: %s", e)
        return "Sorry, I couldn't put together a plan for that."
