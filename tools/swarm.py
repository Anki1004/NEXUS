"""Swarm: run several sub-tasks in parallel — NEXUS's "many bodies".

`parallel_tasks` fans a list of independent sub-tasks out across worker
threads, each handled by the normal Brain pipeline (full tool access), then
returns the combined results. Great for "ye 3 kaam ek saath karo" or research
that splits into independent lookups.

Bounded worker count so a runaway list can't spawn hundreds of threads.
"""
from __future__ import annotations

import threading

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

_MAX_WORKERS = 5
_MAX_TASKS = 12


@tool(
    name="parallel_tasks",
    description=(
        "Run several INDEPENDENT sub-tasks at the same time and combine the "
        "results. Use when the user asks for multiple things at once that don't "
        "depend on each other — 'ye teen kaam ek saath karo', 'in sab cheezon "
        "ka pata lagao', a research question that splits into separate lookups. "
        "Each task is a full plain-language instruction NEXUS can run on its own."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {"type": "string"},
                "description": "the independent sub-tasks to run in parallel",
            }
        },
        "required": ["tasks"],
    },
)
def parallel_tasks(tasks):
    try:
        subtasks = [str(t).strip() for t in (tasks or []) if str(t).strip()]
        if not subtasks:
            return "Kaun se kaam parallel mein karne hain? List do."
        if len(subtasks) == 1:
            # nothing to parallelize — just run it
            return _run_one(subtasks[0])
        if len(subtasks) > _MAX_TASKS:
            return f"Ek saath {_MAX_TASKS} se zyada kaam nahi — {len(subtasks)} diye."

        brain = getattr(ctx, "brain", None)
        if brain is None:
            return "Brain available nahi hai."

        results: list[str | None] = [None] * len(subtasks)
        sem = threading.Semaphore(_MAX_WORKERS)

        def worker(i, task):
            with sem:
                try:
                    results[i] = str(brain.handle(task, "hi"))[:600]
                except Exception as e:  # noqa: BLE001
                    results[i] = f"(fail: {e})"

        threads = [threading.Thread(target=worker, args=(i, t), daemon=True)
                   for i, t in enumerate(subtasks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=240)

        log.info("parallel_tasks ran %d subtasks.", len(subtasks))
        lines = [f"{i+1}. {subtasks[i]} -> {results[i] or '(timed out)'}"
                 for i in range(len(subtasks))]
        return f"{len(subtasks)} kaam parallel mein ho gaye:\n" + "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        log.error("parallel_tasks failed: %s", e)
        return "Sorry, parallel tasks chalate waqt dikkat aa gayi."


def _run_one(task: str) -> str:
    brain = getattr(ctx, "brain", None)
    if brain is None:
        return "Brain available nahi hai."
    try:
        return str(brain.handle(task, "hi"))
    except Exception as e:  # noqa: BLE001
        return f"(fail: {e})"
