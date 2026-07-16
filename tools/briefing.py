"""On-demand daily briefing for NEXUS v5.

The proactive engine already builds a morning briefing (date + weather +
unread mail + today's reminders) once a day on its own. This tool exposes the
same briefing to the LLM so the user can ASK for it any time.
"""
from __future__ import annotations

from datetime import datetime

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


@tool(
    name="morning_briefing",
    description=(
        "Give the user's daily briefing: date, weather, unread email count and "
        "today's reminders. Call when the user asks for their briefing or daily "
        "update — 'briefing do', 'briefing sunao', 'aaj ka update', 'subah ki "
        "report', 'good morning, what's my day look like', 'daily update'."
    ),
    parameters={"type": "object", "properties": {}},
)
def morning_briefing():
    try:
        from core import proactive as _p

        eng = getattr(_p, "_engine", None)
        if eng is None:
            # Engine not started (e.g. --no-proactive): build a one-off.
            eng = _p.ProactiveEngine(ctx.settings)
        return eng._build_briefing(datetime.now())
    except Exception as e:  # noqa: BLE001
        log.error("morning_briefing failed: %s", e)
        return "Sorry, briefing banate waqt dikkat aa gayi."
