"""Tool registry for NEXUS v5 - the contract every tool module builds against.

A ``Tool`` bundles a JSON-Schema description of a callable. The global
``registry`` collects them, exposes OpenAI-style specs to the LLM router, and
safely invokes them by name. The ``@tool(...)`` decorator registers a plain
function as a tool.

Tool functions take keyword arguments matching their ``parameters`` schema and
return a short, human/voice-friendly result string.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Callable

from core.logger import get_logger

log = get_logger(__name__)

# Tools always offered to the model regardless of the query, so common and
# multi-step follow-up actions are never missing. Names that don't exist are
# skipped harmlessly.
_CORE_TOOLS = [
    "get_datetime", "system_info", "battery_status", "get_weather",
    "web_search", "deep_research", "google_search", "open_url", "youtube",
    "create_file", "write_file", "read_file", "open_file", "open_in_explorer",
    "save_note", "read_note", "remember_fact", "recall_fact",
    "take_screenshot", "read_screen_text", "describe_screen",
    "get_clipboard", "set_clipboard", "open_app", "close_app",
    "tell_joke", "calculate", "code_with_claude", "code_headless",
    "solve_with_claude", "browser_test", "browser_agent", "browse_with_claude",
    "send_whatsapp", "send_whatsapp_file", "send_to_phone", "search_files",
    "generate_image_chatgpt", "edit_image_chatgpt", "webcam_photo",
    "power_control", "security_mode", "unlock_pc", "list_processes",
    "free_up_ram", "analyze_data", "translate_doc", "review_code", "screen_help",
    "teach_routine", "run_routine", "list_routines", "morning_briefing",
    "repo_task", "list_known_facts", "forget_fact",
    "set_timer", "set_reminder", "list_reminders", "cancel_reminder",
    "click_text", "parallel_tasks", "self_review", "propose_self_fix",
    "add_monitor", "list_monitors", "remove_monitor",
]

# Words too generic to help match a tool.
_STOPWORDS = {
    "the", "and", "for", "you", "your", "can", "with", "what", "whats", "that",
    "this", "have", "has", "are", "was", "will", "would", "could", "should",
    "please", "tell", "give", "show", "get", "let", "make", "want", "need",
    "from", "into", "about", "now", "all", "any", "how", "who", "why", "when",
    "where", "which", "out", "off", "use", "using", "some", "thing", "things",
    "open", "close", "run", "set", "new", "old", "one", "two", "today",
}

# Expand common shorthand so a query word still matches a tool's description.
_SYNONYMS = {
    "ppt": ["presentation", "powerpoint", "slides", "deck"],
    "pptx": ["presentation", "powerpoint", "slides"],
    "pdf": ["pdf", "document"],
    "doc": ["document", "word"],
    "pic": ["image", "photo", "picture"],
    "photo": ["image", "picture"],
    "image": ["image", "picture"],
    "draw": ["image", "picture", "draw"],
    "logo": ["logo", "image", "design"],
    "poster": ["poster", "image"],
    "wallpaper": ["wallpaper", "image"],
    "lock": ["lock", "power"],
    "unlock": ["unlock"],
    "security": ["security", "intruder"],
    "webcam": ["webcam", "camera", "photo"],
    "ram": ["ram", "memory", "free", "clean", "cleanup", "boost"],
    "clean": ["clean", "cleanup", "ram", "junk", "temp"],
    "cleanup": ["cleanup", "clean", "ram", "junk"],
    "slow": ["ram", "clean", "boost", "speed"],
    "msg": ["message"],
    "whatsapp": ["whatsapp", "message"],
    "yt": ["youtube", "video"],
    "video": ["youtube", "video", "media"],
    "song": ["music", "spotify", "play", "media"],
    "music": ["music", "spotify", "media"],
    "screenshot": ["screenshot", "screen", "capture"],
    "screen": ["screen", "ocr", "vision"],
    "remind": ["reminder", "remind"],
    "reminder": ["reminder"],
    "temperature": ["weather", "temperature", "forecast"],
    "forecast": ["weather", "forecast"],
    "stock": ["stock", "finance", "market"],
    "crypto": ["crypto", "bitcoin", "finance"],
    "email": ["email", "gmail", "mail"],
    "code": ["code", "project", "build", "program"],
    "project": ["project", "code", "build"],
    "test": ["test", "testing", "browser", "selenium", "e2e", "verify"],
    "browser": ["browser", "test", "selenium", "website", "web"],
    "analyze": ["analyze", "analysis", "data", "insights", "chart"],
    "data": ["data", "analyze", "analysis", "csv", "excel", "insights"],
    "translate": ["translate", "translation", "language", "hindi", "english"],
    "review": ["review", "audit", "bug", "debug", "code"],
    "screen": ["screen", "vision", "ocr", "help", "error"],
    "solve": ["solve", "solution", "answer", "detailed"],
    "solution": ["solution", "solve", "answer"],
    "paper": ["paper", "solve", "questions", "exam"],
    "explain": ["explain", "detailed", "notes"],
    "app": ["app", "application", "launch"],
    "volume": ["volume", "sound", "audio", "mute"],
    "brightness": ["brightness", "display"],
    "wifi": ["wifi", "network"],
    "map": ["map", "directions", "location"],
    "contact": ["contact"],
    "note": ["note"],
    "file": ["file", "folder"],
    "folder": ["folder", "directory"],
}


@dataclass
class Tool:
    """A single registered tool."""

    name: str
    description: str
    parameters: dict = field(default_factory=dict)
    func: Callable = None  # type: ignore


class ToolRegistry:
    """Holds all registered tools and dispatches calls."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool_obj: Tool) -> Tool:
        """Register (or replace) a tool by name."""
        if not isinstance(tool_obj, Tool):
            raise TypeError("register() expects a Tool instance")
        if not tool_obj.name:
            raise ValueError("Tool must have a name")
        if tool_obj.name in self._tools:
            log.warning("Tool '%s' is being re-registered (overwriting).", tool_obj.name)
        self._tools[tool_obj.name] = tool_obj
        log.debug("Registered tool: %s", tool_obj.name)
        return tool_obj

    def all(self) -> dict[str, Tool]:
        """Return a copy of the {name: Tool} mapping."""
        return dict(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def get_specs(self) -> list[dict]:
        """Return OpenAI-style function specs for every registered tool."""
        specs: list[dict] = []
        for t in self._tools.values():
            specs.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                        or {"type": "object", "properties": {}},
                    },
                }
            )
        return specs

    def select_specs(self, query: str, max_tools: int = 50) -> list[dict]:
        """Return specs for only the tools RELEVANT to ``query`` (plus a core set).

        Sending all ~150 tools on every request is what makes providers choke
        (groq caps at 128 tools, GitHub Models 413s on the payload, cerebras
        burns its rate limit faster) and slows everything down. We always include
        a small core set, then rank the rest by keyword overlap with the query and
        keep the best, capped at ``max_tools``. Falls back to all specs if the
        registry is already small enough.
        """
        all_specs = self.get_specs()
        if len(all_specs) <= max_tools:
            return all_specs

        # Tokenize the query (+ synonym expansion).
        q = (query or "").lower()
        qtokens = {t for t in re.findall(r"[a-z0-9]+", q)
                   if len(t) >= 3 and t not in _STOPWORDS}
        for tok in list(qtokens):
            for syn in _SYNONYMS.get(tok, []):
                qtokens.add(syn)

        chosen: dict[str, dict] = {}
        spec_by_name = {s["function"]["name"]: s for s in all_specs}

        # 1) Always include the core tools that exist.
        for name in _CORE_TOOLS:
            if name in spec_by_name:
                chosen[name] = spec_by_name[name]

        # 2) Score the remaining tools by keyword overlap (name matches count
        #    double, since a hit in the tool NAME is a strong signal).
        scored: list[tuple[int, str]] = []
        for name, spec in spec_by_name.items():
            if name in chosen:
                continue
            fn = spec["function"]
            name_tokens = set(re.findall(r"[a-z0-9]+", name.replace("_", " ")))
            desc_tokens = set(re.findall(r"[a-z0-9]+", (fn.get("description") or "").lower()))
            score = sum(1 for t in qtokens if t in name_tokens) * 2
            score += sum(1 for t in qtokens if t in desc_tokens)
            if score > 0:
                scored.append((score, name))

        scored.sort(key=lambda x: (-x[0], x[1]))
        for _score, name in scored:
            if len(chosen) >= max_tools:
                break
            chosen[name] = spec_by_name[name]

        log.debug("select_specs: %d/%d tools for query", len(chosen), len(all_specs))
        # Preserve the original registry order for determinism.
        return [s for s in all_specs if s["function"]["name"] in chosen]

    def call(self, name: str, arguments: dict | None = None) -> str:
        """Invoke a tool by name with keyword arguments.

        Never raises: returns a short error string on any failure so the agentic
        loop can keep going and report the problem to the user.
        """
        arguments = arguments or {}
        tool_obj = self._tools.get(name)
        if tool_obj is None:
            log.warning("Unknown tool requested: %s", name)
            return f"Error: tool '{name}' is not available."
        if not callable(tool_obj.func):
            return f"Error: tool '{name}' is not callable."
        try:
            # Only pass kwargs the function actually accepts (unless **kwargs).
            kwargs = self._filter_kwargs(tool_obj.func, arguments)
            result = tool_obj.func(**kwargs)
            if result is None:
                return "Done."
            return str(result)
        except TypeError as e:
            log.error("Tool '%s' bad arguments: %s", name, e)
            return f"Error: bad arguments for '{name}': {e}"
        except Exception as e:  # noqa: BLE001 - tools must never crash the loop
            log.error("Tool '%s' failed: %s", name, e)
            return f"Error running '{name}': {e}"

    @staticmethod
    def _filter_kwargs(func: Callable, arguments: dict) -> dict:
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            return dict(arguments)
        params = sig.parameters
        # If the function accepts **kwargs, pass everything through.
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(arguments)
        return {k: v for k, v in arguments.items() if k in params}


# Module-level singleton registry.
registry = ToolRegistry()


def tool(name: str, description: str, parameters: dict | None = None):
    """Decorator: register ``func`` as a tool and return it unchanged.

    Usage::

        @tool(name="set_volume", description="...", parameters={...})
        def set_volume(action, level=None):
            ...
            return "Volume set."
    """

    def decorator(func: Callable) -> Callable:
        registry.register(
            Tool(
                name=name,
                description=description,
                parameters=parameters or {"type": "object", "properties": {}},
                func=func,
            )
        )
        return func

    return decorator
