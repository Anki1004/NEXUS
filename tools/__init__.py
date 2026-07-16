"""Tool package for NEXUS v5.

Importing this package triggers every tool submodule to register its tools via
the ``@tool`` decorator. Each submodule is imported inside its OWN try/except so
that one broken or missing tool module can never prevent NEXUS from starting -
a warning is logged and the rest of the tools still load.

The 13 tool modules below are implemented by other agents against the contract in
``core.registry``.
"""
from __future__ import annotations

import importlib

from core.logger import get_logger

log = get_logger(__name__)

# All tool submodules to load, in a sensible order.
_TOOL_MODULES = [
    "system_control",
    "app_control",
    "file_ops",
    "desktop_automation",
    "vision",
    "web_search",
    "browser",
    "whatsapp",
    "weather",
    "clipboard",
    "media_control",
    "reminders",
    "utility_tools",
    "memory_tools",
    "terminal_tools",
    "dev_tools",
    "macros",
    "notes",
    "finance",
    "image_gen",
    "gmail_tools",
    "notion_tools",
    "spotify_tools",
    "android_tools",
    "rag_memory",
    "maps_nav",
    "web_automation",
    "vault_face",
    "autonomous",
    "skills",
    "documents",
    "creator",
    "contacts_tools",
    "code_agent",
    "routines",
    "briefing",
    "aerolink_coder",
    "screen_actions",
    "swarm",
    "self_improve",
    "monitors",
    "mcp_client",
]

loaded: list[str] = []
failed: list[str] = []


def _load_all() -> None:
    for name in _TOOL_MODULES:
        try:
            importlib.import_module(f"{__name__}.{name}")
            loaded.append(name)
            log.debug("Loaded tool module: %s", name)
        except Exception as e:  # noqa: BLE001 - never let one bad module break startup
            failed.append(name)
            log.warning("Tool module '%s' failed to load: %s", name, e)

    log.info(
        "Tools loaded: %d ok, %d failed%s",
        len(loaded),
        len(failed),
        f" ({', '.join(failed)})" if failed else "",
    )


_load_all()
