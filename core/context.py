"""Shared runtime context for NEXUS v5.

A single ``ctx`` singleton is populated by ``main.py`` at startup. Tool modules
and integrations import ``from core.context import ctx`` and access the live
subsystems (router, memory, speaker, ...). This indirection avoids circular
imports between core modules and the tool layer.
"""
from __future__ import annotations


def _noop_notify(text: str) -> None:
    """Default notification sink: does nothing (no-op)."""
    return None


class Context:
    """Holds references to the live NEXUS subsystems."""

    def __init__(self) -> None:
        self.settings = None      # config.settings.Settings
        self.router = None        # core.llm.LLMRouter
        self.memory = None        # core.memory.Memory
        self.speaker = None       # core.speaker.Speaker
        self.listener = None      # core.listener.Listener
        self.brain = None         # core.brain.Brain
        self.contacts: dict = {}  # name -> phone number
        self.notify = _noop_notify  # callable(text) -> send a push/Telegram msg
        self.last_file = None     # str: absolute path of the most recently created/saved file
        self.last_upload = None   # str: absolute path of the most recently uploaded INBOUND file/image
        # True only while a request that came in over the network (Telegram,
        # Discord, the mobile server) is being handled. Tools that could run
        # arbitrary commands (tools/code_agent.py full_auto) read it to refuse
        # remote code execution. Set by the integrations, never by the brain.
        self.remote_request = False


# Module-level singleton.
ctx = Context()
