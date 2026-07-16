"""Persistent-memory tools for NEXUS v5.

Lets the assistant remember, recall, list and forget long-lived facts about the
user (e.g. "remember my birthday is March 15"). Facts are stored via
``ctx.memory`` (data/memory.json) and are also injected into the brain's context
on every turn, so remembered facts influence future answers.

Follows the NEXUS tool contract: each function is decorated with ``@tool(...)``,
takes keyword args matching its schema, and returns a short spoken-friendly
string without ever raising.
"""
from __future__ import annotations

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)


def _memory():
    """Return the live Memory instance, or None if unavailable."""
    return getattr(ctx, "memory", None)


@tool(
    name="remember_fact",
    description=(
        "Save a long-term fact about the user so it can be recalled in future "
        "conversations. Use this whenever the user says to remember something or "
        "shares a durable personal detail (name, birthday, preferences, IDs, "
        "where files live, etc.). Provide a short 'key' label and the 'value'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Short label for the fact, e.g. 'birthday', "
                "'favourite color', 'project deadline'.",
            },
            "value": {
                "type": "string",
                "description": "The information to store for that label.",
            },
        },
        "required": ["key", "value"],
    },
)
def remember_fact(key, value):
    try:
        mem = _memory()
        if mem is None:
            return "My memory isn't available right now."
        key = str(key).strip()
        value = str(value).strip()
        if not key or not value:
            return "Tell me both what to remember and its value."
        mem.remember(key, value)
        return f"Got it. I'll remember that {key} is {value}."
    except Exception as e:  # noqa: BLE001
        log.error("remember_fact failed: %s", e)
        return "Sorry, I couldn't save that to memory."


@tool(
    name="recall_fact",
    description=(
        "Look up a previously remembered fact about the user. Pass a 'query' "
        "describing what to recall (matches against fact labels and values)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to recall, e.g. 'birthday' or 'wifi password'.",
            },
        },
        "required": ["query"],
    },
)
def recall_fact(query):
    try:
        mem = _memory()
        if mem is None:
            return "My memory isn't available right now."
        query = str(query).strip()
        if not query:
            return "What would you like me to recall?"
        value = mem.recall(query)
        if value is None:
            return f"I don't have anything remembered about '{query}'."
        return str(value)
    except Exception as e:  # noqa: BLE001
        log.error("recall_fact failed: %s", e)
        return "Sorry, I couldn't check my memory."


@tool(
    name="list_facts",
    description="List all the facts NEXUS currently remembers about the user.",
    parameters={"type": "object", "properties": {}},
)
def list_facts():
    try:
        mem = _memory()
        if mem is None:
            return "My memory isn't available right now."
        facts = mem.all_facts()
        if not facts:
            return "I haven't remembered any facts yet."
        return "Here's what I remember: " + "; ".join(
            f"{k} is {v}" for k, v in facts.items()
        )
    except Exception as e:  # noqa: BLE001
        log.error("list_facts failed: %s", e)
        return "Sorry, I couldn't read my memory."


@tool(
    name="forget_fact",
    description=(
        "Delete a previously remembered fact by its exact label/key. Use when the "
        "user asks NEXUS to forget something."
    ),
    parameters={
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "The exact label of the fact to forget.",
            },
        },
        "required": ["key"],
    },
)
def forget_fact(key):
    try:
        mem = _memory()
        if mem is None:
            return "My memory isn't available right now."
        key = str(key).strip()
        if mem.forget(key):
            return f"Okay, I've forgotten {key}."
        return f"I didn't have anything remembered for '{key}'."
    except Exception as e:  # noqa: BLE001
        log.error("forget_fact failed: %s", e)
        return "Sorry, I couldn't update my memory."


@tool(
    name="list_known_facts",
    description=(
        "List EVERYTHING NEXUS remembers about the user (all stored facts). "
        "Call when the user asks 'mere baare mein kya kya yaad hai', 'what do "
        "you know about me', or wants to audit/see their stored memory."
    ),
    parameters={"type": "object", "properties": {}},
)
def list_known_facts():
    try:
        mem = _memory()
        if mem is None:
            return "My memory isn't available right now."
        facts = mem.all_facts()
        if not facts:
            return "Abhi tak kuch yaad nahi rakha. 'yaad rakhna ...' bolo to save kar lunga."
        lines = [f"{k}: {v}" for k, v in list(facts.items())[:60]]
        more = len(facts) - len(lines)
        return ("Mujhe ye sab yaad hai — " + " | ".join(lines)
                + (f" | ...aur {more} facts" if more > 0 else "")
                + ". Kuch galat/private hai to bolo 'bhool jao <cheez>'.")
    except Exception as e:  # noqa: BLE001
        log.error("list_known_facts failed: %s", e)
        return "Sorry, memory padh nahi paya."
