"""Background self-learning loop for NEXUS v5.

NEXUS gets a little smarter over time by periodically distilling its recent
conversations into a handful of DURABLE facts/preferences about the user and
filing them into long-term memory.

The ``SelfLearner`` runs a daemon thread that wakes every ``interval_minutes``
and calls :meth:`SelfLearner.learn_once`. Each pass:

  * reads the recent conversation history (``memory.history(40)``);
  * skips out early unless a few NEW turns have arrived since the last run
    (tracked with a simple cursor so we never re-mine the same window);
  * asks the LLM (``router.chat``, ``task='complex'``, low temperature) to
    extract only stable, useful facts as a strict JSON array of
    ``{"key", "value"}`` objects;
  * parses that defensively (the model sometimes wraps JSON in prose or code
    fences) and, for each candidate, stores it via ``memory.remember`` only if
    ``memory.recall`` does not already know it.

Everything is wrapped so the loop NEVER raises: a bad LLM reply, a missing
router, or a flaky memory write can only cost one (logged) cycle. Dependencies
are stdlib-only (``json``, ``threading``, ``time``); the router and memory are
injected so this module stays decoupled from the rest of the spine.

Typical wiring from ``main.py``::

    from core.self_learning import get_self_learner
    learner = get_self_learner(ctx.router, ctx.memory)
    learner.start(interval_minutes=30)
"""
from __future__ import annotations

import json
import re
import threading
import time

from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Tuning constants
# --------------------------------------------------------------------------- #
# How many recent turns to feed the extractor each pass. Kept comfortably
# larger than a single interval's worth of chatter so turns don't scroll out of
# the fed window before a pass mines them (the cursor itself is driven off
# memory.total_turns(), which is never trimmed).
_HISTORY_WINDOW = 80

# Minimum number of NEW turns (since the last successful read) before we bother
# spending an LLM call. Keeps idle chatter / single replies from triggering work.
_MIN_NEW_TURNS = 4

# Hard ceiling on how many facts we will save from a single pass, so a runaway
# model can't flood the fact store in one go.
_MAX_FACTS_PER_PASS = 12

# Cap on the length of any single stored key/value (characters).
_MAX_KEY_CHARS = 80
_MAX_VALUE_CHARS = 400

# Token budget for the extraction call (a small JSON object: facts, entities
# and a short episode summary).
_MAX_TOKENS = 900

# Low temperature: we want consistent, conservative extraction, not creativity.
_TEMPERATURE = 0.1

# Floor on the loop interval so a tiny/zero value can't busy-spin the thread.
_MIN_INTERVAL_SECONDS = 30.0

# How long the loop sleeps between checks of its stop flag while waiting out an
# interval. Small enough that ``stop()`` feels responsive on shutdown.
_TICK_SECONDS = 1.0


_SYSTEM_PROMPT = (
    "You are the long-term memory consolidator for NEXUS, a personal voice "
    "assistant. You are given a transcript of a recent conversation between "
    "the user and NEXUS. Extract three layers of memory:\n\n"
    "1. \"facts\": DURABLE facts/preferences about the USER worth remembering "
    "long-term: name, location, job or studies, recurring preferences "
    "(favourite apps, units, language, tone), goals, devices they own. SKIP "
    "trivia and one-offs (current weather, a single command, transient state). "
    "Use short lowercase snake_case keys (e.g. \"user_name\", \"home_city\").\n"
    "2. \"entities\": people, places, projects or things that came up, with ONE "
    "short useful fact about each (e.g. {\"name\": \"Mummy\", \"type\": "
    "\"person\", \"fact\": \"user usually calls her in the evening\"}). Only "
    "include entities that will matter again later; otherwise leave the list "
    "empty.\n"
    "3. \"summary\": 1-3 sentences summarising what happened in this window "
    "(what the user did/asked, what was accomplished). Empty string if it was "
    "only idle chatter.\n\n"
    "Do NOT invent anything. Reply with ONLY a JSON object of the form "
    "{\"facts\": [{\"key\", \"value\"}...], \"entities\": [{\"name\", \"type\", "
    "\"fact\"}...], \"summary\": \"...\"}. No prose, no code fences."
)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _extract_json_array(text):
    """Best-effort pull of a JSON array out of an LLM reply.

    Handles plain arrays, arrays wrapped in ```json fences, and arrays buried
    in surrounding prose. Returns a Python list, or ``[]`` on any failure.
    """
    if not text:
        return []
    s = str(text).strip()

    # Strip a leading/trailing markdown code fence if present.
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()

    # Fast path: the whole thing is the JSON we want.
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            # Some models wrap the list, e.g. {"facts": [...]}.
            for v in parsed.values():
                if isinstance(v, list):
                    return v
            return [parsed]
    except Exception:
        pass

    # Slow path: locate the first [...] block and try to parse just that.
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end != -1 and end > start:
        chunk = s[start : end + 1]
        try:
            parsed = json.loads(chunk)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass

    return []


def _extract_json_object(text):
    """Best-effort pull of a JSON object out of an LLM reply.

    Handles plain objects, objects wrapped in ```json fences, and objects
    buried in surrounding prose. Returns a dict, or ``{}`` on any failure.
    """
    if not text:
        return {}
    s = str(text).strip()

    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()

    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(s[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _clean_entities(items):
    """Normalise raw entity items into (name, type, fact) string triples."""
    out = []
    seen = set()
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or len(name) > _MAX_KEY_CHARS:
            continue
        etype = str(item.get("type") or "").strip()[:40]
        fact = str(item.get("fact") or "").strip()[:_MAX_VALUE_CHARS]
        dedup = name.lower()
        if dedup in seen:
            continue
        seen.add(dedup)
        out.append((name, etype, fact))
        if len(out) >= _MAX_FACTS_PER_PASS:
            break
    return out


def _clean_pairs(items):
    """Normalise raw parsed items into a list of (key, value) string pairs.

    Drops anything that isn't a usable {"key","value"} object, trims lengths,
    de-duplicates by key, and caps the count. Never raises.
    """
    pairs = []
    seen = set()
    if not isinstance(items, list):
        return pairs

    for item in items:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        value = item.get("value")
        if key is None or value is None:
            continue

        key = str(key).strip()
        # Values may legitimately be numbers/bools; stringify for storage.
        if isinstance(value, (list, dict)):
            try:
                value = json.dumps(value, ensure_ascii=False)
            except Exception:
                value = str(value)
        else:
            value = str(value).strip()

        if not key or not value:
            continue

        key = key[:_MAX_KEY_CHARS]
        value = value[:_MAX_VALUE_CHARS]

        dedup = key.lower()
        if dedup in seen:
            continue
        seen.add(dedup)

        pairs.append((key, value))
        if len(pairs) >= _MAX_FACTS_PER_PASS:
            break

    return pairs


def _format_transcript(turns):
    """Render history turns into a compact transcript string for the prompt."""
    lines = []
    for t in turns:
        role = (t.get("role") or "user").strip().lower()
        content = (t.get("content") or "").strip()
        if not content:
            continue
        speaker = "User" if role == "user" else "NEXUS"
        # Keep any single turn from dominating the context window.
        if len(content) > 600:
            content = content[:600] + " ..."
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# SelfLearner
# --------------------------------------------------------------------------- #
class SelfLearner:
    """Periodically distils recent conversation into long-term memory facts."""

    def __init__(self, router, memory, logger=None):
        self.router = router
        self.memory = memory
        self.log = logger or log

        self._thread = None  # type: threading.Thread | None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._interval_seconds = 30 * 60.0

        # Cursor: how many turns existed at the end of the last read. We only do
        # real work once at least ``_MIN_NEW_TURNS`` more have accumulated.
        self._last_seen_count = 0
        # Track totals for diagnostics / callers that want stats.
        self._runs = 0
        self._total_learned = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self, interval_minutes=30):
        """Launch the background daemon thread (idempotent).

        Returns the running thread. Calling ``start`` again while already
        running is a no-op that returns the existing thread.
        """
        try:
            interval = float(interval_minutes) * 60.0
        except (TypeError, ValueError):
            interval = 30 * 60.0
        self._interval_seconds = max(_MIN_INTERVAL_SECONDS, interval)

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self.log.debug("SelfLearner already running; start() ignored.")
                return self._thread

            self._stop_event.clear()
            # Seed the cursor to the current history length so the very first
            # pass only fires after genuinely NEW turns arrive after startup.
            self._last_seen_count = self._current_history_len()

            self._thread = threading.Thread(
                target=self._run_loop,
                name="nexus-self-learner",
                daemon=True,
            )
            self._thread.start()
            self.log.info(
                "Self-learning loop started (every %.0f min).",
                self._interval_seconds / 60.0,
            )
            return self._thread

    def stop(self):
        """Signal the loop to end. Returns immediately; the daemon winds down."""
        self._stop_event.set()
        self.log.info("Self-learning loop stop requested.")

    def is_running(self):
        """True if the background thread is alive and not stopping."""
        t = self._thread
        return bool(t and t.is_alive() and not self._stop_event.is_set())

    # ------------------------------------------------------------------ #
    # Loop body
    # ------------------------------------------------------------------ #
    def _run_loop(self):
        """Daemon target: wait out the interval, then learn, until stopped."""
        # Wait the first interval before the first pass so we don't fire the
        # instant NEXUS boots (there's nothing new to learn yet).
        while not self._stop_event.is_set():
            if self._sleep_interval():
                break  # stop requested during the wait
            try:
                self.learn_once()
            except Exception as e:  # noqa: BLE001 - the loop must never die
                self.log.error("Self-learning pass crashed: %s", e)

    def _sleep_interval(self):
        """Sleep up to one interval in small ticks. Returns True if stopped."""
        waited = 0.0
        interval = self._interval_seconds
        while waited < interval:
            if self._stop_event.wait(_TICK_SECONDS):
                return True
            waited += _TICK_SECONDS
        return self._stop_event.is_set()

    # ------------------------------------------------------------------ #
    # The actual learning step
    # ------------------------------------------------------------------ #
    def learn_once(self):
        """Run one extraction pass. Returns the number of facts saved.

        Safe to call directly (e.g. for a manual "learn now" trigger). Never
        raises: any problem is logged and reported as 0 saved.
        """
        try:
            self._runs += 1

            if self.memory is None:
                self.log.debug("Self-learning: no memory available; skipping.")
                return 0
            if self.router is None or not hasattr(self.router, "chat"):
                self.log.debug("Self-learning: no router available; skipping.")
                return 0

            # Pull the recent window.
            try:
                turns = self.memory.history(_HISTORY_WINDOW) or []
            except Exception as e:  # noqa: BLE001
                self.log.error("Self-learning: history() failed: %s", e)
                return 0

            # Drive the cursor off the memory's monotonic turn count (never
            # trimmed) so it keeps advancing past _HISTORY_WINDOW. Fall back to
            # the length of the fed window if total_turns() is unavailable.
            current_len = self._monotonic_count(fallback=len(turns))
            # How many turns are new since the last time we actually read?
            new_turns = current_len - self._last_seen_count
            if new_turns < _MIN_NEW_TURNS:
                self.log.debug(
                    "Self-learning: only %d new turn(s) (<%d); skipping pass.",
                    max(new_turns, 0),
                    _MIN_NEW_TURNS,
                )
                return 0

            transcript = _format_transcript(turns)
            if not transcript.strip():
                # Advance the cursor anyway so empty turns don't re-trigger.
                self._last_seen_count = current_len
                return 0

            pairs, entities, summary = self._extract_memory(transcript)
            # Mark this window as consumed regardless of yield, so we don't keep
            # re-mining the same turns on every interval.
            self._last_seen_count = current_len

            # Episodic + entity layers (each guarded; failures cost nothing).
            entities_saved = self._store_entities(entities)
            episode_saved = self._store_episode(summary)

            if not pairs and not entities_saved and not episode_saved:
                self.log.debug("Self-learning: nothing durable found this pass.")
                return 0

            saved = self._store_facts(pairs)
            self._total_learned += saved
            if saved or entities_saved or episode_saved:
                self.log.info(
                    "Self-learning: %d fact(s), %d entit(ies), %s episode "
                    "(%d facts total).",
                    saved, entities_saved,
                    "1" if episode_saved else "no",
                    self._total_learned,
                )
            return saved
        except Exception as e:  # noqa: BLE001 - never raise out of a pass
            self.log.error("learn_once failed: %s", e)
            return 0

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _extract_memory(self, transcript):
        """Ask the LLM to consolidate the transcript into all three layers.

        Returns ``(fact_pairs, entity_triples, summary_str)``; each element is
        empty on any failure so callers never need to special-case errors.
        """
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Here is the recent conversation transcript. Consolidate it "
                    "into the JSON object described (facts, entities, summary). "
                    "Reply with ONLY the JSON object.\n\n"
                    "---\n"
                    f"{transcript}\n"
                    "---"
                ),
            },
        ]

        try:
            reply = self.router.chat(
                messages,
                task="complex",
                temperature=_TEMPERATURE,
                max_tokens=_MAX_TOKENS,
            )
        except Exception as e:  # noqa: BLE001
            self.log.error("Self-learning: router.chat failed: %s", e)
            return [], [], ""

        reply = reply or {}
        content = reply.get("content")
        if not content:
            return [], [], ""

        obj = _extract_json_object(content)
        if obj:
            pairs = _clean_pairs(obj.get("facts"))
            entities = _clean_entities(obj.get("entities"))
            summary = str(obj.get("summary") or "").strip()[:600]
            return pairs, entities, summary

        # Older models sometimes still reply with a bare facts array.
        return _clean_pairs(_extract_json_array(content)), [], ""

    def _store_entities(self, entities):
        """Upsert entity triples into memory. Returns how many were stored."""
        upsert = getattr(self.memory, "upsert_entity", None)
        if not callable(upsert) or not entities:
            return 0
        stored = 0
        for name, etype, fact in entities:
            try:
                upsert(name, etype, fact)
                stored += 1
            except Exception as e:  # noqa: BLE001
                self.log.error("Self-learning: upsert_entity('%s') failed: %s", name, e)
        return stored

    def _store_episode(self, summary):
        """Append the episode summary if it is substantial. Returns 0/1."""
        add = getattr(self.memory, "add_episode", None)
        if not callable(add) or not summary or len(summary) < 20:
            return 0
        try:
            add(summary)
            return 1
        except Exception as e:  # noqa: BLE001
            self.log.error("Self-learning: add_episode failed: %s", e)
            return 0

    def _store_facts(self, pairs):
        """Persist new (key, value) pairs via memory; skip ones already known."""
        saved = 0
        for key, value in pairs:
            try:
                if self._already_known(key, value):
                    continue
                self.memory.remember(key, value)
                saved += 1
                self.log.debug("Self-learning remembered: %s = %s", key, value)
            except Exception as e:  # noqa: BLE001
                self.log.error("Self-learning: remember('%s') failed: %s", key, e)
        return saved

    def _already_known(self, key, value):
        """True if memory already holds this fact (by key or matching value)."""
        try:
            existing = self.memory.recall(key)
        except Exception:
            existing = None
        if not existing:
            return False
        existing = str(existing).strip().lower()
        # Known if the stored value matches, or already contains, the new value.
        new_value = str(value).strip().lower()
        if not new_value:
            return True
        return existing == new_value or new_value in existing

    def _monotonic_count(self, fallback=0):
        """Best-effort read of memory's never-trimmed turn count.

        Falls back to ``fallback`` if ``total_turns`` is missing or raises, so
        this module keeps its "never raise" contract on older Memory objects.
        """
        getter = getattr(self.memory, "total_turns", None)
        if callable(getter):
            try:
                return int(getter())
            except Exception:  # noqa: BLE001
                return fallback
        return fallback

    def _current_history_len(self):
        """Current conversation progress, tolerant of failures.

        Prefers the monotonic ``total_turns()`` so ``start()`` seeds the cursor
        consistently with ``learn_once``; falls back to the bounded window.
        """
        try:
            windowed = len(self.memory.history(_HISTORY_WINDOW) or [])
        except Exception:
            windowed = 0
        return self._monotonic_count(fallback=windowed)


# --------------------------------------------------------------------------- #
# Module-level singleton helpers
# --------------------------------------------------------------------------- #
_singleton = None  # type: SelfLearner | None
_singleton_lock = threading.Lock()


def get_self_learner(router=None, memory=None, logger=None):
    """Return the process-wide :class:`SelfLearner`, creating it on first use.

    On the first call ``router`` and ``memory`` should be supplied (typically
    ``ctx.router`` and ``ctx.memory``). Later calls return the same instance;
    if it was created without a router/memory (or those were missing), passing
    them again will fill in the blanks.
    """
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = SelfLearner(router, memory, logger=logger)
        else:
            if router is not None and _singleton.router is None:
                _singleton.router = router
            if memory is not None and _singleton.memory is None:
                _singleton.memory = memory
            if logger is not None:
                _singleton.log = logger
        return _singleton


def start_self_learning(router=None, memory=None, interval_minutes=30, logger=None):
    """Convenience: get-or-create the singleton and start it. Returns the thread.

    Falls back to ``ctx.router`` / ``ctx.memory`` if they aren't passed in.
    """
    if router is None or memory is None:
        try:
            from core.context import ctx

            router = router or getattr(ctx, "router", None)
            memory = memory or getattr(ctx, "memory", None)
        except Exception:
            pass
    learner = get_self_learner(router, memory, logger=logger)
    return learner.start(interval_minutes=interval_minutes)
