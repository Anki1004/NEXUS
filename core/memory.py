"""Persistent memory for NEXUS v5 — backed by a local Obsidian-style vault.

Everything NEXUS remembers is stored as plain Markdown inside a local vault
folder so you can open it in the free Obsidian app ("Open folder as vault") and
read/edit it yourself. No paid services, no cloud.

Vault layout (under OBSIDIAN_VAULT env, else <data>/NEXUS_Vault/):
    Facts.md              - durable key/value facts NEXUS knows about you
    Learnings.md          - insights from the self-learning loop
    Episodes.md           - episodic memory: dated one-paragraph session summaries
    Entities.md           - semantic memory: people/places/things + what's known
    Journal/YYYY-MM-DD.md - daily conversation log
    Memory MOC.md         - a map-of-content with [[links]] to the above

The public API is unchanged so the rest of NEXUS keeps working:
    remember(key,value) · recall(query)->str|None · all_facts()->dict ·
    forget(key)->bool · add_turn(role,content) · history(n)->[{role,content}] ·
    clear_history() · add_learning(text)
Layered-memory additions:
    add_episode(text) · recent_episodes(n) · upsert_entity(name,type,fact) ·
    entities_brief(max_entities)
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

from core.logger import get_logger

log = get_logger(__name__)

_MAX_HISTORY = 200            # in-memory recent turns kept for context
_FACT_RE = re.compile(r"^- \*\*(.+?)\*\*:\s?(.*)$")
_ENTITY_RE = re.compile(r"^- \*\*(.+?)\*\* \[(.*?)\]:\s?(.*)$")
_MAX_ENTITY_FACTS = 8         # facts kept per entity (oldest dropped)


class Memory:
    """Fact store + conversation journal backed by a Markdown (Obsidian) vault."""

    def __init__(self, data_dir) -> None:
        self.data_dir = Path(data_dir)
        # Vault location: explicit OBSIDIAN_VAULT env wins, else <data>/NEXUS_Vault.
        env_vault = os.getenv("OBSIDIAN_VAULT", "").strip()
        self.vault = Path(env_vault) if env_vault else (self.data_dir / "NEXUS_Vault")
        self.journal_dir = self.vault / "Journal"
        try:
            self.journal_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not create vault dir: %s", e)

        self._facts_path = self.vault / "Facts.md"
        self._learn_path = self.vault / "Learnings.md"
        self._episodes_path = self.vault / "Episodes.md"
        self._entities_path = self.vault / "Entities.md"
        self._moc_path = self.vault / "Memory MOC.md"
        self._lock = threading.RLock()

        self._facts: dict = {}
        self._history: list = []
        # Monotonic count of conversation turns added this session. Unlike the
        # trimmed _history list, this is NEVER reduced, so the self-learning
        # cursor can keep advancing past the in-memory window size.
        self._turn_count = 0

        self._ensure_scaffold()
        self._migrate_legacy_json()
        self._facts = self._load_facts()
        self._history = self._load_today_history()
        # Seed from today's loaded journal so a mid-day restart continues sensibly.
        self._turn_count = len(self._history)

    # ------------------------------------------------------------------ #
    # Vault scaffolding
    # ------------------------------------------------------------------ #
    def _ensure_scaffold(self) -> None:
        try:
            if not self._facts_path.exists():
                self._facts_path.write_text(
                    "---\ntype: nexus-memory\n---\n# NEXUS Memory — Facts\n\n"
                    "Durable things NEXUS remembers. Format: `- **key**: value`\n\n",
                    encoding="utf-8",
                )
            if not self._learn_path.exists():
                self._learn_path.write_text(
                    "---\ntype: nexus-learnings\n---\n# NEXUS Learnings\n\n"
                    "Insights NEXUS has picked up over time.\n\n",
                    encoding="utf-8",
                )
            if not self._episodes_path.exists():
                self._episodes_path.write_text(
                    "---\ntype: nexus-episodes\n---\n# NEXUS Memory — Episodes\n\n"
                    "Dated one-paragraph summaries of past sessions.\n\n",
                    encoding="utf-8",
                )
            if not self._entities_path.exists():
                self._entities_path.write_text(
                    "---\ntype: nexus-entities\n---\n# NEXUS Memory — Entities\n\n"
                    "People, places, projects and things NEXUS knows about. "
                    "Format: `- **name** [type]: fact | fact`\n\n",
                    encoding="utf-8",
                )
            if not self._moc_path.exists():
                self._moc_path.write_text(
                    "---\ntype: nexus-moc\n---\n# NEXUS Memory — Map of Content\n\n"
                    "- [[Facts]]\n- [[Learnings]]\n- [[Episodes]]\n- [[Entities]]\n"
                    "- Daily journals are in the `Journal/` folder.\n",
                    encoding="utf-8",
                )
        except Exception as e:  # noqa: BLE001
            log.warning("Vault scaffold failed: %s", e)

    def _migrate_legacy_json(self) -> None:
        """One-time import of an older data/memory.json fact store, if present."""
        legacy = self.data_dir / "memory.json"
        try:
            if not legacy.exists():
                return
            import json
            data = json.loads(legacy.read_text(encoding="utf-8") or "{}")
            if isinstance(data, dict) and data:
                existing = self._load_facts()
                changed = False
                for k, v in data.items():
                    if k not in existing:
                        existing[k] = v
                        changed = True
                if changed:
                    self._facts = existing
                    self._save_facts()
                    log.info("Migrated %d facts from legacy memory.json into the vault.", len(data))
            # Rename so we don't re-import.
            legacy.rename(self.data_dir / "memory.json.migrated")
        except Exception as e:  # noqa: BLE001
            log.warning("Legacy memory migration skipped: %s", e)

    # ------------------------------------------------------------------ #
    # Facts
    # ------------------------------------------------------------------ #
    def _load_facts(self) -> dict:
        facts: dict = {}
        try:
            if self._facts_path.exists():
                for line in self._facts_path.read_text(encoding="utf-8").splitlines():
                    m = _FACT_RE.match(line.strip())
                    if m:
                        facts[m.group(1).strip()] = m.group(2).strip()
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read Facts.md: %s", e)
        return facts

    def _save_facts(self) -> None:
        try:
            lines = [
                "---", "type: nexus-memory", "---",
                "# NEXUS Memory — Facts", "",
                "Durable things NEXUS remembers. Format: `- **key**: value`", "",
            ]
            for k, v in self._facts.items():
                lines.append(f"- **{k}**: {v}")
            lines.append("")
            self._facts_path.write_text("\n".join(lines), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log.error("Could not write Facts.md: %s", e)

    def remember(self, key: str, value) -> None:
        if not key:
            return
        with self._lock:
            self._facts[str(key).strip()] = str(value).strip()
            self._save_facts()
        log.debug("Remembered fact: %s", key)

    @staticmethod
    def _tokens(s) -> set:
        return set(re.findall(r"[a-z0-9]+", str(s).lower()))

    def recall(self, query: str) -> str | None:
        if not query:
            return None
        q = str(query).lower().strip()
        q_tokens = self._tokens(q)
        with self._lock:
            if query in self._facts:
                return str(self._facts[query])
            for k, v in self._facts.items():
                if str(k).lower().strip() == q:
                    return str(v)
            for k, v in self._facts.items():
                kl = str(k).lower().strip()
                # Only accept a substring shortcut for the safe direction (the
                # whole query inside the key), or a sufficiently long key that
                # appears as a whole word in the query. This avoids short/generic
                # keys (e.g. "name", "ka") matching a huge fraction of queries
                # and returning the wrong fact before token scoring runs.
                if q and q in kl:
                    return str(v)
                if len(kl) >= 4 and re.search(rf"\b{re.escape(kl)}\b", q):
                    return str(v)
            best_v, best_score = None, 0
            for k, v in self._facts.items():
                score = len(q_tokens & self._tokens(k))
                if score > best_score:
                    best_v, best_score = v, score
            if best_v is not None and best_score > 0:
                return str(best_v)
            for k, v in self._facts.items():
                if q in str(v).lower():
                    return str(v)
        return None

    def relevant_context(self, query: str, k: int = 6) -> str:
        """Top-k stored facts relevant to ``query`` (token overlap), joined
        into one compact string for prompt injection. '' when nothing scores."""
        if not query:
            return ""
        q_tokens = self._tokens(query)
        if not q_tokens:
            return ""
        scored: list[tuple[int, str]] = []
        with self._lock:
            for key, val in self._facts.items():
                score = len(q_tokens & self._tokens(f"{key} {val}"))
                if score > 0:
                    scored.append((score, f"{key}: {val}"))
        scored.sort(key=lambda t: -t[0])
        return " | ".join(s for _, s in scored[:k])

    def all_facts(self) -> dict:
        with self._lock:
            return dict(self._facts)

    def forget(self, key: str) -> bool:
        with self._lock:
            # exact, then case-insensitive match
            target = None
            if key in self._facts:
                target = key
            else:
                for k in self._facts:
                    if k.lower().strip() == str(key).lower().strip():
                        target = k
                        break
            if target is not None:
                del self._facts[target]
                self._save_facts()
                return True
        return False

    # ------------------------------------------------------------------ #
    # Learnings (used by the self-learning loop)
    # ------------------------------------------------------------------ #
    def add_learning(self, text: str) -> None:
        if not text or not str(text).strip():
            return
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M")
            with self._lock:
                with open(self._learn_path, "a", encoding="utf-8") as fh:
                    fh.write(f"- ({stamp}) {str(text).strip()}\n")
        except Exception as e:  # noqa: BLE001
            log.warning("Could not append learning: %s", e)

    # ------------------------------------------------------------------ #
    # Episodic memory (dated session summaries)
    # ------------------------------------------------------------------ #
    def add_episode(self, text: str) -> None:
        """Append a dated one-paragraph summary of a recent session window."""
        text = str(text or "").replace("\n", " ").strip()
        if not text:
            return
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M")
            with self._lock:
                with open(self._episodes_path, "a", encoding="utf-8") as fh:
                    fh.write(f"- ({stamp}) {text}\n")
        except Exception as e:  # noqa: BLE001
            log.warning("Could not append episode: %s", e)

    def recent_episodes(self, n: int = 3) -> list[str]:
        """Return the last ``n`` episode bullets (timestamp included)."""
        out: list[str] = []
        try:
            with self._lock:
                if self._episodes_path.exists():
                    for line in self._episodes_path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line.startswith("- ("):
                            out.append(line[2:])
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read Episodes.md: %s", e)
        return out[-n:] if n else out

    # ------------------------------------------------------------------ #
    # Entity memory (people / places / projects / things)
    # ------------------------------------------------------------------ #
    def _load_entities(self) -> dict:
        """{name: {"type": str, "facts": [str, ...]}} from Entities.md."""
        entities: dict = {}
        try:
            if self._entities_path.exists():
                for line in self._entities_path.read_text(encoding="utf-8").splitlines():
                    m = _ENTITY_RE.match(line.strip())
                    if m:
                        facts = [f.strip() for f in m.group(3).split("|") if f.strip()]
                        entities[m.group(1).strip()] = {
                            "type": m.group(2).strip(),
                            "facts": facts,
                        }
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read Entities.md: %s", e)
        return entities

    def _save_entities(self, entities: dict) -> None:
        try:
            lines = [
                "---", "type: nexus-entities", "---",
                "# NEXUS Memory — Entities", "",
                "People, places, projects and things NEXUS knows about. "
                "Format: `- **name** [type]: fact | fact`", "",
            ]
            for name, info in entities.items():
                facts = " | ".join(info.get("facts", []))
                lines.append(f"- **{name}** [{info.get('type', '')}]: {facts}")
            lines.append("")
            self._entities_path.write_text("\n".join(lines), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log.error("Could not write Entities.md: %s", e)

    def upsert_entity(self, name: str, etype: str = "", fact: str = "") -> None:
        """Add or enrich an entity; duplicate facts are skipped."""
        name = str(name or "").strip()
        if not name:
            return
        fact = str(fact or "").replace("\n", " ").replace("|", "/").strip()
        with self._lock:
            entities = self._load_entities()
            # Case-insensitive name match so "mummy" and "Mummy" merge.
            key = next(
                (k for k in entities if k.lower() == name.lower()), name
            )
            info = entities.setdefault(key, {"type": "", "facts": []})
            if etype and not info.get("type"):
                info["type"] = str(etype).strip()
            if fact and fact.lower() not in (f.lower() for f in info["facts"]):
                info["facts"].append(fact)
                info["facts"] = info["facts"][-_MAX_ENTITY_FACTS:]
            self._save_entities(entities)

    def entities_brief(self, max_entities: int = 12) -> str:
        """Compact single-string summary of known entities for the prompt."""
        with self._lock:
            entities = self._load_entities()
        parts = []
        for name, info in list(entities.items())[-max_entities:]:
            facts = "; ".join(info.get("facts", [])[:3])
            etype = info.get("type", "")
            parts.append(f"{name}{f' ({etype})' if etype else ''}: {facts}")
        return " | ".join(parts)

    # ------------------------------------------------------------------ #
    # Conversation journal
    # ------------------------------------------------------------------ #
    def _today_path(self) -> Path:
        return self.journal_dir / (time.strftime("%Y-%m-%d") + ".md")

    def _load_today_history(self) -> list:
        hist: list = []
        try:
            path = self._today_path()
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    m = re.match(r"^- \*\*(user|nexus|assistant)\*\* \(.*?\): (.*)$", line.strip())
                    if m:
                        role = "assistant" if m.group(1) in ("nexus", "assistant") else "user"
                        hist.append({"role": role, "content": m.group(2)})
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load today's journal: %s", e)
        return hist[-_MAX_HISTORY:]

    def add_turn(self, role: str, content: str) -> None:
        if not content:
            return
        role_norm = "assistant" if role in ("assistant", "nexus") else "user"
        label = "nexus" if role_norm == "assistant" else "user"
        with self._lock:
            self._history.append({"role": role_norm, "content": str(content)})
            self._turn_count += 1
            if len(self._history) > _MAX_HISTORY:
                self._history = self._history[-_MAX_HISTORY:]
            try:
                path = self._today_path()
                if not path.exists():
                    path.write_text(
                        f"---\ntype: nexus-journal\ndate: {time.strftime('%Y-%m-%d')}\n---\n"
                        f"# {time.strftime('%Y-%m-%d')}\n\n",
                        encoding="utf-8",
                    )
                line = f"- **{label}** ({time.strftime('%H:%M')}): " \
                       f"{str(content).replace(chr(10), ' ').strip()}\n"
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(line)
            except Exception as e:  # noqa: BLE001
                log.warning("Could not append to journal: %s", e)

    def history(self, n: int = 12) -> list[dict]:
        with self._lock:
            recent = self._history[-n:] if n else list(self._history)
        return [{"role": t.get("role", "user"), "content": t.get("content", "")} for t in recent]

    def total_turns(self) -> int:
        """Monotonic count of turns added this session (never trimmed).

        Used by the self-learning cursor so it keeps advancing past the
        in-memory history window instead of saturating at _MAX_HISTORY.
        """
        with self._lock:
            return self._turn_count

    def clear_history(self) -> None:
        with self._lock:
            self._history = []
        log.info("In-session conversation history cleared (journal kept on disk).")
