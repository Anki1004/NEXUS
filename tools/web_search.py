"""Web search tools for NEXUS v5.

Exposes three tools to the AI:

* ``web_search``    - quick factual web search. Tries Tavily (rotating the keys
                      in ``settings.TAVILY_API_KEYS``), then Serper
                      (``SERPER_API_KEY``), then Exa (``EXA_API_KEY``). Returns a
                      concise, voice-friendly summary of the top results.
* ``deep_research`` - multi-step research: the LLM plans 3-4 sub-queries, each is
                      web-searched, then the LLM synthesizes a short report.
* ``get_news``      - latest headlines for a topic (Serper "news" endpoint with a
                      generic web-search fallback).

All HTTP work goes through ``requests`` and every tool wraps its work in
try/except, returning a short human/voice-friendly string. Secret values are
never logged - only presence is checked via ``settings``.
"""
from __future__ import annotations

import datetime
import itertools
import os
import re
import shutil
import subprocess

import requests

from core.registry import tool
from core.context import ctx
from core.logger import get_logger
from utils.helpers import nexus_dir

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Claude CLI research (higher-quality synthesis than the cloud routers)
# --------------------------------------------------------------------------- #
def _claude_exe() -> str | None:
    """Locate the Claude Code CLI (claude.exe) for headless research, or None."""
    cands = [
        os.path.join(os.path.expanduser("~"), ".local", "bin", "claude.exe"),
        os.path.join(os.path.expanduser("~"), ".local", "bin", "claude"),
    ]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        cands.append(os.path.join(local, "Programs", "claude", "claude.exe"))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which("claude") or shutil.which("claude.exe")


def _claude_synthesize(topic: str, evidence: str) -> str | None:
    """Have the Claude CLI write a thorough research report from web findings.

    Returns the markdown report, or None if the CLI is unavailable/failed. This
    gives Claude-quality synthesis on top of NEXUS's live web search.
    """
    claude = _claude_exe()
    if not claude:
        return None
    prompt = (
        "Use your deep-research skill. Apply its methodology to the web-search "
        "findings below and write a rigorous DEEP RESEARCH report on: "
        f"{topic}.\n"
        "Triangulate across independent sources; separate fact from interpretation "
        "from speculation; calibrate confidence; name gaps; and NEVER fabricate a "
        "source or statistic not present in the findings.\n\n"
        "Output ONLY clean Markdown in EXACTLY this structure:\n"
        "## Bottom Line\n(2-4 sentences: the direct answer up front + the headline "
        "confidence level.)\n"
        "## Key Findings\n(the main findings, each stated plainly with concrete "
        "numbers/dates/names and a source cue from the findings; most important first.)\n"
        "## Analysis\n(how the findings fit together; where sources agreed or "
        "disagreed and how you adjudicated.)\n"
        "## Confidence & Open Questions\n(what is well-established vs probable vs "
        "contested vs speculative, and what remains unknown.)\n"
        "## Sources\n(the outlets/sources used, taken from the findings.)\n\n"
        "Tag individual claims with a confidence level (well-established / probable / "
        "contested / speculative) where it adds clarity. Be specific and factual.\n\n"
        f"WEB-SEARCH FINDINGS:\n{evidence}\n"
    )
    try:
        r = subprocess.run(
            [claude, "-p", prompt],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=240,
            creationflags=(0x08000000 if os.name == "nt" else 0),  # no console flash
        )
        out = (r.stdout or "").strip()
        # Strip a wrapping ```markdown fence if present.
        m = re.match(r"^```[a-zA-Z]*\s*\n(.*?)\n?```$", out, re.DOTALL)
        if m:
            out = m.group(1).strip()
        if len(out) >= 200:
            log.info("deep_research: synthesized via Claude CLI (%d chars).", len(out))
            return out
        log.warning("Claude CLI returned too little (%d chars); using fallback.", len(out))
    except Exception as e:  # noqa: BLE001
        log.warning("Claude CLI research failed (%s); using router fallback.", e)
    return None


def _save_report_beautiful_pdf(topic: str, body: str, open_after: bool):
    """Render a research report to a BEAUTIFUL PDF on the Desktop.

    Reuses the SAME magazine-style engine as the ``create_pdf`` tool
    (``tools.documents._render_beautiful_pdf``): the LLM structures the report
    into sections + stat callouts, a topic hero image is fetched, and a designed
    template + web fonts are rendered via headless Chrome. Returns
    ``(filename, None)`` on success or ``(None, error)`` so the caller can fall
    back to the plain ``.md`` save.
    """
    try:
        from pathlib import Path
        from core import render  # lazy

        if render.chrome_path() is None:
            return None, "Chrome not available"

        from tools import documents  # lazy - the beautiful PDF engine

        slug = re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_")[:50] or "topic"
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"NEXUS_Research_{slug}_{stamp}.pdf"
        path = nexus_dir("Research") / filename   # Desktop\NEXUS\Research

        # Full magazine layout: hero cover photo, designed sections, stat
        # callouts, web fonts. Falls back internally to markdown-derived
        # sections if the LLM structuring step is unavailable.
        if not documents._render_beautiful_pdf(topic, body or "", path):
            return None, "PDF render failed"
        if open_after:
            try:
                os.startfile(str(path))  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                log.warning("Could not open research PDF: %s", e)
        return str(path), None
    except Exception as e:  # noqa: BLE001
        log.error("beautiful research PDF failed: %s", e)
        return None, str(e)


def _save_report_to_desktop(topic: str, body: str, open_after: bool):
    """Save a research report to the Desktop, preferring a BEAUTIFUL PDF.

    Tries the Chrome-rendered PDF first; on any failure falls back to the plain
    Markdown ``.md`` save (original behavior). Returns ``(filename, error)`` -
    exactly one is truthy.
    """
    # Preferred: a designed PDF.
    fname, _err = _save_report_beautiful_pdf(topic, body, open_after)
    if fname:
        return fname, None

    # Fallback: the original Markdown save.
    try:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_")[:50] or "topic"
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"NEXUS_Research_{slug}_{stamp}.md"
        path = str(nexus_dir("Research") / filename)
        header = (
            f"# Research: {topic}\n\n"
            f"_Generated by NEXUS on "
            f"{datetime.datetime.now().strftime('%d %b %Y, %I:%M %p')}_\n\n"
        )
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(header + (body or ""))
        if open_after:
            try:
                os.startfile(path)  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                log.warning("Could not open research file: %s", e)
        return path, None
    except Exception as e:  # noqa: BLE001
        log.error("save research failed: %s", e)
        return None, str(e)

# Shared network timeout (connect, read) in seconds.
_TIMEOUT = 15

# Round-robin cursor across Tavily keys so we spread load / rate limits.
_tavily_cursor = itertools.count()


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _settings():
    """Return the live Settings object (or None if context not wired yet)."""
    return getattr(ctx, "settings", None)


def _clean(text) -> str:
    """Collapse whitespace and strip a value down to a tidy single line."""
    if not text:
        return ""
    return " ".join(str(text).split())


def _truncate(text: str, limit: int = 280) -> str:
    text = _clean(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _format_results(results: list[dict], max_results: int) -> str:
    """Turn a list of {title, snippet, url} dicts into a spoken-friendly block."""
    out: list[str] = []
    for i, r in enumerate(results[:max_results], start=1):
        title = _clean(r.get("title")) or "Untitled"
        snippet = _truncate(r.get("snippet") or r.get("content") or "", 200)
        if snippet:
            out.append(f"{i}. {title}: {snippet}")
        else:
            out.append(f"{i}. {title}")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Provider backends - each returns list[{title, snippet, url}] or raises.
# --------------------------------------------------------------------------- #
def _search_tavily(query: str, max_results: int) -> list[dict]:
    s = _settings()
    keys = list(getattr(s, "TAVILY_API_KEYS", []) or []) if s else []
    if not keys:
        raise RuntimeError("no Tavily keys")

    # Rotate the starting key, then fall through the rest on error.
    start = next(_tavily_cursor) % len(keys)
    last_err: Exception | None = None
    for off in range(len(keys)):
        key = keys[(start + off) % len(keys)]
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": key,
                    "query": query,
                    "max_results": max(1, min(int(max_results), 10)),
                    "search_depth": "basic",
                    "include_answer": True,
                },
                timeout=_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            results: list[dict] = []
            answer = _clean(data.get("answer"))
            if answer:
                results.append({"title": "Summary", "snippet": answer, "url": ""})
            for item in data.get("results", []) or []:
                results.append(
                    {
                        "title": item.get("title"),
                        "snippet": item.get("content"),
                        "url": item.get("url"),
                    }
                )
            if results:
                return results
            raise RuntimeError("empty Tavily response")
        except Exception as e:  # noqa: BLE001 - try the next key
            last_err = e
            log.warning("Tavily key #%d failed: %s", (start + off) % len(keys), e)
    raise last_err if last_err else RuntimeError("Tavily: all keys failed")


def _search_serper(query: str, max_results: int) -> list[dict]:
    s = _settings()
    key = getattr(s, "SERPER_API_KEY", "") if s else ""
    if not key:
        raise RuntimeError("no Serper key")
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        json={"q": query, "num": max(1, min(int(max_results), 10))},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[dict] = []

    ab = data.get("answerBox") or {}
    ab_text = ab.get("answer") or ab.get("snippet")
    if ab_text:
        results.append(
            {"title": ab.get("title") or "Answer", "snippet": ab_text, "url": ab.get("link", "")}
        )

    kg = data.get("knowledgeGraph") or {}
    if kg.get("description"):
        results.append(
            {
                "title": kg.get("title") or "Info",
                "snippet": kg.get("description"),
                "url": kg.get("descriptionLink", ""),
            }
        )

    for item in data.get("organic", []) or []:
        results.append(
            {
                "title": item.get("title"),
                "snippet": item.get("snippet"),
                "url": item.get("link"),
            }
        )
    if not results:
        raise RuntimeError("empty Serper response")
    return results


def _search_exa(query: str, max_results: int) -> list[dict]:
    s = _settings()
    key = getattr(s, "EXA_API_KEY", "") if s else ""
    if not key:
        raise RuntimeError("no Exa key")
    resp = requests.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": key, "Content-Type": "application/json"},
        json={
            "query": query,
            "numResults": max(1, min(int(max_results), 10)),
            "contents": {"text": {"maxCharacters": 400}},
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[dict] = []
    for item in data.get("results", []) or []:
        results.append(
            {
                "title": item.get("title"),
                "snippet": item.get("text") or item.get("snippet"),
                "url": item.get("url"),
            }
        )
    if not results:
        raise RuntimeError("empty Exa response")
    return results


def _do_search(query: str, max_results: int) -> list[dict]:
    """Try each provider in order; return the first non-empty result list.

    Raises RuntimeError only if every configured provider fails (or none are
    configured).
    """
    errors: list[str] = []
    for name, fn in (
        ("Tavily", _search_tavily),
        ("Serper", _search_serper),
        ("Exa", _search_exa),
    ):
        try:
            results = fn(query, max_results)
            if results:
                log.debug("web_search served by %s", name)
                return results
        except Exception as e:  # noqa: BLE001 - fall through to next provider
            errors.append(f"{name}: {e}")
            log.warning("%s search failed: %s", name, e)
    raise RuntimeError("; ".join(errors) or "no search providers configured")


def _search_text(query: str, max_results: int = 5) -> str:
    """Run a search and return formatted text, or '' if nothing found."""
    results = _do_search(query, max_results)
    return _format_results(results, max_results)


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="web_search",
    description=(
        "Search the live web for up-to-date information, facts, prices, people, "
        "events or anything not in the model's knowledge. Returns a short "
        "summary of the top results."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search the web for.",
            },
            "max_results": {
                "type": "integer",
                "description": "How many results to summarize (1-10, default 5).",
            },
        },
        "required": ["query"],
    },
)
def web_search(query, max_results=5):
    try:
        query = _clean(query)
        if not query:
            return "Please tell me what you'd like me to search for."
        try:
            max_results = int(max_results)
        except (TypeError, ValueError):
            max_results = 5
        max_results = max(1, min(max_results, 10))

        text = _search_text(query, max_results)
        if not text:
            return f"I couldn't find any results for '{query}'."
        return f"Here's what I found for '{query}':\n{text}"
    except Exception as e:
        log.error("web_search failed: %s", e)
        return "Sorry, I couldn't complete that web search right now."


@tool(
    name="deep_research",
    description=(
        "Run in-depth, multi-step research on a topic: plans focused sub-questions, "
        "searches the web for current facts, then synthesizes a high-quality report "
        "(via the Claude CLI when available) AND automatically builds a BEAUTIFUL "
        "PDF (cover image, sections, stats) saved to the Desktop. This is the tool "
        "for 'deep research on X' / 'research X and make a PDF'. The PDF is "
        "remembered, so from mobile it is auto-sent to the phone. Set open_file=true "
        "to also open the PDF on the laptop."
    ),
    parameters={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "The topic or question to research in depth.",
            },
            "save_to_desktop": {
                "type": "boolean",
                "description": "If true, save the report as a Markdown file on the Desktop.",
            },
            "open_file": {
                "type": "boolean",
                "description": "If true (with save_to_desktop), open the saved report after writing it.",
            },
        },
        "required": ["topic"],
    },
)
def deep_research(topic, save_to_desktop=False, open_file=False):
    try:
        topic = _clean(topic)
        if not topic:
            return "Please tell me what topic you'd like me to research."

        # Coerce LLM string booleans.
        def _as_bool(v):
            if isinstance(v, str):
                return v.strip().lower() in ("true", "yes", "1", "on")
            return bool(v)
        save_to_desktop = _as_bool(save_to_desktop)
        open_file = _as_bool(open_file)

        def _finish(body):
            """Build the beautiful PDF (always), remember it as the last file (so a
            mobile request auto-sends it to the phone), then return a message."""
            msg = f"Here's my research on '{topic}':\n{body}"
            fpath, err = _save_report_to_desktop(topic, body, open_file)
            if fpath:
                # Remember the PDF so the Telegram bridge's preview-back sends it,
                # and a follow-up "send it" / "bhej do" can find it.
                try:
                    ctx.last_file = fpath
                except Exception:  # noqa: BLE001
                    pass
                opened = " and opened it" if open_file else ""
                msg += (f"\n\n(Beautiful PDF saved to NEXUS\\Research as "
                        f"{os.path.basename(fpath)}{opened}.)")
            else:
                msg += f"\n\n(Note: I couldn't build the PDF: {err})"
            return msg

        router = getattr(ctx, "router", None)
        if router is None:
            # No LLM available - fall back to a single search so we still help.
            text = _search_text(topic, 5)
            return _finish(text) if text else f"I couldn't research '{topic}' right now."

        # 1) Plan 3-4 focused sub-queries.
        plan = router.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You plan rigorous deep research. Given a topic, decompose it "
                        "into 5 to 7 short, distinct, ANSWERABLE search queries that "
                        "together fully cover it. Order them foundational/definitional "
                        "first, then substantive, then comparative/synthetic. Reply "
                        "with ONLY the queries, one per line, no numbering, no extra text."
                    ),
                },
                {"role": "user", "content": f"Topic: {topic}"},
            ],
            task="complex",
            temperature=0.4,
            max_tokens=320,
        )
        plan_text = (plan or {}).get("content") or ""
        sub_queries = [
            _clean(line).lstrip("-*0123456789. ").strip()
            for line in plan_text.splitlines()
            if _clean(line)
        ]
        sub_queries = [q for q in sub_queries if q][:7]
        if not sub_queries:
            sub_queries = [topic]

        # 2) BREADTH pass: search every sub-query and collect findings.
        findings: list[str] = []
        for q in sub_queries:
            try:
                text = _search_text(q, 5)
            except Exception as e:  # noqa: BLE001 - one query failing is fine
                log.warning("deep_research sub-query failed (%s): %s", q, e)
                text = ""
            if text:
                findings.append(f"## Sub-query: {q}\n{text}")

        if not findings:
            return f"I couldn't find enough information to research '{topic}'."

        # 2b) DEPTH pass: from the breadth findings, ask for 2-3 follow-up
        # queries that drill into gaps/specifics, then search those too.
        try:
            breadth = "\n\n".join(findings)[:5000]
            fu = router.chat(
                messages=[
                    {"role": "system", "content": (
                        "Given a topic and initial findings, output 2-3 SHORT follow-up "
                        "search queries that drill into specifics, numbers, or gaps not "
                        "yet covered. Reply with ONLY the queries, one per line.")},
                    {"role": "user", "content": f"Topic: {topic}\n\nInitial findings:\n{breadth}"},
                ],
                task="complex", temperature=0.4, max_tokens=160,
            )
            follow = [_clean(l).lstrip("-*0123456789. ").strip()
                      for l in ((fu or {}).get("content") or "").splitlines() if _clean(l)]
            for q in [f for f in follow if f][:3]:
                try:
                    text = _search_text(q, 4)
                    if text:
                        findings.append(f"## Follow-up: {q}\n{text}")
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            log.debug("deep_research depth pass skipped: %s", e)

        evidence = "\n\n".join(findings)
        # Larger budget now that synthesis is Claude-quality (handles big context).
        if len(evidence) > 12000:
            evidence = evidence[:12000]

        # 3) Synthesize the report. PREFER the Claude CLI (Claude-quality writing)
        #    on top of the live web findings; fall back to the cloud router.
        claude_report = _claude_synthesize(topic, evidence)
        if claude_report:
            return _finish(claude_report)

        synth = router.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a research analyst. Using ONLY the search "
                        "findings provided, write a clear, well-structured report "
                        "in MARKDOWN. Format it with:\n"
                        "- 4 to 6 thematic sections, each introduced by a '## '"
                        " heading (descriptive, not 'Section 1').\n"
                        "- 2-4 sentences of prose per section, plus a short "
                        "bullet list ('- ') of the key facts where useful.\n"
                        "- Concrete numbers/stats whenever the findings give them"
                        " (percentages, prices, dates, counts).\n"
                        "Start with a one-paragraph executive summary under a "
                        "'## Overview' heading. Be factual, note disagreements, "
                        "and do NOT invent facts not present in the findings."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Research topic: {topic}\n\n"
                        f"Search findings:\n{evidence}\n\n"
                        "Write the report now."
                    ),
                },
            ],
            task="complex",
            temperature=0.5,
            max_tokens=1024,
        )
        # NOTE: do NOT _clean() here - that collapses newlines and destroys the
        # markdown structure (headings/bullets/paragraphs) the PDF relies on.
        report = ((synth or {}).get("content") or "").strip()
        # Some models wrap the whole report in a ```markdown ... ``` fence;
        # strip it so the heading/bullet structure isn't hidden in a code block.
        m = re.match(r"^```[a-zA-Z]*\s*\n(.*?)\n?```$", report, re.DOTALL)
        if m:
            report = m.group(1).strip()
        if not report:
            # Fall back to raw findings if synthesis produced nothing.
            return _finish(evidence)
        return _finish(report)
    except Exception as e:
        log.error("deep_research failed: %s", e)
        return "Sorry, I couldn't complete that research right now."


@tool(
    name="get_news",
    description=(
        "Get the latest news headlines for a topic (or general top news if no "
        "topic is given). Returns a short list of recent headlines."
    ),
    parameters={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "News topic to fetch (e.g. 'technology', 'India'). "
                "Optional - omit for top headlines.",
            },
        },
        "required": [],
    },
)
def get_news(topic=None):
    try:
        topic = _clean(topic)
        s = _settings()
        key = getattr(s, "SERPER_API_KEY", "") if s else ""

        # Prefer Serper's dedicated news endpoint when available.
        if key:
            try:
                resp = requests.post(
                    "https://google.serper.dev/news",
                    headers={"X-API-KEY": key, "Content-Type": "application/json"},
                    json={"q": topic or "top headlines", "num": 6},
                    timeout=_TIMEOUT,
                )
                resp.raise_for_status()
                items = resp.json().get("news", []) or []
                results = [
                    {
                        "title": it.get("title"),
                        "snippet": " - ".join(
                            x for x in (it.get("source"), it.get("date"), it.get("snippet")) if x
                        ),
                        "url": it.get("link"),
                    }
                    for it in items
                ]
                text = _format_results(results, 6)
                if text:
                    label = f" about {topic}" if topic else ""
                    return f"Here are the latest headlines{label}:\n{text}"
            except Exception as e:  # noqa: BLE001 - fall back to generic search
                log.warning("Serper news failed, falling back to web search: %s", e)

        # Fallback: generic web search phrased as a news query.
        query = f"latest news {topic}".strip() if topic else "latest news headlines today"
        text = _search_text(query, 6)
        if not text:
            return "I couldn't fetch the news right now."
        label = f" about {topic}" if topic else ""
        return f"Here's the latest news{label}:\n{text}"
    except Exception as e:
        log.error("get_news failed: %s", e)
        return "Sorry, I couldn't fetch the news right now."
