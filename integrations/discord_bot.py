"""Discord bridge for NEXUS — another 'body' NEXUS lives in.

A minimal, dependency-free bridge on the Discord Bot gateway is heavy (needs a
websocket lib), so this uses Discord's simple HTTP long-poll-free approach is
not available; instead we support the lightweight, officially-recommended path:
if `discord.py` is installed AND DISCORD_BOT_TOKEN is set, we run a tiny client
that forwards DMs / mentions to Brain.handle and replies. Otherwise this stays
dormant (logs a note) — NEXUS runs fine without it.

Enable:
  pip install discord.py
  set DISCORD_BOT_TOKEN in .env
"""
from __future__ import annotations

import threading

from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

_started = False


def start_discord() -> str:
    """Start the Discord bridge if configured; else return why it's dormant."""
    global _started
    if _started:
        return "Discord already running."
    token = getattr(ctx.settings, "DISCORD_BOT_TOKEN", "") if getattr(ctx, "settings", None) else ""
    if not token:
        return "Discord dormant (no DISCORD_BOT_TOKEN)."
    try:
        import discord  # type: ignore
    except Exception:
        return "Discord dormant (discord.py not installed — `pip install discord.py`)."

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():  # noqa: ANN001
        log.info("Discord bridge online as %s", client.user)

    @client.event
    async def on_message(message):  # noqa: ANN001
        try:
            if message.author == client.user:
                return
            is_dm = getattr(message.channel, "type", None) == discord.ChannelType.private
            mentioned = client.user in getattr(message, "mentions", [])
            if not (is_dm or mentioned):
                return
            text = message.content
            for m in getattr(message, "mentions", []):
                text = text.replace(f"<@{m.id}>", "").replace(f"<@!{m.id}>", "")
            text = text.strip()
            if not text:
                return
            brain = getattr(ctx, "brain", None)
            if brain is None:
                return
            from core.language import detect_language
            # brain.handle is sync; run it off the event loop.
            import asyncio

            def _handle_remote():
                # Discord is a remote trigger: no command execution from here.
                ctx.remote_request = True
                try:
                    return str(brain.handle(text, detect_language(text)))
                finally:
                    ctx.remote_request = False

            reply = await asyncio.get_event_loop().run_in_executor(None, _handle_remote)
            if reply:
                await message.channel.send(reply[:1900])
        except Exception as e:  # noqa: BLE001
            log.error("Discord on_message failed: %s", e)

    def _run():
        try:
            client.run(token, log_handler=None)
        except Exception as e:  # noqa: BLE001
            log.warning("Discord bridge stopped: %s", str(e)[:160])

    threading.Thread(target=_run, name="discord", daemon=True).start()
    _started = True
    return "Discord bridge starting."
