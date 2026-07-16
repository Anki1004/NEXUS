"""Tool-routing evals for NEXUS v5.

Offline mode (default, free): for each utterance, assert the expected tool's
spec is offered to the LLM by registry.select_specs — catches accidental
de-registration / spec-selection regressions instantly.

Live mode (--live, costs LLM calls): runs each utterance through Brain.handle
and asserts the expected tool was actually CALLED — measures real routing
accuracy. Run before releases:  python evals/routing_evals.py [--live]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (utterance, expected_tool)
CASES = [
    ("open chrome", "open_app"),
    ("chrome kholo", "open_app"),
    ("firefox band karo", "close_app"),
    ("what time is it", "get_datetime"),
    ("kitne baje hain", "get_datetime"),
    ("aaj mausam kaisa hai", "get_weather"),
    ("briefing sunao", "morning_briefing"),
    ("aaj ka update do", "morning_briefing"),
    ("focus mode", "run_routine"),
    ("mere routines kya hain", "list_routines"),
    ("screen dekho kya hai", "describe_screen"),
    ("screen pe kya likha hai", "read_screen_text"),
    ("yaad rakhna meri gaadi black hai", "remember_fact"),
    ("mera favourite game kya hai", "recall_fact"),
    ("mere baare mein kya kya yaad hai", "list_known_facts"),
    ("bhool jao meri gaadi wali baat", "forget_fact"),
    ("5 minute ka timer lagao", "set_timer"),
    ("kal 9 baje yaad dilana meeting hai", "set_reminder"),
    ("screenshot le lo", "take_screenshot"),
    ("ek joke sunao", "tell_joke"),
    ("calculate 25 times 4", "calculate"),
    ("search the web for best laptops 2026", "web_search"),
    ("youtube pe lofi music chalao", "youtube"),
    ("battery kitni bachi hai", "battery_status"),
    ("https://github.com/user/repo is repo me bug fix karo aerolink se", "repo_task"),
    ("whatsapp par mummy ko message bhejo", "send_whatsapp"),
]


def offline() -> int:
    from core.registry import registry

    fails = 0
    for utt, expected in CASES:
        specs = registry.select_specs(utt)
        names = {s.get("function", {}).get("name") or s.get("name") for s in specs}
        ok = expected in names
        fails += 0 if ok else 1
        print(("OK   " if ok else "MISS ") + expected.ljust(18) + " <- " + utt)
    print(f"\noffline spec-selection: {len(CASES) - fails}/{len(CASES)} pass")
    return fails


def live() -> int:
    import main as nexus_main  # noqa: F401  (bootstraps ctx)
    from core.context import ctx
    from core.language import detect_language

    called: list[str] = []
    orig = ctx.brain.registry.call if hasattr(ctx.brain, "registry") else None

    from core import registry as regmod
    real_call = regmod.registry.call

    def spy(name, args):
        called.append(name)
        return f"(eval stub: {name} ok)"

    regmod.registry.call = spy
    fails = 0
    try:
        for utt, expected in CASES:
            called.clear()
            try:
                ctx.brain.handle(utt, detect_language(utt))
            except Exception as e:  # noqa: BLE001
                print("ERR  ", expected, "<-", utt, ":", str(e)[:60])
                fails += 1
                continue
            ok = expected in called
            fails += 0 if ok else 1
            print(("OK   " if ok else "MISS ") + expected.ljust(18)
                  + " got " + (",".join(called) or "none").ljust(24) + " <- " + utt)
    finally:
        regmod.registry.call = real_call
    print(f"\nlive routing: {len(CASES) - fails}/{len(CASES)} pass")
    return fails


if __name__ == "__main__":
    import tools  # noqa: F401  (register all tools)
    tools._load_all() if not tools.loaded else None
    sys.exit(1 if (live() if "--live" in sys.argv else offline()) else 0)
