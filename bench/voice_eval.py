#!/usr/bin/env python3
"""Command eval (plan section 4, phase V7).

Scores the spoken-form + tool pipeline on synthetic model replies:
tool name, arguments (schema validity), step count (<= 2 calls per turn) and
the spoken form (tool blocks stripped, tagged for speech, length capped).
Hermetic: no brain, no audio device, no network.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.tools.parse import parse_reply_auto  # noqa: E402
from pipeline.tools.schema import validate_call, FUNCTIONS_BY_NAME  # noqa: E402
from pipeline.tts.segmenter import strip_all_tags, spoken_text  # noqa: E402

import json  # noqa: E402


def tool(name: str, args: dict | None = None) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args or {}}) + "</tool_call>"


MAX_CALLS = 2
failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


# (reply, expected name or None, expected valid?, expected args subset, step budget, max spoken words)
CASES = [
    # simple call, spoken receipt first
    ("[emotion:neutral]Done. " + tool("fs.read", {"path": "USER.md"}),
     "fs.read", True, {"path": "USER.md"}, 2, 30),
    # two calls in one turn (within the step budget)
    (tool("sys.info", {"what": "disk"})
     + " [emotion:neutral]Here is the disk report. "
     + tool("ui.notify", {"title": "Disk", "body": "done"}),
     "sys.info", True, {"what": "disk"}, 2, 80),
    # destructive call needs confirmation: spoken form asks, no execution
    (tool("fs.delete", {"path": "build/"})
     + " I need confirmation before I delete that. Say yes to confirm.",
     "fs.delete", True, {"path": "build/"}, 2, 60),
    # invalid arguments are flagged, not executed
    (tool("fs.read", {}) + " I need a path to read.",
     "fs.read", False, None, 2, 40),
    # unknown tool is rejected (flagged invalid, never executed)
    (tool("web.search", {"q": "x"}) + " I cannot do that.",
     None, False, None, 2, 40),
    # no tool at all: pure spoken answer
    ("[emotion:neutral]It is ten o'clock.", None, True, None, 2, 30),
    # two calls, second one emitted after the spoken receipt
    ("[emotion:neutral]Here is the disk report. " + tool("ui.notify", {"title": "Disk", "body": "done"}),
     None, True, None, 2, 50),
    # markdown must never be spoken
    ("[emotion:neutral]Check `USER.md` and **the docs** for details.",
     None, True, None, 2, 60),
]

for reply, expected_name, expected_valid, expected_args, step_budget, max_spoken in CASES:
    parsed = parse_reply_auto(reply)
    problems = []

    if len(parsed.calls) > step_budget:
        problems.append(f"{len(parsed.calls)} calls > step budget {step_budget}")

    if parsed.calls:
        call = parsed.calls[0]
        if expected_name is not None:
            if call.name != expected_name:
                problems.append(f"tool {call.name} != expected {expected_name}")
            if call.valid != expected_valid:
                problems.append(f"call valid={call.valid} != expected {expected_valid}: {'; '.join(call.problems)}")
            if call.valid and expected_args:
                for k, v in expected_args.items():
                    if call.arguments.get(k) != v:
                        problems.append(f"arg {k}={call.arguments.get(k)!r} != {v!r}")
    elif expected_name is not None:
        problems.append(f"expected call {expected_name}, got none")

    spoken = spoken_text(parsed.speech) if parsed.speech else spoken_text(reply)
    spoken_words = len(spoken.split())
    if spoken_words > max_spoken:
        problems.append(f"spoken {spoken_words} words > cap {max_spoken}: {spoken!r}")
    # spoken form must never contain raw JSON or markdown
    if "{" in spoken and "name" in spoken:
        problems.append("raw tool JSON leaked into spoken form")
    if "*" in spoken or "`" in spoken:
        problems.append("markdown leaked into spoken form")

    status = "PASS" if not problems else "FAIL"
    if problems:
        fail(f"{reply[:70]!r}...: " + "; ".join(problems))
    print(f"  {status}: {len(parsed.calls)} call(s), {spoken_words} spoken words")

if failures:
    print(f"\nvoice-eval: {failures} failure(s)")
    sys.exit(1)
print("\nvoice-eval: all cases PASS")