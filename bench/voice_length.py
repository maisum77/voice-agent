#!/usr/bin/env python3
"""Reply-length gate (plan section 1, phase V3).

Prompts x 4 levels. For every prompt:

1. ``LengthPolicy.choose`` returns the expected level.
2. The level's token budget respects the plan table caps
   (L0 0 / L1 60 / L2 160 / L3 320).
3. A reply at that level has a first sentence that stands alone, stays
   within the spoken word cap, and ends at a sentence boundary - so cutting
   at any point never loses mid-word garbage.

Also exercises the stored-preference path (>= 3 consistent signals writes
USER.md) through a temp file.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.rt.dialog import (  # noqa: E402
    Level,
    PreferenceStore,
    SentenceStreamer,
    LengthPolicy,
    budget_for,
    spoken_words,
)
from pipeline.tts.segmenter import spoken_text  # noqa: E402

PLAN_CAPS = {
    Level.ACK: (0, 6),
    Level.BRIEF: (60, 25),
    Level.STANDARD: (160, 100),
    Level.WALKTHROUGH: (320, 250),
}

# prompt -> expected level. ACK = fast-path commands answered from cache.
PROMPTS = [
    ("set the volume to 70", Level.ACK),
    ("volume up", Level.ACK),
    ("time", Level.ACK),
    ("what time is it", Level.BRIEF),
    ("date", Level.ACK),
    ("disk free", Level.ACK),
    ("open Calendar", Level.ACK),
    ("close Safari", Level.ACK),
    ("mute", Level.ACK),
    ("unmute", Level.ACK),
    ("just tell me the time", Level.BRIEF),
    ("yes or no: is it on", Level.BRIEF),
    ("one line summary", Level.BRIEF),
    ("briefly, what is the weather", Level.BRIEF),
    ("what is on my calendar today", Level.STANDARD),
    ("how do backups work", Level.WALKTHROUGH),
    ("tell me about the new feature", Level.STANDARD),
    ("why does the disk fill up", Level.WALKTHROUGH),
    ("explain how to restore a file", Level.WALKTHROUGH),
    ("walk me through the settings", Level.WALKTHROUGH),
    ("in detail, how does sync work", Level.WALKTHROUGH),
    ("be brief from now on", Level.BRIEF),
    ("give me longer answers", Level.STANDARD),
]

REPLIES = {
    Level.ACK: "Volume set.",
    Level.BRIEF: "It is ten o'clock.",
    Level.STANDARD: (
        "You have three meetings today. The first is with the design team "
        "at ten, then a one-on-one at two. Shall I move anything?"
    ),
    Level.WALKTHROUGH: (
        "Start by opening Settings. Then choose Storage and tap Review. "
        "Finally delete the files you no longer need and empty the bin."
    ),
}

failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


for prompt, expected in PROMPTS:
    policy = LengthPolicy()
    policy.start_session("interactive")
    level = policy.choose(prompt)
    budget = budget_for(level)
    cap_tokens, cap_words = PLAN_CAPS[level]

    problems = []
    if level != expected:
        problems.append(f"level {level.value} != expected {expected.value}")
    if budget.max_tokens > cap_tokens:
        problems.append(f"max_tokens {budget.max_tokens} > plan cap {cap_tokens}")
    if budget.max_words > cap_words:
        problems.append(f"max_words {budget.max_words} > plan cap {cap_words}")

    reply = REPLIES[level]
    streamer = SentenceStreamer(serious=False)
    chunks = []
    for chunk, index in streamer.feed(reply):
        chunks.append((index, chunk))
    for chunk, index in streamer.finish():
        chunks.append((index, chunk))

    first = chunks[0][1] if chunks else ""
    first_words = spoken_words(first)
    total_words = spoken_words(reply)
    first_standalone = bool(first) and first.rstrip()[-1] in ".!?" and first_words >= 2
    boundary_ok = reply.rstrip()[-1] in ".!?" if reply else True

    if not first_standalone:
        problems.append(f"first sentence does not stand alone: {first!r}")
    if total_words > budget.max_words:
        problems.append(f"spoken words {total_words} > cap {budget.max_words}")
    if not boundary_ok:
        problems.append("reply does not end at a sentence boundary")

    status = "PASS" if not problems else "FAIL"
    if problems:
        fail(f"{prompt!r} -> {level.value}: " + "; ".join(problems))
    print(f"  {status}: {prompt!r} -> {level.value} ({total_words} words, "
          f"first {first_words} words)")


# Stored preference: three consistent signals write USER.md; fewer do not.
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "USER.md"
    store = PreferenceStore(path)
    assert store.stored() is None
    written = None
    for _ in range(2):
        written = store.note_signal(Level.BRIEF)
    assert written is None, "two signals must not write"
    assert store.stored() is None
    written = store.note_signal(Level.BRIEF)
    assert written == Level.BRIEF
    assert store.stored() == Level.BRIEF
    text = path.read_text(encoding="utf-8")
    assert "verbosity: L1" in text, text
print("  PASS: stored preference (>= 3 signals writes USER.md)")

if failures:
    print(f"\nvoice-length: {failures} failure(s)")
    sys.exit(1)
print(f"\nvoice-length: all {len(PROMPTS)} prompts PASS")