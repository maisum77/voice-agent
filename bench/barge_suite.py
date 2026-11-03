#!/usr/bin/env python3
"""Barge-in gate (plan section 2, phase V4).

classify_barge matrix - 0 false cuts on the backchannel set, coughs ignored,
explicit stop always a hard cut, real speech cut at 1 s, 3 s and mid-word.

Plus a synthetic cut-latency harness driving VoiceLoop._interrupt with stubs:
stop must land <= 300 ms p95 and must keep the unheard draft for resume.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.rt.dialog import (  # noqa: E402
    BargeKind,
    Level,
    TurnRecord,
    classify_barge,
    is_yes,
    is_no,
)
from pipeline.realtime.voice_loop import VoiceLoop  # noqa: E402
from pipeline.tts.qwen3 import GenerationGuard  # noqa: E402

failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


def check(label: str, got, want) -> None:
    status = "PASS" if got == want else "FAIL"
    if got != want:
        fail(f"{label}: got {got!r}, want {want!r}")
    print(f"  {status}: {label} -> {got.value}")


# ---- classify_barge matrix ----------------------------------------------

BACKCHANNELS = [
    ("mm-hmm", 500),
    ("yeah", 300),
    ("ok", 400),
    ("okay", 600),
    ("ha", 200),
    ("right", 700),
    ("got it", 500),
    ("i see", 900),
    ("exactly", 400),
    ("cool", 300),
]
for text, duration in BACKCHANNELS:
    check(f"backchannel {text!r} @ {duration}ms",
          classify_barge(text, duration_ms=duration), BargeKind.BACKCHANNEL)

# Long strings of backchannel words are a real turn, not an acknowledgement.
check("backchannel paragraph @ 2s",
      classify_barge("yeah yeah yeah, but listen to this", duration_ms=2000),
      BargeKind.BARGE)

# Coughs and low-rms noise are ignored (empty transcript is NONE: no cut).
check("cough (empty transcript)", classify_barge("", duration_ms=1000, rms=0.01), BargeKind.NONE)
check("hmm below whisper rms", classify_barge("hmm", duration_ms=500, rms=0.01), BargeKind.NOISE)

# Explicit stops are hard cuts, always.
for text in ("stop", "cancel", "quiet", "never mind", "nevermind"):
    check(f"stop {text!r}", classify_barge(text, duration_ms=800), BargeKind.STOP)

# Real speech at 1 s, 3 s, mid-word: cut.
check("real speech @ 1s", classify_barge("turn it off", duration_ms=1000), BargeKind.BARGE)
check("real speech @ 3s", classify_barge("wait actually hold on", duration_ms=3000), BargeKind.BARGE)
check("mid-word cut", classify_barge("can you tur", duration_ms=1500), BargeKind.BARGE)

assert is_yes("yes") and is_yes("yeah") and is_yes("ok") and is_yes("go ahead")
assert is_no("no") and is_no("nope") and is_no("cancel") and is_no("never mind")
assert not is_yes("mm-hmm") and not is_no("right")
print("  PASS: yes/no confirmation lexicon")

# ---- cut-latency harness ------------------------------------------------

class StubPlayer:
    def __init__(self):
        self.cleared = 0
        self.cleared_at: list[float] = []

    def clear(self, fade_ms: int = 0) -> None:
        self.cleared += 1
        self.cleared_at.append(time.monotonic())

    def restore(self) -> None:
        pass

    def play(self, audio) -> None:
        pass


class StubAgent:
    def __init__(self):
        self.guard = GenerationGuard()
        self.tts_engine = SimpleNamespace(render=lambda text: (np.zeros(100, dtype=np.float32), 24000))


durations_ms: list[float] = []
for scenario, draft in (
    ("cut @ 1s", ["First sentence.", "Second sentence.", "Third sentence."]),
    ("cut @ 3s", ["Only one long sentence still being generated."]),
    ("cut mid-word", ["Part of a word", "more text"]),
):
    for _ in range(10):
        player = StubPlayer()
        agent = StubAgent()
        loop = VoiceLoop.__new__(VoiceLoop)
        loop.state = "speaking"
        loop._draft = []
        loop._barge_turn = None
        loop._barge_at = 0.0
        loop._cancel_event = SimpleNamespace(is_set=lambda: False, set=lambda: None)
        loop.tts_worker = SimpleNamespace(cancel=lambda: None)
        loop.player = player
        loop.event_log = SimpleNamespace(emit=lambda *a, **k: None)
        turn = TurnRecord(level=Level.STANDARD, user_text="test")
        for i, chunk in enumerate(draft):
            turn.add(chunk, i)
        # Every sentence but the last finished playing; the last was cut.
        for i in range(len(draft) - 1):
            turn.mark_started(i)
        turn.interrupted = False
        loop._turn = turn

        t0 = time.monotonic()
        loop._interrupt()
        dt = (time.monotonic() - t0) * 1000.0
        durations_ms.append(dt)

        if not player.cleared:
            fail(f"{scenario}: player was not cleared")
        if not turn.interrupted:
            fail(f"{scenario}: turn not marked interrupted")
        expected_draft = turn.draft
        if loop._draft != expected_draft:
            fail(f"{scenario}: draft {loop._draft} != expected {expected_draft}")
        if turn.heard_chars != len(" ".join(draft[:-2])):
            fail(f"{scenario}: heard_chars {turn.heard_chars} inconsistent with draft")

p95 = sorted(durations_ms)[int(0.95 * len(durations_ms)) - 1] if durations_ms else 0.0
print(f"  cut latency: n={len(durations_ms)} p95={p95:.1f} ms (budget 300 ms)")
if p95 > 300.0:
    fail(f"stop cut p95 {p95:.1f} ms > 300 ms budget")

if failures:
    print(f"\nbarge-suite: {failures} failure(s)")
    sys.exit(1)
print("\nbarge-suite: all checks PASS")