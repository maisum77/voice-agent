#!/usr/bin/env python3
"""Self-echo gate checks (live pipecat loop, ``make agent``).

The live loop used to speak one word and stop because the mic heard the bot
through the speakers and pipecat started a "user turn" from its own echo
(``broadcast_interruption``). These checks exercise the gate before it ever
reaches the pipeline:

- pure core: first-turn calibration mutes echo from the first frames; the
  estimate persists (decayed) into the next turn and arms instantly;
- a real barge-in (voice louder than the bot's own echo) passes and
  unlocks the turn;
- one hot echo frame cannot disarm the boot calibration;
- the processor mutes audio frames to silence while the bot speaks and
  restores them when it stops; a disabled gate passes everything.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection  # noqa: E402

from pipeline.rt.echo_gate import EchoGateState, SelfEchoGate, mic_rms  # noqa: E402

failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


def audio_frame(rms: float, samples: int = 320, sr: int = 16000) -> InputAudioRawFrame:
    """A 20 ms sine frame at the given RMS on the int16 scale."""
    amp = max(min(rms, 1.0), 0.0)
    data = (np.sin(np.linspace(0, 6.0 * np.pi, samples)) * amp * 32767).astype(np.int16).tobytes()
    return InputAudioRawFrame(audio=data, sample_rate=sr, num_channels=1)


# ---- pure core -----------------------------------------------------------
g = EchoGateState()
g.bot_started(now=0.0)
muted = sum(1 for i in range(10) if not g.decide(0.05, now=0.02 * i))
if muted != 10:
    fail(f"first-turn echo leaked through {10 - muted} frames")
if abs(g.gate() - 2.4 * 0.05) > 1e-9:
    fail(f"echo estimate wrong: gate {g.gate():.3f}")
print("  PASS: first-turn boot mutes the bot's own echo and calibrates")

# A loud voice mid-turn must pass and disarm the gate for the turn.
if not g.decide(0.4, now=1.0):
    fail("real barge-in muted by the gate")
if not g.decide(0.05, now=1.02):
    fail("gate re-armed mid-turn after the barge-in")
if not g.unlocked:
    fail("unlock latch not set")
print("  PASS: barge-in passes and unlocks the turn")

# Turn end decays the estimate but arms the next turn instantly.
g.bot_stopped()
g.bot_started(now=1.2)
late = [g.decide(0.05, now=1.2 + 0.02 * i) for i in range(10)]
if any(late):
    fail(f"next turn leaked echo: {[round(x, 2) for x in late]}")
print("  PASS: persisted estimate arms the next turn from frame one")

# Without a persisted seed, one loud echo frame must not unlock the gate.
fresh = EchoGateState()
fresh.bot_started(now=0.0)
sequence = [0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]  # one hot frame
through = [fresh.decide(r, now=0.02 * i) for i, r in enumerate(sequence)]
if any(through[:5]):
    fail(f"boot unlocked on sparse hot frames: {through}")
if through[5] or through[6]:
    fail("calibrated echo leaked after the boot window")
print("  PASS: a single hot frame can not disarm the boot")

# ---- processor wiring ----------------------------------------------------

async def drive():
    gate = SelfEchoGate(enabled=True, margin=2.4, floor=0.02)
    pushed: list[tuple[object, FrameDirection]] = []

    async def spy(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append((frame, direction))

    gate.push_frame = spy  # type: ignore[method-assign]

    async def send(frame, direction=FrameDirection.DOWNSTREAM):
        await gate.process_frame(frame, direction)

    # Silence when idle: everything passes untouched.
    original = audio_frame(0.2)
    await send(original)
    if pushed[-1][0] is not original:
        fail("idle mic frame was altered")
    print("  PASS: mic passes untouched while the bot is silent")

    # Bot speaks: echo frames become silence of identical shape.
    await send(BotStartedSpeakingFrame())
    for want in (5, 6, 7):
        await send(audio_frame(0.05), FrameDirection.UPSTREAM)
    last = pushed[-1][0]
    if not isinstance(last, InputAudioRawFrame) or any(v != 0 for v in last.audio):
        fail("echo frame was not muted to silence")
    if len(last.audio) != 2 * last.num_frames:
        fail("muted frame is not a matching-size silence")
    print("  PASS: echo frames become matching-size silence")

    # A loud voice during the bot's speech passes with its bytes intact.
    loud = audio_frame(0.5)
    for _ in range(3):
        await send(loud)
    if pushed[-1][0] is not loud:
        fail("real barge-in audio was muted or altered")
    quiet = audio_frame(0.05)
    await send(quiet)
    if pushed[-1][0] is not quiet:
        fail("unlock latch did not hold for the rest of the turn")
    print("  PASS: barge-in audio passes and stays unlocked")

    # Bot stops: mic passes again exactly as it arrived.
    await send(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
    plain = audio_frame(0.1)
    await send(plain)
    if pushed[-1][0] is not plain:
        fail("mic frames altered after the bot stopped")
    print("  PASS: gate disarms when the bot stops")

    # Disabled gate: everything passes inside a bot turn too.
    off = SelfEchoGate(enabled=False)
    pushes_off: list[tuple[object, FrameDirection]] = []

    async def spy_off(frame, direction=FrameDirection.DOWNSTREAM):
        pushes_off.append((frame, direction))

    off.push_frame = spy_off  # type: ignore[method-assign]
    await off.process_frame(BotStartedSpeakingFrame())
    through = audio_frame(0.05)
    await off.process_frame(through)
    if pushes_off[-1][0] is not through:
        fail("disabled gate still mutes frames")
    print("  PASS: --no-echo-gate passes everything")


asyncio.run(drive())

if failures:
    print(f"\nself-echo gate: {failures} failure(s)")
    sys.exit(1)
print("\nself-echo gate: all checks PASS")
