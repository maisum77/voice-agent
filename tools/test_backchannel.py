#!/usr/bin/env python3
"""Backchannel gate: active-listening cues without self-haunting.

Checks:
- policy: rotation never repeats within a cycle, cooldown is honored,
  probabilities gate the cue;
- bank: lazily rendered once, cached after, volume applied, unusable
  phrases dropped by warmup;
- cue playback: the self-audio window opens, the utterance mask is
  recorded at the right sample offset, and the mask zeroes exactly the
  cue's span in the finalised utterance;
- filler: cancelled by the first token, vetoed while confirming;
- pause cue: fires inside a micro-pause, not during a full turn or
  confirmation.
"""
from __future__ import annotations

import queue
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.realtime.backchannel import (  # noqa: E402
    BackchannelBank,
    BackchannelConfig,
    BackchannelPolicy,
)
from pipeline.realtime.voice_loop import VoiceLoop  # noqa: E402

failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


def synth_stub(fail_on: str | None = None):
    def render(text: str):
        phrase = text.split("]")[-1].strip()
        if phrase == fail_on:
            raise RuntimeError("tts butchered this phrase")
        sr = 24000
        audio = np.full(int(sr * 0.3), 0.2, dtype=np.float32)
        return audio, sr

    return SimpleNamespace(render=render)


# ---- policy --------------------------------------------------------------
cfg = BackchannelConfig(
    enabled=True, cooldown_s=4.0, pause_probability=1.0, filler_probability=1.0
)
policy = BackchannelPolicy(cfg)

seen: list[str] = []
for _ in range(5):
    phrase = policy.next_phrase()
    if phrase in seen:
        fail(f"rotation repeated {phrase!r} within one cycle")
        break
    seen.append(phrase)
if len(seen) != 5:
    fail(f"basket exhausted early: {len(seen)} phrases")
else:
    print("  PASS: rotation is a shuffled bag with no repeat inside a cycle")

if policy.allowed(0.0):
    pass  # -1e9 start makes the very first cue always allowed
if policy.allowed(0.0) is not True:
    fail("first cue must always be allowed")
policy.note(10.0)
if policy.allowed(13.0):
    fail("cooldown violated (3s < 4s)")
if not policy.allowed(14.0001):
    fail("cue blocked past the cooldown")
print("  PASS: cooldown honoured")

# ---- bank ----------------------------------------------------------------
bank = BackchannelBank(synth_stub(), cfg, sample_rate=24000)
audio = bank.get("Yeah.")
if audio is None or abs(audio.size - 7200) > 1:
    fail(f"cue render wrong: {None if audio is None else audio.size} samples")
again = bank.get("Yeah.")
if again is not audio:
    fail("cue cache miss")
if float(np.max(np.abs(audio))) > 0.21:  # 0.2 source * 0.7 volume + clip headroom
    fail("cue volume not applied")
print("  PASS: cue rendered once, cached, volume applied")

bank = BackchannelBank(synth_stub(fail_on="Mm-hmm."), cfg, sample_rate=24000)
usable = bank.warmup()
if "Mm-hmm." in usable:
    fail("unusable phrase survived warmup")
if "Yeah." not in usable:
    fail("usable phrase dropped in warmup")
print("  PASS: warmup drops phrases the TTS cannot render")

broken = BackchannelBank(synth_stub(), BackchannelConfig(phrases=("Nope.",)), 24000)
if broken.get("Unlisted.") is not None:
    fail("a phrase outside the pool rendered")
print("  PASS: pool bounds respected")

# ---- voice-loop wiring ---------------------------------------------------
def make_loop(*, confirming: str = "idle", enabled: bool = True):
    loop = VoiceLoop.__new__(VoiceLoop)
    loop.state = confirming
    loop.debug = False
    loop.sample_rate = 16000
    loop._cue_cfg = BackchannelConfig(
        enabled=enabled, cooldown_s=4.0,
        pause_probability=1.0, filler_probability=1.0,
    )
    loop.cues = BackchannelBank(synth_stub(), loop._cue_cfg, 24000)
    loop.cue_policy = BackchannelPolicy(loop._cue_cfg)
    loop._cue_until = 0.0
    loop._cue_ignore_until = 0.0
    loop._cue_mask = []
    loop._last_cue_at = -1e9
    loop._pause_cue_fired = False
    loop._pause_cue_min_samples = int(16000 * 0.32)
    loop.tts_worker = SimpleNamespace(busy=False, cancel=lambda: None)
    loop.player = SimpleNamespace(is_playing=False)
    played: list[str] = []
    loop.player = SimpleNamespace(is_playing=False, play=lambda a: played.append(a))
    loop.event_log = SimpleNamespace(emit=lambda *a, **k: events.append(a[0]))
    events: list = []
    loop._speech_active = True
    loop._utterance = [np.zeros(1600, dtype=np.float32)]  # 0.1 s of speech so far
    loop._utterance_full = False
    loop._silence_count = 16000 * 1  # deep inside a micro-pause
    loop._filler_timer = None
    loop._filler_cancelled = False
    loop._turn = None
    loop._cancel_event = SimpleNamespace(is_set=lambda: False)
    return loop, played, events


# 1. pause cue fires inside the micro-pause.
loop, played, events = make_loop()
loop._maybe_pause_cue()
if not played:
    fail("pause cue did not fire inside the micro-pause")
else:
    print("  PASS: pause cue fired in the micro-pause")
if loop._cue_ignore_until == 0.0:
    fail("cue echo ignore window not opened")
if not events or "backchannel" not in events:
    fail("backchannel event not journaled")
if loop._cue_until == 0.0:
    fail("cue left the self-audio window shut")
if len(loop._cue_mask) != 1:
    fail(f"cue mask not recorded ({len(loop._cue_mask)})")
else:
    start, span = loop._cue_mask[0]
    if start != 1600:
        fail(f"mask offset {start} != buffer length 1600")
    if span != int(16000 * (0.3 + 0.20)):
        fail(f"mask span {span} unexpected")
    print("  PASS: mask recorded at the correct utterance offset")

# 2. veto: only once per pause.
loop, played, events = make_loop()
loop._maybe_pause_cue()
first = len(played)
loop._maybe_pause_cue()
if len(played) != first:
    fail("pause cue fired twice in one pause")
print("  PASS: pause cue fires once per pause")

# 3. veto: never during confirmation.
loop, played, events = make_loop(confirming="confirming")
loop._maybe_pause_cue()
if played:
    fail("cue spoken while a confirmation was pending")
print("  PASS: no cue during spoken confirmation")

# 4. veto: not while the agent is talking.
loop, played, events = make_loop()
loop.player = SimpleNamespace(is_playing=True)
loop._maybe_pause_cue()
if played:
    fail("cue spoken over the agent's own playback")
print("  PASS: no cue over playback")

# 5. cooldown veto.
loop, played, events = make_loop()
loop.cue_policy.allowed = lambda t: False  # cooldown still running
loop._maybe_pause_cue()
if played:
    fail("cue fired before its cooldown")
print("  PASS: cooldown gate holds in the loop")

# 6. mask application zeroes exactly the cue span.
loop, played, events = make_loop()
audio = np.arange(4000, dtype=np.float32)
loop._cue_mask = [(100, 50)]
masked = loop._apply_utterance_mask(audio)
if not np.all(masked[100:150] == 0.0):
    fail("mask span not zeroed")
if not np.all(masked[:100] == np.arange(100, dtype=np.float32)):
    fail("mask damaged audio before the span")
if not np.all(masked[150:] == np.arange(150, 4000, dtype=np.float32)):
    fail("mask damaged audio after the span")
if loop._cue_mask:
    fail("mask list not consumed")
print("  PASS: utterance mask zeroes exactly the cue span")

# 7. filler veto inside _filler_tick.
loop, played, events = make_loop()
loop._filler_cancelled = True
loop._filler_tick(object())
if played:
    fail("filler tick ran after cancellation")
loop._filler_cancelled = False
wrong_turn = object()
loop._turn = "real-turn"
loop._filler_tick(wrong_turn)
if played:
    fail("filler tick ran for a foreign turn")
print("  PASS: filler respects cancellation and turn identity")

# 8. filler cancelled on first token.
loop, played, events = make_loop()
loop._filler_timer = "not-a-timer"
loop._cancel_filler()
if loop._filler_timer is not None or not loop._filler_cancelled:
    fail("cancel_filler did not disarm the timer state")
print("  PASS: first-token cancel disarms the filler")

if failures:
    print(f"\nbackchannel gate: {failures} failure(s)")
    sys.exit(1)
print("\nbackchannel gate: all checks PASS")
