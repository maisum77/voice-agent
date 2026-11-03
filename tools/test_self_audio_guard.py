#!/usr/bin/env python3
"""Self-audio guard gate (P0 fix: replies must not cut after one word).

Every scenario drives ``VoiceLoop._on_audio_impl`` with stubs - no hardware,
no models. The regression this guards: the old per-callback ``is_playing``
flag flickered off during the synthesis gap between two streamed TTS
segments, so the mic's echo of a just-spoken word registered as user speech
and either instantly cancelled generation (``processing``) or cut the reply
(barge path) after a single word.

Checks:
- underrun echo during ``processing``: a burst below the sustained-speech
  gate cancels nothing; a sustained turn does;
- a cough (1-2 voiced frames) during ``processing`` cancels nothing;
- a real barge-in over playback still cuts (speaking state);
- duck/restore no longer flaps: gain is restored only after sustained quiet;
- a mic callback exception is swallowed, not fatal.
"""
from __future__ import annotations

import queue
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.realtime.backchannel import BackchannelConfig  # noqa: E402
from pipeline.realtime.voice_loop import VoiceLoop  # noqa: E402

failures = 0


def fail(msg: str) -> None:
    global failures
    failures += 1
    print(f"  FAIL: {msg}")


class StubPlayer:
    def __init__(self, playing: bool = False):
        self.playing = bool(playing)
        self.ducks = 0
        self.restores = 0

    @property
    def is_playing(self) -> bool:
        return self.playing

    def duck(self) -> None:
        self.ducks += 1

    def restore(self) -> None:
        self.restores += 1


def make_loop(state: str, *, playing: bool = False, busy: bool = False,
              vad_always: bool = True):
    loop = VoiceLoop.__new__(VoiceLoop)
    loop.state = state
    loop._running = True
    loop.debug = False
    loop.sample_rate = 16000
    loop.vad = SimpleNamespace(is_speech=lambda chunk, sr: vad_always)
    loop.player = StubPlayer(playing=playing)
    loop.tts_worker = SimpleNamespace(busy=busy, cancel=lambda: None)
    loop.barge_rms = 0.14
    loop.barge_frames = 5
    loop.barge_frames_processing = 6
    loop._pending_cut = False
    loop._speech_run = 0
    loop._speech_active = False
    loop._silence_count = 0
    loop._utterance = []
    loop._utterance_full = False
    loop.max_utterance_samples = 10 ** 9
    loop.min_utterance_samples = 0
    loop.silence_samples = 16000 * 10  # effectively never in these scenarios
    loop._echo_quiet = 0
    loop._audio_cb_errors = 0
    loop._cue_until = 0.0
    loop._cue_ignore_until = 0.0
    loop._cue_mask = []
    loop._pause_cue_fired = False
    loop._pause_cue_min_samples = int(16000 * 0.32)
    loop._cue_cfg = BackchannelConfig(enabled=False)
    loop._utterance_id = 0
    loop._utterance_q = queue.Queue()
    loop.turn_detector = "stub"
    loop.event_log = SimpleNamespace(emit=lambda *a, **k: None)
    cuts: list[float] = []
    loop._interrupt = lambda: cuts.append(time.monotonic())
    return loop, cuts


def loud_loop_frame() -> np.ndarray:
    return (np.random.default_rng(1).normal(0.0, 0.5, 512)).astype(np.float32)


def quiet_frame() -> np.ndarray:
    return (np.random.default_rng(2).normal(0.0, 0.01, 512)).astype(np.float32)


def speak_frames(loop, n: int) -> None:
    for _ in range(n):
        loop._on_audio_impl(loud_loop_frame())


def hush_frames(loop, n: int) -> None:
    for _ in range(n):
        loop._on_audio_impl(quiet_frame())


# 1. Underrun echo during processing: short bursts must not cancel.
loop, cuts = make_loop("processing", playing=False, busy=False)
speak_frames(loop, 3)
hush_frames(loop, 4)
if cuts:
    fail(f"underrun burst cut generation: {len(cuts)} cut(s), want 0")
else:
    print("  PASS: processing underrun burst does not cancel the reply")

# 2. Cough during processing cancels nothing.
loop, cuts = make_loop("processing")
speak_frames(loop, 2)
hush_frames(loop, 5)
if cuts:
    fail("a cough cancelled the generation")
else:
    print("  PASS: processing cough does not cancel the reply")

# 3. Sustained speech during processing does cancel - promptly, not instantly.
loop, cuts = make_loop("processing")
speak_frames(loop, 3)
if cuts:
    fail(f"processing barge-in cut too early: {len(cuts)} cut(s) before 6 frames")
speak_frames(loop, 4)
if not cuts:
    fail("sustained processing speech never cut")
else:
    print("  PASS: sustained processing speech cuts after the gate")

# 4. Real barge-in over playback still cuts (speaking, ~160 ms).
loop, cuts = make_loop("speaking", playing=True)
before_ducks = loop.player.ducks
speak_frames(loop, 6)
if not cuts:
    fail("real barge-in over playback did not cut")
elif loop.player.ducks <= before_ducks:
    fail("duck was not applied at barge-in onset")
else:
    print("  PASS: real barge-in over playback cuts (and ducks first)")

# 5. Duck/restore stability: gain stays ducked for at least 4 quiet frames.
loop, cuts = make_loop("speaking", playing=True)
speak_frames(loop, 1)          # onset: duck
hush_frames(loop, 3)
if loop.player.restores:
    fail(f"restored after {loop.player.restores} quiet frames (< 4 required)")
hush_frames(loop, 1)
if loop.player.restores < 1:
    fail("no restore after 4 sustained quiet frames")
else:
    print("  PASS: duck holds through the quiet flapping window")

# 7. Cue echo window: mic frames are ignored while our own cue is audible.
loop, cuts = make_loop("idle")
loop._cue_ignore_until = time.monotonic() + 1.0
baseline = list(loop._utterance)
speak_frames(loop, 3)
if loop._utterance != baseline or loop._speech_run:
    fail("cue echo window did not ignore mic frames")
else:
    print("  PASS: cue echo frames are ignored wholesale")

# 8. A callback exception must not kill the mic. The VAD failure is handled
# inside _on_audio_impl by design, so the wrapper is exercised with an
# unexpected error instead (the player hook).
class ExplodingPlayer(StubPlayer):
    @property
    def is_playing(self) -> bool:
        raise RuntimeError("portaudio gone")


loop, cuts = make_loop("idle")
loop.player = ExplodingPlayer()
try:
    loop._on_audio(loud_loop_frame())
except Exception as exc:
    fail(f"callback exception escaped: {exc}")
else:
    if loop._audio_cb_errors != 1:
        fail("callback error was not recorded")
    else:
        print("  PASS: callback exception swallowed and logged")

if failures:
    print(f"\nself-audio guard: {failures} failure(s)")
    sys.exit(1)
print("\nself-audio guard: all checks PASS")
