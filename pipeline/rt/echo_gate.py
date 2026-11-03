"""Self-echo gate for the live pipecat pipeline (``make agent``).

The live loop used to speak one word and stop: the reply plays through the
speakers, the mic hears the bot's own voice, Silero VAD calls it user speech,
pipecat starts a "user turn" and ``broadcast_interruption()`` cancels the
running LLM/TTS. This processor sits between the mic and the STT/VAD and
removes exactly that echo.

How it judges echo without an acoustic echo canceller:

- The echo estimate is calibrated per bot turn *from the mic itself*: at the
  start of each bot turn the user is (almost always) silent, so the mic level
  there *is* the speaker→mic coupling. The median of the first ~250 ms of
  mic input becomes ``echo``; the gate is ``margin × echo``.
- Frames below the gate are replaced with silence while the bot speaks, so
  VAD/SmartTurn/STT never see the bot's own voice. A persistent estimate
  (decayed slightly at turn end) arms the next turn instantly, without a
  boot window.
- Any frame above the gate *unlocks* the gate for the rest of the turn:
  that is a real voice louder than the bot's own echo, i.e. a barge-in.
  The rest of the turn passes untouched, so the user's barge-in keeps
  working normally once it clears the gate.
- When the bot is not speaking, the gate does nothing at all.

The standalone loop (``tools/voice_loop.py``) already handles this internally;
this module places the same discipline inside the pipecat pipeline.
"""
from __future__ import annotations

import time
from collections import deque
from statistics import median
from typing import Optional

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class EchoGateState:
    """Pure decision core: (bot events, mic rms, time) -> pass or mute.

    Kept free of pipecat types so the gate can be unit-tested without a
    pipeline. ``decide`` returns True when the frame must pass through.
    """

    def __init__(
        self,
        *,
        floor: float = 0.02,
        margin: float = 2.4,
        boot_s: float = 0.25,
        min_boot_frames: int = 5,
        max_echo: float = 0.2,
    ):
        self.floor = float(floor)
        self.margin = float(margin)
        self.boot_s = float(boot_s)
        self.min_boot_frames = int(min_boot_frames)
        # Cap on the believed echo level. Without it, a user who talks from
        # the very first bot word would calibrate the gate to themselves and
        # be muted for the whole turn. Trade: very hot external-speaker
        # setups may still leak some echo; ``--no-echo-gate`` is the escape.
        self.max_echo = float(max_echo)
        self._bot = False
        self._echo = 0.0           # last stable echo estimate (persists, decayed)
        self._boot_until = 0.0
        self._boot: deque[float] = deque(maxlen=64)
        self._unlocked = False

    @property
    def unlocked(self) -> bool:
        return self._unlocked

    def bot_started(self, now: float) -> None:
        self._bot = True
        self._boot_until = now + self.boot_s
        self._boot.clear()
        self._unlocked = False

    def bot_stopped(self) -> None:
        self._bot = False
        # Coupling drifts with posture and volume; decay towards it.
        self._echo = min(self.max_echo, max(self.floor, self._echo * 0.7))
        self._unlocked = False

    def gate(self) -> float:
        return max(self.floor, self.margin * self._echo)

    def decide(self, rms: float, now: float) -> bool:
        if not self._bot or self._unlocked:
            return True
        if now < self._boot_until:
            self._boot.append(rms)
            # Incremental calibration: the echo level is usable from the
            # first frame, and the persisted estimate from the last turn
            # seeds turns that follow instantly.
            seed = median(self._boot) if self._boot else self._echo
            gate = max(self.floor, self.margin * seed)
            if rms < gate:
                if len(self._boot) >= self.min_boot_frames:
                    self._echo = min(self.max_echo, seed)
                return False
            if len(self._boot) < self.min_boot_frames:
                # Boot is still calibrating: never unlock on the first
                # frames, or one hot echo frame disarms the whole gate.
                return False
            # Above the gate: a genuinely loud voice. Unlock for the whole
            # turn (do not chop a barge-in into mutes).
            self._unlocked = True
            return True
        # Steady state after the boot window.
        gate = self.gate()
        if rms < gate:
            # Drift tracking while the level is our own echo.
            self._echo = min(self.max_echo, 0.9 * self._echo + 0.1 * rms)
            return False
        self._unlocked = True
        return True


class SelfEchoGate(FrameProcessor):
    """Drops bot self-echo from the mic stream inside the pipecat pipeline."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        margin: float = 2.4,
        floor: float = 0.02,
        boot_s: float = 0.25,
        max_echo: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.enabled = bool(enabled)
        self.state = EchoGateState(
            margin=margin, floor=floor, boot_s=boot_s, max_echo=max_echo
        )
        self._muted = 0
        self._passed = 0

    async def process_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self.state.bot_started(time.monotonic())
            self._muted = 0
            self._passed = 0
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, BotStoppedSpeakingFrame):
            if self.state.unlocked or self._muted or self._passed:
                logger.info(
                    f"echo-gate: turn ended (muted {self._muted}, passed {self._passed} frames,"
                    f" unlocked={self.state.unlocked})"
                )
            self.state.bot_stopped()
            await self.push_frame(frame, direction)
            return

        if not self.enabled or not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return

        rms = mic_rms(frame)
        if self.state.decide(rms, time.monotonic()):
            self._passed += 1
            await self.push_frame(frame, direction)
            return

        self._muted += 1
        # Replace with silence: VAD, SmartTurn and the STT all sit downstream
        # and must never hear the bot through the mic.
        silence = InputAudioRawFrame(
            audio=b"\x00\x00\x00\x00" * (len(frame.audio) // 4),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
        )
        await self.push_frame(silence, direction)


def mic_rms(frame: InputAudioRawFrame) -> float:
    """RMS of an input frame in the float32 [-1, 1] scale (int16 PCM)."""
    if not frame.audio:
        return 0.0
    samples = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))
