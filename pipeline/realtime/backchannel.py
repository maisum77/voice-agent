"""Agent backchanneling: active-listening cues ("mm-hmm", "yeah", …).

Two moments get a cue:

1. ``pause``   - a micro-pause inside the user's own speech (~320 ms in):
                 the agent nods while the user talks, with a cooldown and
                 rolling dice so it never sounds like a metronome.
2. ``filler``  - one cue during the pre-reply latency gap if the LLM's first
                 token has not landed yet; "hmm…" instead of dead air.

Cues are rendered through the same TTS voice once, then cached and played
from memory (< 150 ms). The policy is deliberately conservative: never while
the agent speaks, never during a spoken confirmation (its own "yeah" must
never count as the user's approval), never twice without a cooldown.
"""
from __future__ import annotations

import random
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

DEFAULT_CUES: tuple[str, ...] = (
    "Mm-hmm.",
    "Uh-huh.",
    "Yeah.",
    "Yeah yeah.",
    "Okay.",
    "Right.",
    "Hm.",
)


@dataclass
class BackchannelConfig:
    enabled: bool = True
    cooldown_s: float = 4.0
    volume: float = 0.7
    filler_probability: float = 0.65
    pause_probability: float = 0.55
    filler_delay_ms: int = 450
    phrases: tuple[str, ...] = DEFAULT_CUES


class BackchannelPolicy:
    """When a cue may be spoken, and which one. No audio, no clocks of its own.

    Every call takes an explicit ``now`` so tests can drive time. The phrase
    rotation is a shuffled bag: no immediate repeat, everything used before a
    phrase comes back around.
    """

    def __init__(self, config: BackchannelConfig):
        self.config = config
        self._last_cue_at = -1e9
        self._bag: list[str] = []
        self._lock = threading.Lock()

    def allowed(self, now: float) -> bool:
        return self.config.enabled and (now - self._last_cue_at) >= self.config.cooldown_s

    def note(self, now: float) -> None:
        with self._lock:
            self._last_cue_at = now

    def roll_pause(self) -> bool:
        return random.random() < self.config.pause_probability

    def roll_filler(self) -> bool:
        return random.random() < self.config.filler_probability

    def next_phrase(self) -> Optional[str]:
        with self._lock:
            if not self._bag:
                self._bag = list(self.config.phrases)
                random.shuffle(self._bag)
            return self._bag.pop() if self._bag else None

    def set_phrases(self, phrases) -> None:
        with self._lock:
            self.config.phrases = tuple(phrases)
            self._bag = []


class BackchannelBank:
    """Pre-rendered cue audio, rendered lazily then cached (the L0 pattern).

    The first use of a phrase pays the synthesis cost; every later use is a
    cache hit well under 150 ms. ``warmup`` renders every phrase once at
    startup (off the audio path) and reports which ones actually rendered, so
    a vocabulary the TTS butchers never enters the rotation.
    """

    def __init__(self, tts, config: BackchannelConfig, sample_rate: int = 24000):
        self.tts = tts
        self.config = config
        self.sample_rate = int(sample_rate)
        self._cache: dict[str, np.ndarray] = {}

    def get(self, phrase: str) -> Optional[np.ndarray]:
        cached = self._cache.get(phrase)
        if cached is not None:
            return cached
        if not (self.config.phrases and phrase in self.config.phrases):
            return None
        try:
            audio, sr = self.tts.render(f"[emotion:neutral]{phrase}")
        except Exception:
            return None
        if audio is None or not np.asarray(audio).size:
            return None
        try:
            from pipeline.realtime.tts_worker import _resample

            audio = _resample(
                np.asarray(audio, dtype=np.float32), int(sr), self.sample_rate
            )
        except Exception:
            return None
        if self.config.volume != 1.0:
            audio = audio * float(self.config.volume)
        self._cache[phrase] = np.clip(audio, -1.0, 1.0).astype(np.float32)
        return self._cache[phrase]

    def warmup(self) -> tuple[str, ...]:
        usable: list[str] = []
        for phrase in list(self.config.phrases):
            if self.get(phrase) is not None:
                usable.append(phrase)
        return tuple(usable)
