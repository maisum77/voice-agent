"""The tag-contract guard between the brain and the voice path (phase 5).

Plan 5 / table 7: ``EmotionGuardFrameProcessor`` sits between the LLM and
the TTS. Its one job is honesty about what will be spoken:

- a tag with an emotion outside the bank's five is dropped (the TTS leg
  would otherwise hard-fail on a ref it cannot clone);
- in a serious turn (determined by ``generation_guard.serious_reasons``
  over the user's words per turn), non-verbal tags are stripped: the
  model must not laugh through a data-loss reply;
- a streaming tag fragment held across an LLM token boundary is buffered
  until it is whole, so nothing truncated is ever handed down.

Everything else passes untouched, in order: known emotion tags survive
(this is how ``NeuttsAirService`` picks the ref), text goes on streaming.
"""
from __future__ import annotations

import re
from typing import Optional

from pipecat.frames.frames import Frame, LLMTextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from pipeline.emotion.guard import serious_reasons
from pipeline.tts.segmenter import DELIVERY_EMOTIONS, NONVERBALS

# A tag that may still be arriving across token frames. Held back until
# either closed by "]" or proven not to be a tag (<= 64 chars).
_TAG_TAIL_RE = re.compile(r"\[[A-Za-z0-9_:]{1,64}$")
_TAG_CLOSED_RE = re.compile(r"\[[A-Za-z0-9_:]{0,64}\]")
_EMOTION_TAG_RE = re.compile(r"\[emotion:([A-Za-z_]+)\]")
_ANY_EMOTION_TAG_RE = re.compile(r"\[emotion:[A-Za-z_]+\]")
_NONVERBAL_TAG_RE = re.compile(r"\[(%s)\]" % "|".join(NONVERBALS))


class SeriousTurn:
    """Shared per-turn seriousness, fed by the user-aggregator event."""

    def __init__(self):
        self.serious = False


class EmotionGuardProcessor(FrameProcessor):
    """One streaming text frame in, one clean text frame out."""

    def __init__(self, *, serious: Optional[SeriousTurn] = None, **kwargs):
        super().__init__(**kwargs)
        self._state = serious if serious is not None else SeriousTurn()
        self._held: str = ""  # partial tag tail from the previous frame

    @property
    def state(self) -> SeriousTurn:
        return self._state

    async def process_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            frame.text = self._clean(frame.text)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    def _clean(self, text: str) -> str:
        # Join any held tail from the previous token frame. If the join
        # still looks like an unterminated tag, hold the new tail again.
        buf = self._held + text
        self._held = ""
        match = _TAG_TAIL_RE.search(buf)
        if match:
            self._held = match.group(0)
            buf = buf[: match.start()]        # A serious turn speaks a serious delivery: nonverbals out, and
        # every in-vocabulary emotion tag rewritten to serious (the
        # phase-0 enforce() contract, streamed per frame).
        if self._state.serious:
            buf = _NONVERBAL_TAG_RE.sub("", buf)
            # Every emotion tag, in-vocabulary or not, becomes serious: the
            # model does sometimes invent a sixth label ("fear") on a
            # data-loss turn, and dropping it would leave the TTS to guess.
            buf = _ANY_EMOTION_TAG_RE.sub("[emotion:serious]", buf)

        # Unknown emotions out: no bank ref exists for them.
        buf = _EMOTION_TAG_RE.sub(
            lambda m: m.group(0) if m.group(1) in DELIVERY_EMOTIONS else "", buf
        )
        return buf

    @staticmethod
    def note_user_turn(state: SeriousTurn, user_text: str):
        """Called from the user-aggregator event, before the reply streams.

        Seriousness is a turn property; it must be set before the brain
        streams the reply it applies to.
        """
        state.serious = bool(serious_reasons(user_text))
