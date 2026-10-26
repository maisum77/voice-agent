"""Bench probes for the phase-5 pipeline: a synthetic mic and an event tap.

The exit gate (plan ch. 8, phase 5: e2e p95 <= 2.5 s; barge-in stop
<= 300 ms) is measured from the chapter-9 event rows. The episode tap is
a PipelineWorker observer so it sees every frame regardless of which
processor consumes it - ``vad_end`` is emitted by the user aggregator's
VAD controller, ``stt_final`` by the STT, and neither would reach a tap
standing at the pipeline tail.

    vad_end           UserStoppedSpeakingFrame (VAD 0.2 s stop window)
    turn_complete     user turn stopped (smart-turn decision made)
    stt_final         finalised TranscriptionFrame
    llm_first_token   first LLMTextFrame of the reply
    first_sentence    first sentence-complete point in the reply text
    tts_first_chunk   first TTSAudioRawFrame of the reply
    tts_audio         each TTSAudioRawFrame (playback_start = first of
                      a reply; the tap IS the bench output boundary, the
                      hardware number lands in the phase-1/7 loopback runs)
    speech_onset      UserStartedSpeakingFrame (VAD start detection)
    interruption_frame InterruptionFrame (stop-signal dispatch)
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipecat.frames.frames import (  # noqa: E402
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver  # noqa: E402
from pipecat.processors.frame_processor import (  # noqa: E402
    FrameDirection,
    FrameProcessor,
)

# Silero at 16 kHz consumes 512-sample (32 ms) frames.
CHUNK_16K = 512


class SynthMicSource(FrameProcessor):
    """A stand-in for transport.input() playing scripted turns as audio.

    Frames flow in wall-time cadence: the VAD stop window and smart-turn
    silence thresholds are wall-clock contracts, so a faster-than-real-time
    feed would fake the numbers. ``speak``/``silence`` block until the audio
    is fully pushed, so the bench driver's statement order is also the
    chronological order on the "mic".
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._started = False

    async def _push_pcm(self, pcm: np.ndarray, sr: int = 16000) -> None:
        if not self._started:
            raise RuntimeError(
                "SynthMicSource.speak() before start() - the audio would be "
                "pushed into a pipeline that may not be started yet (D5)"
            )
        i = 0
        n = pcm.size
        while i < n:
            seg = pcm[i : i + CHUNK_16K]
            if seg.size < CHUNK_16K:
                seg = np.pad(seg, (0, CHUNK_16K - seg.size))
            audio = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            await self.push_frame(
                UserAudioRawFrame(audio=audio, sample_rate=sr, num_channels=1)
            )
            i += CHUNK_16K
            # wall-time pacing; AudioRawFrame geometry is the VAD's own
            await asyncio.sleep(CHUNK_16K / sr)

    async def speak(self, pcm: np.ndarray) -> None:
        await self._push_pcm(pcm)

    async def silence(self, seconds: float = 0.8, sr: int = 16000) -> None:
        await self._push_pcm(np.zeros(int(sr * seconds), dtype="float32"), sr)

    def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False

    async def process_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class EventTap(BaseObserver):
    """Timestamps the chapter-9 event rows, pipeline-wide, as JSONL + queue.

    Frames are observed at every push (each processor re-pushes its own
    copy), so rows can repeat within milliseconds; the bench tracker always
    keeps the earliest timestamp, and LLM text is collected only from the
    processor it names (``llm_from``) so the raw stream is counted once.
    """

    def __init__(self, log_path: Path, *, llm_from=None, **kwargs):
        super().__init__(observe_every_push=False, **kwargs)
        self.log_path = log_path
        self._llm_from = llm_from
        self._file = open(log_path, "a", encoding="utf-8")
        self._q: asyncio.Queue[dict] = asyncio.Queue()
        self._turn = 0
        self._in_llm = False
        self._text = ""
        self._first_sentence_seen = False

    def emit(self, event: str, **extra) -> None:
        row = {"event": event, "t": round(time.monotonic(), 6), "turn": self._turn,
               **extra}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()
        self._q.put_nowait(row)

    async def on_process_frame(self, data):
        frame = getattr(data, "frame", None)
        if frame is None:
            return
        cls = type(frame)
        name = cls.__name__

        if cls is UserStoppedSpeakingFrame:
            self.emit("vad_end")
        elif cls is UserStartedSpeakingFrame:
            self.emit("speech_onset")
        elif cls is InterruptionFrame:
            self.emit("interruption_frame")
        elif cls is TranscriptionFrame and frame.finalized:
            self.emit("stt_final", text=frame.text[:160])
        elif cls is LLMFullResponseStartFrame:
            self._turn += 1
            self._in_llm = True
            self._text = ""
            self._first_sentence_seen = False
            self.emit("reply_start")
        elif cls is LLMTextFrame and self._in_llm:
            # Collect the text once: from the processor the bench names
            # (the emotion guard - what the TTS will actually speak).
            if self._llm_from is not None and data.processor is not self._llm_from:
                return
            self.emit("llm_first_token", text=frame.text[:60])
            self._text += frame.text
            import re

            if not self._first_sentence_seen and re.search(r"[.!?](\s|$)", self._text):
                self._first_sentence_seen = True
                self.emit("first_sentence", text=self._text.strip()[:160])
        elif cls is LLMFullResponseEndFrame:
            self._in_llm = False
            self.emit("reply_end", text=self._text[:220])
        elif cls is TTSAudioRawFrame:
            # The tap is the output boundary on the bench: the first audio
            # frame of a reply after the LLM stream marks playback_start.
            self.emit("tts_audio", bytes=len(frame.audio))

    async def wait_for(self, event: str, timeout: float) -> dict:
        """Blocking-until-event probe for the bench driver."""
        seen = []
        while True:
            row = await asyncio.wait_for(self._q.get(), timeout=timeout)
            if row["event"] == event:
                for _ in seen:
                    self._q.put_nowait(_)
                return row
            seen.append(row)

    def close(self) -> None:
        self._file.close()
