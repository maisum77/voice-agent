from __future__ import annotations

import asyncio
from typing import AsyncGenerator

import numpy as np

from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.services.settings import STTSettings  # noqa: E402
from pipecat.services.stt_service import SegmentedSTTService  # noqa: E402
from pipecat.utils.time import time_now_iso8601  # noqa: E402

from pipeline.realtime.stt import make_stt  # noqa: E402


class FasterWhisperSTT(SegmentedSTTService):
    def __init__(
        self,
        *,
        model: str = "distil-large-v3",
        language: str = "auto",
        beam_size: int = 5,
        temperature: float = 0.2,
        device: str = "cpu",
        compute_type: str = "int8",
        **kwargs,
    ):
        super().__init__(
            sample_rate=16000,
            settings=STTSettings(
                model=model,
                language=language,
            ),
            **kwargs,
        )
        self._model = model
        self._language = language
        self._beam_size = beam_size
        self._temperature = temperature
        self._device = device
        self._compute_type = compute_type
        self._stt = None

    async def start(self, frame):
        await super().start(frame)
        self._stt = await asyncio.to_thread(
            make_stt,
            "faster-whisper",
            model=self._model,
            device=self._device,
            language=self._language,
            beam_size=self._beam_size,
            temperature=self._temperature,
        )

    def wants_wav_segments(self) -> bool:
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator:
        pcm = np.frombuffer(audio, dtype=np.int16).astype("float32") / 32768.0
        lang = self._language if self._language != "auto" else None
        text = await asyncio.to_thread(self._stt.transcribe, pcm, self.sample_rate, language=lang)
        text = (text or "").strip()
        if text:
            yield TranscriptionFrame(text=text, user_id="", timestamp=time_now_iso8601())