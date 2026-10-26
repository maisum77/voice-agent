"""pipecat STT around the pinned local Moonshine base ONNX (phase 5).

Phase 5 replaces the in-process loop with pipecat. The STT leg stays on the
weights the repository already gates by hash (models/moonshine/base, fetched
with ``make fetch TARGETS=moonshine_base``) instead of pipecat's own
Moonshine hub download, for two plan reasons:

- B.5 pins exact model files by hash; the repo ships them and the fetch
  script verifies them. Anything that downloads at runtime is a replay
  hazard on the deploy box;
- the phase-2 WER gate (3.5% local) was measured against these weights.

This wraps pipecat's ``SegmentedSTTService``: pipecat buffers the segment
from VAD speech-start..stop and hands the raw 16 kHz mono PCM to
``run_stt``; we transcribe with the Phase-2 transcriber and emit the final
``TranscriptionFrame`` (finalise p95 budget 0.35 s, table 3).
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncGenerator

import numpy as np

from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.services.settings import STTSettings  # noqa: E402
from pipecat.services.stt_service import SegmentedSTTService  # noqa: E402
from pipecat.utils.time import time_now_iso8601  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MOONSHINE = ROOT / "models/moonshine/base"


class MoonshineSTT(SegmentedSTTService):
    """Segmented STT served from the local pinned Moonshine base weights."""

    def __init__(self, *, model_path: Path | None = None, **kwargs):
        super().__init__(
            sample_rate=16000,
            # Store mode needs every field GIVEN or None: this engine has
            # no model switcher and auto-detects no language. (Fail-loud
            # hygiene: pipecat's settings validator otherwise logs ERROR
            # on every start.)
            settings=STTSettings(model="moonshine/base@local", language="en"),
            **kwargs,
        )
        if not (model_path or DEFAULT_MOONSHINE).exists():
            raise RuntimeError(
                f"Moonshine weights missing: {model_path or DEFAULT_MOONSHINE}\n"
                "    fetch them with: make fetch TARGETS=moonshine_base"
            )

    async def start(self, frame):
        await super().start(frame)
        # Heavy load off the event loop; fail loud here rather than on the
        # first utterance.
        from pipeline.realtime.stt import make_stt

        self._stt = await asyncio.to_thread(make_stt, "moonshine")

    def wants_wav_segments(self) -> bool:
        # Local ONNX reads the buffer as raw 16-bit PCM; a WAV container
        # would make it consume the 44-byte header as samples.
        return False

    async def run_stt(self, audio: bytes) -> AsyncGenerator[TranscriptionFrame | None, None]:
        pcm = np.frombuffer(audio, dtype=np.int16).astype("float32") / 32768.0
        text = await asyncio.to_thread(self._stt.transcribe, pcm, self.sample_rate)
        text = (text or "").strip()
        if text:
            yield TranscriptionFrame(text=text, user_id="", timestamp=time_now_iso8601())
