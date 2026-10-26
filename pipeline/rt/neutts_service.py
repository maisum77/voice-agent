"""pipecat TTS around the phase-4 NeuTTS Air voice path (phase 5).

The plan's sketch (B.3) names a ``NeuttsAirService``; pipecat 1.13 ships no
such service, so this is the concrete implementation of exactly that slot:

- speech text flows through ``run_tts`` sentence-by-sentence (pipecat's own
  TextAggregationMode.SENTENCE batching gives the ~10-token opening clause
  the end-to-end budget assumes);
- each speech segment clones the bank ref matching its ``[emotion:x]`` tag
  (neutral when the dev brain emits none), streamed chunk-by-chunk so first
  audio lands not long after ``run_tts`` is entered;
- ``[nonverbal]`` tags splice the bank's pre-rendered reaction clips,
  resampled to the pipeline rate with soxr, or not at all if rates match
  (D5: never a silent fallback).

Barge-in: pipecat cancels ``run_tts`` mid-flight by cancelling its task.
A sync engine generator being driven by ``to_thread(next)`` cannot survive
that cancellation safely (re-entry raises ``generator already executing``
and the engine lock stays taken), so each segment is driven by a pump
thread (``_StreamPump``) that is the only owner of the stream: it checks
the stop flag between chunks and closes the generator itself, unwinding
the engine's lock within ~one chunk of the cancel.
"""
from __future__ import annotations

import asyncio
import queue
import sys
import threading
from pathlib import Path
from typing import AsyncGenerator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService, TextAggregationMode

from pipeline.tts.neutts import NeuTtsAirEngine, SAMPLE_RATE
from pipeline.tts.segmenter import emotion_of, parse_tagged_reply, spoken_text


class _StreamPump:
    """One dedicated thread per segment, owning the engine's sync generator.

    pipecat cancels a ``run_tts`` task at will (barge-in), and cancelling an
    ``asyncio.to_thread(next, generator)`` midway leaves the sync generator
    mid-execution in another thread: re-entry then raises ``generator already
    executing`` and the engine lock stays taken. So the pump:

    - is the ONLY thread that drives or closes the generator;
    - checks the stop event between chunks and closes the generator itself,
      unwinding the engine's ``with self._lock``, so the next segment is
      never wedged;
    - forwards the producer's error to the consumer (fail loud, D5).
    """

    _SENTINEL = object()

    def __init__(self, it):
        self._it = it
        self._stop = threading.Event()
        self._chunks: queue.Queue = queue.Queue(maxsize=4)

    def start(self) -> None:
        threading.Thread(target=self._produce, name="neutts-pump", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _produce(self) -> None:
        try:
            for chunk in self._it:
                if self._stop.is_set():
                    self._it.close()  # releases the engine lock now
                    return
                while True:
                    try:
                        self._chunks.put(chunk, timeout=0.2)
                        break
                    except queue.Full:
                        if self._stop.is_set():
                            self._it.close()
                            return
        except Exception as exc:  # noqa: BLE001 - the consumer must see it
            try:
                self._chunks.put(exc, timeout=5)
            except queue.Full:
                pass
        finally:
            try:
                self._it.close()
            except Exception:
                pass
            try:
                self._chunks.put(self._SENTINEL, timeout=5)
            except queue.Full:
                pass

    async def next_chunk(self) -> Optional[np.ndarray]:
        """The engine's next audio chunk; ``None`` at end of stream."""
        while True:
            item = await asyncio.to_thread(self._chunks.get)
            if item is self._SENTINEL:
                return None
            if isinstance(item, BaseException):
                raise item
            return item


def _resample_or_raise(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample with soxr; a missing resampler raises (D5 policy)."""
    if sr_in == sr_out:
        return wav
    try:
        import soxr
    except ImportError as exc:
        raise RuntimeError(
            f"nonverbal clip needs resampling {sr_in}->{sr_out} Hz but soxr "
            f"is not installed ({exc}); install pysoxr (make aec uses it too)"
        ) from exc
    return soxr.resample(wav, sr_in, sr_out, dtype="float32")


def _pcm16_bytes(wav: np.ndarray) -> bytes:
    """float32 [-1, 1] -> int16 bytes. Plain clip; no normalisation (D2)."""
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class NeuttsAirService(TTSService):
    """NeuTTS Air behind pipecat, cloning the emotion bank refs on demand."""

    def __init__(self, *, bank_dir: Optional[Path] = None, **kwargs):
        super().__init__(
            sample_rate=SAMPLE_RATE,
            # The e2e budget assumes run_tts is handed sentence-sized
            # chunks (first ~10-token clause warms the speaker). SENTENCE
            # is pipecat's default today; pin it so a pipecat upgrade
            # can't silently re-batch the whole reply into one call.
            text_aggregation_mode=TextAggregationMode.SENTENCE,
            # Store mode needs every field GIVEN or None: there is no
            # model switcher, voice switcher, or language here.
            settings=TTSSettings(model="neutts-air", voice="local-bank", language=None),
            **kwargs,
        )
        self._bank_dir = Path(bank_dir or ROOT / "models/voice/bank")
        manifest = self._bank_dir / "bank.json"
        if not manifest.exists():
            raise RuntimeError(f"voice bank missing: {manifest}")
        import json

        self._bank = json.loads(manifest.read_text(encoding="utf-8"))
        self._engine = NeuTtsAirEngine()

    def warmup(self) -> None:
        """Boot-time render so the first *timed* chunk is steady (phase-4 rule)."""
        clip = next(iter(self._bank["clips"].values()))
        self._engine.synth(
            "Right, quick sound check.", self._bank_dir / clip["file"], clip["ref_text"]
        )

    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[TTSAudioRawFrame | None, None]:
        import soundfile as sf

        # Open this request's audio context the way the 1.13 services do
        # (rime/tts.py is the canonical example): the turn context only
        # gets pre-registered by downstream cue frames, so an inline
        # service must register it before the first yield, or the playback
        # handler never starts on it and the audio is silently dropped
        # (D5). Done once, before the segment loop, so a reply made only
        # of [nonverbal] clips still opens a context.
        if not self.audio_context_available(context_id):
            await self.create_audio_context(context_id)
            await self.start_ttfb_metrics()
            yield TTSStartedFrame(context_id=context_id)

        emotion = emotion_of(text)
        clip = self._bank["clips"].get(emotion)
        if clip is None:
            raise RuntimeError(
                f"bank has no ref for emotion {emotion!r}; the guard must map"
                " unknown emotions to a bank emotion before the TTS leg"
            )
        ref_path = self._bank_dir / clip["file"]
        ref_text = clip["ref_text"]

        for seg in parse_tagged_reply(text):
            if seg.is_speech:
                spoken = spoken_text(seg.text)
                if not spoken:
                    continue
                # One engine stream per segment, fully consumed before the
                # next (the engine serialises passes under its own lock).
                # The pump thread owns the stream: see _StreamPump.
                pump = _StreamPump(
                    self._engine.stream(spoken, ref_path, ref_text)
                )
                pump.start()
                try:
                    while True:
                        chunk = await pump.next_chunk()
                        if chunk is None:
                            break
                        yield TTSAudioRawFrame(
                            audio=_pcm16_bytes(chunk), sample_rate=SAMPLE_RATE, num_channels=1
                        )
                finally:
                    # Barge-in path: pipecat cancels this generator's task.
                    # The pump short-circuits between chunks and closes the
                    # stream itself (releasing the engine lock); nothing
                    # calls it.close() here, where the event loop faces a
                    # generator that may still be executing in the thread.
                    pump.stop()
            else:
                info = self._bank.get("nonverbals", {}).get(seg.nonverbal)
                if info is None:
                    raise RuntimeError(f"bank has no nonverbal clip {seg.nonverbal!r}")
                wav, sr = sf.read(str(self._bank_dir / info["file"]), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                wav = _resample_or_raise(wav, sr, SAMPLE_RATE)
                yield TTSAudioRawFrame(
                    audio=_pcm16_bytes(wav), sample_rate=SAMPLE_RATE, num_channels=1
                )
