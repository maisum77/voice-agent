#!/usr/bin/env python3
"""Isolated TTS-leg smoke: does pipecat actually call our run_tts and yield audio?

Drives the real phase-5 chain [frame pump -> guard -> NeuttsAirService ->
collector] as a 4-processor pipeline. The TTS's turn audio context is
created by ``LLMFullResponseStartFrame`` (pipecat 1.13 contract), so the
pump sends that frame around the reply text just the LLM would.

Answers, not opinions:

  - is run_tts invoked per sentence (and with the guard's cleaned text)?
  - do TTSAudioRawFrames reach the collector, and when (first-chunk delta)?
  - does an interruption through the pipeline cancel fast (pump frees the
    engine lock), and does the next segment still speak?
"""
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipecat.frames.frames import (  # noqa: E402
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.task import PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402

from pipeline.rt.emotion_guard import EmotionGuardProcessor  # noqa: E402
from pipeline.rt.neutts_service import NeuttsAirService  # noqa: E402


class Pumper(FrameProcessor):
    """Head: forwards frames, pumps reply-shaped frame sequences on demand."""

    async def process_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    def say(self, text: str, *, interrupt: bool = False) -> None:
        async def _do():
            if interrupt:
                await self.push_frame(InterruptionFrame())
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(TextFrame(text=text))
            await self.push_frame(LLMFullResponseEndFrame())

        asyncio.create_task(_do())


class Collector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.audio_chunks = 0
        self.first_t = None
        self.last_t = None
        self.pushes: list[tuple[str, float]] = []
        self.t0 = time.monotonic()

    async def process_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        await super().process_frame(frame, direction)
        t = time.monotonic() - self.t0
        name = type(frame).__name__
        if name in ("TextFrame", "TTSAudioRawFrame", "TTSStartedFrame",
                    "TTSStoppedFrame", "InterruptionFrame"):
            self.pushes.append((name, t))
        if isinstance(frame, TTSAudioRawFrame):
            if self.first_t is None:
                self.first_t = t
            self.last_t = t
            self.audio_chunks += 1
        await self.push_frame(frame, direction)


async def main() -> None:
    guard = EmotionGuardProcessor()
    tts = NeuttsAirService()
    pumper = Pumper()
    collector = Collector()

    calls: list[tuple[str, float]] = []
    orig_run_tts = tts.run_tts

    async def counted_run_tts(text, context_id):
        calls.append((text, time.monotonic()))
        async for frame in orig_run_tts(text, context_id):
            yield frame

    tts.run_tts = counted_run_tts

    await asyncio.to_thread(tts.warmup)
    collector.t0 = time.monotonic()
    print(f"t0. engine warm ({len(calls)} prior calls, expected 0)")

    worker = PipelineWorker(Pipeline([pumper, guard, tts, collector]), name="tts-smoke")
    runner = WorkerRunner()
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    await asyncio.sleep(1.5)

    print("t1. pushing: '[emotion:amused]Ha ha. Great work. All tests are green.'")
    calls.clear()
    pumper.say("[emotion:amused]Ha ha. Great work. All tests are green.")
    await asyncio.sleep(12)
    for text, t in calls:
        print(f"    run_tts<'{text[:40]}'> at +{t - collector.t0:.2f}s")
    print(
        f"collector: chunks={collector.audio_chunks} "
        f"first_audio=+{(collector.first_t or 0) - collector.t0:.2f}s "
        f"last_audio=+{(collector.last_t or 0) - collector.t0:.2f}s"
    )
    text_pushes = [(n, t) for n, t in collector.pushes if n == "TextFrame"]

    if collector.audio_chunks > 0:
        print("t2. interrupt mid-stream; the pump must free the lock and the "
              "next segment must still speak")
        calls.clear()
        t2 = time.monotonic() - collector.t0
        pumper.say("[emotion:neutral]This is a long utterance meant to be "
                   "interrupted by the barge-in path of the voice pipeline now.",
                   interrupt=True)
        await asyncio.sleep(1.3)
        pumper.say("[emotion:neutral]Quick check that the voice still works.")
        await asyncio.sleep(14)
        for text, t in calls:
            print(f"    run_tts<'{text[:40]}'> at +{t - collector.t0:.2f}s")
        print(f"    total chunks now: {collector.audio_chunks}")

    print("\n--- taps seen by the collector ---")
    for name, t in collector.pushes[:30]:
        print(f"    +{t:5.2f}s  {name}")
    print(f"totals: run_tts calls={len(calls)} chunks={collector.audio_chunks}")
    await runner.cancel("tts-smoke harness done")
    await asyncio.gather(run, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
