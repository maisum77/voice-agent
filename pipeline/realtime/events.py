"""Latency event log for the realtime voice pipeline (plan chapter 9).

The benchmark harness is a thin event logger, not a framework. Every pipeline
stage emits a JSONL record with a monotonic timestamp; analysis is a small
script over the session file.

Events emitted by the realtime loop:

    vad_end          end of user speech; utterance handed to the pipeline
    turn_complete   turn classification result (semantic detector in the new stack)
    stt_final        transcribed text ready
    turn_level       reply-length level and the token budget code enforced
    llm_first_token first token of the reply
    first_sentence  first complete sentence handed to TTS
    speech_chunk     one complete sentence queued for synthesis
    tts_first_chunk first audio chunk synthesised
    playback_start  audio handed to the player
    barge_cut        playback stopped (the stop signal has already dispatched)
    barge_in         what the interruption turned out to be, after STT
    turn_resume      a stored draft was replayed instead of regenerating
    reply_end        the spoken turn ended: words heard, draft kept, interrupted
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional


EVENT_NAMES = (
    "vad_end",
    "turn_complete",
    "stt_final",
    "turn_level",
    "llm_first_token",
    "first_sentence",
    "speech_chunk",
    "tts_first_chunk",
    "playback_start",
    "barge_cut",
    "barge_in",
    "turn_resume",
    "reply_end",
)


class PipelineEventLog:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self._fh = None
        self._seq = 0

    def open(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def emit(self, event: str, **fields) -> dict:
        rec: dict = {"event": event, "t": time.monotonic(), "seq": self._seq}
        rec.update(fields)
        self._seq += 1
        if self._fh is not None:
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()
        return rec

    def __enter__(self) -> "PipelineEventLog":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()


_DEFAULT_LOG = PipelineEventLog()


def emit(event: str, **fields) -> dict:
    return _DEFAULT_LOG.emit(event, **fields)
