"""Latency event log for the realtime voice pipeline (plan chapter 9).

The benchmark harness is a thin event logger, not a framework. Every pipeline
stage emits a JSONL record with a monotonic timestamp; analysis is a small
script over the session file.

Events emitted by the realtime loop:

    vad_end          end of user speech; utterance handed to the pipeline
    turn_complete   turn classification result (semantic detector in the new stack)
    stt_final        transcribed text ready
    llm_first_token first token of the reply
    first_sentence  first complete sentence handed to TTS
    tts_first_chunk first audio chunk synthesised
    playback_start  audio handed to the player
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
    "llm_first_token",
    "first_sentence",
    "tts_first_chunk",
    "playback_start",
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
