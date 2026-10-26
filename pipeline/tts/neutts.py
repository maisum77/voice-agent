"""NeuTTS Air voice engine (plan section 4.5 / phase 4).

Zero-shot cloning for the emotion bank: each delivery in the bank is one
reference clip, and the engine speaks new text in that voice. Three facts
about the upstream package shaped this wrapper:

- the GGUF backbone and the ONNX codec decoder both accept plain file
  paths, so a pinned install never touches the network at runtime;
- ``encode_reference`` runs the 2.5 GB torch codec, so reference codes are
  pre-encoded at build time (tools/encode_voice_bank.py) and loaded from
  disk. The runtime voice path stays CPU-light: ~0.5 GB GGUF + a 300 MB
  ONNX decoder, no safetensors voice model in RAM;
- ``infer_stream`` yields ~0.5 s chunks (25 codec frames of 20 ms), so
  playback can start well inside the 0.45 s first-chunk budget.

Fail-loud policy (defect D5): missing weights, missing reference codes or
a decode failure raise with the fix in the message. The voice path never
silently downgrades to another engine.
"""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np

from pipeline.tts.qwen3 import TTSEngine

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BACKBONE = ROOT / "models/neutts-air/neutts-air-Q4_0.gguf"
DEFAULT_CODEC = ROOT / "models/neucodec-onnx-decoder-int8/model.onnx"
SAMPLE_RATE = 24000

# One generation pass per utterance chunk. Evidence (audition gate): single
# passes degrade after ~17-20 s of continuous audio (rms collapse, whisper
# hears silence), short passes round-trip cleanly. 24 words ~= 10 s max.
STREAM_CHUNK_WORDS = 24

# A pass whose decode degenerates speaks ~0.5 s chunks; ≥ 5 consecutive
# chunks (2.5 s) below this energy means the model is drifting in a silent
# branch instead of speaking (A/B measured: temp 0.5 stalls or blasts a
# full max_context of silence; temp 1.0 stalls occasionally). The pass is
# cut loudly, not silently, and the caller may re-render.
SILENCE_RUN_CHUNKS = 5
SILENCE_CHUNK_RMS = 0.006

# Decode defaults are locked by the audition gate A/B (18 fixed replies,
# seed 1234): temperature 1.0 / top_k 30. temperature 0.5 never emits
# <|SPEECH_GENERATION_END|> reliably — passes either stall or run the full
# max_context as silence — while top_k 30 beats 50 on round-trip WER
# (16.8% -> 11.7% before the bank fix; 3.2% after) and truncations (4 -> 0).
# Keep defaults in sync with bench/audition.py's pinned golden run.


def speech_chunks(text: str, limit: int = STREAM_CHUNK_WORDS) -> list[str]:
    """Split long speech into utterance-bounded stream chunks.

    Splits on sentence boundaries first, accumulating sentences up to
    ``limit`` words; a single over-long sentence gets further split on
    commas/semicolons so no pass exceeds the bound (the left half keeps
    its punctuation).
    """
    text = (text or "").strip()
    if not text:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    # sentences longer than the bound itself: split on clause punctuation
    bounded: list[str] = []
    for sent in sentences:
        if len(sent.split()) <= limit:
            bounded.append(sent)
            continue
        clause = ""
        clause_words = 0
        for piece in re.split(r"(?<=[,;:])\s+", sent):
            pw = len(piece.split())
            if clause and clause_words + pw > limit:
                bounded.append(clause)
                clause, clause_words = piece, pw
            else:
                clause = f"{clause} {piece}".strip()
                clause_words += pw
        if clause:
            bounded.append(clause)
    chunks, buf, buf_words = [], "", 0
    for sent in bounded:
        w = len(sent.split())
        if buf and buf_words + w > limit:
            chunks.append(buf)
            buf, buf_words = sent, w
        else:
            buf = f"{buf} {sent}".strip()
            buf_words += w
    if buf:
        chunks.append(buf)
    return chunks


class NeuTtsAirEngine(TTSEngine):
    """NeuTTS Air (Q4 GGUF backbone) with decode-only ONNX codec."""

    name = "neutts-air"
    sample_rate = SAMPLE_RATE

    def __init__(self, backbone: Optional[Path] = DEFAULT_BACKBONE,
                 codec: Optional[Path] = DEFAULT_CODEC,
                 temperature: float = 1.0, top_k: int = 30,
                 seed: Optional[int] = None,
                 language: str = "en-us"):
        try:
            from neutts import NeuTTS
        except ImportError as exc:
            raise RuntimeError(
                f"package neutts not installed ({exc}). Install with:\n"
                "    .venv/bin/pip install neutts llama-cpp-python"
            ) from exc

        backbone, codec = Path(backbone), Path(codec)
        if not backbone.exists():
            raise RuntimeError(
                f"NeuTTS backbone missing: {backbone}\n"
                "    fetch it with: make fetch TARGETS=tts_neutts_air"
            )
        if not codec.exists():
            raise RuntimeError(
                f"NeuCodec ONNX decoder missing: {codec}\n"
                "    fetch it with: make fetch TARGETS=tts_neucodec_decoder"
            )

        self._model = NeuTTS(
            backbone_repo=str(backbone),
            backbone_device="cpu",
            codec_repo=str(codec),
            codec_device="cpu",
            seed=seed,
            # Air is a phonemes-input model ("Convert the text to speech");
            # a local path bypasses upstream's language lookup, so the
            # eSpeak language code is passed through explicitly.
            language=language,
        )
        self.language = str(language)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self._codes: dict[str, np.ndarray] = {}
        # llama.cpp contexts are single-threaded; the TTS worker is one
        # thread, but nothing else may drive the backbone concurrently.
        self._lock = threading.Lock()

    # -- reference codes ---------------------------------------------------
    def _load_codes(self, ref_audio: Union[str, Path]) -> np.ndarray:
        """Pre-encoded bank codes, looked up next to the clip."""
        key = str(Path(ref_audio))
        cached = self._codes.get(key)
        if cached is not None:
            return cached
        clip = Path(key)
        codes_path = clip.parent / "codes" / f"{clip.stem}.npy"
        if not codes_path.exists():
            raise RuntimeError(
                f"reference codes missing: {codes_path}\n"
                "the runtime never loads the torch codec, so bank codes are\n"
                "pre-encoded once: .venv/bin/python tools/encode_voice_bank.py"
            )
        codes = np.load(codes_path)
        if codes.ndim != 1 or codes.size == 0:
            raise RuntimeError(
                f"invalid reference codes in {codes_path}: shape {codes.shape}"
            )
        self._codes[key] = codes
        return codes

    def encode_reference(self, ref_audio) -> np.ndarray:
        """One-off encoding for an ad-hoc clip (needs the torch codec)."""
        codes = self._model.encode_reference(str(ref_audio))
        arr = np.asarray(
            codes.detach().cpu() if hasattr(codes, "detach") else codes
        ).reshape(-1).astype(np.int64)
        return arr

    # -- synthesis -------------------------------------------------------
    def _acquire(self) -> None:
        """Take the engine lock, bounded: a wedged stream fails loud (D5)."""
        if not self._lock.acquire(timeout=30.0):
            raise RuntimeError(
                "NeuTTS engine lock unavailable for 30 s: an earlier stream "
                "never released it (the segment pump must close on stop)"
            )

    def synth(self, text: str, ref_audio, ref_text: str) -> tuple[np.ndarray, int]:
        text = (text or "").strip()
        if not text:
            raise RuntimeError("NeuTTS asked to synthesise empty text")
        codes = self._load_codes(ref_audio)
        wavs: list[np.ndarray] = []
        self._acquire()
        try:
            for part in speech_chunks(text):
                wav = self._model.infer(
                    text=part,
                    ref_codes=codes,
                    ref_text=ref_text,
                    temperature=self.temperature,
                    top_k=self.top_k,
                )
                wavs.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        finally:
            self._lock.release()
        audio = np.concatenate(wavs)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise RuntimeError("NeuTTS produced empty or non-finite audio")
        return audio, SAMPLE_RATE

    def stream(self, text: str, ref_audio, ref_text: str) -> Generator[np.ndarray, None, None]:
        """Yield ~0.5 s float32 chunks at 24 kHz as they are decoded."""
        text = (text or "").strip()
        if not text:
            raise RuntimeError("NeuTTS asked to synthesise empty text")
        codes = self._load_codes(ref_audio)
        self._acquire()
        try:
            for part in speech_chunks(text):
                silent_run = 0
                emitted = 0
                for chunk in self._model.infer_stream(
                    text=part,
                    ref_codes=codes,
                    ref_text=ref_text,
                    temperature=self.temperature,
                    top_k=self.top_k,
                ):
                    audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    if audio.size == 0 or not np.isfinite(audio).all():
                        raise RuntimeError(
                            "NeuTTS streamed an empty or non-finite audio chunk"
                        )
                    if np.sqrt(np.mean(audio ** 2)) < SILENCE_CHUNK_RMS:
                        silent_run += 1
                        if silent_run >= SILENCE_RUN_CHUNKS:
                            # A stuck pass: the decode drifted into a
                            # silent branch. Cut here (streaming cannot
                            # be rewound) and say so, out loud.
                            print(
                                f"neutts: pass cut after {silent_run} silent "
                                f"chunks (~2.5 s): '{part[:60]}...'",
                                file=sys.stderr,
                            )
                            break
                    else:
                        silent_run = 0
                    emitted += 1
                    yield audio
        finally:
            # Every exit path (exhaustion, close, GeneratorExit from the
            # pump's stop close) must release the engine lock.
            self._lock.release()

    def close(self) -> None:
        self._codes.clear()
        self._model = None  # release the llama.cpp context
