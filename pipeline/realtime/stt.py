"""Speech-to-text backends (free/open-source).

Engine tiers for English, CPU-only, 100% local (plan section 4.3):

    MoonshineSTT        Moonshine base ONNX (61 M) - primary transcriber.
                        Word-streaming capable engine, RTF ~0.05-0.1.
    MoonshineSTT tiny   Moonshine tiny ONNX (27 M) - the low-RAM tier on
                        constrained devices.
    FasterWhisperSTT    faster-whisper distil-small.en int8 - the fallback
                        for unusually noisy or accented audio, and the
                        engine the round-trip WER bench scores with.
    PyWhisperCppSTT     legacy local tiers, kept for coverage.
    OpenAIWhisperSTT

The resampler is mandatory: every conversion to 16 kHz goes through a real
resampler and *raises* on failure. The D5-class silent fallbacks (consuming
audio at the wrong rate) are banned from this codebase.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

MODEL_ROOT = Path("models/moonshine")
DISTIL_DIR = Path("models/stt/distil-small.en")
DISTIL_HUB = "distil-small.en"  # faster-whisper's Systran/faster-distil-whisper-small.en (English only)
DISTIL_LARGE_V3_HUB = "Systran/faster-distil-whisper-large-v3"  # multilingual: 99 languages incl. Urdu/Hindi, CTranslate2 format for faster-whisper

MOONSHINE_FILES = ("encoder_model.onnx", "decoder_model_merged.onnx")


def _to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr == 16000:
        return audio
    try:
        import soxr

        return soxr.resample(audio, sr, 16000).astype("float32")
    except ImportError:
        pass
    try:
        import librosa

        return librosa.resample(audio, orig_sr=sr, target_sr=16000).astype("float32")
    except Exception as exc:
        raise RuntimeError(f"mandatory resample {sr} -> 16000 failed: {exc}") from exc


def _moonshine_local_dir(name: str) -> Optional[Path]:
    root = MODEL_ROOT / name
    if all((root / f).exists() for f in MOONSHINE_FILES):
        return root
    return None


class STTBackend:
    def transcribe(self, audio: np.ndarray, sr: int = 16000, language: Optional[str] = None) -> str:
        raise NotImplementedError


class MoonshineSTT(STTBackend):
    """Moonshine ONNX transcriber (primary tier, plan section 4.3).

    Prefers the local ``models/moonshine/<name>`` directory so a pinned
    release never touches the network at runtime; falls back to the
    huggingface-hub download the ``moonshine_onnx`` package performs.
    """

    name = "moonshine"

    def __init__(self, model: str = "base", models_dir: Optional[Path] = None,
                 precision: str = "float"):
        from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

        model = (model or "base").split("/")[-1].lower()
        if model not in ("base", "tiny"):
            raise ValueError(f"unknown moonshine model {model!r} (use 'base' or 'tiny')")
        self.model_size = model
        if models_dir is None:
            models_dir = _moonshine_local_dir(model)
        if models_dir is not None:
            self.model = MoonshineOnnxModel(
                models_dir=str(models_dir), model_name=model, model_precision=precision,
            )
        else:
            self.model = MoonshineOnnxModel(
                model_name=f"moonshine/{model}", model_precision=precision,
            )
        self._tokenizer = load_tokenizer()

    def transcribe(self, audio, sr=16000, language=None):
        # Moonshine is English-only; language param accepted for interface compliance but ignored.
        audio = _to_16k(audio, sr)
        # Moonshine's supported range is 0.1 s - 64 s per call. Shorter
        # fragments carry no usable text; longer audio is a bug upstream
        # (max utterance is 12 s) and must fail loudly, not truncate.
        if audio.size < 1600:
            return ""
        if audio.size > 16000 * 64:
            raise RuntimeError(
                f"moonshine chunk too long: {audio.size / 16000:.1f}s > 64s"
            )
        try:
            tokens = self.model.generate(audio[None, ...].astype("float32"))
            text = self._tokenizer.decode_batch(tokens)[0]
        except Exception as exc:
            raise RuntimeError(f"moonshine transcription failed: {exc}") from exc
        return (text or "").strip()


class PyWhisperCppSTT(STTBackend):
    def __init__(self, model: str = "base", language: str = "en"):
        from pywhispercpp.model import Model

        self.model = Model(model)
        self.language = language

    def transcribe(self, audio, sr=16000, language=None):
        # Moonshine is English-only; language param accepted for interface compliance but ignored.
        audio = _to_16k(audio, sr)
        segments = self.model.transcribe(audio, language=self.language)
        return " ".join(getattr(s, "text", str(s)) for s in segments).strip()


class FasterWhisperSTT(STTBackend):
    def __init__(self, model: Optional[str] = None, device: str = "cpu",
                 compute_type: str = "int8", language: str = "auto",
                 beam_size: int = 5, temperature: float = 0.2):
        from faster_whisper import WhisperModel

        if model is None:
            # Offline-first: a pinned release ships the distil weights under
            # models/stt/distil-small.en; the hub id is the online fallback.
            model = str(DISTIL_DIR) if (DISTIL_DIR / "model.bin").exists() else DISTIL_HUB
        self.language = language
        self.beam_size = beam_size
        self.temperature = temperature
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio, sr=16000, language=None):
        audio = _to_16k(audio, sr)
        lang = language if language is not None else self.language
        if lang == "auto":
            lang = None  # faster-whisper: None triggers language detection
        segs, _ = self.model.transcribe(
            audio, language=lang, beam_size=self.beam_size,
            vad_filter=True, condition_on_previous_text=False,
            temperature=self.temperature,
        )
        return " ".join(s.text for s in segs).strip()


class OpenAIWhisperSTT(STTBackend):
    def __init__(self, model: str = "base", device: str = "cpu"):
        import whisper

        self.model = whisper.load_model(model, device=device)

    def transcribe(self, audio, sr=16000, language=None):
        # Moonshine is English-only; language param accepted for interface compliance but ignored.
        audio = _to_16k(audio, sr)
        res = self.model.transcribe(audio, language="en")
        return (res.get("text") or "").strip()


# Names that select the Moonshine tier when the backend is "auto". Anything
# else is treated as an explicit whisper model hint and skips Moonshine.
_MOONSHINE_SIZES = {"base", "tiny"}


def make_stt(backend: str = "auto", model: Optional[str] = None, device: str = "cpu",
                 language: str = "en", beam_size: int = 5, temperature: float = 0.2):
    """Build an STT backend.

    ``backend="auto"`` selects the best engine installed (Moonshine primary,
    faster-whisper distil fallback). An explicitly named backend or whisper
    model fails loud when unavailable instead of silently degrading.
    """
    backend = (backend or "auto").lower()
    hint = (model or "").strip().lower() or None

    if backend == "auto":
        if hint is None or hint in _MOONSHINE_SIZES:
            sizes = (hint,) if hint in _MOONSHINE_SIZES else ("base", "tiny")
            for size in sizes:  # primary tier first, low-RAM tier second
                try:
                    return MoonshineSTT(model=size)
                except Exception:
                    pass
            # De-escalation tier: the distil fallback stays behind the same
            # interface, never a silent downgrade below it.
            return FasterWhisperSTT(device=device, language=language, beam_size=beam_size, temperature=temperature)
        # A whisper model id was named explicitly: no downgrade, raise.
        if hint in ("distil-large-v3", "distil_large_v3"):
            hint = DISTIL_LARGE_V3_HUB
        return FasterWhisperSTT(model=hint, device=device, language=language, beam_size=beam_size, temperature=temperature)

    if backend == "moonshine":
        return MoonshineSTT(model=hint if hint in _MOONSHINE_SIZES else "base")
    if backend in ("faster-whisper", "faster_whisper"):
        if hint in ("distil-large-v3", "distil_large_v3"):
            hint = DISTIL_LARGE_V3_HUB
        return FasterWhisperSTT(model=hint or DISTIL_HUB, device=device, language=language, beam_size=beam_size, temperature=temperature)
    if backend == "pywhispercpp":
        return PyWhisperCppSTT(model=hint or "base")
    if backend in ("whisper", "openai-whisper"):
        return OpenAIWhisperSTT(model=hint or "base", device=device)
    raise RuntimeError(f"unknown STT backend {backend!r}")
