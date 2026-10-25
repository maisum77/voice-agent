"""Pre-flight: drive the NeuTTS Air stream end-to-end with dummy ref codes.

This exercises everything except the codec *encoder* (which needs the torch
codec weights): GGUF backbone phoneme prompt -> llama.cpp streaming decode
-> ONNX int8 codec decode -> chunked audio out. It times the first chunk
against the plan's 0.45 s budget and the full segment RTF.

The codes are synthetic (a repeating snippet pattern), so the *voice* is
meaningless here. It answers exactly one question: does the machinery
produce a plausible audio timeline inside budget?
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.tts.neutts import NeuTtsAirEngine  # noqa: E402


def main() -> int:
    print("loading engine...")
    t0 = time.monotonic()
    engine = NeuTtsAirEngine(seed=1234)
    print(f"engine ready in {time.monotonic() - t0:.1f}s")

    m = engine._model
    # ~4 s of voiced reference: codes are synthetic and repeating.
    ref_codes = [int(i % 3000) for i in range(200)]
    ref_text = "Right, let's get this sorted."
    text = "Right, let's get this sorted."

    t0 = time.monotonic()
    chunks, first_at = [], None
    for chunk in engine._model.infer_stream(
        text=text, ref_codes=ref_codes, ref_text=ref_text, temperature=1.0
    ):
        if first_at is None:
            first_at = time.monotonic() - t0
        chunks.append(chunk)
    total = time.monotonic() - t0

    import numpy as np
    audio = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
    speech_s = audio.size / 24000
    print(f"call 1 first chunk: {first_at:.2f}s   (budget 0.45s)")
    print(f"call 1 generated:  {speech_s:.2f}s of audio in {total:.2f}s -> "
          f"RTF {total / speech_s:.2f}")

    # Steady state: the repeated call tells cold start from decode speed.
    t0 = time.monotonic()
    chunks2, first_at2 = [], None
    for chunk in engine._model.infer_stream(
        text=text, ref_codes=ref_codes, ref_text=ref_text, temperature=1.0
    ):
        if first_at2 is None:
            first_at2 = time.monotonic() - t0
        chunks2.append(chunk)
    total2 = time.monotonic() - t0
    audio2 = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks2])
    speech2 = audio2.size / 24000
    print(f"call 2 first chunk: {first_at2:.2f}s")
    print(f"call 2 generated:  {speech2:.2f}s of audio in {total2:.2f}s -> "
          f"RTF {total2 / speech2:.2f}")

    print(f"peak: {float(np.max(np.abs(audio))):.4f}  rms: "
          f"{float(np.sqrt(np.mean(audio**2))):.4f}  finite: "
          f"{bool(np.isfinite(audio).all())}")
    ok = first_at is not None
    print("PASS: the machinery streams chunks." if ok else "FAIL: no chunks.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
