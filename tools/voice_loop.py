#!/usr/bin/env python3
"""Real-time voice loop CLI.

Example:
    .venv/bin/python tools/voice_loop.py --interactive
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.os_integration import VoiceAgent, DEFAULT_BASE, DEFAULT_ADAPTER, DEFAULT_TTS_MODEL, SYSTEM_PROMPT
from pipeline.realtime.stt import make_stt
from pipeline.realtime.voice_loop import VoiceLoop


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tts-model", type=Path, default=DEFAULT_TTS_MODEL)
    ap.add_argument("--tts-device", default="cpu")
    ap.add_argument("--tts-dtype", default="float32")
    ap.add_argument("--tts-engine", default="auto",
                    choices=["auto", "neutts", "qwen3"])
    ap.add_argument("--stt-backend", default="auto")
    ap.add_argument("--stt-model", default="base",
                    help="STT model: base/tiny (moonshine, English only), or distil-large-v3 (multilingual, 99 langs)")
    ap.add_argument("--stt-device", default="cpu")
    ap.add_argument("--stt-language", default="auto",
                    help="STT language: en, ur, hi, or auto for language detection")
    ap.add_argument("--stt-beam-size", type=int, default=5,
                    help="Whisper beam size (higher = more accurate, slower)")
    ap.add_argument("--stt-temperature", type=float, default=0.2,
                    help="Whisper temperature (0.0 = greedy, higher = more varied)")
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--silence-ms", type=int, default=1200)
    ap.add_argument("--min-utterance-ms", type=int, default=500)
    ap.add_argument("--max-utterance-ms", type=int, default=12000)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--interactive", action="store_true",
                    help="Run interactively (default behavior)")
    ap.add_argument("--no-backchannel", dest="backchannel", action="store_false",
                    help="Disable active-listening cues (mm-hmm, yeah, …)")
    ap.set_defaults(backchannel=True)
    ap.add_argument("--cue-cooldown-s", type=float, default=4.0,
                    help="Minimum seconds between any two listening cues")
    ap.add_argument("--cue-volume", type=float, default=0.7,
                    help="Cue playback volume (0-1; it is a murmur, not a reply)")
    ap.add_argument("--cue-phrases", default=None,
                    help="Comma-separated cue pool, e.g. 'Mm-hmm.,Yeah yeah.,Okay.'")
    ap.add_argument("--filler-delay-ms", type=int, default=450,
                    help="Play one pre-reply cue if the first token has not landed in this many ms")
    ap.add_argument("--input-device", type=int, default=None)
    ap.add_argument("--output-device", type=int, default=None)
    ap.add_argument("--llm-base-url", default=None,
                    help="llama-server OpenAI-compatible endpoint (phase 3). "
                         "Example: http://127.0.0.1:8080/v1. Win: "
                         "tools/serve_llm.py starts the server.")
    ap.add_argument("--llm-model", default="qwen35-2b-emotion")
    args = ap.parse_args()

    llm = None
    if args.llm_base_url:
        from pipeline.realtime.llm_server import LlamaServer

        llm = LlamaServer(base_url=args.llm_base_url, model=args.llm_model)
        print(f"[llm] server tier: {args.llm_base_url} / {args.llm_model}")

    if args.debug:
        import sounddevice as sd
        print("[devices]", sd.query_devices())
    agent = VoiceAgent(
        args.base, args.adapter, device=args.device, dtype=args.dtype,
        tts_model=args.tts_model, tts_device=args.tts_device, tts_dtype=args.tts_dtype,
        load_model=args.llm_base_url is None,
    )
    agent.setup_tts()

    system_prompt = SYSTEM_PROMPT.read_text(encoding="utf-8").strip() if SYSTEM_PROMPT.exists() else ""
    stt = make_stt(args.stt_backend, model=args.stt_model, device=args.stt_device,
                   language=args.stt_language, beam_size=args.stt_beam_size, temperature=args.stt_temperature)

    loop = VoiceLoop(
        agent=agent,
        system_prompt=system_prompt,
        stt=stt,
        stt_language=args.stt_language,
        vad_threshold=args.vad_threshold,
        silence_ms=args.silence_ms,
        min_utterance_ms=args.min_utterance_ms,
        max_utterance_ms=args.max_utterance_ms,
        debug=args.debug,
        input_device=args.input_device,
        output_device=args.output_device,
        backchannel=args.backchannel,
        cue_cooldown_s=args.cue_cooldown_s,
        cue_volume=args.cue_volume,
        cue_phrases=[p.strip() for p in args.cue_phrases.split(",") if p.strip()]
        if args.cue_phrases else None,
        filler_delay_ms=args.filler_delay_ms,
    )
    loop.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
