#!/usr/bin/env python3
"""Run the phase-5 agent loop live: a real microphone and speaker.

This is the same pipeline the gate harness measures (pipeline/rt/agent.py):
Silero VAD with a 0.2 s stop window, Smart Turn v3 on the utterance,
pinned Moonshine base STT, an OpenAI-compatible local brain, the
streaming serious-mode guard and the phase-4 NeuTTS Air voice. The
synthetic bench mic becomes pipecat's LocalAudioTransport (PyAudio).

    make serve-llm               # llama-server with the shipped GGUF
    make agent                   # or: .venv/bin/python tools/agent_loop.py
    .venv/bin/python tools/agent_loop.py --mic 2 --speaker 3
    .venv/bin/python tools/agent_loop.py --list-devices

Ctrl-C stops the session cleanly. Everything is fail-loud (D5): an
unreachable brain, a wrong device index or an interrupted start raises
with the fix in the message, never a silent half-session.

Dev-box note (README deltas): the brain behind --brain-url is whatever is
serving it - here llama-server with the Q6_K GGUF (mlx_lm remains the
development fallback); the phase-7 Linux acceptance re-gates the numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_BRAIN_URL = "http://127.0.0.1:8080/v1"
DEFAULT_SYSTEM_PROMPT = (ROOT / "data/persona/system_prompt.txt").read_text()


def _pyaudio():
    try:
        import pyaudio
    except ModuleNotFoundError as exc:  # fail loud with the fix
        raise RuntimeError(
            "pyaudio is missing - install the local transport extra:\n"
            "    .venv/bin/pip install pyaudio   "
            "(macOS: brew install portaudio first)"
        ) from exc
    return pyaudio


def list_devices() -> dict[int, dict]:
    """Dump the PyAudio device table (the --list-devices readout)."""
    pyaudio = _pyaudio()
    pa = pyaudio.PyAudio()
    try:
        out: dict[int, dict] = {}
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            out[i] = info
        return out
    finally:
        pa.terminate()


def pick_devices(args) -> tuple[int | None, int | None]:
    """Validate --mic/--speaker against the device table (fail loud)."""
    devices = list_devices()
    if args.mic is None and args.speaker is None:
        return None, None  # system defaults
    for label, want in (("mic", args.mic), ("speaker", args.speaker)):
        if want is None:
            continue
        info = devices.get(want)
        if info is None:
            table = "\n".join(
                f"  {i:>3}: {d['name']}  (in {d['maxInputChannels']}, "
                f"out {d['maxOutputChannels']})"
                for i, d in devices.items()
            )
            raise RuntimeError(
                f"no audio device with index {want} for --{label}"
                f" - available:\n{table}"
            )
        if label == "mic" and info["maxInputChannels"] < 1:
            raise RuntimeError(f"device {want} has no input channels (mic?)")
        if label == "speaker" and info["maxOutputChannels"] < 1:
            raise RuntimeError(f"device {want} has no output channels (speaker?)")
    return args.mic, args.speaker


def health_check(base_url: str, want: str) -> str:
    """The brain must be up and know the model; fail loud with the fix."""
    import requests

    try:
        r = requests.get(f"{base_url.rstrip('/')}/models", timeout=5)
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
    except Exception as exc:
        raise RuntimeError(
            f"brain not reachable at {base_url} ({exc.__class__.__name__}: {exc})"
            "\nstart it with:"
            "\n    make serve-llm    # llama-server with the shipped Q6_K GGUF"
            "\n    make serve-mlx    # dev fallback: mlx_lm on the merged checkpoint"
        ) from exc
    if want == "auto":
        if not ids:
            raise RuntimeError(f"brain up but served no models at {base_url}")
        return ids[0]
    if want not in ids:
        raise RuntimeError(
            f"brain does not serve {want!r}; it serves: {ids or '(nothing)'}"
        )
    return want


async def run(args) -> int:
    from pipecat.pipeline.task import PipelineWorker
    from pipecat.transports.local.audio import (
        LocalAudioTransport,
        LocalAudioTransportParams,
    )
    from pipecat.workers.runner import WorkerRunner

    from pipeline.rt.agent import build_pipeline
    from pipeline.rt.neutts_service import NeuttsAirService

    brain_model = health_check(args.brain_url, args.brain_model)
    print(f"brain up: {brain_model} at {args.brain_url}", flush=True)

    mic_idx, spk_idx = pick_devices(args)
    devices = list_devices()
    mic_name = devices[mic_idx]["name"] if mic_idx is not None else "default input"
    spk_name = devices[spk_idx]["name"] if spk_idx is not None else "default output"
    print(f"  mic:     {mic_idx if mic_idx is not None else '(default)'} {mic_name}")
    print(f"  speaker: {spk_idx if spk_idx is not None else '(default)'} {spk_name}")

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            input_device_index=mic_idx,
            output_device_index=spk_idx,
        )
    )

    print("loading local weights (Moonshine base, NeuTTS Air voice) ...", flush=True)
    t0 = time.monotonic()
    tts = NeuttsAirService()
    await asyncio.to_thread(tts.warmup)
    print(f"  voice warm in {time.monotonic() - t0:.1f}s", flush=True)

    # STT backend selection
    if args.stt_backend == "faster-whisper":
        from pipeline.rt.faster_whisper_stt import FasterWhisperSTT
        stt = FasterWhisperSTT(
            model=args.stt_model,
            language=args.stt_language,
            beam_size=args.stt_beam_size,
            temperature=args.stt_temperature,
        )
        print(f"  STT: faster-whisper {args.stt_model} ({args.stt_language})")
    else:
        stt = None  # build_pipeline defaults to MoonshineSTT
        print("  STT: Moonshine base (English only)")

    pipeline, context, user_agg, guard, bot_agg = build_pipeline(
        transport=transport,
        brain_base_url=args.brain_url,
        brain_model=brain_model,
        system_prompt=args.system_prompt,
        tts=tts,
        stt=stt,
        echo_gate=args.echo_gate,
        echo_margin=args.echo_margin,
    )

    observers = []
    if args.verbose:
        from pathlib import Path as _P
        from pipeline.rt.probes import EventTap

        tap = EventTap(_P("/dev/null"), llm_from=guard)
        observers.append(tap)

        async def _print_events():
            while True:
                row = await tap._q.get()
                ev = row.get("event")
                if ev == "stt_final":
                    print(f"\nYou: {row.get('text','')}", flush=True)
                elif ev == "reply_end":
                    print(f"Agent: {row.get('text','')}\n", flush=True)

        printer = asyncio.create_task(_print_events())
    else:
        printer = None

    worker = PipelineWorker(pipeline, observers=observers, name="agent-live")
    runner = WorkerRunner()
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run(), name="agent-runner")

    # Fail loud if the pipeline task dies while we wait (D5): cancel the
    # idle wait and re-raise its result instead of sitting through it.
    idle = asyncio.create_task(asyncio.sleep(float("inf")))

    def _runner_exited(_task):
        if not idle.done():
            idle.cancel()

    run_task.add_done_callback(_runner_exited)

    print("\nsession live - speak; Ctrl-C stops\n", flush=True)
    try:
        await idle
    except asyncio.CancelledError:
        pass
    finally:
        if printer is not None and not printer.done():
            printer.cancel()
            await asyncio.gather(printer, return_exceptions=True)
        if not idle.done():
            idle.cancel()
        if run_task.done():
            exc = run_task.exception()
            if exc is not None:
                raise exc
        else:
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
    print("session stopped", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brain-url", default=DEFAULT_BRAIN_URL)
    ap.add_argument("--brain-model", default="auto",
                    help="'auto' takes the served model's id, or the exact name")
    ap.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--mic", type=int, default=None,
                    help="PyAudio input device index (default: system default)")
    ap.add_argument("--speaker", type=int, default=None,
                    help="PyAudio output device index (default: system default)")
    ap.add_argument("--stt-backend", default="moonshine",
                    choices=("moonshine", "faster-whisper"),
                    help="STT backend: moonshine (English only, local ONNX) "
                         "or faster-whisper (multilingual, incl. Urdu/Hindi)")
    ap.add_argument("--stt-model", default="distil-large-v3",
                    help="STT model (faster-whisper: distil-large-v3 multilingual, "
                         "moonshine: ignored)")
    ap.add_argument("--stt-language", default="auto",
                    help="STT language: en, ur, hi, or auto for detection")
    ap.add_argument("--stt-beam-size", type=int, default=5,
                    help="faster-whisper beam size")
    ap.add_argument("--stt-temperature", type=float, default=0.2,
                    help="faster-whisper temperature")
    ap.add_argument("--no-echo-gate", dest="echo_gate", action="store_false",
                    help="Disable the self-echo gate (bot hears itself through the mic)")
    ap.set_defaults(echo_gate=True)
    ap.add_argument("--echo-margin", type=float, default=2.4,
                    help="Mic must beat margin x the bot's own echo level to barge in")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--verbose", action="store_true",
                    help="print transcripts and replies to the console")
    args = ap.parse_args()

    if args.list_devices:
        for i, d in list_devices().items():
            print(f"{i:>3}: {d['name']}  (in {d['maxInputChannels']}, "
                  f"out {d['maxOutputChannels']})")
        return 0

    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\ninterrupted - session stopped", flush=True)
        return 0
    except BaseException as exc:
        print(f"FAIL: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
