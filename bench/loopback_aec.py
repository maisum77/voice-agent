"""Phase-1 gate: the agent must never transcribe its own playback.

The agent plays a clip from the voice bank while the mic path is watched.
If echo cancellation works, the agent's own voice is subtracted before the
VAD ever sees it, so no speech frames appear while it is talking. Without
AEC the clip registers as speech - exactly the D6 self-conversation bug.

Linux target: point --input-device at aec_source after running
tools/setup_pipewire_aec.sh. On a dev box without AEC the bench is
expected to fail; that is the diagnosis, not a false alarm.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import sounddevice as sd  # noqa: E402


def resolve_device(spec: str | None, kind: str) -> int | None:
    if spec is None or str(spec).isdigit():
        return int(spec) if spec else None
    query = spec.lower()
    for i, d in enumerate(sd.query_devices()):
        if (kind == "input" and d["max_input_channels"] > 0) or \
           (kind == "output" and d["max_output_channels"] > 0):
            if query in d["name"].lower():
                return i
    print(f"device {spec!r} not found; using system default", file=sys.stderr)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, default=ROOT / "models/voice/bank")
    ap.add_argument("--clip", default="neutral", help="voice-bank clip name to play")
    ap.add_argument("--input-device", default=None)
    ap.add_argument("--output-device", default=None)
    ap.add_argument("--plays", type=int, default=2)
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--ramp-ms", type=int, default=300,
                    help="ignore this window at each play start (writers/media latency)")
    args = ap.parse_args()

    from pipeline.realtime.vad import SileroVAD
    from pipeline.realtime.audio_io import AudioPlayer, MicCapture

    clip_path = args.bank / f"{args.clip}.wav"
    if not clip_path.exists():
        print(f"clip missing: {clip_path}", file=sys.stderr)
        return 1
    audio, sr = sf.read(str(clip_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    print(f"clip: {clip_path.name} ({len(audio) / sr:.1f}s @ {sr} Hz)")

    in_dev = resolve_device(args.input_device, "input")
    in_name = args.input_device or "default"
    if in_dev is not None:
        in_name = sd.query_devices(in_dev)["name"]
    print(f"capture: {in_name}")

    out_dev = resolve_device(args.output_device, "output")
    player = AudioPlayer(sample_rate=int(sr), device=out_dev)
    vad = SileroVAD(threshold=args.vad_threshold)
    player.start()

    stats = {"frames": 0, "speech_frames": 0, "worst_run": 0, "run": 0}
    playing = {"until": time.monotonic()}
    ramp_until = {"t": 0.0}

    def on_audio(chunk: np.ndarray) -> None:
        now = time.monotonic()
        if now > playing["until"]:
            return
        if now < ramp_until["t"]:
            return
        try:
            speech = bool(vad.is_speech(chunk, 16000))
        except Exception:
            speech = False
        stats["frames"] += 1
        stats["speech_frames"] += int(speech)
        stats["run"] = stats["run"] + 1 if speech else 0
        stats["worst_run"] = max(stats["worst_run"], stats["run"])

    mic = MicCapture(sample_rate=16000, block_size=512, callback=on_audio,
                     device=in_dev)
    mic.start()
    n_plays = max(1, args.plays)
    padding = 0.5
    for i in range(n_plays):
        playing["until"] = time.monotonic() + len(audio) / sr + padding
        ramp_until["t"] = time.monotonic() + args.ramp_ms / 1000
        player.play(audio)
        print(f"play {i + 1}/{n_plays}...", end=" ", flush=True)
        time.sleep(len(audio) / sr + padding)
        print("done")
    mic.stop()
    player.stop()
    vad.reset()

    frames, speech, worst = stats["frames"], stats["speech_frames"], stats["worst_run"]
    rate = speech / frames if frames else 0.0
    print(f"\nframes during playback: {frames}")
    print(f"speech frames detected: {speech} ({rate * 100:.2f}%), longest run {worst}")
    gate = frames > 0 and speech == 0
    if gate:
        print("PASS: the agent's own voice never entered the VAD path.")
        return 0
    print("FAIL: the mic heard the agent's own playback (no effective AEC on "
          "the capture path). On the Linux target this is D6; run "
          "tools/setup_pipewire_aec.sh and capture from aec_source.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
