"""STT swap gate (plan phase 2): transcription WER and finalise latency.

The gate says a stage is done, not that an opinion approves it:

    word error rate on the 50-utterance set   pass <= 8%
    stt finalise p95                          pass <= 0.4 s

The 50-utterance set (bench/audio/prompts50.json) is synthesised and
played through the same capture path the agent uses, or transcribed from a
directory of pre-recorded wavs. Reference text is the utterance itself.

Engines for synthesising the set:
    say     macOS `say` - a dev substitute that bypasses the agent voice;
            the real gate runs through playback on the Linux target
    none    --audio-dir of pre-recorded wav files (the target gate path)

Usage:
    python bench/stt_wer.py --prompts bench/audio/prompts50.json --engine say
    python bench/stt_wer.py --audio-dir bench/stt_set --engine none
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from latency import werr  # noqa: E402
from pipeline.realtime.stt import make_stt  # noqa: E402

FINALISE_BUDGET_S = 0.4
WER_BUDGET = 0.08


def load_prompts(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("prompts", [])
    texts = []
    for r in rows:
        text = r["user"] if isinstance(r, dict) else str(r)
        text = " ".join(text.split())  # the spoken form is the reference
        if text:
            texts.append(text)
    return texts


def synthesise_say(text: str, out: Path) -> Path:
    """macOS `say` renders the utterance; converted to 16 kHz mono wav."""
    if out.exists():
        return out
    subprocess.run(
        ["say", "-o", str(out) + ".aiff", text],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    audio, sr = sf.read(str(out) + ".aiff", dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import soxr

        audio = soxr.resample(audio, sr, 16000).astype("float32")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, 16000)
    aiff = Path(str(out) + ".aiff")
    if aiff.exists():
        aiff.unlink()  # keep only flat wavs
    return out


def synthesised_set(texts: list[str], engine: str, out_dir: Path) -> list[tuple[str, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, text in enumerate(texts):
        wav = out_dir / f"{i:03d}.wav"
        if engine == "say":
            if sys.platform != "darwin":
                raise SystemExit("--engine say is darwin-only; use --engine none --audio-dir")
            wav = synthesise_say(text, wav)
        else:
            raise SystemExit(f"unknown synthesis engine {engine!r}")
        items.append((text, wav))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", type=Path, default=ROOT / "bench/audio/prompts50.json")
    ap.add_argument("--backend", default="auto", help="STT backend (see make_stt)")
    ap.add_argument("--stt-model", default=None)
    ap.add_argument("--engine", default="say", choices=["say"], help="set builder")
    ap.add_argument("--audio-dir", type=Path, default=None,
                    help="pre-synthesised 16 kHz wavs: 000.wav (ref: line i of --refs)")
    ap.add_argument("--refs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "bench/stt_wer")
    ap.add_argument("--keep", action="store_true", help="write wavs under --out/audio")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.audio_dir is not None:
        wavs = sorted(args.audio_dir.glob("*.wav"))
        rows = []
        for wav in wavs:
            ref_file = args.refs or (wav.parent / "text.txt")
            text = _lookup_ref(wav.name, ref_file)
            if text is None:
                print(f"no reference for {wav.name}; add {ref_file} lines by index", file=sys.stderr)
                return 1
            rows.append((text, wav))
    else:
        texts = load_prompts(args.prompts)
        if len(texts) < 50:
            print(f"warning: set has {len(texts)} utterances (gate expects 50)", file=sys.stderr)
        rows = synthesised_set(texts, args.engine, args.out / "audio")

    print(f"loading STT ({args.backend}{', model ' + args.stt_model if args.stt_model else ''})...")
    stt = make_stt(args.backend, model=args.stt_model, device="cpu")
    print(f"engine: {type(stt).__name__} ({getattr(stt, 'model_size', getattr(stt, 'model', '?'))})")

    results = []
    n_fails = 0
    wer_num = wer_den = 0
    times = []
    for i, (ref, wav) in enumerate(rows):
        audio, sr = sf.read(str(wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        t0 = time.monotonic()
        hyp = stt.transcribe(audio, sr)
        dt = time.monotonic() - t0
        wer = werr(ref, hyp)
        ref_words = max(1, len(ref.split()))
        wer_num += wer * ref_words  # werr() is per-sentence normalised
        wer_den += ref_words
        times.append(dt)
        results.append(
            {"i": i, "ref": ref, "hyp": hyp, "wer": round(wer, 4),
             "finalise_s": round(dt, 3)}
        )
        flag = "  <-- above budget" if wer > WER_BUDGET else ""
        if wer > WER_BUDGET:
            n_fails += 1
        if not args.json:
            print(f"  [{i + 1:02d}/{len(rows)}] wer={wer:.2f} {dt * 1000:.0f}ms "
                  f"ref={ref[:48]!r}")
            if flag:
                print(f"      hyp={hyp!r}{flag}")

    report = {
        "engine": type(stt).__name__,
        "backend_arg": args.backend,
        "ref_engine": args.engine,
        "utterances": len(rows),
        "wer_overall": round(wer_num / wer_den, 4) if wer_den else None,
        "wer_budget": WER_BUDGET,
        "wer_utterances_above_budget": n_fails,
        "finalise_s": {
            "p50": round(statistics.median(times), 3) if times else None,
            "p95": round(sorted(times)[int(0.95 * (len(times) - 1))], 3) if times else None,
            "budget": FINALISE_BUDGET_S,
        },
        "results": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.json:
        print(f"\nWER overall: {report['wer_overall']} (pass <= {WER_BUDGET})")
        print(f"finalise p50: {report['finalise_s']['p50']}s "
              f"p95: {report['finalise_s']['p95']}s (pass <= {FINALISE_BUDGET_S}s)")
        print(f"-> {args.out / 'manifest.json'}")
    else:
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    wer = report["wer_overall"]
    p95 = report["finalise_s"]["p95"]
    ok = (wer is not None and wer <= WER_BUDGET) and (
        p95 is not None and p95 <= FINALISE_BUDGET_S
    )
    return 0 if ok else 1


def _lookup_ref(name: str, refs_path: Path) -> str | None:
    if not refs_path.exists():
        return None
    idx = int(Path(name).stem.split("_")[-1])
    lines = [l.strip() for l in refs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[idx] if idx < len(lines) else None


if __name__ == "__main__":
    raise SystemExit(main())
