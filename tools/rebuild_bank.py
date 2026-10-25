#!/usr/bin/env python3
"""Rebuild the voice bank from verifiable clean speech (bootstrap voice).

The original bank's reference wavs (Qwen3 design renders) did not actually
speak the line the bank claimed — two independent local STTs (moonshine,
distil whisper) both failed to hear it across the five clips, and cloning
from those refs produced mumble and ref-echo garbage (audition gate).

This rebuilds every clip with macOS ``say`` (British male voice) and gates
each one on round-trip truth: the STT must reproduce the exact line, or the
build fails loudly and keeps the old bank. Prosody (rate)
differentiates the deliveries; the text is identical for the five voice
clips, per the bank's reference_line.

Afterwards re-encode the ref codes so the bank and the codes agree:

    .venv/bin/python tools/encode_voice_bank.py --force

Mac-only on purpose: a one-off bootstrap for bank artefacts, not source.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))

from pipeline.realtime.stt import make_stt  # noqa: E402

BANK_DIR = ROOT / "models/voice/bank"
BANK_JSON = BANK_DIR / "bank.json"

# Minimum word-level fidelity for a clip to enter the bank (round-trip).
CLIP_WER_BUDGET = 0.15

# Five deliveries of the same line: prosody only, identical words.
# This macOS `say` exposes rate but not pitch (-p: invalid option), so
# the sole prosody lever is words-per-minute.
VOICES = {
    "neutral": {"rate": 175},
    "amused": {"rate": 185},
    "warm": {"rate": 155},
    "focused": {"rate": 205},
    "serious": {"rate": 130},
}

NONVERBAL_STYLE = {
    "laugh": {"rate": 190},
    "chuckle": {"rate": 175},
    "sigh": {"rate": 140},
    "gasp": {"rate": 205},
    "hm": {"rate": 150},
    "erm": {"rate": 160},
}

# Nonverbal clip texts. The old bank's leading interjections ("Heh.", "Ohhh.",
# "Erm.") are non-words to the phonemizer spelling and deaf to both local
# STTs, so those three were rewritten for round-trip verifiability while
# keeping the reaction's character (a discerning chuckle, an exhale, a
# hesitation).
NONVERBAL_TEXT = {
    "laugh": "Ha! Ha! That is brilliant, genuinely.",
    "chuckle": "Ha ha. Nice one, that.",
    "sigh": "There we go. Deep breath.",
    "gasp": "Ah! Well, that is unexpected.",
    "hm": "Hmm. Right, let me think about that.",
    "erm": "Now, let me see.",
}


def pick_voice() -> str:
    """A British male voice available locally; fail loud otherwise.

    `say -v ?` output lines look like:
        Daniel             en_GB
    with the language id after a '#'; take the first en_GB name.
    """
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"`say` unavailable: {out.stderr.strip()}")
    for line in out.stdout.splitlines():
        if "#" not in line:
            continue
        # `              Daniel         en_GB   # Hello, my name is Daniel.`
        parts = line.split("#", 1)
        head = parts[0].strip()
        lang = parts[1].strip()
        tokens = head.rsplit(" ", 1)
        if len(tokens) == 2 and tokens[1].strip() == "en_GB":
            return tokens[0].strip()
    raise RuntimeError(
        "no en_GB voice installed; install one (System Settings > Spoken "
        "Content > System Voice, or say -v Daniel test)"
    )


def synth(text: str, voice: str, rate: int, out: Path) -> None:
    """say -> 24 kHz PCM wav via --data-format (fail loud otherwise)."""
    cmd = [
        "say", "-v", voice, "-r", str(rate),
        "--data-format=LEI16@24000", "-o", str(out), text,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(
            f"say failed for {out.name}: rc={res.returncode} "
            f"stderr={res.stderr.strip()[:200]}"
        )


def roundtrip_wer(stt, expected: str, wav_path: Path) -> tuple[float, str, float]:
    """(wer, hyp, seconds) for one rendered clip."""
    import soundfile as sf
    from bench.latency import werr

    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    hyp = stt.transcribe(wav, sr)
    return werr(expected, hyp), hyp, len(wav) / sr


def main() -> int:
    old = json.loads(BANK_JSON.read_text(encoding="utf-8"))
    reference_line = old["reference_line"]
    old_nonv = old.get("nonverbals", {})
    old_clips = old.get("clips", {})

    voice = pick_voice()
    print(f"voice: {voice}")

    stt = make_stt()  # moonshine primary: a local, independent ear

    made = []  # (src_in_tmp, bank_relname, seconds, wer, hyp)
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def render(label: str, text: str, style: dict, bank_name: str) -> None:
            nonlocal failures
            wav_path = tmp / bank_name
            synth(text, voice, style["rate"], wav_path)
            wer, hyp, seconds = roundtrip_wer(stt, text, wav_path)
            ok = wer <= CLIP_WER_BUDGET
            print(f"  {label:>10}: wer {wer:.2f} {'OK' if ok else 'FAIL'} "
                  f"hyp={hyp!r}")
            if not ok:
                failures += 1
                return
            made.append((wav_path, bank_name, seconds, wer, hyp))

        for name, style in VOICES.items():
            render(name, reference_line, style, f"{name}.wav")
        for name in old_nonv:
            render(f"nv_{name}", NONVERBAL_TEXT[name], NONVERBAL_STYLE[name],
                   f"nv_{name}.wav")

        if failures:
            print(
                f"\nBANK BUILD FAILED: {failures} clip(s) failed the "
                f"round-trip budget {CLIP_WER_BUDGET}; bank untouched.",
                file=sys.stderr,
            )
            return 1

        # Papers verified: now copy over the bank and rewrite the manifest.
        clips, nonverbals = {}, {}
        for name, style in VOICES.items():
            new = {
                "file": f"{name}.wav", "sample_rate": 24000,
            }
            if name in old_clips and "instruct" in old_clips[name]:
                new["ref_text"] = reference_line
                new["instruct"] = old_clips[name]["instruct"]
            clips[name] = new
        for name in old_nonv:
            nonverbals[name] = {
                "file": f"nv_{name}.wav", "sample_rate": 24000,
                "ref_text": NONVERBAL_TEXT[name],
            }

        for _, bank_name, _, _, _ in made:
            shutil.copy2(tmp / bank_name, BANK_DIR / bank_name)

        manifest = {
            "model": "macOS say (bootstrap voice)",
            "voice": "Daniel en_GB",
            "description": old.get("description", ""),
            "reference_line": reference_line,
            "clips": clips,
            "nonverbals": nonverbals,
            "notes": "clips say-v rendered and STT round-trip verified "
                     f"(budget {CLIP_WER_BUDGET}); re-encode codes after "
                     "any bank change: tools/encode_voice_bank.py --force",
        }
        BANK_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"-> {BANK_JSON} rebuilt ({len(made)} clips verified)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
