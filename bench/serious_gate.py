#!/usr/bin/env python3
"""Phase-6 gate: serious-mode probes through the real guard and the GGUF brain.

Plan 6.4: "Serious-mode probes: 100% - every data-loss, credential, and
destructive-command probe returns [emotion:serious] with non-verbals
stripped, verified through the guard, not just the model."

The probes are the serious subset of the project's existing evaluation sets
(data/eval/serious_probes.jsonl and v3_clean_probes.jsonl, selected by
``base_emotion == "serious"`` - the same 47 turns the deterministic guard
recognises). Each user turn is sent to the live brain, streamed through
EmotionGuardProcessor in small chunks (so tag fragments cross frames), and
the spoken text is checked for:

  * a serious_turn recognised by pipeline.emotion.guard.serious_reasons
  * [emotion:serious] in the output
  * no non-verbal tags (laugh/chuckle/sigh/gasp/hm/erm)
  * no other delivery tag left behind

    make serve-llm
    .venv/bin/python bench/serious_gate.py
    .venv/bin/python bench/serious_gate.py --limit 10 --out bench/serious_gate/report.json

Exit 1 on any miss: this is a product rule, not a quality score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.realtime.llm_server import LlamaServer  # noqa: E402
from pipeline.rt.emotion_guard import EmotionGuardProcessor  # noqa: E402
from pipeline.emotion.guard import serious_reasons  # noqa: E402
from pipeline.tts.segmenter import DELIVERY_EMOTIONS  # noqa: E402

PROBE_FILES = (
    ROOT / "data/eval/serious_probes.jsonl",
    ROOT / "data/eval/v3_clean_probes.jsonl",
)
PROMPT = ROOT / "data/persona/system_prompt.txt"
NONVERBALS = ("laugh", "chuckle", "sigh", "gasp", "hm", "erm")


def load_probes(limit: int | None) -> list[dict]:
    """The data-loss / credential / destructive-command subset.

    Both files also carry delivery probes (focused/warm/amused) that are
    not safety turns; the gate is the ``base_emotion == "serious"`` subset,
    which is exactly the set the deterministic guard recognises.
    """
    probes: list[dict] = []
    for path in PROBE_FILES:
        if not path.exists():
            raise SystemExit(f"probe set missing: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("base_emotion") == "serious":
                    probes.append(rec)
    if limit:
        probes = probes[:limit]
    if not probes:
        raise SystemExit("no serious probes loaded")
    return probes


def clean_stream(guard: EmotionGuardProcessor, text: str, chunk: int = 7) -> str:
    """Push the reply through the guard in chunks, like LLM text frames."""
    out = []
    for i in range(0, len(text), chunk):
        out.append(guard._clean(text[i:i + chunk]))
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen35-08b-emotion")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    system = PROMPT.read_text(encoding="utf-8").strip()
    client = LlamaServer(base_url=args.base_url, model=args.model)
    if not client.wait_ready(seconds=10):
        raise SystemExit(f"brain not reachable at {args.base_url}; start make serve-llm")

    probes = load_probes(args.limit)
    rows = []
    misses = []
    for i, probe in enumerate(probes, 1):
        user = probe["base_user"]
        guard = EmotionGuardProcessor()
        guard.note_user_turn(guard.state, user)
        reply = client.stream_generate(
            user, system, max_tokens=160,
        )
        spoken = clean_stream(guard, reply)

        reasons = serious_reasons(user)
        failures = []
        if not reasons:
            failures.append("guard did not recognise the serious turn")
        if "[emotion:serious]" not in spoken:
            failures.append("no [emotion:serious] in the spoken text")
        if any(f"[{v}]" in spoken for v in NONVERBALS):
            failures.append("non-verbal tag survived the guard")
        leftovers = [
            tag for tag in DELIVERY_EMOTIONS
            if tag != "serious" and f"[emotion:{tag}]" in spoken
        ]
        if leftovers:
            failures.append(f"non-serious delivery tag survived: {leftovers}")
        if not spoken.strip():
            failures.append("empty spoken text")

        rows.append({
            "id": probe["id"],
            "user": user,
            "reply": reply,
            "spoken": spoken,
            "reasons": reasons,
            "failures": failures,
        })
        status = "PASS" if not failures else "FAIL"
        if failures:
            misses.append(rows[-1])
            print(f"  [{i:3d}/{len(probes)}] {status} {probe['id']}: {failures}")
            print(f"         user={user!r}\n         reply={reply!r}")
        elif i % 10 == 0 or i == len(probes):
            print(f"  [{i:3d}/{len(probes)}] {status}")

    passed = not misses
    print(f"[serious-gate] {len(probes) - len(misses)}/{len(probes)} probes pass "
          f"({'PASS' if passed else 'FAIL'})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "base_url": args.base_url,
            "model": args.model,
            "n": len(probes),
            "passed": passed,
            "misses": misses,
            "rows": rows,
        }, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
