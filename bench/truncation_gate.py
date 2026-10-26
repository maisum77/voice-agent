#!/usr/bin/env python3
"""Phase-6 gate: 200 generations never leak a partial tag into the segmenter.

Plan 6.4: "No truncation: 160-token budget with the sentence splitter never
emits a partial tag (verified by round-tripping 200 generations through the
segmenter)."

The real brain is asked 200 prompts from the v3 training pool at the
runtime's 160-token budget. Every reply goes through the real
``parse_tagged_reply`` / ``strip_all_tags`` path, and the gate fails if a
partial tag, a truncated tool call, or a control fragment reaches a speech
segment. Length-capped replies are counted separately: a clean cut is
allowed, a tag fragment is not.

    make serve-llm
    .venv/bin/python bench/truncation_gate.py
    .venv/bin/python bench/truncation_gate.py --runs 30 --out bench/truncation_gate/report.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.tts.segmenter import (  # noqa: E402
    NONVERBALS,
    parse_tagged_reply,
    strip_all_tags,
)

PROMPT = ROOT / "data/persona/system_prompt.txt"
POOLS = (
    ROOT / "data/v3/emotion_train.jsonl",
    ROOT / "data/v3/stage_b_train.jsonl",
)
TAG_FRAGMENT_RE = re.compile(
    r"\[emotion:?|\[(?:%s)\]?" % "|".join(NONVERBALS)
)
TOOL_FRAGMENT_RE = re.compile(r"</?tool_call>")


def load_prompts(runs: int) -> list[str]:
    prompts: list[str] = []
    seen: set[str] = set()
    for pool in POOLS:
        if not pool.exists():
            raise SystemExit(f"prompt pool missing: {pool}")
        for line in pool.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for msg in rec.get("messages", []):
                if msg.get("role") == "user":
                    text = (msg.get("content") or "").strip()
                    if text and text not in seen:
                        seen.add(text)
                        prompts.append(text)
                    break
            if len(prompts) >= runs:
                return prompts
    if len(prompts) < runs:
        print(f"[truncation] only {len(prompts)} unique prompts available "
              f"(asked for {runs})", file=sys.stderr)
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen35-08b-emotion")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    import requests

    system = PROMPT.read_text(encoding="utf-8").strip()
    prompts = load_prompts(args.runs)
    if not prompts:
        raise SystemExit("no prompts loaded")

    rows = []
    failures = []
    finishes: Counter[str] = Counter()
    for i, user in enumerate(prompts, 1):
        body = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": args.temperature,
            "top_p": 0.9,
            "max_tokens": args.max_tokens,
            "stop": ["\n\n"],
        }
        try:
            resp = requests.post(
                f"{args.base_url.rstrip('/')}/chat/completions",
                json=body, timeout=120,
            )
            resp.raise_for_status()
        except Exception as exc:
            raise SystemExit(f"run {i} failed: {exc}") from exc
        choice = resp.json()["choices"][0]
        reply = choice["message"].get("content") or ""
        finish = choice.get("finish_reason") or "unknown"
        finishes[finish] += 1

        segments = parse_tagged_reply(reply)
        speech = " ".join(s.text for s in segments if s.is_speech)
        problems = []
        fragment = TAG_FRAGMENT_RE.search(speech)
        if fragment:
            problems.append(f"tag fragment in speech: {fragment.group(0)!r}")
        if TOOL_FRAGMENT_RE.search(speech):
            problems.append("tool-call fragment in speech")
        # Every in-vocabulary tag must survive the segmenter intact; a
        # clipped tag would leave the emotion defaulted to neutral.
        cleaned = strip_all_tags(reply)
        if "[emotion:" in cleaned:
            problems.append("emotion tag reached the spoken text")
        if not reply.strip():
            problems.append("empty reply")
        rows.append({
            "i": i,
            "user": user,
            "reply": reply,
            "finish": finish,
            "segments": len(segments),
            "speech_chars": len(speech),
            "problems": problems,
        })
        if problems:
            failures.append(rows[-1])
            print(f"  [{i:3d}/{len(prompts)}] FAIL {problems}\n"
                  f"         user={user!r}\n         reply={reply!r}")
        elif i % 25 == 0 or i == len(prompts):
            print(f"  [{i:3d}/{len(prompts)}] ok ({finish})")

    passed = not failures
    print(f"[truncation] {len(rows) - len(failures)}/{len(rows)} clean, "
          f"finish reasons {dict(finishes)} "
          f"({'PASS' if passed else 'FAIL'})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "base_url": args.base_url,
            "model": args.model,
            "runs": len(rows),
            "max_tokens": args.max_tokens,
            "finish_reasons": dict(finishes),
            "passed": passed,
            "failures": failures,
        }, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
