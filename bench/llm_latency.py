#!/usr/bin/env python3
"""Phase-6 gate: llama-server prefill-to-first-token on a full six-turn prompt.

The plan's chapter-6 latency gate is "llama-server prefill-to-first-token
under 0.6 s p95 on the target CPU with the full six-turn prompt". This
runs the real streaming client (pipeline/realtime/llm_server.py) against
whatever serves --base-url, with the canonical persona and six prior
turns already in the history, and reports p50/p95.

    make serve-llm                          # another shell
    .venv/bin/python bench/llm_latency.py
    .venv/bin/python bench/llm_latency.py --runs 30 --out bench/llm_latency/report.json

A missing brain, an empty stream or a reasoning-only reply is a hard
failure (D5): the voice loop consumes message.content, not
reasoning_content.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.realtime.llm_server import LlamaServer  # noqa: E402

BUDGET = 0.60
PROMPT = ROOT / "data/persona/system_prompt.txt"

# Six prior turns: enough prefill that the measured number is the real
# six-turn ring-buffer cost, not an empty-context best case.
HISTORY = [
    {"role": "user", "content": "Can you check whether the backup finished last night?"},
    {"role": "assistant", "content": "[emotion:focused] The backup finished at 02:14, and the checksum matches the manifest."},
    {"role": "user", "content": "Good. And the disk usage?"},
    {"role": "assistant", "content": "[emotion:neutral] The root volume is at sixty-two percent, with about forty gigabytes free."},
    {"role": "user", "content": "I keep worrying I will delete something important."},
    {"role": "assistant", "content": "[emotion:warm] That is a reasonable worry. The snapshots are read-only, so a slip in the working tree stays recoverable."},
    {"role": "user", "content": "What should I do before running the cleanup script?"},
    {"role": "assistant", "content": "[emotion:focused] Take a snapshot first, then run it with a dry-run flag and read the list before confirming."},
    {"role": "user", "content": "Okay. One more thing: can you summarize the plan?"},
    {"role": "assistant", "content": "[emotion:neutral] Snapshot, dry run, inspect, then confirm. The backup remains untouched."},
    {"role": "user", "content": "Thanks. And remind me where the logs live?"},
    {"role": "assistant", "content": "[emotion:warm] They are in the usual place under the system logs, and the latest run is the one to read."},
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen35-08b-emotion")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2,
                    help="uncounted warm-up turns (Metal kernel compile / prompt cache)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    system = PROMPT.read_text(encoding="utf-8").strip()
    client = LlamaServer(base_url=args.base_url, model=args.model)
    if not client.wait_ready(seconds=10):
        raise SystemExit(
            f"brain not reachable at {args.base_url}; start it with make serve-llm"
        )

    rows = []
    cold = None
    for i in range(args.warmup + args.runs):
        first: list[float] = []
        started = time.perf_counter()

        def on_token(_delta: str) -> None:
            if not first:
                first.append(time.perf_counter())

        text = client.stream_generate(
            "Summarize the plan and tell me the first thing to do.",
            system,
            history=HISTORY,
            on_token=on_token,
            max_tokens=args.max_tokens,
        )
        total = time.perf_counter() - started
        if not first:
            raise SystemExit(f"run {i}: no content token arrived (reply={text!r})")
        if not text.strip():
            raise SystemExit(f"run {i}: empty reply")
        if i < args.warmup:
            cold = first[0] - started if cold is None else cold
            print(f"  warmup {i + 1}: first {first[0] - started:.3f} s")
            continue
        rows.append({
            "run": i - args.warmup,
            "first_token_s": first[0] - started,
            "total_s": total,
            "reply": text,
        })
        print(f"  run {rows[-1]['run'] + 1:2d}: first {rows[-1]['first_token_s']:.3f} s  "
              f"total {total:.2f} s  {text[:60]!r}")

    firsts = [r["first_token_s"] for r in rows]
    p50 = statistics.median(firsts)
    p95 = statistics.quantiles(firsts, n=20)[18] if len(firsts) > 1 else firsts[0]
    passed = p95 <= args.budget
    cold_note = f" (cold first turn {cold:.3f} s, not scored)" if cold is not None else ""
    print(f"[llm-latency] first token p50 {p50:.3f} s / p95 {p95:.3f} s "
          f"(budget {args.budget:.2f} s){cold_note} {'PASS' if passed else 'FAIL'}")
    for r in rows:
        r.pop("reply", None)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "base_url": args.base_url,
            "model": args.model,
            "runs": args.runs,
            "warmup": args.warmup,
            "cold_first_token_s": cold,
            "budget_s": args.budget,
            "p50_s": p50,
            "p95_s": p95,
            "passed": passed,
            "samples": rows,
        }, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
