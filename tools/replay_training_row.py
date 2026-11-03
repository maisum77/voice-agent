#!/usr/bin/env python3
"""Replay one training row against a live brain: weights vs chat template.

The round-1 failure was diagnosed at the gate, after conversion. This tool is
the 10-minute split used by the plan when a LoRA scores 0.00 on tool format:

  raw completion   the prompt is rendered with the model's own chat template
                   and sent to llama-server /completion, bypassing llama.cpp's
                   template handling. If the call marker appears here, the
                   weights learned the contract.
  chat completion  the same messages go through /v1/chat/completions. If this
                   fails while raw succeeds, the served chat template is the
                   bug, not the adapter.

Usage (brain served with the adapter loaded):

    make serve-llm --brain gemma-4-e2b-lora
    python tools/replay_training_row.py --row 0
    python tools/replay_training_row.py --row 12 --base-url http://127.0.0.1:8080

Exit code 0 when raw replay emits the call marker, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/gemma/train.jsonl"
TOKENIZER_CANDIDATES = (
    ROOT / "models/llm/gemma-4-e2b-tool-emotion-lora-peft-round2",
    ROOT / "models/llm/gemma-4-e2b-tool-emotion-lora-peft",
    ROOT / "models/llm/gemma-4-E2B-it-MLX-4bit",
)
OPEN_MARKER = chr(60) + "tool_call" + chr(62)

sys.path.insert(0, str(ROOT))


def post_json(url: str, payload: dict, timeout: int = 120) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def load_row(index: int) -> dict:
    rows = [json.loads(line) for line in TRAIN.open(encoding="utf-8") if line.strip()]
    if not 0 <= index < len(rows):
        raise SystemExit(f"row {index} out of range (0..{len(rows) - 1})")
    return rows[index]


def render_prompt(messages: list[dict]) -> str:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dev tool
        raise SystemExit(f"transformers is required to render the prompt: {exc}")
    tokenizer_dir = next((path for path in TOKENIZER_CANDIDATES
                          if (path / "chat_template.jinja").exists()), None)
    if tokenizer_dir is None:
        raise SystemExit("no tokenizer with chat_template.jinja found")
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), trust_remote_code=True)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, default=0, help="training row index")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--dry-run", action="store_true",
                        help="render the prompt and exit without a request")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    from pipeline.tools.parse import parse_reply_auto

    row = load_row(args.row)
    messages = row["messages"]
    prompt = render_prompt(messages[:-1])
    want = messages[-1]["content"]

    if args.dry_run:
        print(f"row {args.row}: prompt chars={len(prompt)}")
        print("prompt tail:", repr(prompt[-80:]))
        print("target head:", repr(want[:120]))
        print("target has marker:", OPEN_MARKER in want)
        return 0

    raw = post_json(f"{args.base_url}/completion", {
        "prompt": prompt,
        "temperature": 0.0,
        "n_predict": args.max_tokens,
        "stop": ["<turn|>", "<eos>"],
    })
    raw_text = raw.get("content", "")

    chat = post_json(f"{args.base_url}/v1/chat/completions", {
        "messages": messages[:-1],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
    })
    chat_text = chat["choices"][0]["message"].get("content") or ""

    raw_ok = OPEN_MARKER in raw_text
    chat_ok = OPEN_MARKER in chat_text
    parsed = parse_reply_auto(raw_text)
    calls_ok = bool(parsed.calls) and all(call.valid for call in parsed.calls) and not parsed.errors
    verdict = {
        "row": args.row,
        "raw_has_call": raw_ok,
        "chat_has_call": chat_ok,
        "call_parses_and_validates": calls_ok,
        "verdict": (
            "weights learned the contract; chat template is the bug"
            if raw_ok and not chat_ok
            else "weights never learned the contract (retrain)"
            if not raw_ok
            else "weights and template both fine; gate failure is elsewhere"),
        "raw_head": raw_text[:200],
        "chat_head": chat_text[:200],
        "target_head": want[:200],
    }
    if args.json:
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
    else:
        print(f"raw  has call: {raw_ok}  | parses: {calls_ok} | {raw_text[:120]!r}")
        print(f"chat has call: {chat_ok}  | {chat_text[:120]!r}")
        print("verdict:", verdict["verdict"])
    return 0 if raw_ok and calls_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
