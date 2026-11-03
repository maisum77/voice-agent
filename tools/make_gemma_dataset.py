#!/usr/bin/env python3
"""Build the Gemma 4 tool + emotion training set from the v3 corpora.

The two source sets were produced for different jobs:

  data/tool/v3/train.jsonl     1,108 rows: persona + tool prompt, JSON
                               <tool_call> contract, 21 callable intents and
                               the deliberately ambiguous "ask first" ones
  data/v3/emotion_train.jsonl    500 rows: persona only, delivery tag and
                               conversational tone

At inference the daemon always sends one system message: the persona plus the
tool block (``build_system_prompt()``). Both source sets carry older system
messages, so the builder replaces every row's system message with the live
canonical one. That keeps training and runtime byte-identical and stops the
adapter learning "no tools are available" as a second mode.

Cleaning is explicit and reported, never silent:

  * degenerate targets whose words repeat six or more times in a row (the
    four corrupted ``bhi bhi ...`` emotion rows) are dropped;
  * exact duplicate (system, user, assistant) triples are dropped;
  * tool rows with an unparseable or schema-invalid call are dropped;
  * rows with a missing or out-of-vocabulary delivery tag are dropped.

Output (the MLX trainer consumes this layout directly)::

    data/gemma/train.jsonl   98% of the kept rows
    data/gemma/valid.jsonl    2% holdout, for loss monitoring only
    data/gemma/manifest.json  counts, drop reasons, hashes

The real model gate stays ``data/tool/v3/eval.jsonl``: it is never mixed
into training, and the A/B harness scores its targets against the same
canonical prompt.

Usage::

    python tools/make_gemma_dataset.py
    python tools/make_gemma_dataset.py --out data/gemma
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.tools.parse import parse_reply_auto  # noqa: E402
from pipeline.tools.schema import build_system_prompt  # noqa: E402

TOOL_TRAIN = ROOT / "data/tool/v3/train.jsonl"
EMOTION_TRAIN = ROOT / "data/v3/emotion_train.jsonl"
AMBIGUITY = ROOT / "data/tool/ambiguity.jsonl"
PERSONA = ROOT / "data/persona/system_prompt.txt"
OUT_DIR = ROOT / "data/gemma"
DELIVERY_EMOTIONS = ("neutral", "amused", "warm", "focused", "serious")
WORD_RE = re.compile(r"\w+", re.UNICODE)
MAX_WORD_RUN = 6
VALID_FRACTION = 0.02
MIN_VALID = 24
SEED = 20261101


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def has_degenerate_run(text: str, limit: int = MAX_WORD_RUN) -> bool:
    """True when one word repeats ``limit`` times in a row (a stuck decoder)."""
    run = 1
    previous = None
    for word in WORD_RE.findall(text.lower()):
        if word == previous:
            run += 1
            if run >= limit:
                return True
        else:
            run = 1
            previous = word
    return False


def assistant_of(row: dict) -> str:
    return row["messages"][-1]["content"]


def user_of(row: dict) -> str:
    return row["messages"][1]["content"]


def check_row(row: dict) -> str | None:
    """Return a drop reason, or None when the row is trainable."""
    messages = row.get("messages") or []
    if len(messages) != 3 or [m.get("role") for m in messages] != [
            "system", "user", "assistant"]:
        return "shape"
    target = assistant_of(row)
    if not target.strip():
        return "empty_target"
    if has_degenerate_run(target):
        return "degenerate_repetition"

    parsed = parse_reply_auto(target)
    if parsed.errors:
        return "parse_error"
    if parsed.calls and not all(call.valid for call in parsed.calls):
        return "invalid_call"
    if parsed.emotion not in DELIVERY_EMOTIONS:
        return "bad_emotion"
    return None


def normalise_system(row: dict, system: str) -> dict:
    messages = [dict(m) for m in row["messages"]]
    messages[0]["content"] = system
    return {"messages": messages}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    for path in (TOOL_TRAIN, EMOTION_TRAIN, AMBIGUITY):
        if not path.exists():
            raise SystemExit(f"missing source: {path}")

    tool_rows = read_jsonl(TOOL_TRAIN)
    emotion_rows = read_jsonl(EMOTION_TRAIN)
    ambiguity_rows = read_jsonl(AMBIGUITY)
    if not tool_rows:
        raise SystemExit("tool training set is empty")

    # The canonical prompt is built from the live persona plus the live tool
    # block - the same function the daemon and the A/B gate call. The tool
    # corpus carries an older persona, so copying its first system message
    # would silently train against a prompt the runtime no longer sends.
    persona = PERSONA.read_text(encoding="utf-8")
    system = build_system_prompt(persona)
    if "Available tools." not in system:
        raise SystemExit("canonical prompt does not carry the tool block")

    drops: dict[str, int] = {}
    kept: list[dict] = []
    seen: set[str] = set()
    sources = {"tool": 0, "emotion": 0, "ambiguity": 0}

    for source, rows in (("tool", tool_rows), ("emotion", emotion_rows),
                         ("ambiguity", ambiguity_rows)):
        for row in rows:
            reason = check_row(row)
            if reason:
                drops[reason] = drops.get(reason, 0) + 1
                continue
            clean = normalise_system(row, system)
            fingerprint = hashlib.sha256(json.dumps(
                [clean["messages"][0]["content"],
                 clean["messages"][1]["content"],
                 clean["messages"][2]["content"]],
                ensure_ascii=False).encode("utf-8")).hexdigest()
            if fingerprint in seen:
                drops["duplicate"] = drops.get("duplicate", 0) + 1
                continue
            seen.add(fingerprint)
            clean["source"] = source
            kept.append(clean)
            sources[source] += 1

    if not kept:
        raise SystemExit("no rows survived cleaning")

    # One user turn must not teach two different calls. Prefer the typed tool
    # over a raw shell fallback, then the first row in source order; count the
    # rest as conflicting_call so the manifest shows the resolution.
    def turn_key(row: dict) -> str:
        return " ".join(user_of(row).split()).casefold()

    def call_sig(row: dict) -> tuple[str, str]:
        parsed = parse_reply_auto(assistant_of(row))
        if not parsed.calls:
            return ("<none>", "")
        call = parsed.calls[0]
        return (call.name, json.dumps(call.arguments, sort_keys=True))

    groups: dict[str, list[dict]] = {}
    for row in kept:
        groups.setdefault(turn_key(row), []).append(row)
    resolved: list[dict] = []
    for group in groups.values():
        if len({call_sig(row) for row in group}) <= 1:
            resolved.extend(group)
            continue
        group.sort(key=lambda row: (call_sig(row)[0] == "shell.run",))
        resolved.append(group[0])
        drops["conflicting_call"] = drops.get("conflicting_call", 0) + len(group) - 1
    kept = resolved
    sources = {"tool": 0, "emotion": 0, "ambiguity": 0}
    for row in kept:
        sources[row["source"]] = sources.get(row["source"], 0) + 1

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    n_valid = max(MIN_VALID, int(len(kept) * VALID_FRACTION))
    n_valid = min(n_valid, len(kept) // 5)
    valid, train = kept[:n_valid], kept[n_valid:]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    valid_path = out / "valid.jsonl"
    for path, rows in ((train_path, train), (valid_path, valid)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    target_lengths = [len(assistant_of(row)) for row in kept]
    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "sources": {"tool": len(tool_rows), "emotion": len(emotion_rows),
                    "ambiguity": len(ambiguity_rows)},
        "kept": {"tool": sources["tool"], "emotion": sources["emotion"],
                 "total": len(kept)},
        "split": {"train": len(train), "valid": len(valid)},
        "dropped": drops,
        "system_source": "data/persona/system_prompt.txt + schema.tool_prompt()",
        "system_chars": len(system),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "target_chars": {
            "median": int(statistics.median(target_lengths)),
            "max": max(target_lengths),
        },
        "sha256": {"train": sha256(train_path), "valid": sha256(valid_path)},
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"kept {len(kept)} rows: {sources['tool']} tool, "
          f"{sources['emotion']} emotion")
    if drops:
        print("dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(drops.items())))
    print(f"wrote {train_path} ({len(train)}) and {valid_path} ({len(valid)})")
    print(f"manifest {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
