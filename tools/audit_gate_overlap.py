#!/usr/bin/env python3
"""Gate-leakage and dataset audit for the Gemma tool/emotion LoRA.

The A/B gate is only meaningful if the training set never saw a gate probe and
the training prompt is the live canonical prompt. This script checks, in one
run, everything that has silently invalidated a training round before:

  * the 32 tool-gate probes (data/tool/v3/eval.jsonl) never appear in train/valid
  * every training row carries build_system_prompt(persona) exactly (hash match)
  * the dataset file hashes still match data/gemma/manifest.json
  * every target carries a delivery tag, and every embedded call is valid
  * both call-bearing and clarify (no-call) rows exist in useful numbers

Exit code 0 = trainable; 1 = fix the dataset before spending GPU time.

Usage:
    python tools/audit_gate_overlap.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.tools.parse import parse_reply_auto  # noqa: E402
from pipeline.tools.schema import FUNCTIONS_BY_NAME, build_system_prompt  # noqa: E402

TRAIN = ROOT / "data/gemma/train.jsonl"
VALID = ROOT / "data/gemma/valid.jsonl"
MANIFEST = ROOT / "data/gemma/manifest.json"
GATE = ROOT / "data/tool/v3/eval.jsonl"
PERSONA = ROOT / "data/persona/system_prompt.txt"

OPEN_MARKER = chr(60) + "tool_call" + chr(62)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def user_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def user_of(row: dict) -> str:
    return user_key(row["messages"][1]["content"])


def target_of(row: dict) -> str:
    return row["messages"][-1]["content"]


def main() -> int:
    failures: list[str] = []
    notes: list[str] = []

    for path in (TRAIN, VALID, MANIFEST, GATE, PERSONA):
        if not path.exists():
            failures.append(f"missing {path.relative_to(ROOT)}")
    if failures:
        for f in failures:
            print("FAIL", f)
        return 1

    manifest = json.loads(MANIFEST.read_text())
    train = read_jsonl(TRAIN)
    valid = read_jsonl(VALID)
    gate = read_jsonl(GATE)
    persona = PERSONA.read_text(encoding="utf-8")
    system = build_system_prompt(persona)
    system_sha = hashlib.sha256(system.encode()).hexdigest()

    # 1. file hashes match the manifest (the dataset was not edited in place)
    for name, path in (("train", TRAIN), ("valid", VALID)):
        expected = manifest.get("sha256", {}).get(name)
        actual = file_sha(path)
        if expected and expected != actual:
            failures.append(
                f"{name} sha256 {actual[:12]} != manifest {expected[:12]}: "
                "regenerate with tools/make_gemma_dataset.py or update the manifest")

    # 2. training system prompt is the live canonical prompt
    if manifest.get("system_sha256") and manifest["system_sha256"] != system_sha:
        failures.append(
            f"manifest prompt sha {manifest['system_sha256'][:12]} != live {system_sha[:12]}")
    wrong_system = [i for i, r in enumerate(train)
                    if r["messages"][0]["content"] != system]
    if wrong_system:
        failures.append(f"{len(wrong_system)}/{len(train)} rows carry a stale system prompt")
    if hashlib.sha256(system.encode()).hexdigest()[:12] != manifest.get("system_sha256", "")[:12]:
        notes.append("live prompt hash differs from manifest; rows checked against live prompt")

    # 3. gate probes never appear in training data
    gate_users = {user_of(r) for r in gate}
    leaked = sorted(gate_users & {user_of(r) for r in train + valid})
    if leaked:
        failures.append(f"{len(leaked)} gate probe(s) present in train/valid: {leaked[:3]}")

    # 4. shape, delivery tags, call validity
    call_rows = 0
    clarify_rows = 0
    unknown: set[str] = set()
    bad_tags = 0
    bad_calls = 0
    for row in train + valid:
        messages = row.get("messages") or []
        roles = [m.get("role") for m in messages]
        if roles != ["system", "user", "assistant"]:
            failures.append(f"bad shape {roles} in row {user_of(row)[:40]!r}")
            continue
        target = target_of(row)
        if "[emotion:" not in target:
            bad_tags += 1
        parsed = parse_reply_auto(target)
        if parsed.errors:
            bad_calls += 1
        if OPEN_MARKER in target:
            call_rows += 1
        else:
            clarify_rows += 1
        for call in parsed.calls:
            if call.name not in FUNCTIONS_BY_NAME:
                unknown.add(call.name)
            elif not call.valid:
                bad_calls += 1
    if bad_tags:
        failures.append(f"{bad_tags} rows without a delivery tag")
    if bad_calls:
        failures.append(f"{bad_calls} rows with invalid tool calls")
    if unknown:
        failures.append(f"calls to unknown functions: {sorted(unknown)}")
    if call_rows < 100:
        failures.append(f"only {call_rows} call-bearing rows; the gate needs demonstrations")
    if clarify_rows < 20:
        failures.append(f"only {clarify_rows} clarify/no-call rows; contrasts are required")

    # 5. duplicate user turns are only a problem when they disagree on the call
    groups: dict[str, list[str]] = {}
    for row in train:
        groups.setdefault(user_of(row), []).append(target_of(row))
    conflicting = 0
    redundant = 0
    for targets in groups.values():
        if len(targets) < 2:
            continue
        redundant += 1
        signatures = set()
        for target in targets:
            parsed = parse_reply_auto(target)
            call = parsed.calls[0] if parsed.calls else None
            signatures.add(
                (call.name, json.dumps(call.arguments, sort_keys=True)) if call else ("<none>", ""))
        if len(signatures) > 1:
            conflicting += 1
    if conflicting:
        failures.append(f"{conflicting} user turns map to conflicting tool calls")
    if redundant:
        notes.append(f"{redundant} duplicate user turns with identical calls (prose variants, harmless)")

    print("dataset audit")
    print(f"  train/valid rows      {len(train)} / {len(valid)}")
    print(f"  call / clarify rows   {call_rows} / {clarify_rows}")
    print(f"  gate probes           {len(gate)} (leaks: {len(leaked)})")
    print(f"  system prompt sha     {system_sha[:16]} ({len(system)} chars)")
    print(f"  manifest prompt sha   {manifest.get('system_sha256', '?')[:16]}")
    print(f"  duplicate user turns  {redundant} (conflicting calls: {conflicting})")
    for note in notes:
        print("  note:", note)

    if failures:
        for message in failures:
            print("FAIL", message)
        return 1
    print("PASS: dataset is trainable and the gate probes stay held out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
