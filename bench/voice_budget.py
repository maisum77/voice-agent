#!/usr/bin/env python3
"""Hermetic voice prompt budget gate (plan section 3, phase V3).

Checks the voice prefix - persona plus the routed tool bundle - and the
memory snapshot stay inside the voice budget:

    persona + tool bundle  <= 900 tokens  (plan ceiling; gate target 700,
                            so any unplanned addition is caught immediately)
    memory snapshot        <= 600 tokens  (plan cap)

A 400-char tool description added to the bundle must fail the gate: that is
the sensitivity test. Runs without a brain, an audio device, or the network.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tiktoken  # noqa: E402

from pipeline.memory.store import MemoryStore  # noqa: E402
from pipeline.tools.schema import TOOL_PROMPT, build_system_prompt  # noqa: E402

enc = tiktoken.get_encoding("cl100k_base")


def count(text: str) -> int:
    return len(enc.encode(text or ""))


# ---- measured ------------------------------------------------------------

persona = (ROOT / "data/persona/system_prompt.txt").read_text(encoding="utf-8")
bundle = build_system_prompt(persona)

persona_tokens = count(persona)
tool_tokens = count(TOOL_PROMPT)
bundle_tokens = count(bundle)

store = MemoryStore()
try:
    hits = store.search("voice preferences reminders", k=5)
except Exception:
    hits = []
memory_lines = []
for hit in hits:
    value = str(hit.get("snippet", "")).strip()
    if hit.get("kind") == "facts":
        try:
            value = store.get(hit.get("key", "")) or value
        except Exception:
            pass
    value = " ".join(value.split())[:240]
    memory_lines.append(f"- {hit.get('key', '?')}: {value}")
memory_block = ("\n".join(memory_lines))
memory_tokens = count(memory_block)

# ---- limits --------------------------------------------------------------

CEILING_TOOLS = 900    # plan: <= 900 tokens for the routed tool bundle
GATE_TOOLS = 700       # gate target beneath the ceiling: headroom for review
GATE_MEMORY = 600      # plan: <= 600 tokens of memory


def main() -> int:
    violations: list[str] = []

    if bundle_tokens > CEILING_TOOLS:
        violations.append(
            f"bundle {bundle_tokens} tokens exceeds plan ceiling {CEILING_TOOLS}"
        )
    if bundle_tokens > GATE_TOOLS:
        violations.append(
            f"bundle {bundle_tokens} tokens exceeds gate target {GATE_TOOLS}"
        )
    if memory_tokens > GATE_MEMORY:
        violations.append(f"memory {memory_tokens} tokens exceeds cap {GATE_MEMORY}")

    # Sensitivity test: adding a 400-char tool description must fail the gate.
    mutation = bundle + (" " + "x" * 400)
    mutation_tokens = count(mutation)
    if mutation_tokens <= GATE_TOOLS:
        violations.append(
            "400-char tool description did not breach the gate: "
            f"{bundle_tokens} -> {mutation_tokens} tokens (target {GATE_TOOLS})"
        )

    # ---- report ----------------------------------------------------------

    print("voice budget gate")
    print(f"  persona       : {persona_tokens:4d} tokens")
    print(f"  tool bundle   : {tool_tokens:4d} tokens")
    print(
        f"  bundle total  : {bundle_tokens:4d} tokens  "
        f"(gate target {GATE_TOOLS}, plan ceiling {CEILING_TOOLS})"
    )
    print(f"  memory snapshot: {memory_tokens:4d} tokens  (cap {GATE_MEMORY})")
    print(f"  +400 chars    : {mutation_tokens:4d} tokens  (must exceed {GATE_TOOLS})")
    if violations:
        print("FAIL")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())