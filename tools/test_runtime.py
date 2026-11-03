#!/usr/bin/env python3
"""Round-trip tests for the runtime added in phase 7.

Covers the four new seams:

  parse      Gemma 4 native calls next to the JSON contract
  policy     hard denies, confirmation, credential refusal, bounds
  executor   filesystem/shell/memory handlers + the audit trail
  memory     Markdown source of truth + FTS index + sessions

    make test-runtime

Everything runs in temp directories; no real user files, no real services,
no real package managers. Exit 1 on the first failed assertion group.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASSES: list[str] = []


def ok(label: str) -> None:
    PASSES.append(label)
    print(f"  PASS {label}")


def check(label: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"{label}: {detail}")
    ok(label)


def test_parse() -> None:
    from pipeline.tools.parse import GEMMA_STR, parse_reply_auto

    text = ("[emotion:focused]<|tool_call>call:fs.read{path:"
            + GEMMA_STR + "~/Documents/taxes-2025.csv" + GEMMA_STR
            + "}<tool_call|>Reading the tax file.")
    p = parse_reply_auto(text)
    check("gemma block parses", p.fmt == "gemma" and len(p.calls) == 1)
    check("gemma arguments", p.calls[0].arguments == {"path": "~/Documents/taxes-2025.csv"})
    check("gemma speech stripped", "Reading the tax file." in p.speech)
    check("gemma emotion", p.emotion == "focused")

    p2 = parse_reply_auto("call:ui.volume{action:" + GEMMA_STR + "set" + GEMMA_STR
                          + ",level:42}")
    check("gemma multi-arg + int", p2.calls[0].arguments == {"action": "set", "level": 42})

    p3 = parse_reply_auto('[emotion:serious]<tool_call>{"name":"fs.delete",'
                          '"arguments":{"path":"/tmp/x"}}</tool_call>Remove it?')
    check("json contract wins", p3.fmt == "json" and p3.calls[0].name == "fs.delete")

    # A call cut off by the token budget must never reach the speech path.
    p4 = parse_reply_auto('[emotion:focused]<tool_call>{"name":"sys.info",'
                          '"arguments":{"what":"mem')
    check("truncated json call is not speech",
          "<tool_call>" not in p4.speech and "sys.info" not in p4.speech, repr(p4.speech))
    check("truncated json call reported", any("unterminated" in e for e in p4.errors))
    p5 = parse_reply_auto('<|tool_call>call:fs.read{path:<|"|>~/Documents/tax')
    check("truncated gemma call is not speech",
          "call:" not in p5.speech and "fs.read" not in p5.speech, repr(p5.speech))
    check("truncated gemma call reported", any("unterminated" in e for e in p5.errors))


def test_policy() -> None:
    from pipeline.tools.policy import check

    d = check({"name": "shell.run", "arguments": {"command": "rm -rf /"}})
    check("hard deny rm -rf /", not d.allowed)
    d = check({"name": "shell.run", "arguments": {"command": "sudo apt install x"}})
    check("sudo needs confirmation", d.allowed and d.confirm)
    d = check({"name": "fs.read", "arguments": {"path": "~/.ssh/id_rsa"}})
    check("credential read refused", not d.allowed)
    d = check({"name": "ui.volume", "arguments": {"action": "set", "level": 150}})
    check("volume bounds", not d.allowed)
    d = check({"name": "sys.info", "arguments": {"what": "cpu"}})
    check("read tier free", d.allowed and not d.confirm)
    d = check({"name": "no.such.tool", "arguments": {}})
    check("unknown function refused", not d.allowed)


def test_executor(tmp: Path) -> None:
    from pipeline.tools.audit import AuditLogger
    from pipeline.tools.executor import Executor

    audit_dir = tmp / "audit"
    ex = Executor(audit=AuditLogger(directory=audit_dir))
    check("all 21 schema functions have handlers", not ex.unsupported)

    target = tmp / "notes" / "hello.txt"
    r = ex.execute({"name": "fs.write", "arguments": {"path": str(target), "content": "hi"}})
    check("fs.write", r.ok and r.executed and target.read_text() == "hi")

    r = ex.execute({"name": "fs.read", "arguments": {"path": str(target)}})
    check("fs.read", r.ok and '"content": "hi"' in r.output)

    r = ex.execute({"name": "fs.list", "arguments": {"path": str(tmp / "notes")}})
    check("fs.list", r.ok and "hello.txt" in r.output)

    r = ex.execute({"name": "shell.run", "arguments": {"command": "echo runtime-ok"}})
    check("shell.run read-only executes", r.ok and r.executed and "runtime-ok" in r.output)

    doomed = tmp / "doomed.txt"
    doomed.write_text("x")
    r = ex.execute({"name": "shell.run",
                    "arguments": {"command": f"rm '{doomed}'"}})
    check("rm stops at confirmation", r.needs_confirmation and not r.executed and doomed.exists())
    r = ex.execute({"name": "shell.run",
                    "arguments": {"command": f"rm '{doomed}'"}}, confirmed=True)
    check("confirmed rm executes", r.ok and r.executed and not doomed.exists())

    r = ex.execute({"name": "fs.delete", "arguments": {"path": str(target)}})
    check("fs.delete confirms", r.needs_confirmation and target.exists())
    r = ex.execute({"name": "fs.delete", "arguments": {"path": str(target)}}, confirmed=True)
    check("confirmed fs.delete", r.ok and not target.exists())

    r = ex.execute({"name": "shell.run", "arguments": {"command": "rm -rf /"}})
    check("denied call is refused, not confirmed", not r.ok and not r.needs_confirmation)

    entries = list(audit_dir.glob("calls-*.jsonl"))
    lines = [line for path in entries for line in path.read_text().splitlines()]
    check("every call audited", len(lines) >= 8, f"{len(lines)} lines")
    check("audit keeps refusals", any('"allowed": false' in line for line in lines))


def test_memory(tmp: Path) -> None:
    from pipeline.memory.store import MemoryStore

    root = tmp / "memory"
    store = MemoryStore(root)
    p = store.upsert_fact("piano", "The user plays piano and owns a K3")
    check("fact written as Markdown", p.exists() and p.parent.name == "facts")
    check("fact round-trip", store.get("piano") == "The user plays piano and owns a K3")

    store.upsert_fact("backup", "Backups run nightly and land in /srv/snapshots")
    res = store.search("backup snapshots")
    check("search finds fact", bool(res) and res[0]["key"] == "backup")
    check("search snippet", "snapshot" in res[0]["snippet"].lower())

    # Upserting the same fact must replace its index row, not duplicate it.
    store.upsert_fact("backup", "Backups run hourly and land in /srv/snapshots")
    res = store.search("backup snapshots")
    check("upsert does not duplicate search rows",
          len([r for r in res if r["key"] == "backup"]) == 1, str(res))
    check("upsert updates the indexed value", "hourly" in res[0]["snippet"].lower())

    store.add_session("Talked about backups; the user keeps weekly copies.")
    check("session file", any((root / "sessions").glob("*.md")))

    stats = store.stats()
    check("index covers files", stats["indexed"] == stats["md_files"] >= 3, str(stats))
    check("fts5 available", stats["fts5"])

    # index is disposable: delete it, rebuild from Markdown, search again
    store.db_path.unlink()
    check("reindex rebuilds", store.reindex() >= 3 and store.search("piano")[0]["key"] == "piano")

    check("delete removes file", store.delete_fact("piano") and store.get("piano") is None)


def test_memory_tools(tmp: Path) -> None:
    from pipeline.tools.audit import AuditLogger
    from pipeline.tools.executor import Executor

    os.environ["AGENT_MEMORY_DIR"] = str(tmp / "memtools")
    ex = Executor(audit=AuditLogger(directory=tmp / "audit2"))
    r = ex.execute({"name": "mem.write", "arguments": {"key": "snack", "value": "likes almonds"}})
    check("mem.write tool", r.ok and r.executed)
    r = ex.execute({"name": "mem.read", "arguments": {"key": "snack"}})
    check("mem.read tool", r.ok and "almonds" in r.output)
    r = ex.execute({"name": "mem.read", "arguments": {}})
    check("mem.read profile", r.ok and "Profile" in r.output)


def test_brain_registry() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("serve_llm", ROOT / "tools" / "serve_llm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    e2b = mod.load_brain("gemma-4-e2b")
    check("gemma registry entry", e2b["reply_format"] == "gemma"
          and e2b["gguf"].endswith("Q4_K_M.gguf"))
    qwen = mod.load_brain("qwen35-08b-emotion")
    check("qwen registry entry", qwen["reply_format"] == "json")


def test_daemon_memory(tmp: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "companiond", ROOT / "tools" / "companiond.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from pipeline.memory.store import MemoryStore

    store = MemoryStore(tmp / "daemon-mem")
    store.upsert_fact("coffee", "The user drinks flat whites")
    comp = mod.Companion("http://127.0.0.1:1/v1", "test", "persona", memory=store)
    block = comp._memory_block("what coffee do I drink?")
    check("daemon injects memory", "flat whites" in block and "coffee" in block)
    check("daemon memory stays empty without a match",
          comp._memory_block("quantum chromodynamics") == "")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-runtime-") as td:
        tmp = Path(td)
        print("[runtime tests]")
        test_parse()
        test_policy()
        test_executor(tmp)
        test_memory(tmp)
        test_memory_tools(tmp)
        test_brain_registry()
        test_daemon_memory(tmp)
    print(f"\n[runtime tests] {len(PASSES)} checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
