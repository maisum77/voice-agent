#!/usr/bin/env python3
"""The command line for persistent memory (Markdown source of truth + index).

Human entry points, so the memory store is never a black box only the
assistant can touch:

    make memory-find Q="where are the snapshots"
    .venv/bin/python tools/memory_cli.py add piano "user plays, owns a K3"
    .venv/bin/python tools/memory_cli.py get piano
    .venv/bin/python tools/memory_cli.py keys
    .venv/bin/python tools/memory_cli.py find "music" -k 5
    .venv/bin/python tools/memory_cli.py session "Talked about backups; user keeps copies weekly"
    .venv/bin/python tools/memory_cli.py stats
    .venv/bin/python tools/memory_cli.py reindex
    .venv/bin/python tools/memory_cli.py delete piano

Every fact lives as ``~/.agent/memory/facts/<slug>.md`` with plain
frontmatter; the SQLite index (``.index.sqlite3``) is a disposable cache
that ``reindex`` rebuilds from the files at any time.

The same store backs the agent's ``mem.read`` / ``mem.write`` tool handlers
(pipeline/tools/executor.py) and the companion daemon, so the CLI, the model
and the user are always looking at exactly one source of truth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.memory.store import MemoryStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="create or replace a fact")
    p_add.add_argument("key")
    p_add.add_argument("value")
    p_add.add_argument("--kind", choices=("facts", "projects"), default="facts")
    p_add.add_argument("--source", default="user")

    p_get = sub.add_parser("get", help="print one fact's value")
    p_get.add_argument("key")
    p_get.add_argument("--kind", choices=("facts", "projects"), default="facts")

    p_del = sub.add_parser("delete", help="remove a fact file")
    p_del.add_argument("key")
    p_del.add_argument("--kind", choices=("facts", "projects"), default="facts")

    sub.add_parser("keys", help="list remembered keys")

    p_find = sub.add_parser("find", help="rank memory against a query")
    p_find.add_argument("query")
    p_find.add_argument("-k", type=int, default=5)

    p_ses = sub.add_parser("session", help="append a conversation summary block")
    p_ses.add_argument("summary")

    sub.add_parser("profile", help="print the profile summary")
    sub.add_parser("stats", help="store layout and index state")
    sub.add_parser("reindex", help="rebuild the SQLite index from the Markdown files")

    args = ap.parse_args()
    store = MemoryStore()

    if args.cmd == "add":
        path = store.upsert_fact(args.key, args.value, source=args.source, kind=args.kind)
        print(f"saved: {path}")
    elif args.cmd == "get":
        value = store.get(args.key, kind=args.kind)
        if value is None:
            print(f"nothing remembered under key {args.key!r}", file=sys.stderr)
            return 1
        print(value)
    elif args.cmd == "delete":
        removed = store.delete_fact(args.key, kind=args.kind)
        if removed:
            print(f"deleted: {args.key}")
        else:
            print(f"no such key: {args.key}", file=sys.stderr)
            return 1
    elif args.cmd == "keys":
        for key in store.keys():
            print(key)
    elif args.cmd == "find":
        rows = store.search(args.query, k=args.k)
        if not rows:
            print("no memory matched", file=sys.stderr)
            return 1
        for r in rows:
            print(f"[{r['score']:>7}] {r['kind']}/{r['key']}  {r['path']}")
            print(f"          {r['snippet']}")
    elif args.cmd == "session":
        print(f"appended: {store.add_session(args.summary)}")
    elif args.cmd == "profile":
        print(store.profile_summary())
    elif args.cmd == "stats":
        for k, v in store.stats().items():
            print(f"  {k}: {v}")
    elif args.cmd == "reindex":
        n = store.reindex()
        print(f"indexed {n} Markdown files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
