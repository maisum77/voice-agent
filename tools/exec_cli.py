#!/usr/bin/env python3
"""Run one tool call through policy + executor from the command line.

    make exec TOOL=sys.info ARGS='{"what":"cpu"}'
    make exec TOOL=fs.list ARGS='{"path":"~"}'
    make exec TOOL=sys.service ARGS='{"action":"restart","name":"ssh"}' CONFIRM=1

The same gate the daemon and the voice loop use: policy first, executor
second, audit log for both. ``CONFIRM=1`` answers the confirmation prompt;
without it, confirm-tier calls stop at the prompt and print the reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.tools.executor import Executor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, help="function name from schema.py")
    ap.add_argument("--args", default="{}", help="JSON object of arguments")
    ap.add_argument("--confirm", action="store_true",
                    help="answer the confirmation prompt (Tier-2 actions)")
    ap.add_argument("--user-text", default="", help="what the user asked, for policy context")
    args = ap.parse_args()

    try:
        call_args = json.loads(args.args)
    except ValueError as exc:
        print(f"error: --args is not JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(call_args, dict):
        print("error: --args must be a JSON object", file=sys.stderr)
        return 2

    result = Executor().execute({"name": args.tool, "arguments": call_args},
                                user_text=args.user_text, confirmed=args.confirm)
    if result.needs_confirmation:
        print(f"confirmation required: {result.confirm_reason}")
        print("re-run with --confirm (or CONFIRM=1 through make) to proceed")
        return 3
    if result.ok:
        print(result.output)
        return 0
    print(f"error: {result.error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
