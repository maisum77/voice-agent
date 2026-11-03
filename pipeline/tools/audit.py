"""Append-only audit log for every tool call the runtime makes.

The plan's phase on OS control: "the agent runs as its own unprivileged user,
and every tool call lands in an audit log". An AI that controls an OS will
occasionally misunderstand a request; when that happens the answer to "what
did it actually do" has to come from disk, not from memory.

One JSON object per line. Never rewritten, nothing deleted. The file lives
outside the repository (``~/.agent/audit/`` by default, ``AGENT_AUDIT_DIR``
to override) so wiping a checkout does not wipe the history.

Large argument values (file contents, command output) are previewed rather
than embedded, for the same reason logs do not store secrets.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

PREVIEW_CHARS = 200


def default_audit_dir() -> Path:
    env = os.environ.get("AGENT_AUDIT_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".agent" / "audit"


def _preview(value: object, limit: int = PREVIEW_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > limit:
        return text[:limit] + f"...[{len(text)} chars]"
    return text


def _redact_args(arguments: dict) -> dict:
    """Keep argument structure, preview long values (fs.write content, commands)."""
    out = {}
    for key, value in arguments.items():
        if isinstance(value, (dict, list)):
            out[key] = _preview(value)
        else:
            out[key] = _preview(value)
    return out


class AuditLogger:
    """Appends one record per tool call, executed or refused."""

    def __init__(self, directory: Path | str | None = None):
        self.directory = Path(directory) if directory else default_audit_dir()
        self.enabled = True

    def path_for(self, ts: float | None = None) -> Path:
        """monthly rotations: calls-YYYY-MM.jsonl, newest is the one used"""
        stamp = ts if ts is not None else time.time()
        return self.directory / time.strftime("calls-%Y-%m.jsonl", time.gmtime(stamp))

    def record(
        self,
        name: str,
        arguments: dict,
        *,
        user_text: str = "",
        risk: str = "",
        allowed: bool,
        confirm_needed: bool = False,
        executed: bool,
        ok: bool,
        error: str | None = None,
        output: str | None = None,
        duration_s: float | None = None,
    ) -> Path:
        if not self.enabled:
            raise RuntimeError("audit logger disabled: tool calls may not run unaudited")
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "user": os.environ.get("USER") or os.environ.get("LOGNAME") or "?",
            "host": socket.gethostname(),
            "name": name,
            "arguments": _redact_args(arguments),
            "user_text": _preview(user_text),
            "risk": risk,
            "allowed": allowed,
            "confirm_needed": confirm_needed,
            "executed": executed,
            "ok": ok,
            "error": (error[:PREVIEW_CHARS] if error else None),
            "output": (output[:PREVIEW_CHARS] if output else None),
            "duration_s": (round(duration_s, 4) if duration_s is not None else None),
        }
        path = self.path_for()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return path
