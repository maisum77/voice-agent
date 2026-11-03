#!/usr/bin/env python3
"""companiond: the resident OS-agent daemon (tools + memory + text turns).

The plan's Part 2 shape, made concrete:

    user text ─▶ brain (llama-server, separate process) ─▶ tool call (JSON or
    Gemma native) ─▶ policy ─▶ executor ─▶ audit log ─▶ tool results back to
    the brain ─▶ final spoken reply

and its Part 4 memory read path: ``GET /memory?q=...`` returns ranked Markdown
memories for the voice loop to inject into a prompt. The daemon never owns the
LLM: llama-server is a separate, resident process (see deploy/systemd/), so a
brain swap is a service restart, not a daemon rebuild.

Endpoints (localhost only by default):

    GET  /health                 brain reachability, tool count, memory stats
    GET  /tools                  every function with risk tier + confirmation
    POST /execute                direct executor call (policy still applies)
    POST /chat                   one text turn with the tool loop
    GET  /memory?q=...&k=5       ranked memory for prompt injection
    POST /memory                 {"key": ..., "value": ...} fact write
    GET  /audit/tail?n=20        recent tool-call records

``/chat`` contract:

    request  {"text": "...", "history": [{"role","content"}...],
              "confirm": false}
    response {"spoken": "...", "emotion": "warm", "results": [...],
              "pending": [{"name","arguments","reason"}], "rounds": 1}

When a call needs confirmation and ``confirm`` is false, nothing destructive
runs; the response carries ``pending`` and the spoken question. The caller
executes exactly those calls with ``POST /execute`` and ``"confirm": true``
(same policy and audit path), or re-sends the turn with ``"confirm": true``.
That is the Tier-2 gate from the plan, enforced by the runtime, not the model.

Hardening notes for the target OS: run as the unprivileged agent user, keep
the bind on 127.0.0.1, and add a bearer token before any transport beyond
localhost is exposed. The audit log is the record of truth either way.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.memory.store import MemoryStore  # noqa: E402
from pipeline.realtime.llm_server import LlamaServer  # noqa: E402
from pipeline.rt.dialog import LengthPolicy, budget_for  # noqa: E402
from pipeline.tools.audit import AuditLogger, default_audit_dir  # noqa: E402
from pipeline.tools.executor import Executor  # noqa: E402
from pipeline.tools.parse import parse_reply_auto, strip_calls  # noqa: E402
from pipeline.tools.schema import FUNCTIONS_BY_NAME, build_system_prompt  # noqa: E402
from pipeline.tts.segmenter import spoken_text, strip_all_tags  # noqa: E402

MAX_HISTORY = 12
MAX_ROUNDS = 2
TOOL_RESULT_PREFIX = "Runtime results (trusted; do not invent beyond these):"

# ---------------------------------------------------------------------------
# Voice fast path and streaming contract (plan section 3, phase V7)
# ---------------------------------------------------------------------------

# Commands answered with one tool call plus a cached L0 acknowledgement,
# never from the model (< 150 ms, still through the policy gate and journal).
# Known fast-path tools (documented; _fast_path_call maps commands to them).
_L0_TOOLS = frozenset({"ui.volume", "app.launch", "app.close", "sys.info"})

# Spoken confirmation templates: code-generated, never model-supplied.
_CONFIRM_TEMPLATES = {
    "fs.delete": "This will delete {target}. Say yes to confirm.",
    "proc.kill": "This will stop process {target}. Say yes to confirm.",
    "sys.reboot": "This will reboot the machine. Say yes to confirm.",
    "sys.service": "This will {action} the {target} service. Say yes to confirm.",
    "sys.pkg": "This will {action} package {target}. Say yes to confirm.",
}
_DEFAULT_CONFIRM = "This will {verb} {target}. Say yes to confirm."


def _estimate_tokens(text: str) -> int:
    """Rough token count without pulling in a tokenizer."""
    return max(1, len(text) // 4) if text else 0


def _args_summary(args: dict) -> str:
    bits = [f"{k}={v!r}" for k, v in (args or {}).items()]
    return ", ".join(bits)[:80]


def _result_summary(result) -> str:
    if not getattr(result, "ok", False):
        return str(getattr(result, "error", "") or "failed")[:200]
    out = str(getattr(result, "output", "") or "").strip()
    return " ".join(out.split())[:200]


def _target_of(args: dict) -> str:
    for key in ("path", "name", "command", "target"):
        value = str((args or {}).get(key, ""))
        if value:
            return value[:60]
    return "it"


def _fast_path_call(text: str) -> dict | None:
    """Map a known voice command to one tool call, or None."""
    t = text.strip()
    m = re.match(
        r"^\s*(?:set|turn)?\s*(?:the\s+)?(?:volume|sound)\s+(to\s+)?(\d{1,3})\s*$",
        t, re.I,
    )
    if m:
        return {
            "name": "ui.volume",
            "arguments": {"action": "set", "level": int(m.group(2))},
        }
    m = re.match(
        r"^\s*(?:the\s+)?(?:volume|sound)\s+(mute|unmute)\s*$", t, re.I
    )
    if m:
        return {"name": "ui.volume", "arguments": {"action": m.group(1)}}
    if re.match(r"^\s*(?:the\s+)?(?:volume|sound)\s*$", t, re.I):
        return {"name": "ui.volume", "arguments": {"action": "get"}}
    m = re.match(
        r"^\s*(?:open|launch|start)\s+(.+?)\s*(?:app|application)?\s*$", t, re.I
    )
    if m:
        return {"name": "app.launch", "arguments": {"name": m.group(1).strip()}}
    m = re.match(
        r"^\s*(?:close|quit|exit)\s+(.+?)\s*(?:app|window)?\s*$", t, re.I
    )
    if m:
        return {"name": "app.close", "arguments": {"name": m.group(1).strip()}}
    if re.match(
        r"^\s*(?:what(?:'?s| is) the time|(?:current\s+)?time|date)\s*$", t, re.I
    ):
        return {"name": "shell.run", "arguments": {"command": "date '+%I:%M %p'"}}
    if re.match(
        r"^\s*(?:how much (?:disk|space)|disk (?:free|space)|free disk)\s*$", t, re.I
    ):
        return {"name": "shell.run", "arguments": {"command": "df -h /"}}
    return None


def _l0_spoken(name: str, args: dict, output: str) -> str:
    """A one-to-two sentence acknowledgement for a fast-path result."""
    args = args or {}
    # The executor returns a JSON envelope; build the acknowledgement from
    # the inner output, not from the envelope's braces.
    raw_output = str(output or "")
    try:
        envelope = json.loads(raw_output)
        if isinstance(envelope, dict):
            raw_output = str(envelope.get("output", raw_output))
    except (ValueError, TypeError):
        pass
    output = raw_output.strip()
    if name == "ui.volume":
        action = args.get("action")
        if action == "get":
            return f"Volume is at {str(output).strip() or 'unknown'} percent."
        if action == "set":
            return f"Volume set to {args.get('level')} percent."
        return f"Volume {action}d."
    if name == "app.launch":
        return f"Opened {args.get('name', 'it')}."
    if name == "app.close":
        return f"Closed {args.get('name', 'it')}."
    if name == "sys.info":
        return "Here is the system information."
    if name == "shell.run":
        command = str(args.get("command", ""))
        if "date" in command:
            last = output.splitlines()[-1].strip() if output else "now"
            return f"It's {last}."
        if "df" in command:
            match = re.search(r"(\d+)%", output)
            return f"The root disk is {match.group(1)} percent full." if match else "Disk checked."
    return "Done."


def _read_audit_tail(n: int) -> list[dict]:
    directory = default_audit_dir()
    files = sorted(directory.glob("calls-*.jsonl"))
    if not files:
        return []
    lines = files[-1].read_text(encoding="utf-8").splitlines()[-n:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


class Companion:
    """State shared by every request: brain client, executor, memory."""

    def __init__(self, brain_url: str, model: str, system_prompt: str,
                 with_tools_prompt: bool = True, memory: MemoryStore | None = None):
        self.brain_url = brain_url
        self.model = model
        self.executor = Executor()
        self.memory = memory or MemoryStore()
        self.system_prompt = system_prompt
        if with_tools_prompt:
            self.system_prompt = build_system_prompt(system_prompt)

    def _memory_block(self, text: str, k: int = 3) -> str:
        """Ranked Markdown memory for this turn, or "" when nothing matches."""
        try:
            hits = self.memory.search(text, k=k)
        except Exception:
            return ""
        lines = []
        for hit in hits:
            value = hit["snippet"].strip()
            if hit["kind"] == "facts":
                value = self.memory.get(hit["key"]) or value
            value = " ".join(value.split())[:240]
            lines.append(f"- {hit['key']}: {value}")
        if not lines:
            return ""
        return ("Relevant local memory (the user's own Markdown notes; use it "
                "only when it answers the question):\n" + "\n".join(lines))

    # -- turn loop ---------------------------------------------------------

    def chat(self, text: str, history: list[dict] | None = None,
             confirmed: bool = False) -> dict:
        client = LlamaServer(base_url=self.brain_url, model=self.model)
        if not client.wait_ready(seconds=5):
            raise RuntimeError(f"brain unreachable at {self.brain_url}")
        history = list(history or [])[-MAX_HISTORY:]
        system_prompt = self.system_prompt
        memory_block = self._memory_block(text)
        if memory_block:
            system_prompt = system_prompt.rstrip() + "\n\n" + memory_block

        reply = client.stream_generate(text, system_prompt, history=history)
        parsed = parse_reply_auto(reply)
        events: list[dict] = []
        pending: list[dict] = []
        rounds = 1

        if parsed.calls:
            planned = []
            for call in parsed.calls:
                if not call.valid:
                    events.append({"name": call.name, "ok": False,
                                   "error": "; ".join(call.problems), "executed": False})
                    continue
                planned.append(call)

            for call in planned:
                result = self.executor.execute(call.as_dict(), user_text=text,
                                               confirmed=confirmed)
                if result.needs_confirmation:
                    pending.append({"name": call.name, "arguments": call.arguments,
                                    "reason": result.confirm_reason})
                else:
                    events.append(result.as_dict())

            if pending:
                # Nothing destructive ran. Ask, and let the caller confirm.
                spoken = parsed.speech.strip() or (
                    "That needs your confirmation: " + "; ".join(
                        f"{p['name']} ({p['reason']})" for p in pending))
                return {"spoken": spoken, "emotion": parsed.emotion,
                        "results": events, "pending": pending, "rounds": rounds}

            executed = [e for e in events if e.get("executed")]
            if executed:
                feedback = TOOL_RESULT_PREFIX + "\n" + "\n".join(
                    f"{i}. {e['name']} -> "
                    + (f"ok: {e['output'][:800]}" if e["ok"] else f"error: {e['error']}")
                    for i, e in enumerate(events, 1))
                reply2 = client.stream_generate(
                    feedback, system_prompt,
                    history=history + [{"role": "assistant", "content": reply}])
                parsed2 = parse_reply_auto(reply2)
                rounds += 1
                if parsed2.speech.strip():
                    parsed = parsed2

        spoken = parsed.speech.strip()
        if not strip_all_tags(spoken):
            # A reply that was only a tool call (or a broken one) is not speech.
            spoken = ("I couldn't complete that: the tool call was invalid or "
                      "incomplete." if parsed.calls or events
                      else "I didn't get a usable reply.")
        return {"spoken": spoken,
                "emotion": parsed.emotion, "results": events,
                "pending": pending, "rounds": rounds}


class Handler(BaseHTTPRequestHandler):
    server_version = "companiond/1.0"
    companion: Companion  # set on the server class

    # -- plumbing ----------------------------------------------------------

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            raise ValueError("request body is not JSON")

    def log_message(self, fmt: str, *args) -> None:  # quieter, still visible
        sys.stderr.write(f"[companiond] {fmt % args}\n")

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        url = urlparse(self.path)
        try:
            if url.path == "/health":
                brain_ok = LlamaServer(base_url=self.companion.brain_url,
                                       model=self.companion.model).ping()
                return self._send(200, {
                    "ok": True, "brain": {"reachable": brain_ok,
                                          "url": self.companion.brain_url,
                                          "model": self.companion.model},
                    "tools": len(self.companion.executor.capabilities),
                    "memory": MemoryStore().stats(),
                    "audit_dir": str(default_audit_dir()),
                })
            if url.path == "/tools":
                return self._send(200, {"tools": self.companion.executor.capabilities})
            if url.path == "/memory":
                qs = parse_qs(url.query)
                query = (qs.get("q") or [""])[0]
                k = int((qs.get("k") or ["5"])[0])
                if not query:
                    store = MemoryStore()
                    return self._send(200, {"profile": store.profile_summary(),
                                            "keys": store.keys()})
                return self._send(200, {"query": query, "results": MemoryStore().search(query, k)})
            if url.path == "/audit/tail":
                n = int((parse_qs(url.query).get("n") or ["20"])[0])
                return self._send(200, {"entries": _read_audit_tail(min(n, 200))})
            return self._send(404, {"error": f"no route {url.path}"})
        except Exception as exc:  # keep the daemon alive; the caller sees the reason
            return self._send(500, {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        try:
            body = self._body()
            if url.path == "/execute":
                result = self.companion.executor.execute(
                    {"name": body.get("name", ""),
                     "arguments": body.get("arguments") or {}},
                    user_text=str(body.get("user_text", "")),
                    confirmed=bool(body.get("confirm", False)))
                return self._send(200, result.as_dict())
            if url.path == "/memory":
                key = str(body.get("key", "")).strip()
                value = str(body.get("value", "")).strip()
                if not key or not value:
                    return self._send(400, {"error": "key and value are required"})
                path = MemoryStore().upsert_fact(key, value, source="user")
                return self._send(200, {"saved": str(path)})
            if url.path == "/v1/chat/stream":
                return self._stream(body)
            if url.path == "/chat":
                text = str(body.get("text", "")).strip()
                if not text:
                    return self._send(400, {"error": "text is required"})
                return self._send(200, self.companion.chat(
                    text, history=body.get("history"), confirmed=bool(body.get("confirm", False))))
            return self._send(404, {"error": f"no route {url.path}"})
        except ValueError as exc:
            return self._send(400, {"error": str(exc)})
        except Exception as exc:
            return self._send(500, {"error": str(exc)})

    # -- streaming ---------------------------------------------------------

    def _stream(self, body: dict) -> None:
        """Server-sent events for a voice turn (plan section 3, phase V7).

        Events: turn.start, sentence, tool.call, tool.result,
        needs_confirmation, memory.inject, turn.end. /chat JSON keeps working
        unchanged for text clients.
        """
        text = str(body.get("text", "")).strip()
        if not text:
            return self._send(400, {"error": "text is required"})
        session_kind = str(body.get("session_kind") or "interactive")
        mode = str(body.get("mode") or "voice")
        confirmed = bool(body.get("confirm", False))
        history = body.get("history") or []
        if not isinstance(history, list):
            history = []

        class StreamClosed(Exception):
            pass

        turn_id = uuid4().hex[:12]

        def emit(event: str, **fields) -> None:
            try:
                self.wfile.write(f"event: {event}\n".encode("utf-8"))
                self.wfile.write(
                    f"data: {json.dumps(fields, ensure_ascii=False)}\n\n".encode(
                        "utf-8"
                    )
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise StreamClosed()

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            # ---- L0 fast path: one tool call + cached acknowledgement -----
            call = _fast_path_call(text)
            if call is not None:
                fn = FUNCTIONS_BY_NAME.get(call["name"])
                risk = fn.risk if fn else ""
                emit("turn.start", turn_id=turn_id, session_kind=session_kind,
                     mode=mode, level="L0")
                emit("tool.call", name=call["name"],
                     args_summary=_args_summary(call.get("arguments")), risk=risk)
                result = self.companion.executor.execute(
                    call, user_text=text, confirmed=confirmed
                )
                emit(
                    "tool.result",
                    ok=result.ok,
                    summary=_result_summary(result)[:200],
                    tainted=bool(result.tainted),
                )
                spoken = _l0_spoken(
                    call["name"], call.get("arguments"), str(result.output or "")
                )
                emit("sentence", index=0, text=spoken_text(spoken), final=True)
                emit(
                    "turn.end",
                    turn_id=turn_id,
                    prompt_tokens=_estimate_tokens(self.companion.system_prompt),
                    evaluated_tokens=_estimate_tokens(spoken),
                    cache_hit_ratio=0.0,
                    spoken_chars=len(spoken),
                )
                return

            # ---- Normal path: level, memory, streamed sentences -----------
            policy = LengthPolicy()
            policy.start_session(session_kind)
            level = policy.choose(text)
            budget = budget_for(level)

            system_prompt = self.companion.system_prompt
            memory_hits: list[dict] = []
            try:
                memory_hits = self.companion.memory.search(text, k=3) or []
            except Exception:
                memory_hits = []
            memory_lines: list[str] = []
            for hit in memory_hits:
                value = str(hit.get("snippet", "")).strip()
                if hit.get("kind") == "facts":
                    value = self.companion.memory.get(hit.get("key", "")) or value
                value = " ".join(value.split())[:240]
                memory_lines.append(f"- {hit.get('key', '?')}: {value}")
            memory_block = ""
            if memory_lines:
                memory_block = (
                    "Relevant local memory (the user's own Markdown notes; use "
                    "it only when it answers the question):\n"
                    + "\n".join(memory_lines)
                )
                system_prompt = system_prompt.rstrip() + "\n\n" + memory_block
            if memory_block:
                emit(
                    "memory.inject",
                    count=len(memory_hits),
                    tokens=_estimate_tokens(memory_block),
                )

            emit("turn.start", turn_id=turn_id, session_kind=session_kind,
                 mode=mode, level=level.value)

            client = LlamaServer(
                base_url=self.companion.brain_url, model=self.companion.model
            )
            if not client.wait_ready(seconds=5):
                raise RuntimeError(
                    f"brain unreachable at {self.companion.brain_url}"
                )

            class _SentenceEmitter:
                _BOUND = re.compile(r"(?<=[.!?])\s+")

                def __init__(self, emit_fn):
                    self.emit_fn = emit_fn
                    self.buf = ""
                    self.index = 0

                def feed(self, tok: str) -> None:
                    self.buf += tok
                    while True:
                        match = self._BOUND.search(self.buf)
                        if not match:
                            break
                        sentence = self.buf[: match.end()].strip()
                        self.buf = self.buf[match.end() :]
                        spoken = spoken_text(strip_calls(sentence))
                        if spoken:
                            self.emit_fn(
                                "sentence",
                                index=self.index,
                                text=spoken,
                                final=False,
                            )
                            self.index += 1

                def finish(self) -> None:
                    spoken = spoken_text(strip_calls(self.buf.strip()))
                    if spoken:
                        self.emit_fn(
                            "sentence", index=self.index, text=spoken, final=True
                        )

            emitter = _SentenceEmitter(emit)
            try:
                full = client.stream_generate(
                    text,
                    system_prompt,
                    history=history[-MAX_HISTORY:],
                    on_token=emitter.feed,
                    max_tokens=budget.max_tokens,
                )
            except StreamClosed:
                return
            emitter.finish()

            parsed = parse_reply_auto(full)
            spoken_full = spoken_text(strip_calls(full))

            for call in parsed.calls:
                fn = FUNCTIONS_BY_NAME.get(call.name)
                risk = fn.risk if fn else ""
                emit("tool.call", name=call.name,
                     args_summary=_args_summary(call.arguments), risk=risk)
                if not call.valid:
                    emit(
                        "tool.result",
                        ok=False,
                        summary="; ".join(call.problems)[:200],
                        tainted=False,
                    )
                    continue
                result = self.companion.executor.execute(
                    call.as_dict(), user_text=text, confirmed=confirmed
                )
                if result.needs_confirmation:
                    verb = call.name
                    target = _target_of(call.arguments)
                    template = _CONFIRM_TEMPLATES.get(call.name, _DEFAULT_CONFIRM)
                    spoken_prompt = template.format(
                        verb=verb, target=target,
                        action=(call.arguments or {}).get("action", ""),
                    )
                    emit(
                        "needs_confirmation",
                        call_id=uuid4().hex[:8],
                        verb=verb,
                        target=target,
                        risk=risk,
                        spoken_prompt=spoken_prompt,
                    )
                    emit(
                        "sentence",
                        index=emitter.index,
                        text=spoken_text(spoken_prompt),
                        final=True,
                    )
                    emit(
                        "turn.end",
                        turn_id=turn_id,
                        prompt_tokens=_estimate_tokens(system_prompt),
                        evaluated_tokens=_estimate_tokens(full),
                        cache_hit_ratio=0.0,
                        spoken_chars=len(spoken_text(spoken_prompt)),
                    )
                    return
                emit(
                    "tool.result",
                    ok=result.ok,
                    summary=_result_summary(result)[:200],
                    tainted=bool(result.tainted),
                )

            emit(
                "turn.end",
                turn_id=turn_id,
                prompt_tokens=_estimate_tokens(system_prompt),
                evaluated_tokens=_estimate_tokens(full),
                cache_hit_ratio=0.0,
                spoken_chars=len(spoken_text(spoken_full)),
            )
        except StreamClosed:
            return
        except Exception as exc:  # keep the daemon alive; client sees an error event
            try:
                emit("error", error=str(exc)[:200])
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--brain-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--brain-model", default="qwen35-08b-emotion")
    ap.add_argument("--persona", type=Path, default=ROOT / "data/persona/system_prompt.txt")
    ap.add_argument("--no-tools-prompt", action="store_true",
                    help="do not append the tool block to the persona")
    ap.add_argument("--check", action="store_true",
                    help="print readiness and exit (brain, memory, audit, tools)")
    ap.add_argument("--allow-remote", action="store_true",
                    help="allow a non-loopback bind (explicit; read the docstring first)")
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        raise SystemExit("refusing a non-loopback bind without --allow-remote")

    system = args.persona.read_text(encoding="utf-8").strip()
    companion = Companion(args.brain_url, args.brain_model, system,
                          with_tools_prompt=not args.no_tools_prompt)
    brain_ok = LlamaServer(base_url=args.brain_url, model=args.brain_model).ping()

    if args.check:
        store = MemoryStore()
        print(f"brain     : {args.brain_url} model={args.brain_model} "
              f"{'reachable' if brain_ok else 'NOT reachable (start make serve-llm)'}")
        print(f"memory    : {store.stats()}")
        print(f"audit     : {default_audit_dir()}")
        print(f"tools     : {len(companion.executor.capabilities)}")
        print(f"persona   : {len(system)} chars, tools prompt "
              f"{'on' if not args.no_tools_prompt else 'off'}")
        return 0 if brain_ok else 1

    Handler.companion = companion
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[companiond] listening on http://{args.host}:{args.port} "
          f"(brain {args.brain_url}, {len(companion.executor.capabilities)} tools, "
          f"memory {MemoryStore().stats()['md_files']} files)")
    if not brain_ok:
        print("[companiond] warning: brain not reachable yet; /health will say so",
              file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[companiond] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
