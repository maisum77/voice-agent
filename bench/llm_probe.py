"""Phase-3 probe: llama-server client behaviour without llama.cpp.

Points the LlamaServer client at an in-process stub that answers the
OpenAI-compatible streaming contract, then checks the three things that
gate the phase:

    1. multi-turn history  (turn 2 knows turn 1 happened)
    2. first-token latency (p95 budget 0.55 s, gate 0.6 s)
    3. cancel mid-stream   (barge-in path stops cleanly)

The real latency gate runs against llama-server on the target hardware
(`tools/serve_llm.py`); this probe exercises the client code paths on any
box, and doubles as a regression harness when the client is refactored.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class StubHandler(BaseHTTPRequestHandler):
    """Streams replies; the reply reflects the *conversation* it received,
    so assertions can prove what the client actually sent."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the probe output clean
        return

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "stub"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        messages = payload.get("messages", [])
        users = [m["content"] for m in messages if m.get("role") == "user"]

        if len(users) >= 2:
            # turn 2: prove turn 1's content reached the server
            text = f"you said {users[0]}"
            n_tokens = 4
            token_delay = 0.01
        else:
            # turn 1: slow stream so cancel has something to interrupt
            text = "hello " * 100
            n_tokens = 100
            token_delay = 0.02

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")  # EOF ends the stream for the client
        self.close_connection = True
        self.end_headers()
        piece_len = max(1, len(text) // n_tokens)
        try:
            for i in range(0, len(text), piece_len):
                chunk = {"choices": [{"delta": {"content": text[i:i + piece_len]}}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(token_delay)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18181)
    args = ap.parse_args()

    from pipeline.realtime.llm_server import LlamaServer

    server = ThreadingHTTPServer(("127.0.0.1", args.port), StubHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = LlamaServer(base_url=f"http://127.0.0.1:{args.port}/v1", model="stub")
    failures = []

    # 0. health
    assert client.ping(), "client.ping() failed against the stub"

    # 1. multi-turn: turn 2's reply must reference turn 1 verbatim
    history = []
    first_at = {"ms": None}
    t0 = time.monotonic()

    def on_token(tok: str) -> None:
        if first_at["ms"] is None:
            first_at["ms"] = (time.monotonic() - t0) * 1000

    r1 = client.stream_generate("My name is Sam.", system_prompt="sys",
                                history=history, on_token=on_token)
    first_token_ms = first_at["ms"] or (time.monotonic() - t0) * 1000
    history.append({"role": "user", "content": "My name is Sam."})
    history.append({"role": "assistant", "content": r1})
    r2 = client.stream_generate("Repeat what I said before.", system_prompt="sys", history=history)
    print(f"turn1: {r1!r}")
    print(f"first token: {first_token_ms:.0f} ms (budget 600)")
    print(f"turn2: {r2!r}")
    if "Sam" not in r2:
        failures.append("multi-turn history did not reach the server")
    if r1.split() != ["hello"] * 100:
        failures.append("stream text interrupted")

    # 2. first-token budget vs the p95 gate
    if first_token_ms > 600:
        failures.append(f"first token {first_token_ms:.0f} ms > 600 ms budget")

    # 3. cancel mid-stream: barge-in stops the intake and stays quiet
    cancel = threading.Event()
    n_tokens = {"n": 0}
    t0 = time.monotonic()
    token_stream = []
    out = client.stream_generate(
        "Talk for a long time.", system_prompt="sys",
        cancel_event=cancel,
        on_token=lambda t: (
            token_stream.append(t),
            cancel.set() if len(token_stream) >= 3 else None,
        ),
    )
    took = time.monotonic() - t0
    print(f"cancel: stopped after {len(out.split())} words in {took * 1000:.0f} ms")
    if len(out.split()) > 25:
        failures.append(f"cancel did not stop generation early ({out.split()[:6]}...)")

    server.shutdown()
    if failures:
        print("\nFAIL:", "; ".join(failures))
        return 1
    print("\nPASS: history, first-token budget and cancel all behave.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
