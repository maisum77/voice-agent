"""The persona brain behind a llama.cpp server (OpenAI-compatible streaming).

Plan section 4.4 / phase 3: model code lives in its own process, the agent
process consumes a *socket*. Swapping the 2B student for the 0.8B
de-escalation tier or the 4B upgrade is a restart of llama-server, not a
code change, and the KV cache survives across turns inside the server.

The conversation history is the six-turn ring buffer from the plan: the
persona system prompt is pinned in front, the oldest turns drop rather
than summarise (the persona prompt already carries the relationship
context), and prefill stays near the ~500-token budget indefinitely.

Generation contract (table 9 / section 4.4):

    temperature 0.7  top-p 0.9  max 160 tokens \u00b7 stop on double-newline
    first token p95 <= 0.55 s   (bench/latency.py gate: 0.6 s)
"""
from __future__ import annotations

import json
import threading
import time
from typing import Callable, Optional

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "qwen35-2b-emotion"


class HistoryRing:
    """The last N user/assistant turns; the oldest drop, newest kept."""

    def __init__(self, max_turns: int = 6):
        self.max_turns = int(max_turns)
        self.messages: list[dict] = []

    def append(self, user: str, assistant: str) -> None:
        self.messages.append({"role": "user", "content": user})
        self.messages.append({"role": "assistant", "content": assistant})
        over = len(self.messages) - 2 * self.max_turns
        if over > 0:
            self.messages = self.messages[over:]

    def copy(self) -> list[dict]:
        return list(self.messages)

    def __len__(self) -> int:
        return len(self.messages) // 2


class LlamaServer:
    """Streaming client for llama-server's /v1/chat/completions."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 api_key: str = "local", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    # -- health ----------------------------------------------------------
    def ping(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/models", headers=self._headers, timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def wait_ready(self, seconds: float = 30.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.ping():
                return True
            time.sleep(0.25)
        return False

    # -- generation ------------------------------------------------------
    def stream_generate(
        self,
        user_text: str,
        system_prompt: str,
        cancel_event: Optional[threading.Event] = None,
        history: Optional[list] = None,
        on_token: Optional[Callable[[str], None]] = None,
        max_tokens: int = 160,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop: Optional[list[str]] = None,
    ) -> str:
        """Stream one reply; returns the full text. Raises on failure."""
        cancel_event = cancel_event or threading.Event()
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history or [])
        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stop": list(stop) if stop else ["\n\n"],
        }
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers, data=json.dumps(payload),
                stream=True, timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(
                f"llama-server unreachable at {self.base_url}: {exc}"
            ) from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"llama-server returned {resp.status_code}: {resp.text[:200]}"
            )

        collected: list[str] = []
        generated = ""
        try:
            for line in resp.iter_lines(decode_unicode=True):
                if cancel_event.is_set():
                    break
                if not line or not line.startswith("data:"):
                    continue
                body = line[len("data:"):].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except ValueError:
                    continue
                choices = chunk.get("choices") or [{}]
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                generated += delta
                collected.append(delta)
                if on_token is not None:
                    try:
                        on_token(delta)
                    except Exception:
                        pass
                # Keep parity with the client-side stop; llama-server also
                # enforces it when started with --stop.
                hit_stop = any(s in generated for s in payload["stop"])
                if hit_stop:
                    break
        finally:
            resp.close()
        text = "".join(collected)
        # Trim anything after the stop sequence: the server-streamed text can
        # overshoot by a chunk.
        for s in payload["stop"]:
            if s in text:
                text = text.split(s)[0]
                break
        return text

    # compatibility shim so the VoiceLoop can call one interface
    def generate(self, *args, **kwargs) -> str:
        return self.stream_generate(*args, **kwargs)
