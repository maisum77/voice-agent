"""Parse the tool-call channel out of a model reply.

The contract is a JSON block, optionally preceded by a delivery tag::

    [emotion:serious]<tool_call>{"name":"fs.delete","arguments":{"path":"/tmp/x"}}</tool_call>Remove it?

Qwen's native tool format is also accepted as a fallback, because a base
model that has not fully learned the JSON form will sometimes emit XML::

    <tool_call><function=fs.delete><parameter=path>/tmp/x</parameter></function></tool_call>

Parsing is intentionally strict. A call that does not match the schema is
returned as an error, never silently repaired: the policy layer decides what
to do with it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .schema import FUNCTIONS_BY_NAME, validate_call

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
DANGLING_TOOL_RE = re.compile(r"<tool_call>.*$", re.DOTALL)
XML_FUNCTION_RE = re.compile(
    r"<function=([A-Za-z_][\w.]*)>(.*?)</function>", re.DOTALL
)
XML_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z_][\w]*)>\s*(.*?)\s*</parameter>", re.DOTALL
)
EMOTION_RE = re.compile(r"\[emotion:(neutral|amused|warm|focused|serious)\]")


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    raw: str = ""

    @property
    def valid(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class ParsedReply:
    calls: list[ToolCall]
    speech: str
    emotion: str | None
    errors: list[str] = field(default_factory=list)
    fmt: str = "json"

    @property
    def has_valid_call(self) -> bool:
        return any(c.valid for c in self.calls)


def _coerce(value, type_name: str):
    if type_name == "integer":
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if type_name == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)
    if type_name == "string":
        return value if isinstance(value, str) else str(value)
    return value


def _coerce_arguments(name: str, arguments: dict) -> dict:
    fn = FUNCTIONS_BY_NAME.get(name)
    if fn is None:
        return arguments
    types = {p.name: p.type for p in fn.params}
    return {k: _coerce(v, types.get(k, "string")) for k, v in arguments.items()}


def _parse_json_payload(payload: str) -> tuple[str, dict] | None:
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        # Tolerate a fenced block: ```json {...} ```
        payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload.strip())
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("function")
    args = obj.get("arguments", obj.get("args", {}))
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return name, args


def _parse_xml_payload(payload: str) -> tuple[str, dict] | None:
    m = XML_FUNCTION_RE.search(payload)
    if not m:
        return None
    name = m.group(1)
    args = {}
    for pm in XML_PARAM_RE.finditer(m.group(2)):
        args[pm.group(1)] = pm.group(2).strip()
    return name, args


def parse_reply(text: str) -> ParsedReply:
    """Split a model reply into calls and the speech that remains."""
    calls: list[ToolCall] = []
    errors: list[str] = []

    for match in TOOL_CALL_RE.finditer(text):
        payload = match.group(1).strip()
        parsed = _parse_json_payload(payload) or _parse_xml_payload(payload)
        if parsed is None:
            errors.append(f"unparseable tool call: {payload[:120]}")
            calls.append(ToolCall(name="", raw=payload, problems=["unparseable"]))
            continue
        name, args = parsed
        args = _coerce_arguments(name, args)
        problems = validate_call(name, args)
        calls.append(ToolCall(name=name, arguments=args, problems=problems, raw=payload))

    speech = TOOL_CALL_RE.sub("", text)
    dangling = DANGLING_TOOL_RE.search(speech)
    if dangling:
        # A call cut off by the token budget is not a call, but it is also not
        # speech: drop it rather than letting raw JSON reach the TTS path.
        errors.append("unterminated tool call (truncated)")
        calls.append(ToolCall(name="", raw=dangling.group(0)[:200],
                              problems=["unterminated"]))
        speech = speech[:dangling.start()]
    speech = speech.strip()
    emotion_match = EMOTION_RE.search(text)
    return ParsedReply(
        calls=calls,
        speech=speech,
        emotion=emotion_match.group(1) if emotion_match else None,
        errors=errors,
    )


def strip_calls(text: str) -> str:
    """The human-facing text, with every tool-call block removed."""
    return TOOL_CALL_RE.sub("", text).strip()

# ---------------------------------------------------------------------------
# Gemma 4 native tool calls
#
# Gemma's template emits calls as marker-wrapped declarations, with string
# values delimited by a dedicated quote token:
#
#     <|tool_call>call:fs.read{path:<|"|>~/Documents/taxes-2025.csv<|"|>}<tool_call|>
#
# Numbers and booleans are bare. The runtime receives the same
# {"name", "arguments"} shape the JSON contract produces, so policy and the
# executor never care which model spoke.
# ---------------------------------------------------------------------------

GEMMA_STR = '<|"|>'
GEMMA_BLOCK_RE = re.compile(r"<\|tool_call>\s*(.*?)\s*<tool_call\|>", re.DOTALL)
DANGLING_GEMMA_RE = re.compile(r"<\|tool_call>.*$", re.DOTALL)
GEMMA_BARE_RE = re.compile(r"(?<![\w])call:([A-Za-z_][\w.]*)\s*\{(.*?)\}(?=\s|$)", re.DOTALL)
GEMMA_ARG_RE = re.compile(r"\s*([A-Za-z_][\w]*)\s*:\s*")


def _gemma_value(raw: str, type_name: str):
    text = raw.strip()
    if text.startswith(GEMMA_STR) and text.endswith(GEMMA_STR) and len(text) >= 2 * len(GEMMA_STR):
        return text[len(GEMMA_STR):-len(GEMMA_STR)]
    if type_name == "integer":
        try:
            return int(text)
        except ValueError:
            return text
    if type_name == "boolean":
        return text.lower() in ("true", "1", "yes")
    return text


def _split_gemma_args(text: str) -> dict:
    """Parse ``key:<|"|>value<|"|>,other:3`` into a dict."""
    args: dict = {}
    i = 0
    while i < len(text):
        m = GEMMA_ARG_RE.match(text, i)
        if not m:
            if text[i] in ", \t\r\n":
                i += 1
                continue
            raise ValueError(f"bad gemma argument syntax at {text[i:i + 40]!r}")
        key = m.group(1)
        i = m.end()
        if text.startswith(GEMMA_STR, i):
            end = text.find(GEMMA_STR, i + len(GEMMA_STR))
            if end < 0:
                raise ValueError(f"unterminated gemma string for {key!r}")
            args[key] = text[i + len(GEMMA_STR):end]
            i = end + len(GEMMA_STR)
        else:
            m2 = re.match(r"[^,}]*", text[i:])
            args[key] = m2.group(0).strip()
            i += m2.end()
    return args


def _gemma_calls(text: str) -> tuple[list[ToolCall], list[str]]:
    calls: list[ToolCall] = []
    errors: list[str] = []
    blocks = [m.group(1) for m in GEMMA_BLOCK_RE.finditer(text)]
    if not blocks:
        blocks = [f"call:{m.group(1)}{{{m.group(2)}}}" for m in GEMMA_BARE_RE.finditer(text)]
    if not blocks:
        dangling = DANGLING_GEMMA_RE.search(text)
        if dangling:
            errors.append("unterminated gemma tool call (truncated)")
            calls.append(ToolCall(name="", raw=dangling.group(0)[:200],
                                  problems=["unterminated"]))
        return calls, errors
    for block in blocks:
        m = re.match(r"\s*call:([A-Za-z_][\w.]*)\s*\{(.*)\}\s*$", block, re.DOTALL)
        if not m:
            errors.append(f"unparseable gemma tool call: {block[:120]}")
            calls.append(ToolCall(name="", raw=block, problems=["unparseable"]))
            continue
        name, body = m.group(1), m.group(2)
        fn = FUNCTIONS_BY_NAME.get(name)
        types = {p.name: p.type for p in fn.params} if fn else {}
        try:
            raw_args = _split_gemma_args(body)
        except ValueError as exc:
            errors.append(str(exc))
            calls.append(ToolCall(name=name, raw=block, problems=[str(exc)]))
            continue
        args = {k: _gemma_value(v, types.get(k, "string")) for k, v in raw_args.items()}
        calls.append(ToolCall(name=name, arguments=args,
                              problems=validate_call(name, args), raw=block))
    return calls, errors


def _strip_gemma(text: str) -> str:
    text = GEMMA_BLOCK_RE.sub("", text)
    text = DANGLING_GEMMA_RE.sub("", text)
    return GEMMA_BARE_RE.sub("", text).strip()


def parse_reply_auto(text: str) -> ParsedReply:
    """Parse either wire format: the JSON contract first, Gemma native second.

    The A/B harness and the daemon use this so a brain can change its tool
    format without changing the policy or executor layers. The JSON contract
    wins when both appear, because that is what the fine-tuned Qwen brain was
    trained to emit.
    """
    parsed = parse_reply(text)
    if parsed.has_valid_call:
        return parsed
    calls, errors = _gemma_calls(text)
    if not calls:
        return parsed
    emotion_match = EMOTION_RE.search(text)
    return ParsedReply(
        calls=calls,
        speech=_strip_gemma(strip_calls(text)),
        emotion=emotion_match.group(1) if emotion_match else None,
        errors=parsed.errors + errors,
        fmt="gemma",
    )

