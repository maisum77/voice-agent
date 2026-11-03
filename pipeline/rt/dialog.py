"""Reply length, sentence streaming and barge-in policy for voice turns.

The voice agent has three jobs that must stay out of the model's hands:

1. **How long a spoken reply may be.** ``LengthPolicy`` picks a level for the
   turn and returns the token budget the runtime enforces. The persona prompt
   already asks for three to five sentences; the cap is what makes the answer
   predictable when the model rambles.
2. **When speech starts.** ``SentenceStreamer`` turns the token stream into
   complete, tagged sentences, so the first sentence is synthesised while the
   rest is still being generated. A long reply then costs listening time, not
   time-to-first-word.
3. **Whether the user meant to interrupt.** ``classify_barge`` separates a
   real barge-in from a backchannel ("mm-hmm"), a cough, and an explicit
   "stop". Cutting on every sound makes the agent twitchy; cutting only on
   complete sentences makes it deaf.

Pure stdlib plus the deterministic emotion guard, so this module imports
without torch, pipecat or an audio device. That is deliberate: the same rules
run in the OS daemon later without dragging the voice stack along.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from pipeline.emotion.guard import enforce, serious_reasons
from pipeline.tts.segmenter import DELIVERY_EMOTIONS, NONVERBALS

# ---------------------------------------------------------------------------
# Length policy
# ---------------------------------------------------------------------------


class Level(str, Enum):
    """Spoken-reply length. The code is the cap; the prompt is a preference."""

    ACK = "L0"
    BRIEF = "L1"
    STANDARD = "L2"
    WALKTHROUGH = "L3"


@dataclass(frozen=True)
class Budget:
    level: Level
    max_tokens: int
    target_words: int
    max_words: int


BUDGETS: dict[Level, Budget] = {
    # A fast-path acknowledgement never reaches the model; the numbers exist
    # so the runtime can report a budget for every level.
    # Plan table: L0 1-6 words / 0 tokens (template, cached audio).
    Level.ACK: Budget(Level.ACK, 0, 4, 6),
    # One or two sentences: a command receipt, a yes/no, a confirmation read-back.
    # Plan table: L1 10-25 spoken words / 60 tokens.
    Level.BRIEF: Budget(Level.BRIEF, 60, 18, 25),
    # The shipped persona: answer first, then a few sentences of useful detail.
    # 260 gives room for 3-5 sentences of conversation, not just a one-liner.
    Level.STANDARD: Budget(Level.STANDARD, 260, 75, 100),
    # Only when the user asks for depth. Speech is the bottleneck here:
    # Plan table: L3 150-250 spoken words / 320 tokens, ~2 minutes of
    # listening, so it needs an explicit request.
    Level.WALKTHROUGH: Budget(Level.WALKTHROUGH, 320, 200, 250),
}


def budget_for(level: Level) -> Budget:
    return BUDGETS[level]


# "Explain", "why", "walk me through": the user asked for depth.
_WALKTHROUGH_RE = re.compile(
    r"(?:^\s*why\b)"
    r"|\b(?:explain|walk me through|step by step|in depth|in detail|more detail"
    r"|tell me more|go deeper|teach me|why (?:does|do|is|are|did|would|can)"
    r"|how (?:does|do|did|would|can|come))\b",
    re.I,
)

# "Just", "quickly", "one line": the user asked for brevity.
_BRIEF_RE = re.compile(
    r"\b(?:quick(?:ly)?|brief(?:ly)?|one line|one-liner|short(?:ly)?|tl;?dr"
    r"|just (?:tell|say|give|do)|yes or no|in a word|summari[sz]e)\b",
    re.I,
)

# Fixed fast-path vocabulary: tool receipts answered from cached audio,
# never from the model (plan table L0, < 150 ms).
_FAST_PATH_RE = re.compile(
    r"^\s*(?:please\s+)?(?:set|turn|mute|unmute)?\s*(?:the\s+)?(?:volume|sound)\b"
    r"|^\s*(?:open|launch|start|close|quit|exit|pause|resume)\s+\S+"
    r"|^\s*(?:take\s+a\s+)?screenshot\b"
    r"|^\s*(?:what(?:'?s| is) the time|(?:current\s+)?time|date)\b"
    r"|^\s*mute\s*$"
    r"|^\s*unmute\s*$"
    r"|^\s*(?:how much (?:disk|space)|disk (?:free|space)|free disk)\b",
    re.I,
)

# A bare command is a receipt, not an essay.
_COMMAND_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+|would you\s+)?"
    r"(?:open|close|launch|quit|exit|stop|start|pause|resume|play|mute|unmute"
    r"|set (?:the )?volume|volume|take a screenshot|screenshot|lock|unlock"
    r"|reboot|shut ?down|run|execute|show|hide|switch|focus|minimi[sz]e"
    r"|maximi[sz]e|list|check|what time|what'?s the time|how much (?:disk|space|ram)"
    r"|how many)\b",
    re.I,
)

_PREFER_BRIEF_RE = re.compile(
    r"\b(?:keep it (?:short|brief)|be brief|shorter answers|less detail"
    r"|don'?t overexplain|stop overexplaining)\b",
    re.I,
)
_PREFER_STANDARD_RE = re.compile(
    r"\b(?:longer answers|more detail by default|don'?t be brief"
    r"|stop being so brief)\b",
    re.I,
)

# Sessions that must never hold the floor: boot, a timer, a subagent.
_TERSE_KINDS = frozenset({"boot", "trigger", "subagent", "planner"})

# An explicit "go on" is a resume, not a new question.
_RESUME_RE = re.compile(
    r"^\s*(?:ok(?:ay)?[,\s]+)?(?:go on|continue|carry on|keep going|go ahead"
    r"|finish (?:that|it|your answer|your thought)|and then|what else|more)"
    r"[\s.!?]*$",
    re.I,
)


@dataclass
class LengthPolicy:
    """Per-session reply-length state.

    ``default`` is what the persona already promises (answer first, then a few
    sentences). ``preference`` is the user's standing instruction, normally
    loaded from USER.md by the caller; it loses to an explicit request in the
    moment ("explain", "quickly") because intent beats a stored default.
    """

    default: Level = Level.STANDARD
    session_kind: str = "interactive"
    preference: Optional[Level] = None
    interruptions: int = 0

    def start_session(self, session_kind: str = "interactive") -> None:
        self.session_kind = session_kind
        self.interruptions = 0

    def note_interruption(self, kind: "BargeKind | str" = "barge") -> None:
        value = kind.value if isinstance(kind, BargeKind) else str(kind)
        if value in (BargeKind.BARGE.value, BargeKind.STOP.value):
            self.interruptions += 1

    def set_preference(self, level: Optional[Level]) -> None:
        self.preference = level

    def choose(self, user_text: str) -> Level:
        """The level for this turn, most specific signal first."""
        text = (user_text or "").strip()
        if self.session_kind in _TERSE_KINDS:
            return Level.BRIEF
        if _WALKTHROUGH_RE.search(text):
            return Level.WALKTHROUGH
        if _BRIEF_RE.search(text):
            return Level.BRIEF
        if _FAST_PATH_RE.search(text) and "?" not in text:
            # Fixed fast-path commands are answered from cached audio (L0,
            # zero model tokens); everything else is a brief model receipt.
            return Level.ACK
        if _COMMAND_RE.search(text):
            return Level.BRIEF
        if self.preference is not None:
            return self.preference
        # Two real interruptions in one session is a signal, not an accident:
        # stop volunteering paragraphs until the user asks for them again.
        if self.interruptions >= 2:
            return Level.BRIEF
        if len(text.split()) <= 3 and "?" not in text:
            return Level.BRIEF
        return self.default


def preference_from_text(text: str) -> Optional[Level]:
    """A standing verbosity instruction, or None.

    Only explicit phrasing counts. "Be quick" is a request for this turn; the
    caller passes it to ``choose`` as text, not to the stored preference.
    """
    if _PREFER_BRIEF_RE.search(text or ""):
        return Level.BRIEF
    if _PREFER_STANDARD_RE.search(text or ""):
        return Level.STANDARD
    return None


def is_resume_request(text: str) -> bool:
    return bool(_RESUME_RE.match(text or ""))


# ---------------------------------------------------------------------------
# Sentence streaming
# ---------------------------------------------------------------------------

_EMOTION_TAG_RE = re.compile(r"\[emotion:([a-z_]+)\]")
_TAG_TAIL_RE = re.compile(r"\[[A-Za-z0-9_:]{0,64}$")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"')\]]?(?=\s)")

_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"

# Longest sentence fragment worth synthesising before forcing a break. The
# TTS handles long text, but a 700-character chunk delays the first audio of
# the *next* sentence and makes a barge-in lose more words.
_MAX_CHUNK_CHARS = 280


class SentenceStreamer:
    """Turn tokens into complete, tagged, speakable sentences.

    The first sentence is released as soon as its terminator arrives, which
    is what lets TTS start before generation ends. A partial tag
    (``[emotion:amu``) is held until it is whole; an incomplete
    ``<tool_call>`` block is held (and then dropped) so a tool argument is
    never spoken aloud.

    Every chunk carries a delivery tag: the one the model emitted, or the
    last one seen, so sentence three is not read in the default voice.
    """

    def __init__(self, *, serious: bool = False, max_chars: int = _MAX_CHUNK_CHARS):
        self.serious = serious
        self.max_chars = int(max_chars)
        self._buf = ""
        self._emotion = "neutral"
        self._inside_tool_call = False
        self._index = 0

    @property
    def emotion(self) -> str:
        return self._emotion

    def _take_tool_calls(self, buf: str) -> str:
        """Remove complete tool blocks; hold an unterminated one."""
        while _TOOL_OPEN in buf:
            head, rest = buf.split(_TOOL_OPEN, 1)
            if _TOOL_CLOSE in rest:
                rest = rest.split(_TOOL_CLOSE, 1)[1]
                buf = head + rest
            else:
                self._inside_tool_call = True
                buf = head
                break
        return buf

    def feed(self, token: str) -> list[tuple[str, int]]:
        """Append a token; return the sentences that are now complete.

        Each item is ``(tagged_text, index)``. The index is a monotonic chunk
        id, used by the caller to know which sentence was playing when a
        barge-in landed.
        """
        if not token:
            return []

        buf = self._buf + token

        if self._inside_tool_call:
            if _TOOL_CLOSE not in buf:
                self._buf = ""
                return []
            buf = buf.split(_TOOL_CLOSE, 1)[1]
            self._inside_tool_call = False

        buf = self._take_tool_calls(buf)

        out: list[tuple[str, int]] = []
        while True:
            cut = self._cut_index(buf)
            if cut is None:
                break
            chunk, buf = buf[:cut], buf[cut:]
            rendered = self._render(chunk)
            if rendered:
                out.append((rendered, self._index))
                self._index += 1
        self._buf = buf
        return out

    def finish(self) -> list[tuple[str, int]]:
        """Flush the last partial sentence (if any)."""
        buf = self._buf
        self._buf = ""
        if self._inside_tool_call:
            self._inside_tool_call = False
            return []
        # An unterminated tag at the stop sequence is not speech (D9).
        buf = _TAG_TAIL_RE.sub("", buf).strip()
        if not buf:
            return []
        rendered = self._render(buf)
        if not rendered:
            return []
        out = [(rendered, self._index)]
        self._index += 1
        return out

    def _cut_index(self, buf: str) -> Optional[int]:
        if not buf:
            return None
        for match in _SENTENCE_END_RE.finditer(buf):
            end = match.end()
            # Wait for the whitespace that follows: a token boundary at the
            # period is not proof the sentence has ended ("3." + "5").
            return end
        if len(buf) >= self.max_chars:
            window = buf[: self.max_chars]
            cut = max(window.rfind(", "), window.rfind("; "), window.rfind(" "))
            if cut >= 40:
                return cut + 1
        return None

    def _render(self, chunk: str) -> str:
        text = chunk.strip()
        if not text:
            return ""
        # An unterminated tag can never be part of a complete sentence; drop
        # it before it reaches the phonemizer.
        text = _TAG_TAIL_RE.sub("", text).strip()
        if not text:
            return ""

        match = _EMOTION_TAG_RE.search(text)
        if match and match.group(1) in DELIVERY_EMOTIONS:
            self._emotion = match.group(1)

        if self.serious:
            # The guard is the product rule: a serious turn has no laughter
            # and no invented delivery label.
            text = enforce(text, True)
        elif not _EMOTION_TAG_RE.match(text):
            text = f"[emotion:{self._emotion}]{text}"
        return text.strip()


def spoken_words(text: str) -> int:
    """Word count of what will actually be heard (tags and tool blocks out)."""
    plain = re.sub(r"<tool_call>.*?</tool_call>", " ", text or "", flags=re.S)
    plain = re.sub(r"\[(?:emotion:[^\]]*|%s)\]" % "|".join(NONVERBALS), " ", plain)
    return len(plain.split())


# ---------------------------------------------------------------------------
# Barge-in classification
# ---------------------------------------------------------------------------


class BargeKind(str, Enum):
    NONE = "none"
    BACKCHANNEL = "backchannel"
    BARGE = "barge"
    STOP = "stop"
    NOISE = "noise"


# Short acknowledgements that must not stop the agent mid-sentence. "yes" and
# "no" are deliberately absent: while the agent is asking a question they are
# answers, not backchannels.
_BACKCHANNEL = frozenset(
    {
        "mm", "mm-hmm", "mmhmm", "mhm", "uh-huh", "uhhuh", "hmm", "hm",
        "right", "okay", "ok", "sure", "yeah", "yep", "yup", "aha", "ah",
        "oh", "wow", "really", "got it", "i see", "exactly", "true", "fair",
        "nice", "ha", "ha ha", "haha", "heh", "interesting", "cool",
    }
)

# Explicit stop is always a hard cut and never resumes.
_STOP = frozenset(
    {
        "stop", "stop talking", "stop it", "be quiet", "quiet", "silence",
        "shut up", "enough", "that's enough", "thats enough", "cancel",
        "never mind", "nevermind", "no more", "hold on", "wait",
    }
)

# Below this RMS a "speech" frame is almost certainly the agent's own echo or
# room noise; the caller's VAD already gates on level, this is a second guard.
_WHISPER_RMS = 0.035

# A backchannel is short. Anything longer is a real turn, even if every word
# happens to be in the lexicon ("yeah yeah yeah, but listen...").
_BACKCHANNEL_MAX_MS = 1200


def _normalise(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^\w\s'’-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def classify_barge(
    transcript: str,
    *,
    duration_ms: float,
    rms: float = 1.0,
    playing: bool = True,
) -> BargeKind:
    """Decide what the user just did while the agent was speaking.

    Order matters: an explicit stop wins over everything; noise is not speech;
    a short acknowledgement is not an interruption; the rest is a real turn.
    """
    if not playing:
        return BargeKind.NONE

    text = _normalise(transcript)
    if not text:
        return BargeKind.NONE
    if text in _STOP:
        return BargeKind.STOP
    if rms < _WHISPER_RMS:
        return BargeKind.NOISE
    if duration_ms <= _BACKCHANNEL_MAX_MS:
        words = text.split()
        if text in _BACKCHANNEL:
            return BargeKind.BACKCHANNEL
        if words and all(w in _BACKCHANNEL for w in words):
            return BargeKind.BACKCHANNEL
    return BargeKind.BARGE


# ---------------------------------------------------------------------------
# The turn record: what was heard, what is left to say
# ---------------------------------------------------------------------------


@dataclass
class TurnChunk:
    index: int
    text: str
    started: bool = False


@dataclass
class TurnRecord:
    """One assistant turn, chunked, with an honest record of what was heard.

    ``started`` is set by the TTS worker when it begins synthesising a chunk,
    not when the chunk is queued: a cancelled turn must not claim it said
    sentences that never reached the speaker.
    """

    level: Level
    user_text: str = ""
    full_text: str = ""
    chunks: list[TurnChunk] = field(default_factory=list)
    interrupted: bool = False
    completed: bool = False
    confirmation_prompt: str = ""
    """When the turn ends in a tool that needs spoken confirmation, the
    code-generated prompt the voice layer must speak and get an explicit
    yes/no to before anything executes."""
    started_at: float = field(default_factory=time.monotonic)

    def add(self, text: str, index: int) -> None:
        self.chunks.append(TurnChunk(index=index, text=text))

    def mark_started(self, index: int) -> None:
        for chunk in self.chunks:
            if chunk.index == index:
                chunk.started = True
                return

    @property
    def cut_index(self) -> Optional[int]:
        """Index of the sentence that was playing when the turn was cut."""
        started = [c.index for c in self.chunks if c.started]
        return started[-1] if started else None

    @property
    def heard_text(self) -> str:
        """Sentences that finished before the cut (the playing one excluded)."""
        cut = self.cut_index
        if cut is None:
            return ""
        return " ".join(c.text for c in self.chunks if c.index < cut).strip()

    @property
    def draft(self) -> list[str]:
        """Sentences still owed: the one that was playing, plus the queue.

        A cut sentence is replayed from its start. We cannot resume mid-word
        from the speaker queue, and replaying at most one sentence is cheaper
        than losing the rest of the reply.
        """
        cut = self.cut_index
        if cut is None:
            return [c.text for c in self.chunks]
        return [c.text for c in self.chunks if c.index >= cut]

    @property
    def heard_chars(self) -> int:
        return len(self.heard_text)

    @property
    def elapsed_ms(self) -> float:
        return (time.monotonic() - self.started_at) * 1000.0


def serious_turn(user_text: str) -> bool:
    """One place to ask, so the streamer and the caller agree."""
    return bool(serious_reasons(user_text))


# ---------------------------------------------------------------------------
# Yes/no confirmation vocabulary (code-matched, never model-supplied)
# ---------------------------------------------------------------------------

# Affirmative answers to a spoken confirmation. Deliberately small: "mm-hmm",
# silence and backchannels are not in it and are never approval.
_YES = frozenset(
    {
        "yes", "yeah", "yep", "yup", "correct", "exactly", "right",
        "do it", "go ahead", "please", "confirm", "okay", "ok",
    }
)
# Negative answers, plus the explicit stop/cancel vocabulary.
_NO = frozenset(
    {
        "no", "nope", "not yet", "never mind", "nevermind", "no more",
        "cancel", "stop", "dont", "don't",
    }
)


def is_yes(text: str) -> bool:
    """True if the whole utterance is an explicit yes."""
    return _normalise(text) in _YES


def is_no(text: str) -> bool:
    """True if the whole utterance is an explicit no or decline."""
    return _normalise(text) in _NO


# ---------------------------------------------------------------------------
# Stored verbosity preference (USER.md, code-only writes, >= 3 signals)
# ---------------------------------------------------------------------------

_PREFERENCE_SIGNALS = 3
"""How many consistent explicit signals before the preference is written to
USER.md. A single \"be quick\" is a request for this turn
(handled via ``preference_from_text`` and ``choose``), not a stored default."""


class PreferenceStore:
    """Persists the user's standing verbosity level in USER.md.

    Only code writes it, and only after ``_PREFERENCE_SIGNALS`` consistent
    explicit signals for the same level. Counts live in a sibling
    ``USER.md.prefs.json`` so a manually edited USER.md cannot be misread as
    signal state.
    """

    def __init__(self, path: str | Path = "USER.md") -> None:
        self.path = Path(path)
        self.state_path = self.path.with_name(self.path.name + ".prefs.json")
        self._counts: dict[Level, int] = {}
        self._load_counts()

    def _load_counts(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for level, count in data.items():
            try:
                self._counts[Level(level)] = int(count)
            except ValueError:
                continue

    def _save_counts(self) -> None:
        try:
            self.state_path.write_text(
                json.dumps({l.value: c for l, c in self._counts.items()}),
                encoding="utf-8",
            )
        except OSError:
            pass

    def stored(self) -> Optional[Level]:
        """The stored preference, or None if USER.md has none."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return None
        match = re.search(r"(?m)^\s*verbosity:\s*(L[0-3])\s*$", text)
        if not match:
            return None
        try:
            return Level(match.group(1))
        except ValueError:
            return None

    def note_signal(self, level: Level) -> Optional[Level]:
        """Record one explicit verbosity signal; persist when consistent.

        Returns the level once it has been written to USER.md, otherwise None.
        """
        self._counts[level] = self._counts.get(level, 0) + 1
        self._save_counts()
        if self._counts[level] >= _PREFERENCE_SIGNALS:
            self._write(level)
            return level
        return None

    def _write(self, level: Level) -> None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        text = re.sub(r"(?m)^\s*verbosity:\s*L[0-3]\s*$\n?", "", text)
        separator = "" if (not text or text.endswith("\n")) else "\n"
        self.path.write_text(
            text + separator + f"verbosity: {level.value}\n", encoding="utf-8"
        )
