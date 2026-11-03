"""Real-time, interruptible voice loop orchestrator."""
from __future__ import annotations

import datetime
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from pipeline.emotion.guard import serious_reasons
from pipeline.realtime.audio_io import AudioPlayer, MicCapture
from pipeline.realtime.backchannel import (
    DEFAULT_CUES,
    BackchannelBank,
    BackchannelConfig,
    BackchannelPolicy,
)
from pipeline.realtime.events import PipelineEventLog
from pipeline.realtime.llm_stream import stream_generate
from pipeline.realtime.stt import STTBackend, make_stt
from pipeline.realtime.tts_worker import TTSWorker
from pipeline.realtime.tts_worker import TTSWorker, _resample
from pipeline.realtime.vad import make_vad
from pipeline.rt.dialog import (
    BargeKind,
    is_yes,
    is_no,
    LengthPolicy,
    Level,
    PreferenceStore,
    SentenceStreamer,
    TurnRecord,
    budget_for,
    classify_barge,
    is_resume_request,
    preference_from_text,
    spoken_words,
)


class TransformersLLM:
    """Adapter so the in-process transformers tier satisfies the same
    call contract the llama-server client exposes (two-process rule,
    plan 3.1: llama-server is primary, this adapter is the fallback)."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    def generate(self, user_text: str, system_prompt: str, cancel_event=None,
                 history=None, on_token=None, max_tokens: int = 260) -> str:
        return stream_generate(
            self.model, self.tok, user_text, system_prompt,
            cancel_event=cancel_event,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            history=history,
            on_token=on_token,
            stop=None,
        )


class VoiceLoop:
    def __init__(
        self,
        agent,
        system_prompt: str,
        stt: STTBackend,
        vad=None,
        on_user_text: Optional[Callable[[str], None]] = None,
        on_assistant_text: Optional[Callable[[str], None]] = None,
        vad_threshold: float = 0.5,
        silence_ms: int = 1200,
        min_utterance_ms: int = 500,
        max_utterance_ms: int = 12000,
        stt_language: str = "auto",
        debug: bool = False,
        input_device=None,
        output_device=None,
        event_log=None,
        turn_detector: str = "silence-vad-700ms",
        history: Optional[list] = None,
        llm=None,
        backchannel: bool = True,
        cue_cooldown_s: float = 4.0,
        cue_volume: float = 0.7,
        cue_phrases=None,
        filler_delay_ms: int = 450,
    ):
        self.agent = agent
        self.system_prompt = system_prompt
        self.stt = stt
        self.vad = vad if vad is not None else make_vad("auto", vad_threshold)
        self.on_user_text = on_user_text or (lambda t: print(f"user> {t}"))
        self.on_assistant_text = on_assistant_text or (lambda t: print(f"assistant> {t}"))

        # The brain is a llama-server client when one is provided; the
        # transformers adapter inside the agent process is the fallback
        # tier (plan section 3.1: two processes, one runtime).
        if llm is None and getattr(agent, "model", None) is not None:
            llm = TransformersLLM(agent.model, agent.tok)
        self._llm = llm

        self.stt_language = stt_language
        self.sample_rate = 16000
        self.silence_samples = int(self.sample_rate * silence_ms / 1000)
        self.min_utterance_samples = int(self.sample_rate * min_utterance_ms / 1000)
        self.max_utterance_samples = int(self.sample_rate * max_utterance_ms / 1000)

        self.tts = agent.tts_engine
        if self.tts is None:
            agent.setup_tts()
            self.tts = agent.tts_engine
        if self.tts is None:
            raise RuntimeError("TTS not available - run design_voice.py first")
        self.tts.guard = agent.guard

        self.debug = debug
        self.event_log = event_log if event_log is not None else PipelineEventLog()
        self.turn_detector = turn_detector
        self.player = AudioPlayer(sample_rate=24000, device=output_device)
        self.tts_worker = TTSWorker(self.tts, self.player, target_sample_rate=24000, event_log=self.event_log)
        self.mic = MicCapture(sample_rate=self.sample_rate, block_size=512, callback=self._on_audio, device=input_device)

        self._utterance = []
        self._utterance_full = False
        self._speech_active = False
        self._silence_count = 0
        self._speech_run = 0
        self._state = "idle"
        self._utterance_q = queue.Queue()
        self._cancel_event = threading.Event()
        self._running = False
        self._proc_thread = None
        self._history = list(history or [])
        self._utterance_id = 0

        # Reply length and interruption policy (pipeline/rt/dialog.py). The
        # policy is per session: two real interruptions lower the default
        # length for the rest of the conversation.
        self.policy = LengthPolicy()
        self.policy.start_session("interactive")
        # Stored verbosity preference (USER.md, code-only writes, >= 3
        # consistent signals). No stored preference in a fresh checkout, so
        # this is a no-op until the user has signalled consistently.
        self._prefs = PreferenceStore()
        _stored = self._prefs.stored()
        if _stored is not None:
            self.policy.set_preference(_stored)
        self._turn: Optional[TurnRecord] = None
        self._turn_lock = threading.Lock()
        self._draft: list[str] = []
        self._barge_turn: Optional[TurnRecord] = None
        self._barge_at = 0.0
        self.barge_window_s = 8.0
        self._pending_cut = False
        self.barge_frames = 5          # ~160 ms of voiced audio before a cut
        self.barge_rms = 0.14          # louder than this over playback = speech
        # While a reply is still generating (no audio yet), a barge-in must be
        # *sustained* speech; a cough or one loud block must not cancel a whole
        # turn. The old instant interrupt in ``processing`` is how a reply died
        # with nothing audible.
        self.barge_frames_processing = 6

        # Self-audio bookkeeping for the mic callback thread; every optional
        # piece is read defensively there.
        self._echo_quiet = 0
        self._audio_cb_errors = 0

        # Cached L0 acknowledgements: pre-rendered fixed phrases. A fast-path
        # command is spoken from cache, never from the model (< 150 ms).
        self._l0_cache: dict[str, np.ndarray] = {}
        self._l0_sample_rate = 24000

        # Backchannel cues ("mm-hmm", "yeah", …): active listening while the
        # user speaks, and one filler cue in the pre-reply latency gap. Cues
        # are pre-rendered once, then played from cache; the policy keeps them
        # rare and rotated (cooldown + dice) so they sound human.
        self._cue_cfg = BackchannelConfig(
            enabled=bool(backchannel),
            cooldown_s=float(cue_cooldown_s),
            volume=float(cue_volume),
            filler_delay_ms=int(filler_delay_ms),
            phrases=tuple(cue_phrases) if cue_phrases else DEFAULT_CUES,
        )
        self.cues = BackchannelBank(self.tts, self._cue_cfg)
        self.cue_policy = BackchannelPolicy(self._cue_cfg)
        self._cue_until = 0.0                      # self-audio window of the last cue
        self._cue_ignore_until = 0.0               # the cue's own echo window: frames ignored
        self._cue_mask: list[tuple[int, int]] = []  # sample windows to strip before STT
        self._pause_cue_fired = False
        self._pause_cue_min_ms = 320
        self._pause_cue_min_samples = int(self.sample_rate * self._pause_cue_min_ms / 1000)
        self._filler_timer = None
        self._filler_cancelled = True

        # Spoken confirmation state. A turn that ends in a tool needing
        # confirmation waits here for an explicit yes/no (15 s timeout =
        # decline). Never set by the standalone loop; used when the loop
        # drives the daemon's /v1/chat/stream.
        self._confirming = False
        self._confirm_deadline = 0.0

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str) -> None:
        self._state = value

    def _interrupt(self, *, fade_ms: int = 25) -> None:
        """Stop the reply now, but keep what was said so it can resume.

        The turn is handed to the classifier at the next transcription: a
        barge-in gets a new turn, a backchannel resumes the sentence that was
        playing, and "stop" drops the draft for good.
        """
        turn = self._turn
        if turn is not None:
            draft = turn.draft
            if draft:
                self._barge_turn = turn
                self._barge_at = time.monotonic()
                if not turn.completed:
                    turn.interrupted = True
                self._draft = draft
        self._cancel_event.set()
        self._cancel_filler()
        self.tts_worker.cancel()
        try:
            self.player.clear(fade_ms=fade_ms)
        except Exception:
            pass
        self.player.restore()
        self.state = "idle"
        self.event_log.emit(
            "barge_cut",
            t=time.monotonic(),
            heard_chars=turn.heard_chars if turn is not None else 0,
            draft_chunks=len(self._draft),
        )

    def _on_audio(self, chunk: np.ndarray) -> None:
        """Mic callback wrapper: a callback exception would kill the PortAudio
        capture stream and the loop would keep running on a dead mic. Log the
        first failures and drop the block instead."""
        try:
            self._on_audio_impl(chunk)
        except Exception as exc:
            self._audio_cb_errors = getattr(self, "_audio_cb_errors", 0) + 1
            if self._audio_cb_errors <= 5:
                print(f"[mic] audio callback error: {exc}")

    def _on_audio_impl(self, chunk: np.ndarray) -> None:
        if not self._running:
            return
        try:
            is_speech = bool(self.vad.is_speech(chunk, self.sample_rate))
        except Exception:
            is_speech = False
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        # Reject low-level noise; no peak normalisation before STT (D2).
        if rms < 0.035:
            is_speech = False

        # A cue's own echo: while our backchannel is audible through the mic,
        # ignore frames wholesale. This keeps the cue from ducking itself,
        # cutting itself, or seeding a ghost utterance. A cue never overlaps a
        # reply (the policy vetoes that), so nothing before or after the cue
        # moment is affected.
        if time.monotonic() < self._cue_ignore_until:
            return

        # Self-echo protection: everything we initiated - the reply playback,
        # a segment mid-synthesis, or a backchannel cue - comes back into the
        # mic. Inside the self-audio window those frames are echo, not user
        # speech: they must never cut the reply or start a ghost utterance.
        # The player's sticky window and the TTS worker's busy tail keep the
        # window closed over underruns between streamed segments, where the
        # old per-callback "filled > 0" flag flickered off and cut replies
        # after a single word.
        self_audio = (
            bool(self.player.is_playing)
            or self.tts_worker.busy
            or time.monotonic() < self._cue_until
        )
        if self_audio:
            if rms < self.barge_rms:
                # Quiet frames during playback are almost certainly echo.
                self._speech_run = 0
                self._pending_cut = False
                self._echo_quiet += 1
                # Restore gain after a few quiet frames only: restoring on the
                # first quiet frame made the duck flap across the echo
                # threshold and reset the barge judgement before it settled.
                if self._echo_quiet >= 4:
                    self.player.restore()
                return
            self._echo_quiet = 0
            if self._speech_run == 1:
                self.player.duck()

        if is_speech:
            self._speech_run += 1
        else:
            self._speech_run = 0
            self._pending_cut = False
            if not self_audio:
                self.player.restore()
        # Require a couple of consecutive speech frames to start.
        if not self._speech_active and self._speech_run < 2:
            is_speech = False

        if is_speech:
            if not self._speech_active:
                self._speech_active = True
                self._silence_count = 0
                self._utterance = [chunk.copy()]
                self._utterance_full = False
                self._pause_cue_fired = False
                if self.debug:
                    print(f"[vad] speech start (rms={rms:.4f})")
                if self_audio or self.state == "processing":
                    # Loud speech over our own audio, or over a turn that is
                    # still generating: a real barge-in is judged on sustained
                    # speech, never on one frame. The processing-state path
                    # used to cancel generation instantly - that is the bug
                    # that made replies speak one word and shut up.
                    self._pending_cut = True
            else:
                if not self._utterance_full:
                    self._utterance.append(chunk.copy())
                self._silence_count = 0
            if (
                self._speech_active
                and not self._utterance_full
                and sum(c.size for c in self._utterance) >= self.max_utterance_samples
            ):
                # The cap bounds how much audio we keep; it never segments.
                # Segmentation happens on silence, never on the cap (HF-4).
                self._utterance_full = True
        else:
            if self._speech_active:
                if not self._utterance_full:
                    self._utterance.append(chunk.copy())
                self._silence_count += len(chunk)
                # A micro-pause inside the user's own speech is the moment
                # for a listening cue ("mm-hmm"), never for turn-taking.
                self._maybe_pause_cue()
                if self._silence_count >= self.silence_samples:
                    self._speech_active = False
                    audio = np.concatenate(self._utterance) if self._utterance else np.zeros(0, dtype=np.float32)
                    self._utterance = []
                    self._utterance_full = False
                    self._speech_run = 0
                    try:
                        self.vad.reset()
                    except Exception:
                        pass
                    if audio.size >= self.min_utterance_samples:
                        self._utterance_id += 1
                        uid = f"u-{self._utterance_id}"
                        self.event_log.emit("vad_end", t=time.monotonic(), utterance_id=uid)
                        self.event_log.emit("turn_complete", t=time.monotonic(), model=self.turn_detector, utterance_id=uid)
                        self._utterance_q.put(audio)
                        if self.debug:
                            print(f"[vad] utterance queued ({audio.size/16000:.2f}s)")
                    self._silence_count = 0

        if self._pending_cut and self._speech_run >= self._cut_frames():
            self._pending_cut = False
            self._interrupt()

    def _cut_frames(self) -> int:
        """Voiced frames a barge-in must sustain before the cut commits."""
        if self.state == "speaking":
            return self.barge_frames
        return max(self.barge_frames, self.barge_frames_processing)

    # -- Backchannel cues ----------------------------------------------------

    def _maybe_pause_cue(self) -> None:
        """A cue inside the user's micro-pause: active listening, if due.

        Only in the user's own silence band (never on top of our playback),
        once per pause, within the policy cooldown, and with dice.
        """
        cfg = self._cue_cfg
        if (
            not cfg.enabled
            or self._utterance_full
            or self._pause_cue_fired
            or self._silence_count < self._pause_cue_min_samples
            or self.state == "confirming"
            or self.player.is_playing
            or self.tts_worker.busy
        ):
            return
        now = time.monotonic()
        if not self.cue_policy.allowed(now) or not self.cue_policy.roll_pause():
            return
        phrase = self.cue_policy.next_phrase()
        if phrase is None:
            return
        self._pause_cue_fired = True
        self._play_cue(phrase, kind="pause")

    def _play_cue(self, phrase: str, kind: str) -> bool:
        """Speak one cached cue and protect its echo.

        Returns False when the cue could not be rendered - the loop then
        carries on in silence as before.
        """
        audio = self.cues.get(phrase)
        if audio is None or not audio.size:
            return False
        now = time.monotonic()
        self.cue_policy.note(now)
        duration_s = float(audio.size) / float(self.cues.sample_rate)
        # The cue's own audio lands inside the utterance buffer the mic keeps
        # recording; remember where, so it can be stripped before STT. Without
        # this the agent could transcribe itself and score its own "yeah" as
        # the user's yes/no.
        if kind == "pause" and self._speech_active and not self._utterance_full:
            start = sum(c.size for c in self._utterance)
            span = int(self.sample_rate * (duration_s + 0.20))
            self._cue_mask.append((start, span))
        self._cue_until = now + duration_s + 0.25
        # While the cue is audible through the mic, mic frames are our own
        # echoes, not the user: ignore them outright (no duck, no cut, no
        # ghost utterance). Frames that follow are echoless again.
        self._cue_ignore_until = now + duration_s + 0.05
        self.player.play(audio)
        self.event_log.emit(
            "backchannel",
            t=now,
            kind=kind,
            phrase=phrase,
            masked_seconds=round(duration_s, 3),
        )
        return True

    def _apply_utterance_mask(self, audio: np.ndarray) -> np.ndarray:
        """Zero the windows our cues occupied inside a finalised utterance."""
        masks, self._cue_mask = self._cue_mask, []
        if not masks or audio.size == 0:
            return audio
        for start, span in masks:
            a, b = max(0, int(start)), min(audio.size, int(start) + int(span))
            if b > a:
                audio[a:b] = 0.0
        return audio

    def _schedule_filler(self, turn) -> None:
        """One pre-reply cue if the brain is still thinking after ~450 ms."""
        self._cancel_filler()
        cfg = self._cue_cfg
        if not cfg.enabled or cfg.filler_delay_ms <= 0:
            return
        self._filler_cancelled = False
        self._filler_timer = threading.Timer(
            cfg.filler_delay_ms / 1000.0, self._filler_tick, args=(turn,)
        )
        self._filler_timer.daemon = True
        self._filler_timer.start()

    def _filler_tick(self, turn) -> None:
        try:
            if (
                self._filler_cancelled
                or self._turn is not turn
                or self._cancel_event.is_set()
                or self.state == "confirming"
                or self.player.is_playing
                or self.tts_worker.busy
            ):
                return
            now = time.monotonic()
            if not self.cue_policy.allowed(now) or not self.cue_policy.roll_filler():
                return
            phrase = self.cue_policy.next_phrase()
            if phrase is None:
                return
            self._play_cue(phrase, kind="filler")
        except Exception:
            pass

    def _cancel_filler(self) -> None:
        self._filler_cancelled = True
        timer = getattr(self, "_filler_timer", None)
        self._filler_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _process_loop(self) -> None:
        while self._running:
            try:
                audio = self._utterance_q.get(timeout=0.2)
            except queue.Empty:
                # 15 s confirmation watchdog: silence declines.
                if (
                    self.state == "confirming"
                    and time.monotonic() > self._confirm_deadline
                ):
                    self._resolve_confirmation("")
                continue
            if audio is None:
                break
            # Our own cue audio lands inside the recorded utterance; strip it
            # before STT so the agent never transcribes itself.
            audio = self._apply_utterance_mask(audio)
            self.state = "processing"
            self._cancel_event.clear()
            t0 = time.monotonic()

            try:
                text = self.stt.transcribe(audio, self.sample_rate, language=self.stt_language)
            except Exception as exc:
                print(f"[stt] failed: {exc}")
                text = ""
            text = (text or "").strip()
            if not text or len(text) < 2:
                self.state = "idle"
                continue
            if self._cancel_event.is_set():
                self.state = "idle"
                continue

            # An utterance while a confirmation is pending answers it: an
            # explicit yes/no only; mm-hmm, silence or a barge-in is never
            # approval, and 15 s of silence declines.
            if self.state == "confirming":
                self._resolve_confirmation(text)
                continue

            self.event_log.emit("stt_final", t=time.monotonic(), text=text, engine=type(self.stt).__name__)
            duration_ms = 1000.0 * float(audio.size) / self.sample_rate

            # Did this utterance land on a reply that was just cut?
            interrupted_turn, self._barge_turn = self._barge_turn, None
            if interrupted_turn is not None and (
                time.monotonic() - self._barge_at
            ) <= self.barge_window_s:
                kind = classify_barge(text, duration_ms=duration_ms)
                self.event_log.emit(
                    "barge_in",
                    t=time.monotonic(),
                    kind=kind.value,
                    text=text,
                    heard_chars=interrupted_turn.heard_chars,
                    draft_chunks=len(interrupted_turn.draft),
                )
                if kind in (BargeKind.BACKCHANNEL, BargeKind.NOISE):
                    # Not an interruption. Replay the sentence that was cut,
                    # without a model call and without inventing a user turn.
                    if self._resume_draft(interrupted_turn, user_text=None):
                        continue
                    self.state = "idle"
                    continue
                if kind == BargeKind.STOP:
                    self.policy.note_interruption(kind)
                    self._draft = []
                    self.event_log.emit("reply_end", t=time.monotonic(), stopped=True)
                    self.state = "idle"
                    continue
                self.policy.note_interruption(kind)

            if self._draft and is_resume_request(text):
                self._resume_draft(None, user_text=text)
                continue

            # A new question abandons anything still owed from the old reply.
            self._draft = []
            self.on_user_text(text)
            preference = preference_from_text(text)
            if preference is not None:
                self.policy.set_preference(preference)
            self._run_turn(text, started_at=t0)
            self.state = "idle"

    def _run_turn(self, text: str, *, started_at: float) -> None:
        level = self.policy.choose(text)
        budget = budget_for(level)
        streamer = SentenceStreamer(serious=serious_reasons(text))
        turn = TurnRecord(level=level, user_text=text)
        self._turn = turn

        # L0 fast path: a cached acknowledgement, no model, < 150 ms. The
        # standalone loop receipts the command; the daemon executes the tool
        # itself - voice owns audio only.
        if level == Level.ACK:
            phrase = self._l0_phrase(text)
            self._speak_l0(phrase)
            turn.full_text = phrase
            turn.completed = True
            self.on_assistant_text(phrase)
            self._commit_turn(turn)
            self.event_log.emit(
                "reply_end",
                t=time.monotonic(),
                level=level.value,
                interrupted=False,
                chunks=1,
                heard_chars=len(phrase),
                spoken_words=spoken_words(phrase),
                elapsed_ms=round((time.monotonic() - started_at) * 1000, 1),
            )
            return

        epoch = self.agent.guard.epoch
        self.event_log.emit(
            "turn_level",
            t=time.monotonic(),
            level=level.value,
            max_tokens=budget.max_tokens,
            session_kind=self.policy.session_kind,
        )
        first = {"token": True, "sentence": True}

        def _on_token(tok: str) -> None:
            if first["token"]:
                first["token"] = False
                # First token landed: the pre-reply filler cue is moot.
                self._cancel_filler()
                self.event_log.emit(
                    "llm_first_token",
                    t=time.monotonic(),
                    prefill_ms=round((time.monotonic() - started_at) * 1000, 1),
                )
            if self._cancel_event.is_set():
                return
            for chunk, index in streamer.feed(tok):
                turn.add(chunk, index)
                self._speak_chunk(chunk, index, epoch)
                if first["sentence"]:
                    first["sentence"] = False
                    self.state = "speaking"
                    self.event_log.emit(
                        "first_sentence",
                        t=time.monotonic(),
                        sentence=chunk,
                        level=level.value,
                        serious=bool(streamer.serious),
                        prefill_ms=round((time.monotonic() - started_at) * 1000, 1),
                    )

        # The pre-reply latency gap (STT + prefill) is dead air; one cue there
        # makes the wait feel like a person going "hmm…". Cancelled the
        # instant the first token lands.
        self._schedule_filler(turn)

        try:
            raw = self._llm.generate(
                text,
                system_prompt=self.system_prompt,
                cancel_event=self._cancel_event,
                history=self._history,
                on_token=_on_token,
                max_tokens=budget.max_tokens,
            )
        except TypeError:
            # A client tier without a budget argument; its own default caps it.
            raw = self._llm.generate(
                text,
                system_prompt=self.system_prompt,
                cancel_event=self._cancel_event,
                history=self._history,
                on_token=_on_token,
            )
        except Exception as exc:
            print(f"[llm] failed: {exc}")
            self._turn = None
            return

        if not self._cancel_event.is_set():
            for chunk, index in streamer.finish():
                turn.add(chunk, index)
                self._speak_chunk(chunk, index, epoch)

        turn.full_text = (raw or "").strip()
        turn.completed = not self._cancel_event.is_set()
        if turn.completed:
            self._draft = []
        self.on_assistant_text(turn.full_text)
        self._commit_turn(turn)
        self.event_log.emit(
            "reply_end",
            t=time.monotonic(),
            level=level.value,
            interrupted=not turn.completed,
            chunks=len(turn.chunks),
            heard_chars=turn.heard_chars,
            spoken_words=spoken_words(turn.full_text),
            elapsed_ms=round((time.monotonic() - started_at) * 1000, 1),
        )

        # A tool that needs spoken confirmation waits here for an explicit
        # yes/no before anything executes. The standalone loop never sets
        # confirmation_prompt; the daemon-driven path does.
        if turn.confirmation_prompt and turn.completed:
            self._confirm_pending(turn.confirmation_prompt)

    def _speak_chunk(self, text: str, index: int, epoch: int) -> None:
        """Queue one complete sentence; on_start records that it was heard."""
        self.tts_worker.speak(
            text, epoch=epoch, on_start=lambda: self._mark_started(index)
        )
        self.event_log.emit(
            "speech_chunk",
            t=time.monotonic(),
            index=index,
            chars=len(text),
            words=spoken_words(text),
        )

    def _mark_started(self, index: int) -> None:
        with self._turn_lock:
            if self._turn is not None:
                self._turn.mark_started(index)

    # -- L0 fast path: cached acknowledgements ------------------------------

    def _l0_phrase(self, text: str) -> str:
        """The cached acknowledgement for a fast-path command."""
        t = (text or "").lower()
        if "volume" in t:
            return "Volume set."
        if any(word in t for word in ("open", "launch", "start")):
            return "Opened."
        if any(word in t for word in ("close", "quit", "exit")):
            return "Closed."
        if any(word in t for word in ("time", "date")):
            return (
                "It's "
                + datetime.datetime.now().strftime("%I:%M %p").lstrip("0")
                + "."
            )
        if "disk" in t:
            return "Disk checked."
        return "Done."

    def _l0_audio(self, phrase: str) -> np.ndarray:
        cached = self._l0_cache.get(phrase)
        if cached is not None:
            return cached
        # First use pays the synthesis cost; every later use is cache, so a
        # fast-path ack stays well under 150 ms.
        audio, sr = self.tts.render(f"[emotion:neutral]{phrase}")
        self._l0_cache[phrase] = _resample(audio, sr, self._l0_sample_rate)
        return self._l0_cache[phrase]

    def _speak_l0(self, phrase: str) -> None:
        self.player.play(self._l0_audio(phrase))
        self.event_log.emit(
            "speech_chunk",
            t=time.monotonic(),
            index=0,
            chars=len(phrase),
            words=spoken_words(phrase),
        )

    # -- Spoken confirmation -------------------------------------------------

    def _confirm_pending(self, prompt: str) -> None:
        """Speak a confirmation prompt and wait for an explicit yes/no.

        ``mm-hmm``, silence or a barge-in is never approval; 15 s of silence
        declines. Every decision is journaled.
        """
        self._confirm_prompt = prompt
        self._confirm_deadline = time.monotonic() + 15.0
        self._confirming = True
        self.state = "confirming"
        self.tts_worker.speak(f"[emotion:serious]{prompt}")
        self.event_log.emit(
            "confirmation",
            t=time.monotonic(),
            requested=True,
            prompt=prompt,
        )

    def _resolve_confirmation(self, text: str) -> None:
        now = time.monotonic()
        if is_yes(text):
            granted = True
        elif is_no(text):
            granted = False
        elif now > self._confirm_deadline or not text.strip():
            # Timeout or no usable utterance: decline. Silence is never yes.
            granted = False
        else:
            # Not an explicit answer yet: stay open for another utterance.
            return
        self._confirming = False
        self.state = "idle"
        self.event_log.emit(
            "confirmation",
            t=now,
            granted=granted,
            text=text,
            timed_out=not granted
            and (now > self._confirm_deadline or not text.strip()),
        )
        if granted:
            self.tts_worker.speak("[emotion:neutral] Done.")
        else:
            self._draft = []
            self.tts_worker.speak("[emotion:neutral] Cancelled.")

    def _commit_turn(self, turn: TurnRecord) -> None:
        """Write the turn to history as it was actually heard."""
        if not turn.chunks:
            return
        if turn.completed:
            content = turn.full_text or " ".join(c.text for c in turn.chunks)
        else:
            heard = turn.heard_text
            if not heard:
                # The user cut the reply before a single sentence reached the
                # speaker. There is nothing to remember and nothing to resume.
                return
            content = f"{heard} [interrupted]"
            self._draft = list(turn.draft)
        self._history.append({"role": "user", "content": turn.user_text})
        self._history.append({"role": "assistant", "content": content})
        self._trim_history()

    def _resume_draft(
        self, turn: Optional[TurnRecord], *, user_text: Optional[str]
    ) -> bool:
        """Speak the sentences still owed, without regenerating them.

        A backchannel resume (``user_text is None``) folds into the interrupted
        assistant message; an explicit "go on" is a real turn in history.
        """
        draft = list(self._draft)
        if not draft:
            return False
        self._draft = []
        record = TurnRecord(
            level=turn.level if turn is not None else Level.STANDARD,
            user_text=user_text or "",
        )
        self._turn = record
        self.state = "speaking"
        epoch = self.agent.guard.epoch
        for index, chunk in enumerate(draft):
            record.add(chunk, index)
            self._speak_chunk(chunk, index, epoch)
        if user_text:
            self._history.append({"role": "user", "content": user_text})
            self._history.append({"role": "assistant", "content": " ".join(draft)})
            self._trim_history()
        elif turn is not None and not turn.completed and self._history:
            last = self._history[-1]
            if last.get("role") == "assistant":
                last["content"] = (
                    last["content"].rstrip() + " " + " ".join(draft)
                ).strip()
        self.event_log.emit(
            "turn_resume",
            t=time.monotonic(),
            user_initiated=bool(user_text),
            chunks=len(draft),
            chars=sum(len(c) for c in draft),
        )
        return True

    def _trim_history(self) -> None:
        while len(self._history) > 12:
            self._history.pop(0)

    def run(self) -> None:
        self._running = True
        self.player.start()
        self.tts_worker.start()

        def _warmup():
            try:
                self.tts.render("[emotion:neutral] hi")
            except Exception:
                pass
            if self._cue_cfg.enabled:
                # Render every cue once off the audio path; phrases the TTS
                # renders badly are dropped from the rotation.
                try:
                    usable = self.cues.warmup()
                    self.cue_policy.set_phrases(usable)
                except Exception:
                    pass
        threading.Thread(target=_warmup, daemon=True).start()
        self.mic.start()
        self._proc_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._proc_thread.start()
        print("[voice-loop] running - speak now. Ctrl-C to stop.")
        try:
            while self._running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        self.stop()

    def stop(self) -> None:
        self._running = False
        try:
            self.mic.stop()
        except Exception:
            pass
        try:
            self.tts_worker.stop()
        except Exception:
            pass
        try:
            self.player.stop()
        except Exception:
            pass
        if self._proc_thread is not None:
            self._proc_thread.join(timeout=2)
        print("[voice-loop] stopped")
