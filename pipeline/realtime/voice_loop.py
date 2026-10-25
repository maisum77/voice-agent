"""Real-time, interruptible voice loop orchestrator."""
from __future__ import annotations

import queue
import re
import threading
import time
from typing import Callable, Optional

import numpy as np

from pipeline.emotion.guard import apply as apply_emotion_guard
from pipeline.realtime.audio_io import AudioPlayer, MicCapture
from pipeline.realtime.events import PipelineEventLog
from pipeline.realtime.llm_stream import stream_generate
from pipeline.realtime.stt import STTBackend, make_stt
from pipeline.realtime.tts_worker import TTSWorker
from pipeline.realtime.vad import make_vad


class TransformersLLM:
    """Adapter so the in-process transformers tier satisfies the same
    call contract the llama-server client exposes (two-process rule,
    plan 3.1: llama-server is primary, this adapter is the fallback)."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    def generate(self, user_text: str, system_prompt: str, cancel_event=None,
                 history=None, on_token=None, max_tokens: int = 160) -> str:
        return stream_generate(
            self.model, self.tok, user_text, system_prompt,
            cancel_event=cancel_event,
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            history=history,
            on_token=on_token,
            stop="\n\n",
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
        silence_ms: int = 700,
        min_utterance_ms: int = 500,
        max_utterance_ms: int = 12000,
        debug: bool = False,
        input_device=None,
        output_device=None,
        event_log=None,
        turn_detector: str = "silence-vad-700ms",
        history: Optional[list] = None,
        llm=None,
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

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str) -> None:
        self._state = value

    def _interrupt(self) -> None:
        self._cancel_event.set()
        self.tts_worker.cancel()
        try:
            self.player.clear()
        except Exception:
            pass
        self.state = "idle"

    def _on_audio(self, chunk: np.ndarray) -> None:
        if not self._running:
            return
        # Self-echo protection (D6): until the PipeWire echo-cancel module is
        # verified on the target OS, gate the VAD off during playback so the
        # agent's own voice never enters the turn-detection path.
        if self.player.is_playing:
            self._speech_run = 0
            return
        try:
            is_speech = bool(self.vad.is_speech(chunk, self.sample_rate))
        except Exception:
            is_speech = False
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        # Reject low-level noise; no peak normalisation before STT (D2).
        if rms < 0.035:
            is_speech = False
        if is_speech:
            self._speech_run += 1
        else:
            self._speech_run = 0
        # Require a couple of consecutive speech frames to start.
        if not self._speech_active and self._speech_run < 2:
            is_speech = False

        if is_speech:
            if not self._speech_active:
                self._speech_active = True
                self._silence_count = 0
                self._utterance = [chunk.copy()]
                self._utterance_full = False
                if self.debug:
                    print(f"[vad] speech start (rms={rms:.4f})")
                if self.state in ("speaking", "processing") or self.player.is_playing:
                    self._interrupt()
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

    def _process_loop(self) -> None:
        while self._running:
            try:
                audio = self._utterance_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if audio is None:
                break
            self.state = "processing"
            self._cancel_event.clear()
            t0 = time.monotonic()
            token_state = {"first": True}

            def _on_token(tok: str) -> None:
                if token_state["first"]:
                    token_state["first"] = False
                    self.event_log.emit(
                        "llm_first_token",
                        t=time.monotonic(),
                        prefill_ms=round((time.monotonic() - t0) * 1000, 1),
                    )

            try:
                text = self.stt.transcribe(audio, self.sample_rate)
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
            self.on_user_text(text)
            self.event_log.emit("stt_final", t=time.monotonic(), text=text, engine=type(self.stt).__name__)

            raw = self._llm.generate(
                text,
                system_prompt=self.system_prompt,
                cancel_event=self._cancel_event,
                history=self._history,
                on_token=_on_token,
            )
            if self._cancel_event.is_set():
                self.state = "idle"
                continue
            raw = (raw or "").strip()
            if not raw:
                self.state = "idle"
                continue

            result = apply_emotion_guard(text, raw)
            tagged = result.text
            self.on_assistant_text(tagged)

            first_sentence = tagged.strip()
            for part in re.split(r"(?<=[.!?])\s+", tagged.strip()):
                if part.strip():
                    first_sentence = part.strip()
                    break
            self.event_log.emit("first_sentence", t=time.monotonic(), sentence=first_sentence, serious=bool(result.serious))

            if self._cancel_event.is_set():
                self.state = "idle"
                continue
            self.tts_worker.speak(tagged, epoch=self.agent.guard.epoch)
            self.state = "speaking"

            self._history.append({"role": "user", "content": text})
            self._history.append({"role": "assistant", "content": tagged})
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
