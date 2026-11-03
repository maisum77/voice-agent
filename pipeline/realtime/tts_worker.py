"""Cancellable TTS worker with sentence/segment streaming playback."""
from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import numpy as np

from pipeline.tts.qwen3 import EmotionTTS


def _resample(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr == target_sr or audio.size == 0:
        return audio
    try:
        import librosa

        return librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype("float32")
    except Exception as exc:
        raise RuntimeError(f"mandatory resample {sr} -> {target_sr} failed: {exc}") from exc


def _fade_edges(audio: np.ndarray, sr: int, ms: int = 4) -> np.ndarray:
    """Micro-fade the head and tail of one synthesized chunk.

    Played back-to-back, raw chunk joins can land mid-cycle and click. The
    fades are far too short to be heard as pauses between clauses.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = int(sr * ms / 1000)
    if audio.size <= 2 * n:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


class TTSWorker:
    def __init__(self, tts: EmotionTTS, player, target_sample_rate: int = 24000, event_log=None):
        self.tts = tts
        self.player = player
        self.target_sample_rate = int(target_sample_rate)
        self.event_log = event_log
        self._q: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        # Self-audio window state: ``busy`` stays true while an item is being
        # synthesised AND for a tail after it finishes. The tail is what keeps
        # the voice loop's echo protection alive across the gap while the next
        # queued sentence is still being synthesised (the last one already
        # finished playing) - the underrun that used to end replies early.
        self._busy_tail_s = 0.5
        self._busy = False
        self._busy_until = 0.0

    @property
    def busy(self) -> bool:
        """True while synthesis is running or just about to run.

        The voice loop treats ``busy`` like playback: our own microphone echo
        in that window must never be mistaken for the user.
        """
        return self._busy or time.monotonic() < self._busy_until

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def speak(self, tagged_reply: str, epoch: Optional[int] = None, on_start=None) -> None:
        """Queue one reply.

        ``on_start`` fires when synthesis of this item actually begins, not
        when it is queued. The voice loop uses that distinction to record what
        the user really heard: a chunk cleared by a barge-in never started,
        and must not be counted as spoken.
        """
        if epoch is None:
            epoch = self.tts.guard.epoch
        self._q.put((tagged_reply, epoch, on_start))

    def cancel(self) -> int:
        new_epoch = self.tts.cancel()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self.player.clear()
        except Exception:
            pass
        return new_epoch

    def _run(self) -> None:
        while self._running:
            item = self._q.get()
            if item is None:
                break
            if len(item) == 3:
                text, epoch, on_start = item
            else:  # compatibility with a caller that queued a 2-tuple
                text, epoch = item
                on_start = None
            if not self.tts.guard.is_current(epoch):
                continue
            self._busy = True
            if on_start is not None:
                try:
                    on_start()
                except Exception:
                    pass
            first_chunk = True
            first_played = False
            try:
                for audio, sr in self.tts.render_streaming(text):
                    if not self.tts.guard.is_current(epoch):
                        break
                    if not len(audio):
                        continue
                    if first_chunk:
                        first_chunk = False
                        self.event_log.emit("tts_first_chunk", t=time.monotonic(), engine=type(self.tts.engine).__name__)
                    self.player.play(
                        _fade_edges(
                            _resample(audio, int(sr), self.target_sample_rate),
                            self.target_sample_rate,
                        )
                    )
                    if not first_played:
                        first_played = True
                        self.event_log.emit("playback_start", t=time.monotonic(), epoch=int(epoch))
            except Exception as exc:
                print(f"[tts] synthesis failed: {exc}")
            finally:
                self._busy = False
                self._busy_until = time.monotonic() + self._busy_tail_s
