"""Low-latency audio capture and playback using sounddevice (PortAudio)."""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional dependency
    sd = None


class AudioPlayer:
    """Streaming playback queue. Chunks are played in order; clear() drops them.

    Gain lives in the callback, not in ``play``: ducking a reply that is
    already queued must take effect on the next audio block, not the next
    reply. ``clear(fade_ms=...)`` ramps the current block to silence so a
    barge-in cuts without a click.
    """

    def __init__(self, sample_rate: int = 24000, block_size: int = 1024, gain: float = 1.5,
                 device=None, duck_factor: float = 0.4):
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.base_gain = float(gain)
        self.gain = float(gain)
        self.duck_factor = float(duck_factor)
        self.device = device
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._current: Optional[np.ndarray] = None
        self._pos = 0
        self._stream = None
        self._lock = threading.Lock()
        self._playing = False
        # Self-audio window (P0 fix). ``is_playing`` used to be recomputed per
        # callback as ``filled > 0``, so it flickered off during the synthesis
        # gap between two streamed TTS segments - exactly when the mic still
        # heard the tail of the last segment. The voice loop then treated our
        # own voice as user speech and cut the reply after a single word.
        # The window now stays open from queue time through the drain tail.
        self.self_audio_grace_s = 0.30
        self._queued_samples = 0
        self._self_audio_until = 0.0

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
        gain = self.gain
        while filled < frames:
            if self._current is None or self._pos >= len(self._current):
                try:
                    self._current = self._q.get_nowait()
                except queue.Empty:
                    self._current = None
                    break
                self._pos = 0
            take = min(frames - filled, len(self._current) - self._pos)
            out[filled:filled + take, 0] = self._current[self._pos:self._pos + take]
            self._pos += take
            filled += take
        if gain != 1.0:
            np.tanh(out * gain, out=out)
        outdata[:] = out
        self._playing = filled > 0
        # Track played bytes so the self-audio window matches the drain:
        # ``_queued_samples`` counts everything queued and not yet played
        # (including the block being played), so while audio is flowing the
        # window extends past the drain and covers the underrun gap between
        # streamed TTS segments plus the echo tail after the speaker stops.
        if filled:
            now = time.monotonic()
            with self._lock:
                self._queued_samples = max(0, self._queued_samples - filled)
                if self._playing:
                    self._self_audio_until = max(
                        self._self_audio_until,
                        now + max(self.self_audio_grace_s,
                                  self._queued_samples / self.sample_rate),
                    )

    def duck(self) -> None:
        """Lower the current playback while a possible backchannel is judged."""
        self.gain = self.base_gain * self.duck_factor

    def restore(self) -> None:
        self.gain = self.base_gain

    @property
    def is_playing(self) -> bool:
        """True while audio is flowing AND until the drain tail has decayed.

        The sticky tail keeps the voice loop's echo protection alive during
        the synthesis gap between two streamed segments; a per-callback
        ``filled > 0`` flag flickers off exactly there and used to cut the
        reply after a single word.
        """
        with self._lock:
            if self._playing:
                return True
            return time.monotonic() < self._self_audio_until

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed")
        if self._stream is not None:
            return
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            self._current = None
            self._pos = 0
            self._playing = False
            self._queued_samples = 0
            self._self_audio_until = 0.0
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break

    def play(self, audio: np.ndarray) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not audio.size:
            return
        with self._lock:
            self._q.put(audio)
            self._queued_samples += len(audio)
            self._self_audio_until = max(
                self._self_audio_until,
                time.monotonic() + max(
                    self.self_audio_grace_s,
                    self._queued_samples / self.sample_rate,
                ),
            )

    def clear(self, fade_ms: int = 0) -> None:
        """Drop queued audio now.

        ``fade_ms`` leaves a short ramp of the block that is already playing,
        so a barge-in is silence rather than a click. The queue is always
        drained: an interrupted reply must never resume by itself.
        """
        with self._lock:
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            if (
                fade_ms > 0
                and self._current is not None
                and self._pos < len(self._current)
            ):
                tail = self._current[self._pos :].copy()
                fade = min(len(tail), int(self.sample_rate * fade_ms / 1000))
                if fade > 0:
                    tail = tail[:fade]
                    tail *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    self._current = tail
                    self._pos = 0
                    return
            self._current = None
            self._pos = 0
            self._playing = False
            # A barge-in cut closes the self-audio window immediately: the
            # user's own speech must be heard right away, not gated by a tail
            # window for audio that no longer exists.
            self._queued_samples = 0
            self._self_audio_until = 0.0


class MicCapture:
    """Continuous mono capture, resampled to 16 kHz by policy.

    Capture discipline (plan section 4.1):

    - the stream is opened at the device's *native* rate, so PortAudio's own
      rate conversion is bypassed and no silent rate change happens first;
    - every callback chunk is resampled to 16 kHz with soxr through a
      streaming resampler; a missing soxr or a failed conversion raises -
      no silent fallback that could feed wrong-rate audio downstream (D5);
    - the callback receives float32 at 16 kHz, so the VAD sees the geometry
      it expects (512-sample frames).
    """

    def __init__(self, sample_rate: int = 16000, block_size: int = 512,
                 callback: Optional[Callable[[np.ndarray], None]] = None, device=None,
                 native_rate: Optional[int] = None):
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.callback = callback
        self.device = device
        self.native_rate = int(native_rate) if native_rate else None
        self._stream = None
        self._resampler = None

    def _resolve_native_rate(self) -> int:
        if self.native_rate:
            return self.native_rate
        info = sd.query_devices(self.device, kind="input")
        rate = int(float(info.get("default_samplerate") or 0))
        if rate <= 0:
            raise RuntimeError(
                f"input device reports no default sample rate: {info.get('name')!r}"
            )
        return rate

    def _cb(self, indata, frames, time_info, status):
        if self.callback is None or self._resampler is None:
            return
        try:
            out = self._resampler.resample_chunk(
                np.asarray(indata[:, 0], dtype=np.float32)
            )
        except Exception as exc:
            # No silent fallback: fail loud, the pipeline stops producing
            # audio rather than consuming the wrong rate ever again.
            raise RuntimeError(
                f"mandatory resample {self.native_rate} -> {self.sample_rate} failed: {exc}"
            ) from exc
        if out.size:
            self.callback(np.asarray(out, dtype=np.float32).copy())

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed")
        if self._stream is not None:
            return
        import soxr

        rate = self._resolve_native_rate()
        self.native_rate = rate
        self._resampler = soxr.ResampleStream(
            rate, self.sample_rate, num_channels=1, dtype="float32"
        )
        native_block = max(1, int(round(self.block_size * rate / self.sample_rate)))
        self._stream = sd.InputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            blocksize=native_block,
            device=self.device,
            callback=self._cb,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        # Flush the resampler's lookahead tail so the last ~20 ms of speech
        # captured before the stop is delivered, not silently dropped.
        if self._resampler is not None:
            try:
                tail = self._resampler.resample_chunk(
                    np.zeros(0, dtype=np.float32), last=True
                )
                if tail.size and self.callback is not None:
                    self.callback(np.asarray(tail, dtype=np.float32))
            except Exception:
                pass
            self._resampler = None
