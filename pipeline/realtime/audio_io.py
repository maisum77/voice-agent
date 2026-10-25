"""Low-latency audio capture and playback using sounddevice (PortAudio)."""
from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional dependency
    sd = None


class AudioPlayer:
    """Streaming playback queue. Chunks are played in order; clear() drops them."""

    def __init__(self, sample_rate: int = 24000, block_size: int = 1024, gain: float = 1.5, device=None):
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.gain = float(gain)
        self.device = device
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._current: Optional[np.ndarray] = None
        self._pos = 0
        self._stream = None
        self._lock = threading.Lock()
        self._playing = False

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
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
        outdata[:] = out
        self._playing = filled > 0

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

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
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break

    def play(self, audio: np.ndarray) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not audio.size:
            return
        if self.gain != 1.0:
            audio = np.tanh(audio * self.gain).astype(np.float32)
        with self._lock:
            self._q.put(audio)

    def clear(self) -> None:
        with self._lock:
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self._current = None
            self._pos = 0
            self._playing = False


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
