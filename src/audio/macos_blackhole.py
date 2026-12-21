"""macOS BlackHole 2ch audio capturer with anti-aliased resampling to 16kHz Mono int16."""

from __future__ import annotations

import asyncio
from fractions import Fraction
import logging
import time
from typing import Any

import numpy as np

from src.audio.base import (
    AudioChunk,
    BaseAudioCapturer,
    SilenceGate,
    SpeakerLabel,
    push_drop_oldest,
)
from src.config import AudioConfig

logger = logging.getLogger(__name__)


def downsample_to_pcm16_mono(
    indata: np.ndarray,
    src_rate: int,
    dst_rate: int = 16000,
) -> bytes:
    """Convert float32/int16 multi-channel audio to 16kHz Mono int16 PCM with anti-aliasing."""
    if indata.ndim == 2 and indata.shape[1] > 1:
        mono = np.mean(indata.astype(np.float32), axis=1)
    else:
        mono = indata.reshape(-1).astype(np.float32)

    if src_rate != dst_rate:
        from scipy.signal import resample_poly

        ratio = Fraction(dst_rate, src_rate).limit_denominator(1000)
        mono = resample_poly(mono, up=ratio.numerator, down=ratio.denominator).astype(np.float32)

    # Convert float32 [-1.0, 1.0] to signed int16 safely
    if np.issubdtype(indata.dtype, np.floating):
        scaled = np.clip(mono * 32767.0, -32768.0, 32767.0)
    else:
        scaled = np.clip(mono, -32768.0, 32767.0)
    return scaled.astype("<i2").tobytes()


class MacOSBlackHoleCapturer(BaseAudioCapturer):
    """Captures system loopback via BlackHole 2ch (or default mic) using sounddevice."""

    def __init__(
        self,
        config: AudioConfig,
        device_keyword: str | None = None,
        speaker: SpeakerLabel = "THEM",
    ) -> None:
        super().__init__(speaker=speaker)
        self._config = config
        self._device_keyword = device_keyword if device_keyword is not None else config.macos_device_keyword
        self._silence_gate = SilenceGate(
            rms_threshold=config.silence_rms_threshold,
            hangover_sec=config.silence_hangover_sec,
        )
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[AudioChunk] | None = None
        self._pcm_buffer = bytearray()
        self._native_rate: int = config.sample_rate

    def _find_device(self, sd: Any) -> tuple[int | None, dict[str, Any]]:
        devices = sd.query_devices()
        if not self._device_keyword:
            default_in = sd.default.device[0]
            return default_in, sd.query_devices(default_in, kind="input")

        keyword_lower = self._device_keyword.lower()
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0 and keyword_lower in dev["name"].lower():
                return idx, dev

        available = [d["name"] for d in devices if d.get("max_input_channels", 0) > 0]
        raise RuntimeError(
            f"Không tìm thấy thiết bị âm thanh chứa '{self._device_keyword}' trên macOS.\n"
            f"Hãy cài đặt BlackHole: brew install blackhole-2ch và cấu hình Multi-Output Device.\n"
            f"Các thiết bị input hiện có: {available}"
        )

    async def start(self, queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return

        import sounddevice as sd

        device_idx, dev_info = self._find_device(sd)
        self._native_rate = int(dev_info.get("default_samplerate", 48000))
        input_channels = min(int(dev_info.get("max_input_channels", 2)), 2)
        blocksize = int(self._native_rate * self._config.chunk_ms / 1000)

        self._loop = asyncio.get_running_loop()
        self._queue = queue
        self._pcm_buffer.clear()
        self._silence_gate.reset()

        logger.info(
            "Starting macOS sounddevice [%s]: '%s' (%dHz, %dch -> %dHz Mono)",
            self.speaker,
            dev_info["name"],
            self._native_rate,
            input_channels,
            self._config.sample_rate,
        )

        def _audio_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.warning("sounddevice [%s] status: %s", self.speaker, status)
            if not self._running or self._paused or self._loop is None or self._queue is None:
                return

            pcm = downsample_to_pcm16_mono(
                indata,
                src_rate=self._native_rate,
                dst_rate=self._config.sample_rate,
            )
            self._pcm_buffer.extend(pcm)

            chunk_bytes = self._config.chunk_bytes
            while len(self._pcm_buffer) >= chunk_bytes:
                frame = bytes(self._pcm_buffer[:chunk_bytes])
                del self._pcm_buffer[:chunk_bytes]
                now = time.monotonic()
                rms, is_speech = self._silence_gate.evaluate(frame, now=now)
                chunk = AudioChunk(
                    pcm=frame,
                    speaker=self.speaker,
                    rms=rms,
                    is_speech=is_speech,
                    timestamp=now,
                )
                self._loop.call_soon_threadsafe(self._enqueue_threadsafe, chunk)

        self._running = True
        self._stream = sd.InputStream(
            device=device_idx,
            samplerate=self._native_rate,
            channels=input_channels,
            dtype="float32",
            blocksize=blocksize,
            callback=_audio_callback,
        )
        self._stream.start()

    def _enqueue_threadsafe(self, chunk: AudioChunk) -> None:
        if self._queue is None:
            return
        if push_drop_oldest(self._queue, chunk):
            self._dropped_chunks += 1

    async def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            stream = self._stream
            self._stream = None
            try:
                stream.stop()
                stream.close()
            except Exception as exc:
                logger.warning("Error closing macOS audio stream [%s]: %s", self.speaker, exc)
        self._pcm_buffer.clear()
        logger.info("Stopped macOS sounddevice [%s] cleanly", self.speaker)
