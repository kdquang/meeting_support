"""Windows 10/11 native WASAPI Loopback & Microphone capturer via PyAudioWPatch.

Requires NO virtual audio cable (captures system output directly from Windows WASAPI).
"""

from __future__ import annotations

import asyncio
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
from src.audio.resampler import downsample_to_pcm16_mono
from src.config import AudioConfig

logger = logging.getLogger(__name__)


class WindowsWASAPICapturer(BaseAudioCapturer):
    """Captures Windows system output via WASAPI Loopback (THEM) or default mic (ME)."""

    def __init__(
        self,
        config: AudioConfig,
        device_keyword: str = "",
        speaker: SpeakerLabel = "THEM",
    ) -> None:
        super().__init__(speaker=speaker)
        self._config = config
        self._device_keyword = device_keyword.strip()
        self._silence_gate = SilenceGate(
            rms_threshold=config.silence_rms_threshold,
            hangover_sec=config.silence_hangover_sec,
        )
        self._pa: Any = None
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[AudioChunk] | None = None
        self._pcm_buffer = bytearray()
        self._native_rate: int = config.sample_rate
        self._native_channels: int = 2

    def _resolve_device(self, pa: Any, pyaudio: Any) -> dict[str, Any]:
        if self.speaker == "ME":
            if self._device_keyword:
                kw = self._device_keyword.lower()
                for idx in range(pa.get_device_count()):
                    dev = pa.get_device_info_by_index(idx)
                    if (
                        dev.get("maxInputChannels", 0) > 0
                        and not dev.get("isLoopbackDevice", False)
                        and kw in dev["name"].lower()
                    ):
                        return dev
            return pa.get_default_input_device_info()

        # System audio loopback (THEM) via WASAPI
        if self._device_keyword:
            kw = self._device_keyword.lower()
            for dev in pa.get_loopback_device_info_generator():
                if kw in dev["name"].lower():
                    return dev
            available = [d["name"] for d in pa.get_loopback_device_info_generator()]
            raise RuntimeError(
                f"Không tìm thấy thiết bị WASAPI loopback chứa '{self._device_keyword}'.\n"
                f"Các thiết bị loopback hiện có: {available}"
            )

        # Default speakers loopback
        if hasattr(pa, "get_default_wasapi_loopback"):
            return pa.get_default_wasapi_loopback()

        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        if default_speakers.get("isLoopbackDevice"):
            return default_speakers

        for loopback in pa.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                return loopback

        raise RuntimeError(
            "Không tìm thấy thiết bị WASAPI Loopback mặc định trên Windows. "
            "Hãy kiểm tra thiết bị loa/tai nghe mặc định trong Sound Settings."
        )

    async def start(self, queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return

        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu thư viện 'PyAudioWPatch' trên Windows. Hãy cài bằng:\n"
                "  .venv\\Scripts\\pip install PyAudioWPatch"
            ) from exc

        pa = pyaudio.PyAudio()
        try:
            dev = self._resolve_device(pa, pyaudio)
        except Exception:
            pa.terminate()
            raise

        self._pa = pa
        self._native_rate = int(dev.get("defaultSampleRate", 48000))
        self._native_channels = max(1, min(int(dev.get("maxInputChannels", 2)), 2))
        frames_per_buffer = max(256, int(self._native_rate * self._config.chunk_ms / 1000))

        self._loop = asyncio.get_running_loop()
        self._queue = queue
        self._pcm_buffer.clear()
        self._silence_gate.reset()

        logger.info(
            "Starting Windows WASAPI [%s]: '%s' (%dHz, %dch -> %dHz Mono)",
            self.speaker,
            dev["name"],
            self._native_rate,
            self._native_channels,
            self._config.sample_rate,
        )

        def _callback(in_data: bytes | None, frame_count: int, time_info: Any, status: int):
            if not self._running or self._paused or not in_data or self._loop is None:
                return (None, pyaudio.paContinue)

            samples = np.frombuffer(in_data, dtype="<i2")
            if self._native_channels > 1:
                usable = len(samples) - (len(samples) % self._native_channels)
                samples = samples[:usable].reshape(-1, self._native_channels)

            pcm = downsample_to_pcm16_mono(
                samples,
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

            return (None, pyaudio.paContinue)

        self._running = True
        self._stream = pa.open(
            format=pyaudio.paInt16,
            channels=self._native_channels,
            rate=self._native_rate,
            input=True,
            input_device_index=int(dev["index"]),
            frames_per_buffer=frames_per_buffer,
            stream_callback=_callback,
        )
        self._stream.start_stream()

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
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            except Exception as exc:
                logger.warning("Error closing Windows WASAPI stream [%s]: %s", self.speaker, exc)

        if self._pa is not None:
            pa = self._pa
            self._pa = None
            try:
                pa.terminate()
            except Exception as exc:
                logger.warning("Error terminating PyAudioWPatch [%s]: %s", self.speaker, exc)

        self._pcm_buffer.clear()
        logger.info("Stopped Windows WASAPI [%s] cleanly", self.speaker)
