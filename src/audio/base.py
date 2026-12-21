"""Base audio capture abstractions, RMS silence gate, and bounded queue helpers."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np

SpeakerLabel = Literal["THEM", "ME"]


@dataclass(slots=True)
class AudioChunk:
    """Normalized PCM audio frame (16-bit signed LE, 16kHz, Mono)."""

    pcm: bytes
    speaker: SpeakerLabel = "THEM"
    rms: float = 0.0
    is_speech: bool = True
    timestamp: float = 0.0


def compute_rms_int16(pcm: bytes) -> float:
    """Compute RMS amplitude on signed 16-bit little-endian PCM bytes (~0% CPU)."""
    if not pcm:
        return 0.0
    # Ensure buffer length is even for int16 view
    usable = len(pcm) - (len(pcm) % 2)
    if usable == 0:
        return 0.0
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


class SilenceGate:
    """Lightweight RMS silence gate with hangover window to avoid clipping sentence tails."""

    def __init__(self, rms_threshold: float = 120.0, hangover_sec: float = 1.5) -> None:
        self.rms_threshold = rms_threshold
        self.hangover_sec = hangover_sec
        self._last_speech_ts: float = 0.0

    def evaluate(self, pcm: bytes, now: float | None = None) -> tuple[float, bool]:
        """Return (rms, should_forward) where should_forward is True during speech or hangover."""
        ts = time.monotonic() if now is None else now
        rms = compute_rms_int16(pcm)
        if self.rms_threshold <= 0:
            return rms, True
        if rms >= self.rms_threshold:
            self._last_speech_ts = ts
            return rms, True
        if self._last_speech_ts > 0.0 and (ts - self._last_speech_ts) <= self.hangover_sec:
            return rms, True
        return rms, False

    def reset(self) -> None:
        self._last_speech_ts = 0.0


def push_drop_oldest(queue: asyncio.Queue[AudioChunk], chunk: AudioChunk) -> bool:
    """Push chunk into a bounded queue, dropping the oldest frame if full.

    Returns True if an older chunk had to be dropped (backpressure occurred).
    """
    dropped = False
    if queue.full():
        try:
            queue.get_nowait()
            dropped = True
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(chunk)
    except asyncio.QueueFull:
        dropped = True
    return dropped


class BaseAudioCapturer(ABC):
    """Abstract interface for OS-specific audio capturers."""

    def __init__(self, speaker: SpeakerLabel = "THEM") -> None:
        self.speaker: SpeakerLabel = speaker
        self._paused: bool = False
        self._running: bool = False
        self._dropped_chunks: int = 0

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @abstractmethod
    async def start(self, queue: asyncio.Queue[AudioChunk]) -> None:
        """Start capturing audio and pushing AudioChunk items into queue."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop capturing and release all OS resources / subprocesses cleanly."""


class CompositeAudioCapturer(BaseAudioCapturer):
    """Runs multiple capturers (e.g., system loopback THEM + mic ME) into one shared queue."""

    def __init__(self, capturers: list[BaseAudioCapturer]) -> None:
        super().__init__(speaker="THEM")
        self._capturers = capturers

    @property
    def dropped_chunks(self) -> int:
        return sum(c.dropped_chunks for c in self._capturers)

    def pause(self) -> None:
        super().pause()
        for c in self._capturers:
            c.pause()

    def resume(self) -> None:
        super().resume()
        for c in self._capturers:
            c.resume()

    async def start(self, queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        self._running = True
        started: list[BaseAudioCapturer] = []
        try:
            for capturer in self._capturers:
                await capturer.start(queue)
                started.append(capturer)
        except Exception:
            self._running = False
            for capturer in started:
                await capturer.stop()
            raise

    async def stop(self) -> None:
        self._running = False
        await asyncio.gather(*(c.stop() for c in self._capturers), return_exceptions=True)
