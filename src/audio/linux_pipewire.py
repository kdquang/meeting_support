"""Ubuntu / Linux PipeWire & PulseAudio loopback capturer using parec."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time

from src.audio.base import (
    AudioChunk,
    BaseAudioCapturer,
    SilenceGate,
    SpeakerLabel,
    push_drop_oldest,
)
from src.config import AudioConfig

logger = logging.getLogger(__name__)


class LinuxPipeWireCapturer(BaseAudioCapturer):
    """Captures system loopback (@DEFAULT_MONITOR@) or mic (@DEFAULT_SOURCE@) via parec."""

    def __init__(
        self,
        config: AudioConfig,
        device: str | None = None,
        speaker: SpeakerLabel = "THEM",
    ) -> None:
        super().__init__(speaker=speaker)
        self._config = config
        self._device = device or config.linux_monitor_device
        self._silence_gate = SilenceGate(
            rms_threshold=config.silence_rms_threshold,
            hangover_sec=config.silence_hangover_sec,
        )
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None

    async def start(self, queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return

        parec_bin = shutil.which("parec")
        if not parec_bin:
            raise RuntimeError(
                "Không tìm thấy lệnh 'parec'. Hãy cài đặt trên Ubuntu bằng:\n"
                "  sudo apt install -y pulseaudio-utils"
            )

        cmd = [
            parec_bin,
            "--format=s16le",
            f"--rate={self._config.sample_rate}",
            f"--channels={self._config.channels}",
            f"--device={self._device}",
            f"--latency-msec={self._config.chunk_ms}",
        ]
        logger.info("Starting parec [%s]: %s", self.speaker, " ".join(cmd))

        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._running = True
        self._silence_gate.reset()
        self._reader_task = asyncio.create_task(
            self._read_loop(queue), name=f"parec-reader-{self.speaker}"
        )

    async def _read_loop(self, queue: asyncio.Queue[AudioChunk]) -> None:
        assert self._process is not None and self._process.stdout is not None
        stdout = self._process.stdout
        chunk_bytes = self._config.chunk_bytes
        buf = bytearray()

        try:
            while self._running:
                data = await stdout.read(chunk_bytes)
                if not data:
                    break
                buf.extend(data)
                while len(buf) >= chunk_bytes:
                    pcm = bytes(buf[:chunk_bytes])
                    del buf[:chunk_bytes]

                    if self._paused:
                        continue

                    now = time.monotonic()
                    rms, is_speech = self._silence_gate.evaluate(pcm, now=now)
                    chunk = AudioChunk(
                        pcm=pcm,
                        speaker=self.speaker,
                        rms=rms,
                        is_speech=is_speech,
                        timestamp=now,
                    )
                    if push_drop_oldest(queue, chunk):
                        self._dropped_chunks += 1
        except asyncio.CancelledError:
            raise
        finally:
            if self._running and self._process and self._process.returncode is None:
                # Wait briefly to collect stderr if parec exited unexpectedly
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
            if self._running and self._process and self._process.returncode not in (None, 0):
                stderr_msg = ""
                if self._process.stderr:
                    raw = await self._process.stderr.read()
                    stderr_msg = raw.decode("utf-8", errors="replace").strip()
                logger.error(
                    "parec [%s] exited unexpectedly (code=%s): %s",
                    self.speaker,
                    self._process.returncode,
                    stderr_msg,
                )

    async def stop(self) -> None:
        self._running = False

        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        self._reader_task = None

        if self._process is not None:
            proc = self._process
            self._process = None
            if proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    logger.warning("parec [%s] did not exit on SIGTERM; sending SIGKILL", self.speaker)
                    proc.kill()
                    await proc.wait()
                except ProcessLookupError:
                    pass
        logger.info("Stopped parec [%s] cleanly", self.speaker)
