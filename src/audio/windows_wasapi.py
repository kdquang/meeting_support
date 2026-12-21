"""Windows 10/11 native WASAPI Loopback & Microphone capturer via PyAudioWPatch.

Requires NO virtual audio cable (captures system output directly from Windows WASAPI).
Optimized for Windows 10/11:
- Offloads DSP resampling & RMS SilenceGate off PortAudio's real-time callback thread.
- Automatic paInt16 -> paFloat32 fallback for picky WASAPI/USB DAC drivers.
- Hot-swap & stream-health monitor via Win32 Core Audio (IMMDeviceEnumerator) to
  automatically recover when switching Headphones <-> Speakers or when Bluetooth
  headsets switch between Stereo (A2DP) and Hands-Free AG Audio.
"""

from __future__ import annotations

import asyncio
from collections import deque
import ctypes
from ctypes import wintypes
import logging
import platform
import time
from typing import Any
import uuid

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

# Win32 Core Audio constants (MMDevice API)
_CLSCTX_ALL = 23
_COINIT_APARTMENTTHREADED = 0x2
_RPC_E_CHANGED_MODE = 0x80010106
_E_RENDER = 0
_E_CAPTURE = 1
_E_CONSOLE = 0

_RAW_QUEUE_MAXLEN = 64
_DEVICE_MONITOR_INTERVAL_SEC = 2.5


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, guid_str: str) -> _GUID:
        raw = uuid.UUID(guid_str).bytes_le
        inst = cls()
        ctypes.memmove(ctypes.byref(inst), raw, 16)
        return inst


_CLSID_MMDEVICE_ENUMERATOR = _GUID.from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
_IID_IMMDEVICE_ENUMERATOR = _GUID.from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}")


def get_default_windows_endpoint_id(is_capture: bool = False) -> str | None:
    """Query Windows Core Audio for the current default audio endpoint GUID string.

    Returns None on non-Windows OS or if no default device is available.
    Safe to call from either STA (Qt main thread) or MTA threads.
    """
    if platform.system() != "Windows":
        return None

    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED) & 0xFFFFFFFF
    need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE (not RPC_E_CHANGED_MODE)
    if hr_init not in (0, 1, _RPC_E_CHANGED_MODE):
        return None

    enum_ptr = ctypes.c_void_p()
    dev_ptr = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_MMDEVICE_ENUMERATOR),
            None,
            _CLSCTX_ALL,
            ctypes.byref(_IID_IMMDEVICE_ENUMERATOR),
            ctypes.byref(enum_ptr),
        )
        if hr != 0 or not enum_ptr.value:
            return None

        enum_vtbl = ctypes.cast(
            ctypes.cast(enum_ptr, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint is vtable index 4
        get_default = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(enum_vtbl[4])

        flow = _E_CAPTURE if is_capture else _E_RENDER
        hr_dev = get_default(enum_ptr, flow, _E_CONSOLE, ctypes.byref(dev_ptr))
        if hr_dev != 0 or not dev_ptr.value:
            return None

        dev_vtbl = ctypes.cast(
            ctypes.cast(dev_ptr, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        # IMMDevice::GetId is vtable index 5
        get_id = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_wchar_p),
        )(dev_vtbl[5])

        id_ptr = ctypes.c_wchar_p()
        hr_id = get_id(dev_ptr, ctypes.byref(id_ptr))
        if hr_id != 0 or not id_ptr.value:
            return None
        try:
            return str(id_ptr.value)
        finally:
            ole32.CoTaskMemFree(id_ptr)
    except Exception as exc:
        logger.debug("Core Audio default endpoint query failed: %s", exc)
        return None
    finally:
        if dev_ptr.value:
            try:
                dev_vtbl = ctypes.cast(
                    ctypes.cast(dev_ptr, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(dev_vtbl[2])(dev_ptr)
            except Exception:
                pass
        if enum_ptr.value:
            try:
                enum_vtbl = ctypes.cast(
                    ctypes.cast(enum_ptr, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(enum_vtbl[2])(enum_ptr)
            except Exception:
                pass
        if need_uninit:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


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

        # Offloaded raw audio ring buffer (PortAudio callback -> asyncio worker)
        self._raw_blocks: deque[bytes] = deque(maxlen=_RAW_QUEUE_MAXLEN)
        self._raw_event: asyncio.Event | None = None
        self._pcm_buffer = bytearray()

        self._native_rate: int = config.sample_rate
        self._native_channels: int = 2
        self._sample_dtype: str = "<i2"
        self._current_endpoint_id: str | None = None
        self._current_device_name: str = ""

        self._process_task: asyncio.Task[None] | None = None
        self._monitor_task: asyncio.Task[None] | None = None

    def pause(self) -> None:
        super().pause()
        self._raw_blocks.clear()
        self._pcm_buffer.clear()
        self._silence_gate.reset()

    def resume(self) -> None:
        self._raw_blocks.clear()
        self._pcm_buffer.clear()
        self._silence_gate.reset()
        super().resume()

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

    def _open_stream(self, pyaudio: Any) -> None:
        """Open a fresh PyAudioWPatch stream with automatic paInt16 -> paFloat32 fallback."""
        pa = pyaudio.PyAudio()
        try:
            dev = self._resolve_device(pa, pyaudio)
            native_rate = int(dev.get("defaultSampleRate", 48000))
            native_channels = max(1, min(int(dev.get("maxInputChannels", 2)), 2))
            frames_per_buffer = max(256, int(native_rate * self._config.chunk_ms / 1000))

            def _callback(in_data: bytes | None, frame_count: int, time_info: Any, status: int):
                # Keep PortAudio real-time C callback strictly lock-free & DSP-free
                if not self._running or self._paused or not in_data or self._loop is None:
                    return (None, pyaudio.paContinue)
                if len(self._raw_blocks) == _RAW_QUEUE_MAXLEN:
                    self._dropped_chunks += 1
                self._raw_blocks.append(bytes(in_data))
                if self._raw_event is not None:
                    self._loop.call_soon_threadsafe(self._raw_event.set)
                return (None, pyaudio.paContinue)

            # Try paInt16 first; fall back to paFloat32 for picky USB DAC / WASAPI drivers
            stream = None
            sample_dtype = "<i2"
            last_exc: Exception | None = None
            for fmt, dtype_str in ((pyaudio.paInt16, "<i2"), (pyaudio.paFloat32, "<f4")):
                try:
                    stream = pa.open(
                        format=fmt,
                        channels=native_channels,
                        rate=native_rate,
                        input=True,
                        input_device_index=int(dev["index"]),
                        frames_per_buffer=frames_per_buffer,
                        stream_callback=_callback,
                    )
                    sample_dtype = dtype_str
                    break
                except OSError as exc:
                    last_exc = exc
                    logger.debug(
                        "WASAPI [%s] format %s failed (%s); trying fallback...",
                        self.speaker,
                        dtype_str,
                        exc,
                    )

            if stream is None:
                raise RuntimeError(f"Không mở được luồng WASAPI cho '{dev['name']}': {last_exc}")

            self._pa = pa
            self._stream = stream
            self._native_rate = native_rate
            self._native_channels = native_channels
            self._sample_dtype = sample_dtype
            self._current_device_name = str(dev["name"])
            self._current_endpoint_id = get_default_windows_endpoint_id(
                is_capture=(self.speaker == "ME")
            )
            self._raw_blocks.clear()
            self._pcm_buffer.clear()
            self._silence_gate.reset()

            fmt_label = "int16" if sample_dtype == "<i2" else "float32"
            logger.info(
                "Starting Windows WASAPI [%s]: '%s' (%dHz, %dch, %s -> %dHz Mono)",
                self.speaker,
                self._current_device_name,
                self._native_rate,
                self._native_channels,
                fmt_label,
                self._config.sample_rate,
            )
            stream.start_stream()
        except Exception:
            try:
                pa.terminate()
            except Exception:
                pass
            raise

    def _close_stream(self) -> None:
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

    def _process_raw_block(self, raw: bytes) -> None:
        """Convert raw int16/float32 block to 16kHz Mono PCM chunks & enqueue."""
        if self._queue is None or self._paused or not raw:
            return

        samples = np.frombuffer(raw, dtype=self._sample_dtype)
        if self._native_channels > 1:
            usable = len(samples) - (len(samples) % self._native_channels)
            if usable <= 0:
                return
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
            if push_drop_oldest(self._queue, chunk):
                self._dropped_chunks += 1

    async def _process_loop(self) -> None:
        assert self._raw_event is not None
        try:
            while self._running:
                await self._raw_event.wait()
                self._raw_event.clear()
                while self._raw_blocks and self._running:
                    raw = self._raw_blocks.popleft()
                    if not self._paused:
                        self._process_raw_block(raw)
        except asyncio.CancelledError:
            raise

    async def _monitor_loop(self, pyaudio: Any) -> None:
        """Watch for default device hot-swap (Headphones/Bluetooth/Speakers) or dead streams."""
        backoff = 1.0
        try:
            while self._running:
                await asyncio.sleep(_DEVICE_MONITOR_INTERVAL_SEC)
                if not self._running:
                    break

                needs_reopen = False
                reason = ""

                # 1. Check if active stream died (e.g., Bluetooth headset disconnected)
                if self._stream is None:
                    needs_reopen = True
                    reason = "stream not initialized"
                else:
                    try:
                        if not self._stream.is_active():
                            needs_reopen = True
                            reason = "stream became inactive"
                    except Exception as exc:
                        needs_reopen = True
                        reason = f"stream health error: {exc}"

                # 2. Check if Windows default endpoint changed (only when tracking default device)
                if not needs_reopen and not self._device_keyword:
                    latest_ep = get_default_windows_endpoint_id(is_capture=(self.speaker == "ME"))
                    if (
                        latest_ep is not None
                        and self._current_endpoint_id is not None
                        and latest_ep != self._current_endpoint_id
                    ):
                        needs_reopen = True
                        reason = "Windows default audio device changed"

                if not needs_reopen:
                    backoff = 1.0
                    continue

                logger.warning(
                    "Windows WASAPI [%s] %s; reopening audio stream...",
                    self.speaker,
                    reason,
                )
                self._close_stream()
                try:
                    self._open_stream(pyaudio)
                    backoff = 1.0
                except Exception as exc:
                    logger.warning(
                        "Failed reopening Windows WASAPI [%s] (%s); retrying in %.1fs...",
                        self.speaker,
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 5.0)
        except asyncio.CancelledError:
            raise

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

        self._loop = asyncio.get_running_loop()
        self._queue = queue
        self._raw_event = asyncio.Event()
        self._running = True

        try:
            self._open_stream(pyaudio)
        except Exception:
            self._running = False
            raise

        self._process_task = asyncio.create_task(
            self._process_loop(),
            name=f"wasapi-process-{self.speaker}",
        )
        self._monitor_task = asyncio.create_task(
            self._monitor_loop(pyaudio),
            name=f"wasapi-monitor-{self.speaker}",
        )

    async def stop(self) -> None:
        self._running = False

        for task in (self._monitor_task, self._process_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._monitor_task = None
        self._process_task = None

        self._close_stream()
        self._raw_blocks.clear()
        self._pcm_buffer.clear()
        logger.info("Stopped Windows WASAPI [%s] cleanly", self.speaker)
