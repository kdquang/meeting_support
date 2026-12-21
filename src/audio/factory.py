"""Platform factory to instantiate the proper OS audio capturer(s)."""

from __future__ import annotations

import platform

from src.audio.base import BaseAudioCapturer, CompositeAudioCapturer, SpeakerLabel
from src.config import AudioConfig


def create_speaker_capturer(config: AudioConfig, speaker: SpeakerLabel) -> BaseAudioCapturer:
    """Create a single audio capturer for either 'THEM' (loopback) or 'ME' (mic)."""
    system = platform.system()

    if system == "Linux":
        from src.audio.linux_pipewire import LinuxPipeWireCapturer

        device = config.linux_monitor_device if speaker == "THEM" else config.linux_mic_device
        return LinuxPipeWireCapturer(config=config, device=device, speaker=speaker)

    if system == "Darwin":
        from src.audio.macos_blackhole import MacOSBlackHoleCapturer

        keyword = config.macos_device_keyword if speaker == "THEM" else ""
        return MacOSBlackHoleCapturer(config=config, device_keyword=keyword, speaker=speaker)

    if system == "Windows":
        from src.audio.windows_wasapi import WindowsWASAPICapturer

        keyword = config.windows_device_keyword if speaker == "THEM" else ""
        return WindowsWASAPICapturer(config=config, device_keyword=keyword, speaker=speaker)

    raise RuntimeError(
        f"Hệ điều hành '{system}' chưa được hỗ trợ. "
        "Teams Copilot hỗ trợ Linux (Ubuntu), macOS và Windows 10/11."
    )


def create_audio_capturers(config: AudioConfig) -> dict[SpeakerLabel, BaseAudioCapturer]:
    """Create per-speaker audio capturers (isolated queues for THEM and optional ME)."""
    capturers: dict[SpeakerLabel, BaseAudioCapturer] = {
        "THEM": create_speaker_capturer(config, "THEM")
    }
    if config.capture_mic:
        capturers["ME"] = create_speaker_capturer(config, "ME")
    return capturers


def create_audio_capturer(config: AudioConfig) -> BaseAudioCapturer:
    """Create a single (or composite) audio capturer for simple single-queue callers."""
    capturers = create_audio_capturers(config)
    if len(capturers) == 1:
        return next(iter(capturers.values()))
    return CompositeAudioCapturer(list(capturers.values()))
