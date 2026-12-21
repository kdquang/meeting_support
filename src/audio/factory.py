"""Platform factory to instantiate the proper OS audio capturer(s)."""

from __future__ import annotations

import platform

from src.audio.base import BaseAudioCapturer, CompositeAudioCapturer, SpeakerLabel
from src.config import AudioConfig


def create_audio_capturers(config: AudioConfig) -> dict[SpeakerLabel, BaseAudioCapturer]:
    """Create per-speaker audio capturers (isolated queues for THEM and optional ME)."""
    system = platform.system()

    if system == "Linux":
        from src.audio.linux_pipewire import LinuxPipeWireCapturer

        capturers: dict[SpeakerLabel, BaseAudioCapturer] = {
            "THEM": LinuxPipeWireCapturer(
                config=config,
                device=config.linux_monitor_device,
                speaker="THEM",
            )
        }
        if config.capture_mic:
            capturers["ME"] = LinuxPipeWireCapturer(
                config=config,
                device=config.linux_mic_device,
                speaker="ME",
            )
        return capturers

    if system == "Darwin":
        from src.audio.macos_blackhole import MacOSBlackHoleCapturer

        capturers = {
            "THEM": MacOSBlackHoleCapturer(
                config=config,
                device_keyword=config.macos_device_keyword,
                speaker="THEM",
            )
        }
        if config.capture_mic:
            capturers["ME"] = MacOSBlackHoleCapturer(
                config=config,
                device_keyword="",  # Default macOS system microphone
                speaker="ME",
            )
        return capturers

    if system == "Windows":
        from src.audio.windows_wasapi import WindowsWASAPICapturer

        capturers = {
            "THEM": WindowsWASAPICapturer(
                config=config,
                device_keyword=config.windows_device_keyword,
                speaker="THEM",
            )
        }
        if config.capture_mic:
            capturers["ME"] = WindowsWASAPICapturer(
                config=config,
                device_keyword="",  # Default Windows microphone
                speaker="ME",
            )
        return capturers

    raise RuntimeError(
        f"Hệ điều hành '{system}' chưa được hỗ trợ. "
        "Teams Copilot hỗ trợ Linux (Ubuntu), macOS và Windows 10/11."
    )


def create_audio_capturer(config: AudioConfig) -> BaseAudioCapturer:
    """Create a single (or composite) audio capturer for simple single-queue callers."""
    capturers = create_audio_capturers(config)
    if len(capturers) == 1:
        return next(iter(capturers.values()))
    return CompositeAudioCapturer(list(capturers.values()))
