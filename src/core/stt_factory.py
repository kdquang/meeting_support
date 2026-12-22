"""STT provider factory & automatic AssemblyAI <-> Speechmatics <-> Deepgram failover client."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Literal

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings
from src.core.stt_assemblyai import AssemblyAISTTClient
from src.core.stt_deepgram import (
    DeepgramSTTClient,
    InterimCallback,
    StatusCallback,
    UtteranceCallback,
)
from src.core.stt_speechmatics import SpeechmaticsSTTClient

logger = logging.getLogger(__name__)

STTProviderName = Literal["deepgram", "assemblyai", "speechmatics"]
ALL_STT_PROVIDERS: tuple[STTProviderName, ...] = ("assemblyai", "speechmatics", "deepgram")
STT_PROVIDER_LABELS: dict[STTProviderName, str] = {
    "assemblyai": "AssemblyAI",
    "speechmatics": "Speechmatics",
    "deepgram": "Deepgram",
}

ProviderAudioBytesCallback = Callable[[int, SpeakerLabel, STTProviderName], None]
ProviderChangedCallback = Callable[[STTProviderName], Awaitable[None] | None]


def is_api_key_configured(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.lower().startswith("your_")


def has_provider_key(settings: Settings, provider: STTProviderName) -> bool:
    if provider == "assemblyai":
        return is_api_key_configured(settings.assemblyai_api_key)
    if provider == "speechmatics":
        return is_api_key_configured(settings.speechmatics_api_key)
    return is_api_key_configured(settings.deepgram_api_key)


def get_provider_key_env_name(provider: STTProviderName) -> str:
    if provider == "assemblyai":
        return "ASSEMBLYAI_API_KEY"
    if provider == "speechmatics":
        return "SPEECHMATICS_API_KEY"
    return "DEEPGRAM_API_KEY"


def resolve_stt_providers(
    settings: Settings,
    preferred_override: STTProviderName | None = None,
) -> list[STTProviderName]:
    """Build ordered list of STT providers to attempt based on override, config.yaml, and .env keys."""
    configured = [p for p in ALL_STT_PROVIDERS if has_provider_key(settings, p)]
    fb = settings.stt.fallback_provider

    if preferred_override is not None:
        chain: list[STTProviderName] = [preferred_override]
        if fb != "none":
            if fb in configured and fb != preferred_override:
                chain.append(fb)
            for p in configured:
                if p not in chain:
                    chain.append(p)
        return chain

    pref = settings.stt.provider
    chain = []

    if pref == "auto":
        chain.extend(configured)
        if not chain:
            chain.append("assemblyai")
    else:
        # Try configured preferred first; if missing key, fall back to configured fallback/others
        if has_provider_key(settings, pref):
            chain.append(pref)
        if fb != "none" and fb != pref and has_provider_key(settings, fb):
            chain.append(fb)
        if fb != "none":
            for p in configured:
                if p not in chain:
                    chain.append(p)
        if not chain:
            chain.append(pref)

    # Deduplicate while preserving order
    seen: set[str] = set()
    return [p for p in chain if not (p in seen or seen.add(p))]  # type: ignore[func-returns-value]


class FailoverSTTClient:
    """Manages primary STT client, runtime UI switching, and failover on HTTP 401/402/403."""

    def __init__(
        self,
        settings: Settings,
        glossary_terms: list[str] | None = None,
        speaker: SpeakerLabel = "THEM",
        on_utterance: UtteranceCallback | None = None,
        on_interim: InterimCallback | None = None,
        on_status: StatusCallback | None = None,
        on_audio_bytes: ProviderAudioBytesCallback | None = None,
        on_provider_changed: ProviderChangedCallback | None = None,
        provider_override: STTProviderName | None = None,
    ) -> None:
        self._settings = settings
        self._glossary_terms = glossary_terms or []
        self._speaker = speaker
        self._on_utterance = on_utterance
        self._on_interim = on_interim
        self._on_status = on_status
        self._on_audio_bytes = on_audio_bytes
        self._on_provider_changed = on_provider_changed

        self._providers: list[STTProviderName] = resolve_stt_providers(
            settings, preferred_override=provider_override
        )
        self._provider_index: int = 0
        self._active_client: DeepgramSTTClient | AssemblyAISTTClient | SpeechmaticsSTTClient | None = None
        self._audio_queue: asyncio.Queue[AudioChunk] | None = None
        self._running = False
        self._switch_task: asyncio.Task[None] | None = None
        self._switch_lock = asyncio.Lock()

    @property
    def providers(self) -> list[STTProviderName]:
        return list(self._providers)

    @property
    def active_provider(self) -> STTProviderName:
        return self._providers[min(self._provider_index, len(self._providers) - 1)]

    @property
    def pending_text(self) -> str:
        return self._active_client.pending_text if self._active_client is not None else ""

    def clear_pending_text(self) -> None:
        if self._active_client is not None:
            self._active_client.clear_pending_text()

    def _build_client(
        self, provider: STTProviderName
    ) -> DeepgramSTTClient | AssemblyAISTTClient | SpeechmaticsSTTClient:
        def _audio_cb(num_bytes: int, spk: SpeakerLabel) -> None:
            if self._on_audio_bytes is not None:
                self._on_audio_bytes(num_bytes, spk, provider)

        async def _auth_err_cb(status_code: int) -> None:
            await self._handle_provider_auth_error(provider, status_code)

        if provider == "assemblyai":
            cls = AssemblyAISTTClient
        elif provider == "speechmatics":
            cls = SpeechmaticsSTTClient
        else:
            cls = DeepgramSTTClient

        return cls(
            settings=self._settings,
            glossary_terms=self._glossary_terms,
            speaker=self._speaker,
            on_utterance=self._on_utterance,
            on_interim=self._on_interim,
            on_status=self._on_status,
            on_audio_bytes=_audio_cb,
            on_auth_error=_auth_err_cb,
        )

    async def _emit_status(self, text: str) -> None:
        if self._on_status is None:
            return
        res = self._on_status(text)
        if asyncio.iscoroutine(res):
            await res

    async def _emit_provider_changed(self, provider: STTProviderName) -> None:
        if self._on_provider_changed is None:
            return
        res = self._on_provider_changed(provider)
        if asyncio.iscoroutine(res):
            await res

    async def _handle_provider_auth_error(
        self,
        failed_provider: STTProviderName,
        status_code: int,
    ) -> None:
        if not self._running:
            return

        label = STT_PROVIDER_LABELS[failed_provider]
        if self._provider_index + 1 >= len(self._providers):
            await self._emit_status(f"Lỗi {label} Key ({status_code})")
            return

        next_provider = self._providers[self._provider_index + 1]
        next_label = STT_PROVIDER_LABELS[next_provider]
        logger.warning(
            "STT failover [%s]: %s returned HTTP %d -> switching to %s...",
            self._speaker,
            label,
            status_code,
            next_label,
        )
        await self._emit_status(f"{label} lỗi ({status_code}) → {next_label}...")

        # Spawn switch outside the failing supervisor task so stop() doesn't self-cancel
        if self._switch_task is None or self._switch_task.done():
            self._switch_task = asyncio.create_task(
                self._switch_to_next_provider(),
                name=f"stt-failover-{self._speaker}",
            )

    async def _switch_to_next_provider(self) -> None:
        async with self._switch_lock:
            if not self._running or self._audio_queue is None:
                return
            old_client = self._active_client
            self._provider_index += 1
            if self._provider_index >= len(self._providers):
                return

            if old_client is not None:
                try:
                    await old_client.stop()
                except Exception as exc:
                    logger.debug("Ignoring old STT stop error during failover: %s", exc)

            if not self._running:
                return

            next_provider = self._providers[self._provider_index]
            logger.info("Starting fallback STT provider [%s]: %s", self._speaker, next_provider)
            self._active_client = self._build_client(next_provider)
            await self._emit_provider_changed(next_provider)
            await self._active_client.start(self._audio_queue)

    async def switch_provider(self, provider: STTProviderName) -> None:
        """Manually switch STT provider live (called from UI selector)."""
        async with self._switch_lock:
            if not has_provider_key(self._settings, provider):
                env_name = get_provider_key_env_name(provider)
                raise RuntimeError(f"Thiếu {env_name} trong file .env")

            old_client = self._active_client
            self._providers = resolve_stt_providers(self._settings, preferred_override=provider)
            self._provider_index = 0

            if old_client is not None:
                try:
                    await old_client.stop()
                except Exception as exc:
                    logger.debug("Ignoring old STT stop error during manual switch: %s", exc)

            if not self._running or self._audio_queue is None:
                await self._emit_provider_changed(provider)
                return

            label = STT_PROVIDER_LABELS[provider]
            logger.info("Manually switching STT [%s] -> %s", self._speaker, label)
            await self._emit_status(f"Đang chuyển sang {label}...")
            self._active_client = self._build_client(provider)
            await self._emit_provider_changed(provider)
            await self._active_client.start(self._audio_queue)

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        self._running = True
        self._audio_queue = audio_queue
        if self._provider_index >= len(self._providers):
            self._provider_index = 0
        provider = self._providers[self._provider_index]
        logger.info(
            "Initializing STT [%s]: primary=%s (chain=%s)",
            self._speaker,
            provider,
            " -> ".join(self._providers),
        )
        self._active_client = self._build_client(provider)
        await self._emit_provider_changed(provider)
        await self._active_client.start(audio_queue)

    async def stop(self) -> None:
        self._running = False
        if self._switch_task and not self._switch_task.done():
            self._switch_task.cancel()
            try:
                await self._switch_task
            except asyncio.CancelledError:
                pass
        self._switch_task = None

        if self._active_client is not None:
            client = self._active_client
            self._active_client = None
            await client.stop()
        self._audio_queue = None
