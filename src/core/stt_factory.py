"""STT provider factory & automatic failover between Deepgram, AssemblyAI and Speechmatics."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Literal

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings, is_api_key_configured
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
STTClient = DeepgramSTTClient | AssemblyAISTTClient | SpeechmaticsSTTClient
# Also the order in which "auto" looks for a key
STT_CLIENTS: dict[STTProviderName, type[STTClient]] = {
    "speechmatics": SpeechmaticsSTTClient,
    "assemblyai": AssemblyAISTTClient,
    "deepgram": DeepgramSTTClient,
}
ALL_STT_PROVIDERS: tuple[STTProviderName, ...] = tuple(STT_CLIENTS)
STT_PROVIDER_LABELS: dict[STTProviderName, str] = {
    "speechmatics": "Speechmatics",
    "assemblyai": "AssemblyAI",
    "deepgram": "Deepgram",
}
ProviderAudioBytesCallback = Callable[[int, SpeakerLabel, STTProviderName], None]
ProviderChangedCallback = Callable[[STTProviderName], None]


def has_provider_key(settings: Settings, provider: STTProviderName) -> bool:
    return is_api_key_configured(getattr(settings, f"{provider}_api_key"))


def get_provider_key_env_name(provider: STTProviderName) -> str:
    return f"{provider.upper()}_API_KEY"


def resolve_stt_providers(
    settings: Settings, preferred_override: STTProviderName | None = None
) -> list[STTProviderName]:
    """Build ordered list of STT providers to attempt based on the UI choice, config.yaml and .env keys."""
    ready = [name for name in ALL_STT_PROVIDERS if has_provider_key(settings, name)]
    pref = preferred_override or settings.stt.provider
    if pref == "auto":
        return ready or [ALL_STT_PROVIDERS[0]]
    chain = [p for p in dict.fromkeys((pref, settings.stt.fallback_provider)) if p in ready]
    return chain or [pref]  # No usable key: start anyway so the UI shows which key is missing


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

        self._providers: list[STTProviderName] = resolve_stt_providers(settings, provider_override)
        self._provider_index: int = 0
        self._active_client: STTClient | None = None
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

    def _build_client(self, provider: STTProviderName) -> STTClient:
        def _audio_cb(num_bytes: int, spk: SpeakerLabel) -> None:
            if self._on_audio_bytes is not None:
                self._on_audio_bytes(num_bytes, spk, provider)

        async def _auth_err_cb(status_code: int) -> None:
            await self._handle_provider_auth_error(provider, status_code)

        return STT_CLIENTS[provider](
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

    async def _handle_provider_auth_error(
        self,
        failed_provider: STTProviderName,
        status_code: int,
    ) -> None:
        if not self._running:
            return

        label = STT_PROVIDER_LABELS[failed_provider]
        if self._provider_index + 1 >= len(self._providers):
            problem = "hết hạn mức" if status_code == 402 else "Key"
            await self._emit_status(f"Lỗi {label} {problem} ({status_code})")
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
                self._switch_to_next_provider(failed_provider),
                name=f"stt-failover-{self._speaker}",
            )

    async def _switch_to_next_provider(self, failed_provider: STTProviderName) -> None:
        async with self._switch_lock:
            if self.active_provider != failed_provider:
                return  # The user picked another provider in the meantime
            logger.info("Starting fallback STT provider [%s]", self._speaker)
            self._provider_index += 1
            await self._restart_client()

    async def switch_provider(self, provider: STTProviderName) -> None:
        """Manually switch STT provider live (called from the UI selector)."""
        async with self._switch_lock:
            self._providers = resolve_stt_providers(self._settings, preferred_override=provider)
            self._provider_index = 0
            await self._restart_client()

    async def _restart_client(self) -> None:
        """Replace the running client by one for the active provider. While paused, only show the choice."""
        old_client, self._active_client = self._active_client, None
        if old_client is not None:
            try:
                await old_client.stop()
            except Exception as exc:
                logger.debug("Ignoring old STT stop error during a switch: %s", exc)
        provider = self.active_provider
        if self._on_provider_changed is not None:
            self._on_provider_changed(provider)
        if not self._running or self._audio_queue is None:
            return
        logger.info(
            "Initializing STT [%s]: %s (chain=%s)", self._speaker, provider, " -> ".join(self._providers)
        )
        self._active_client = self._build_client(provider)
        await self._active_client.start(self._audio_queue)

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        """Start, or resume with the provider that was active before the last stop."""
        if self._running:
            return
        self._running = True
        self._audio_queue = audio_queue
        await self._restart_client()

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
