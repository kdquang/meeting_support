"""STT provider factory & automatic Deepgram <-> AssemblyAI failover client."""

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

logger = logging.getLogger(__name__)

STTProviderName = Literal["deepgram", "assemblyai"]
ProviderAudioBytesCallback = Callable[[int, SpeakerLabel, STTProviderName], None]


def is_api_key_configured(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.lower().startswith("your_")


def resolve_stt_providers(settings: Settings) -> list[STTProviderName]:
    """Build ordered list of STT providers to attempt based on config.yaml and .env keys."""
    has_dg = is_api_key_configured(settings.deepgram_api_key)
    has_aai = is_api_key_configured(settings.assemblyai_api_key)
    pref = settings.stt.provider
    fb = settings.stt.fallback_provider

    chain: list[STTProviderName] = []
    if pref == "assemblyai":
        if has_aai or not (fb == "deepgram" and has_dg):
            chain.append("assemblyai")
        if fb == "deepgram" and has_dg:
            chain.append("deepgram")
    elif pref == "auto":
        if has_dg:
            chain.append("deepgram")
        if has_aai:
            chain.append("assemblyai")
        if not chain:
            chain.append("deepgram")
    else:  # "deepgram"
        if has_dg:
            chain.append("deepgram")
            if fb == "assemblyai" and has_aai:
                chain.append("assemblyai")
        elif fb == "assemblyai" and has_aai:
            # Deepgram key missing/placeholder -> start straight on AssemblyAI fallback
            chain.append("assemblyai")
        else:
            chain.append("deepgram")

    # Deduplicate while preserving order
    seen: set[str] = set()
    return [p for p in chain if not (p in seen or seen.add(p))]  # type: ignore[func-returns-value]


class FailoverSTTClient:
    """Manages primary STT client and transparently fails over on HTTP 401/402/403."""

    def __init__(
        self,
        settings: Settings,
        glossary_terms: list[str] | None = None,
        speaker: SpeakerLabel = "THEM",
        on_utterance: UtteranceCallback | None = None,
        on_interim: InterimCallback | None = None,
        on_status: StatusCallback | None = None,
        on_audio_bytes: ProviderAudioBytesCallback | None = None,
    ) -> None:
        self._settings = settings
        self._glossary_terms = glossary_terms or []
        self._speaker = speaker
        self._on_utterance = on_utterance
        self._on_interim = on_interim
        self._on_status = on_status
        self._on_audio_bytes = on_audio_bytes

        self._providers: list[STTProviderName] = resolve_stt_providers(settings)
        self._provider_index: int = 0
        self._active_client: DeepgramSTTClient | AssemblyAISTTClient | None = None
        self._audio_queue: asyncio.Queue[AudioChunk] | None = None
        self._running = False
        self._switch_task: asyncio.Task[None] | None = None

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

    def _build_client(self, provider: STTProviderName) -> DeepgramSTTClient | AssemblyAISTTClient:
        def _audio_cb(num_bytes: int, spk: SpeakerLabel) -> None:
            if self._on_audio_bytes is not None:
                self._on_audio_bytes(num_bytes, spk, provider)

        async def _auth_err_cb(status_code: int) -> None:
            await self._handle_provider_auth_error(provider, status_code)

        cls = AssemblyAISTTClient if provider == "assemblyai" else DeepgramSTTClient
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

    async def _handle_provider_auth_error(
        self,
        failed_provider: STTProviderName,
        status_code: int,
    ) -> None:
        if not self._running:
            return

        label = "AssemblyAI" if failed_provider == "assemblyai" else "Deepgram"
        if self._provider_index + 1 >= len(self._providers):
            await self._emit_status(f"Lỗi {label} Key ({status_code})")
            return

        next_provider = self._providers[self._provider_index + 1]
        next_label = "AssemblyAI" if next_provider == "assemblyai" else "Deepgram"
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
        await self._active_client.start(self._audio_queue)

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        self._running = True
        self._audio_queue = audio_queue
        self._provider_index = 0
        provider = self._providers[0]
        logger.info(
            "Initializing STT [%s]: primary=%s (chain=%s)",
            self._speaker,
            provider,
            " -> ".join(self._providers),
        )
        self._active_client = self._build_client(provider)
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
