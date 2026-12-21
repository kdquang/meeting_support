"""Deepgram Nova-3 Streaming WebSocket STT client using aiohttp."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import time
from urllib.parse import urlencode

import aiohttp

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings

logger = logging.getLogger(__name__)

UtteranceCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
InterimCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
StatusCallback = Callable[[str], Awaitable[None] | None]

# Flush continuous speech early if a finalized segment buffer gets long (for responsive subtitles)
MAX_BUFFERED_WORDS_BEFORE_FLUSH = 22
MAX_KEYTERMS = 80


async def _invoke_callback(cb: Callable | None, *args) -> None:
    if cb is None:
        return
    result = cb(*args)
    if asyncio.iscoroutine(result):
        await result


class DeepgramSTTClient:
    """Streams normalized PCM chunks to Deepgram Nova-3 with silence KeepAlive & auto-reconnect."""

    def __init__(
        self,
        settings: Settings,
        glossary_terms: list[str] | None = None,
        speaker: SpeakerLabel = "THEM",
        on_utterance: UtteranceCallback | None = None,
        on_interim: InterimCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> None:
        self._settings = settings
        self._glossary_terms = glossary_terms or []
        self._speaker = speaker
        self._on_utterance = on_utterance
        self._on_interim = on_interim
        self._on_status = on_status

        self._running = False
        self._main_task: asyncio.Task[None] | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None

    def _build_ws_url(self) -> str:
        stt = self._settings.stt
        audio = self._settings.audio
        params: list[tuple[str, str]] = [
            ("model", stt.model),
            ("language", stt.language),
            ("encoding", "linear16"),
            ("sample_rate", str(audio.sample_rate)),
            ("channels", str(audio.channels)),
            ("smart_format", "true"),
            ("interim_results", "true"),
            ("endpointing", str(stt.endpointing_ms)),
            ("utterance_end_ms", str(stt.utterance_end_ms)),
        ]
        for term in self._glossary_terms[:MAX_KEYTERMS]:
            params.append(("keyterm", term))
        return f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        if not self._settings.deepgram_api_key:
            raise RuntimeError("Thiếu DEEPGRAM_API_KEY trong file .env.")
        self._running = True
        self._main_task = asyncio.create_task(
            self._connection_supervisor(audio_queue),
            name=f"deepgram-stt-{self._speaker}",
        )

    async def stop(self) -> None:
        self._running = False
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.send_str(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._main_task and not self._main_task.done():
            self._main_task.cancel()
            try:
                await self._main_task
            except asyncio.CancelledError:
                pass
        self._main_task = None
        self._ws = None

    async def _connection_supervisor(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        backoff = 1.0
        headers = {"Authorization": f"Token {self._settings.deepgram_api_key}"}

        async with aiohttp.ClientSession() as http:
            while self._running:
                ws_url = self._build_ws_url()
                try:
                    await _invoke_callback(self._on_status, "Đang kết nối STT...")
                    async with http.ws_connect(ws_url, headers=headers, heartbeat=20) as ws:
                        self._ws = ws
                        backoff = 1.0
                        await _invoke_callback(self._on_status, "Đang nghe")
                        logger.info("Deepgram Nova-3 connected [%s]", self._speaker)

                        sender_task = asyncio.create_task(
                            self._sender_loop(ws, audio_queue),
                            name=f"dg-sender-{self._speaker}",
                        )
                        receiver_task = asyncio.create_task(
                            self._receiver_loop(ws),
                            name=f"dg-receiver-{self._speaker}",
                        )

                        done, pending = await asyncio.wait(
                            {sender_task, receiver_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)

                        # Re-raise unexpected errors from finished task to trigger backoff
                        for task in done:
                            exc = task.exception()
                            if exc and not isinstance(exc, asyncio.CancelledError):
                                raise exc
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if not self._running:
                        break
                    logger.warning(
                        "Deepgram [%s] disconnected (%s). Reconnecting in %.1fs...",
                        self._speaker,
                        exc,
                        backoff,
                    )
                    await _invoke_callback(self._on_status, f"Đang nối lại ({backoff:.0f}s)...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                finally:
                    self._ws = None

    async def _sender_loop(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        audio_queue: asyncio.Queue[AudioChunk],
    ) -> None:
        keepalive_sec = self._settings.stt.keepalive_sec
        last_tx_ts = time.monotonic()

        while self._running and not ws.closed:
            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                now = time.monotonic()
                if (now - last_tx_ts) >= keepalive_sec:
                    await ws.send_str(json.dumps({"type": "KeepAlive"}))
                    last_tx_ts = now
                continue

            if chunk.speaker != self._speaker:
                continue

            now = time.monotonic()
            if chunk.is_speech:
                await ws.send_bytes(chunk.pcm)
                last_tx_ts = now
            elif (now - last_tx_ts) >= keepalive_sec:
                await ws.send_str(json.dumps({"type": "KeepAlive"}))
                last_tx_ts = now

    async def _receiver_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        final_parts: list[str] = []

        async def flush_utterance() -> None:
            if not final_parts:
                return
            utterance = " ".join(final_parts).strip()
            final_parts.clear()
            if utterance:
                await _invoke_callback(self._on_utterance, utterance, self._speaker)

        async for msg in ws:
            if not self._running:
                break
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")
                if msg_type == "Results":
                    alts = data.get("channel", {}).get("alternatives", [])
                    transcript = alts[0].get("transcript", "").strip() if alts else ""
                    is_final = bool(data.get("is_final", False))
                    speech_final = bool(data.get("speech_final", False))

                    if transcript:
                        if is_final:
                            final_parts.append(transcript)
                            buffered_words = sum(len(p.split()) for p in final_parts)
                            if speech_final or buffered_words >= MAX_BUFFERED_WORDS_BEFORE_FLUSH:
                                await flush_utterance()
                        else:
                            await _invoke_callback(self._on_interim, transcript, self._speaker)
                    elif speech_final and final_parts:
                        await flush_utterance()
                elif msg_type == "UtteranceEnd":
                    await flush_utterance()
            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break

        await flush_utterance()
