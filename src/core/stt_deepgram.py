"""Deepgram Nova-3 Streaming WebSocket STT client using aiohttp (D2, D3, D4, T1 + Smart Tail Split)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import re
import time
from urllib.parse import urlencode

import aiohttp

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings

logger = logging.getLogger(__name__)

UtteranceCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
InterimCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
StatusCallback = Callable[[str], Awaitable[None] | None]
AudioBytesCallback = Callable[[int, SpeakerLabel], None]
AuthErrorCallback = Callable[[int], Awaitable[None] | None]

# Sentence/clause segmentation thresholds
MAX_BUFFERED_WORDS_BEFORE_FLUSH = 22
MIN_WORDS_FOR_SPEECH_FINAL_FLUSH = 12
MIN_WORDS_FOR_CLAUSE_SPLIT = 14
MIN_WORDS_BEFORE_CLAUSE_BREAK = 8
MIN_WORDS_FOR_SENTENCE_FLUSH = 3
STALE_TAIL_FLUSH_SEC = 2.5
MAX_KEYTERMS = 80

# Match sentence-ending punctuation (. ? !) not immediately preceded by a digit (avoids 3.5 / v1.0)
_SENTENCE_END_RE = re.compile(r"(?<!\d)[.?!]+[\"')\]}»”’]*(?=\s|$)")
_CLAUSE_BREAK_RE = re.compile(r"[,;:—–](?=\s|$)")


def split_ready_and_tail(
    final_parts: list[str],
    speech_final: bool,
    from_finalize: bool = False,
) -> tuple[str, list[str]]:
    """Extract ready-to-translate complete sentence(s) while retaining any unfinished tail.

    Fixes two real-world streaming issues at once:
    1. When Deepgram emits '[complete sentence]. Let me just', flushes '[complete sentence].'
       immediately and keeps 'Let me just' to join cleanly with 'walk me through the steps.'
    2. Prevents T1 fragment-merging from holding complete sentences or clumping 3-4 sentences.
    """
    full_text = " ".join(p.strip() for p in final_parts if p.strip()).strip()
    if not full_text:
        return "", []

    if from_finalize:
        return full_text, []

    words = full_text.split()
    word_count = len(words)

    # 1. Check for sentence-ending punctuation anywhere inside the buffered text
    sentence_matches = list(_SENTENCE_END_RE.finditer(full_text))
    if sentence_matches:
        last_end = sentence_matches[-1].end()
        ready = full_text[:last_end].strip()
        tail = full_text[last_end:].strip()
        ready_words = len(ready.split())
        if ready_words >= MIN_WORDS_FOR_SENTENCE_FLUSH or speech_final:
            return ready, ([tail] if tail else [])

    # 2. T1: On speech_final without sentence punctuation, flush only if >= 12 words
    if speech_final and word_count >= MIN_WORDS_FOR_SPEECH_FINAL_FLUSH:
        return full_text, []

    # 3. Long run-on without sentence punctuation: split cleanly at last comma/clause break
    if word_count >= MIN_WORDS_FOR_CLAUSE_SPLIT:
        clause_matches = list(_CLAUSE_BREAK_RE.finditer(full_text))
        for match in reversed(clause_matches):
            ready = full_text[: match.end()].strip()
            tail = full_text[match.end() :].strip()
            if len(ready.split()) >= MIN_WORDS_BEFORE_CLAUSE_BREAK:
                return ready, ([tail] if tail else [])

    # 4. Hard cap so punctuation-less continuous speech never stalls subtitles
    if word_count >= MAX_BUFFERED_WORDS_BEFORE_FLUSH:
        return full_text, []

    return "", [full_text]


def _should_flush_final_parts(
    final_parts: list[str],
    speech_final: bool,
    from_finalize: bool = False,
) -> bool:
    """Backward-compatible boolean helper indicating whether any ready text should flush."""
    ready, _ = split_ready_and_tail(final_parts, speech_final=speech_final, from_finalize=from_finalize)
    return bool(ready)


async def _invoke_callback(cb: Callable | None, *args) -> None:
    if cb is None:
        return
    result = cb(*args)
    if asyncio.iscoroutine(result):
        await result


class DeepgramSTTClient:
    """Streams normalized PCM chunks to Deepgram Nova-3 with Finalize, KeepAlive, byte counter & reconnect."""

    def __init__(
        self,
        settings: Settings,
        glossary_terms: list[str] | None = None,
        speaker: SpeakerLabel = "THEM",
        on_utterance: UtteranceCallback | None = None,
        on_interim: InterimCallback | None = None,
        on_status: StatusCallback | None = None,
        on_audio_bytes: AudioBytesCallback | None = None,
        on_auth_error: AuthErrorCallback | None = None,
    ) -> None:
        self._settings = settings
        self._glossary_terms = glossary_terms or []
        self._speaker = speaker
        self._on_utterance = on_utterance
        self._on_interim = on_interim
        self._on_status = on_status
        self._on_audio_bytes = on_audio_bytes
        self._on_auth_error = on_auth_error

        self._bytes_sent: int = 0
        self._running = False
        self._main_task: asyncio.Task[None] | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._pending_tail: str = ""
        self._latest_interim: str = ""

    @property
    def bytes_sent(self) -> int:
        return self._bytes_sent

    @property
    def audio_seconds_sent(self) -> float:
        return self._bytes_sent / 32000.0

    @property
    def pending_text(self) -> str:
        """Latest un-finalized live speech (interim or carried-over tail not yet in TranscriptBuffer)."""
        return (self._latest_interim or self._pending_tail).strip()

    def clear_pending_text(self) -> None:
        self._pending_tail = ""
        self._latest_interim = ""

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
        if stt.use_keyterms:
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

                        for task in done:
                            exc = task.exception()
                            if exc and not isinstance(exc, asyncio.CancelledError):
                                raise exc
                except asyncio.CancelledError:
                    raise
                except aiohttp.WSServerHandshakeError as exc:
                    if not self._running:
                        break
                    if exc.status in (401, 402, 403):
                        logger.error(
                            "Deepgram [%s] authentication/billing failed (HTTP %d). "
                            "Kiểm tra lại DEEPGRAM_API_KEY trong file .env.",
                            self._speaker,
                            exc.status,
                        )
                        if self._on_auth_error is not None:
                            await _invoke_callback(self._on_auth_error, exc.status)
                        else:
                            await _invoke_callback(
                                self._on_status, f"Lỗi Deepgram Key ({exc.status})"
                            )
                        break
                    logger.warning(
                        "Deepgram [%s] handshake failed (HTTP %d). Reconnecting in %.1fs...",
                        self._speaker,
                        exc.status,
                        backoff,
                    )
                    await _invoke_callback(self._on_status, f"Đang nối lại ({backoff:.0f}s)...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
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
        # Match silence hangover (0.6s) when waiting for idle Finalize — cuts ~400ms on Windows WASAPI
        # loopback where OS stops firing callbacks completely during system silence.
        idle_finalize_sec = max(0.2, min(1.0, self._settings.audio.silence_hangover_sec))
        last_tx_ts = time.monotonic()
        was_speech = False

        while self._running and not ws.closed:
            wait_timeout = idle_finalize_sec if was_speech else 1.0
            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                now = time.monotonic()
                if was_speech:
                    await ws.send_str(json.dumps({"type": "Finalize"}))
                    was_speech = False
                    last_tx_ts = now
                elif (now - last_tx_ts) >= keepalive_sec:
                    await ws.send_str(json.dumps({"type": "KeepAlive"}))
                    last_tx_ts = now
                continue

            if chunk.speaker != self._speaker:
                continue

            now = time.monotonic()
            if chunk.is_speech:
                await ws.send_bytes(chunk.pcm)
                self._bytes_sent += len(chunk.pcm)
                if self._on_audio_bytes is not None:
                    self._on_audio_bytes(len(chunk.pcm), self._speaker)
                was_speech = True
                last_tx_ts = now
            else:
                if was_speech:
                    await ws.send_str(json.dumps({"type": "Finalize"}))
                    was_speech = False
                    last_tx_ts = now
                elif (now - last_tx_ts) >= keepalive_sec:
                    await ws.send_str(json.dumps({"type": "KeepAlive"}))
                    last_tx_ts = now

    async def _receiver_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        final_parts: list[str] = []
        stale_timer_task: asyncio.Task[None] | None = None

        def cancel_stale_timer() -> None:
            nonlocal stale_timer_task
            if stale_timer_task and not stale_timer_task.done():
                stale_timer_task.cancel()
            stale_timer_task = None

        async def flush_all() -> None:
            cancel_stale_timer()
            self._latest_interim = ""
            self._pending_tail = ""
            if not final_parts:
                return
            utterance = " ".join(final_parts).strip()
            final_parts.clear()
            if utterance:
                await _invoke_callback(self._on_utterance, utterance, self._speaker)

        def arm_stale_timer() -> None:
            nonlocal stale_timer_task
            cancel_stale_timer()
            if not final_parts:
                return

            async def _flush_after_delay() -> None:
                await asyncio.sleep(STALE_TAIL_FLUSH_SEC)
                await flush_all()

            stale_timer_task = asyncio.create_task(_flush_after_delay())

        try:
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
                        from_finalize = bool(data.get("from_finalize", False))

                        if transcript:
                            if is_final:
                                final_parts.append(transcript)
                                ready, remaining = split_ready_and_tail(
                                    final_parts,
                                    speech_final=speech_final,
                                    from_finalize=from_finalize,
                                )
                                final_parts[:] = remaining
                                self._pending_tail = " ".join(final_parts).strip()
                                self._latest_interim = ""
                                if ready:
                                    cancel_stale_timer()
                                    await _invoke_callback(self._on_utterance, ready, self._speaker)
                                if final_parts:
                                    arm_stale_timer()
                                else:
                                    cancel_stale_timer()
                            else:
                                # Show live interim preview (prefixing any carried-over tail for seamless reading)
                                preview = (
                                    f"{' '.join(final_parts)} {transcript}".strip()
                                    if final_parts
                                    else transcript
                                )
                                self._latest_interim = preview
                                await _invoke_callback(self._on_interim, preview, self._speaker)
                        elif from_finalize and final_parts:
                            await flush_all()
                        elif speech_final and final_parts:
                            ready, remaining = split_ready_and_tail(
                                final_parts, speech_final=True, from_finalize=False
                            )
                            final_parts[:] = remaining
                            self._pending_tail = " ".join(final_parts).strip()
                            self._latest_interim = ""
                            if ready:
                                cancel_stale_timer()
                                await _invoke_callback(self._on_utterance, ready, self._speaker)
                            if final_parts:
                                arm_stale_timer()
                    elif msg_type == "UtteranceEnd":
                        await flush_all()
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            await flush_all()
