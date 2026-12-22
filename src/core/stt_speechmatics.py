"""Speechmatics Realtime v2 WebSocket STT client using aiohttp.

Highlights:
- Connects to Speechmatics Realtime WebSocket API v2 (`wss://global.rt.speechmatics.com/v2/`
  or regional endpoints like `eu.rt.speechmatics.com/v2`).
- Streams continuous 80ms 16kHz PCM frames after receiving `RecognitionStarted`.
- Handles Windows WASAPI loopback silence idling by injecting gentle zero-PCM frames for ~2s
  so `max_delay` finalizes trailing sentences cleanly without stalling.
- Supports `additional_vocab` from `context/glossary.txt`, `operating_point` (`enhanced`/`standard`),
  and graceful downgrade if optional config parameters are rejected.
- Splits punctuated finalized segments immediately while carrying unfinished trailing fragments
  smoothly into the next `AddTranscript`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import re
import time
from typing import Any

import aiohttp

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings
from src.core.stt_assemblyai import is_dangling_end_word, split_into_sentences
from src.core.stt_deepgram import split_ready_and_tail

logger = logging.getLogger(__name__)

UtteranceCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
InterimCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
StatusCallback = Callable[[str], Awaitable[None] | None]
AudioBytesCallback = Callable[[int, SpeakerLabel], None]
AuthErrorCallback = Callable[[int], Awaitable[None] | None]

TARGET_FRAME_BYTES_16K_MONO = 2560   # 80ms @ 16kHz int16 mono
SILENCE_FRAME_80MS = b"\x00" * TARGET_FRAME_BYTES_16K_MONO
IDLE_SILENCE_INJECT_SEC = 2.4        # Feed 80ms silence on WASAPI idle so max_delay finalizes cleanly
STALE_TAIL_FLUSH_SEC = 2.2           # Flush carried-over unpunctuated tail after speech stops
MAX_ADDITIONAL_VOCAB = 100

_LEADING_PUNCT_RE = re.compile(r"^[\s,.;:!?—–-]+")

# Words that should never terminate a sentence with a synthetic period when a speaker pauses mid-thought
_FAKE_DANGLING_PERIOD_WORDS = frozenset(
    {
        "a", "an", "the",
        "to", "of", "for", "with", "from", "into", "onto",
        "which", "whose", "while", "if", "because", "since", "unless", "until", "whether",
        "and", "or", "but", "just", "uh", "um",
        "have", "has", "had",
        "get", "make", "take", "create",
        "my", "your", "our", "their",
    }
)


def clean_leading_punctuation(text: str) -> str:
    """Strip orphaned leading punctuation (e.g. ', because...' or '. So...') after a prior flush."""
    return _LEADING_PUNCT_RE.sub("", text).strip()


def ends_with_fake_dangling_period(text: str) -> bool:
    """Return True if Speechmatics inserted a synthetic '.' after a hanging word (e.g. \"it's a.\", \"to get.\")."""
    stripped = text.strip()
    if not stripped or not stripped.endswith(".") or stripped.endswith("..."):
        return False
    words = stripped[:-1].strip().split()
    if not words:
        return False
    last_word = words[-1].lower().strip(".,!?;:\"'()[]{} ")
    return last_word in _FAKE_DANGLING_PERIOD_WORDS


def extract_speechmatics_transcript(data: dict[str, Any]) -> str:
    """Extract clean transcript string from Speechmatics AddTranscript / AddPartialTranscript."""
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        transcript = (metadata.get("transcript") or "").strip()
        if transcript:
            return " ".join(transcript.split())

    results = data.get("results")
    if not isinstance(results, list) or not results:
        return ""

    tokens: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        alts = item.get("alternatives")
        if not isinstance(alts, list) or not alts:
            continue
        content = (alts[0].get("content") or "").strip()
        if not content:
            continue
        if item.get("attaches_to") == "previous" and tokens:
            tokens[-1] = f"{tokens[-1]}{content}"
        else:
            tokens.append(content)
    return " ".join(tokens).strip()


def _join_transcript_parts(parts: list[str]) -> str:
    """Join Speechmatics finalized chunks without double spaces before punctuation."""
    out = ""
    for raw in parts:
        piece = raw.strip()
        if not piece:
            continue
        if not out:
            out = piece
        elif piece[0] in ".,!?;:)]}\"'" or out[-1] in "([{\"'":
            out = f"{out}{piece}"
        else:
            out = f"{out} {piece}"
    return out.strip()


async def _invoke_callback(cb: Callable | None, *args) -> None:
    if cb is None:
        return
    result = cb(*args)
    if asyncio.iscoroutine(result):
        await result


class SpeechmaticsSTTClient:
    """Streams continuous 16kHz PCM frames to Speechmatics Realtime v2 WebSocket."""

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
        self._seq_no: int = 0
        self._running = False
        self._vocab_disabled = False
        self._advanced_config_disabled = False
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
        """Latest un-finalized live speech not yet flushed into TranscriptBuffer."""
        return (self._latest_interim or self._pending_tail).strip()

    def clear_pending_text(self) -> None:
        self._pending_tail = ""
        self._latest_interim = ""

    def _build_ws_url(self) -> str:
        base = self._settings.stt.speechmatics_endpoint.strip()
        return base or "wss://global.rt.speechmatics.com/v2/"

    def _build_start_recognition_msg(self) -> dict[str, Any]:
        stt = self._settings.stt
        audio = self._settings.audio
        lang = (stt.language or "en").strip() or "en"

        t_cfg: dict[str, Any] = {
            "language": lang,
            "enable_partials": True,
            "max_delay": float(stt.speechmatics_max_delay),
        }
        if not self._advanced_config_disabled:
            t_cfg["operating_point"] = stt.speechmatics_operating_point
            t_cfg["max_delay_mode"] = "flexible"

        if stt.use_keyterms and self._glossary_terms and not self._vocab_disabled:
            vocab = [
                {"content": term.strip()}
                for term in self._glossary_terms[:MAX_ADDITIONAL_VOCAB]
                if term.strip()
            ]
            if vocab:
                t_cfg["additional_vocab"] = vocab

        return {
            "message": "StartRecognition",
            "audio_format": {
                "type": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": int(audio.sample_rate),
            },
            "transcription_config": t_cfg,
        }

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        if not self._settings.speechmatics_api_key:
            raise RuntimeError("Thiếu SPEECHMATICS_API_KEY trong file .env.")
        self._running = True
        self._main_task = asyncio.create_task(
            self._connection_supervisor(audio_queue),
            name=f"speechmatics-stt-{self._speaker}",
        )

    async def stop(self) -> None:
        self._running = False
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.send_str(
                    json.dumps({"message": "EndOfStream", "last_seq_no": self._seq_no})
                )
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
        self._pending_tail = ""
        self._latest_interim = ""

    async def _connection_supervisor(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        backoff = 1.0
        headers = {"Authorization": f"Bearer {self._settings.speechmatics_api_key}"}

        async with aiohttp.ClientSession() as http:
            while self._running:
                ws_url = self._build_ws_url()
                self._seq_no = 0
                recognition_started = asyncio.Event()
                auth_error_code: int | None = None

                try:
                    await _invoke_callback(self._on_status, "Đang kết nối Speechmatics...")
                    async with http.ws_connect(ws_url, headers=headers, heartbeat=20) as ws:
                        self._ws = ws
                        start_msg = self._build_start_recognition_msg()
                        await ws.send_str(json.dumps(start_msg))

                        sender_task = asyncio.create_task(
                            self._sender_loop(ws, audio_queue, recognition_started),
                            name=f"sm-sender-{self._speaker}",
                        )
                        receiver_task = asyncio.create_task(
                            self._receiver_loop(ws, recognition_started),
                            name=f"sm-receiver-{self._speaker}",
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

                        if recognition_started.is_set():
                            backoff = 1.0
                except asyncio.CancelledError:
                    raise
                except aiohttp.WSServerHandshakeError as exc:
                    if not self._running:
                        break
                    if exc.status in (401, 402, 403):
                        auth_error_code = exc.status
                    else:
                        logger.warning(
                            "Speechmatics [%s] handshake failed (HTTP %d). Reconnecting in %.1fs...",
                            self._speaker,
                            exc.status,
                            backoff,
                        )
                        await _invoke_callback(self._on_status, f"Đang nối lại ({backoff:.0f}s)...")
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2.0, 15.0)
                except _SpeechmaticsAuthError as exc:
                    auth_error_code = exc.status_code
                except _SpeechmaticsConfigError as exc:
                    err_low = str(exc).lower()
                    if not self._vocab_disabled and "vocab" in err_low:
                        logger.warning(
                            "Speechmatics [%s] rejected additional_vocab (%s); retrying without vocab.",
                            self._speaker,
                            exc,
                        )
                        self._vocab_disabled = True
                        continue
                    if not self._advanced_config_disabled:
                        logger.warning(
                            "Speechmatics [%s] rejected advanced config (%s); retrying with basic config.",
                            self._speaker,
                            exc,
                        )
                        self._advanced_config_disabled = True
                        continue
                    logger.error("Speechmatics [%s] fatal config error: %s", self._speaker, exc)
                    await _invoke_callback(self._on_status, "Lỗi cấu hình Speechmatics")
                    break
                except Exception as exc:
                    if not self._running:
                        break
                    logger.warning(
                        "Speechmatics [%s] disconnected (%s). Reconnecting in %.1fs...",
                        self._speaker,
                        exc,
                        backoff,
                    )
                    await _invoke_callback(self._on_status, f"Đang nối lại ({backoff:.0f}s)...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                finally:
                    self._ws = None

                if auth_error_code is not None:
                    logger.error(
                        "Speechmatics [%s] authentication/quota failed (HTTP %d). "
                        "Kiểm tra lại SPEECHMATICS_API_KEY trong file .env.",
                        self._speaker,
                        auth_error_code,
                    )
                    if self._on_auth_error is not None:
                        await _invoke_callback(self._on_auth_error, auth_error_code)
                    else:
                        await _invoke_callback(
                            self._on_status, f"Lỗi Speechmatics Key ({auth_error_code})"
                        )
                    break

    async def _sender_loop(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        audio_queue: asyncio.Queue[AudioChunk],
        recognition_started: asyncio.Event,
    ) -> None:
        await asyncio.wait_for(recognition_started.wait(), timeout=15.0)

        pcm_buf = bytearray()
        last_speech_ts = 0.0

        while self._running and not ws.closed:
            now = time.monotonic()
            in_post_speech_window = (
                last_speech_ts > 0.0 and (now - last_speech_ts) <= IDLE_SILENCE_INJECT_SEC
            )
            wait_timeout = 0.08 if in_post_speech_window else 1.0

            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                if in_post_speech_window:
                    if pcm_buf:
                        if len(pcm_buf) < TARGET_FRAME_BYTES_16K_MONO:
                            pcm_buf.extend(b"\x00" * (TARGET_FRAME_BYTES_16K_MONO - len(pcm_buf)))
                        frame = bytes(pcm_buf[:TARGET_FRAME_BYTES_16K_MONO])
                        del pcm_buf[:TARGET_FRAME_BYTES_16K_MONO]
                    else:
                        frame = SILENCE_FRAME_80MS
                    await ws.send_bytes(frame)
                    self._seq_no += 1
                    self._bytes_sent += len(frame)
                    if self._on_audio_bytes is not None:
                        self._on_audio_bytes(len(frame), self._speaker)
                continue

            if chunk.speaker != self._speaker:
                continue

            if chunk.is_speech:
                last_speech_ts = now

            pcm_buf.extend(chunk.pcm)
            while len(pcm_buf) >= TARGET_FRAME_BYTES_16K_MONO:
                frame = bytes(pcm_buf[:TARGET_FRAME_BYTES_16K_MONO])
                del pcm_buf[:TARGET_FRAME_BYTES_16K_MONO]
                await ws.send_bytes(frame)
                self._seq_no += 1
                self._bytes_sent += len(frame)
                if self._on_audio_bytes is not None:
                    self._on_audio_bytes(len(frame), self._speaker)

    async def _receiver_loop(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        recognition_started: asyncio.Event,
    ) -> None:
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
            combined = clean_leading_punctuation(_join_transcript_parts(final_parts))
            final_parts.clear()
            if combined:
                for sent in split_into_sentences(combined):
                    cleaned_sent = clean_leading_punctuation(sent)
                    if cleaned_sent:
                        await _invoke_callback(self._on_utterance, cleaned_sent, self._speaker)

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

                    msg_type = data.get("message")
                    if msg_type == "RecognitionStarted":
                        recognition_started.set()
                        await _invoke_callback(self._on_status, "Đang nghe")
                        logger.info(
                            "Speechmatics Realtime connected [%s]: id=%s",
                            self._speaker,
                            data.get("id"),
                        )
                    elif msg_type == "AddPartialTranscript":
                        partial = extract_speechmatics_transcript(data)
                        if not final_parts:
                            partial = clean_leading_punctuation(partial)
                        preview = (
                            _join_transcript_parts(final_parts + [partial])
                            if final_parts
                            else partial
                        )
                        self._latest_interim = preview
                        if preview:
                            await _invoke_callback(self._on_interim, preview, self._speaker)
                    elif msg_type == "AddTranscript":
                        seg = extract_speechmatics_transcript(data)
                        if not final_parts:
                            seg = clean_leading_punctuation(seg)
                        if seg:
                            final_parts.append(seg)
                            joined = clean_leading_punctuation(_join_transcript_parts(final_parts))
                            if not joined:
                                final_parts.clear()
                                continue
                            ready, remaining = split_ready_and_tail(
                                [joined],
                                speech_final=False,
                                from_finalize=False,
                            )
                            # Guard against synthetic '.' inserted mid-thought after dangling words
                            # (e.g. "meaning it's a." / "I have to get.")
                            if ready and not remaining and ends_with_fake_dangling_period(ready):
                                held = ready[:-1].rstrip()
                                ready = ""
                                remaining = [held] if held else []
                            # Guard against dangling end word on unpunctuated clause splits
                            elif ready and ready[-1] not in ".?!":
                                ready_words = ready.split()
                                if ready_words and is_dangling_end_word(ready_words[-1]):
                                    ready = ""
                                    remaining = [joined]

                            final_parts[:] = remaining
                            self._pending_tail = _join_transcript_parts(final_parts)
                            self._latest_interim = ""
                            if ready:
                                cancel_stale_timer()
                                for sent in split_into_sentences(ready):
                                    cleaned_sent = clean_leading_punctuation(sent)
                                    if cleaned_sent:
                                        await _invoke_callback(
                                            self._on_utterance, cleaned_sent, self._speaker
                                        )
                            if final_parts:
                                arm_stale_timer()
                            else:
                                cancel_stale_timer()
                    elif msg_type == "EndOfTranscript":
                        await flush_all()
                        break
                    elif msg_type == "Warning":
                        logger.warning(
                            "Speechmatics warning [%s]: %s (%s)",
                            self._speaker,
                            data.get("type"),
                            data.get("reason"),
                        )
                    elif msg_type == "Error":
                        err_type = str(data.get("type") or "").lower()
                        reason = str(data.get("reason") or data)
                        if err_type in ("not_authorised", "not_allowed", "forbidden"):
                            raise _SpeechmaticsAuthError(401, reason)
                        if err_type == "quota_exceeded" or (
                            err_type == "job_rejected"
                            and any(k in reason.lower() for k in ("quota", "credit", "balance"))
                        ):
                            raise _SpeechmaticsAuthError(402, reason)
                        if err_type in ("invalid_message", "protocol_error"):
                            raise _SpeechmaticsConfigError(reason)
                        raise RuntimeError(f"{err_type}: {reason}")
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            await flush_all()


class _SpeechmaticsAuthError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class _SpeechmaticsConfigError(Exception):
    pass
