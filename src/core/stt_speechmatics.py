"""Speechmatics Agent STT (linden-1) WebSocket client.

The server returns one final segment per sentence, about 2.4s after the sentence ends. Its live text is
right much sooner, so finished sentences are taken from there. A session is closed after IDLE_CLOSE_SEC without audio (pause, silence)
and reopened by the next sound, so idle time is not billed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import aiohttp

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings
from src.core.stt_assemblyai import (
    IDLE_SILENCE_INJECT_SEC,
    SILENCE_FRAME_80MS,
    TARGET_FRAME_BYTES_16K_MONO,
    AudioBytesCallback,
    AuthErrorCallback,
    InterimCallback,
    StatusCallback,
    UtteranceCallback,
    _invoke_callback,
    find_stable_cut,
)

logger = logging.getLogger(__name__)

MODEL = "linden-1"  # The only model the /v2/agent endpoint accepts
MAX_VOCAB = 50
# shortcut: a closed session keeps its slot for ~8s and this plan has 2 slots, so with the mic on, speech
# right after an idle close loses its first seconds; when that happens, raise this or the plan's quota
IDLE_CLOSE_SEC = 120.0
START_TIMEOUT_SEC = 20.0  # Loading a custom vocabulary can take up to 15s
BILL_INTERVAL_SEC = 5.0
# The default of 0.2s ends the sentence at every short hesitation ("The problem is." / "That the job...")
MIN_TURN_SILENCE_SEC = 0.6
# After a longer hesitation the server still ends the sentence behind one of these: wait for the rest
HANGING_WORDS = frozenset(
    "a an the to of for with from into onto which whose while if because since unless until whether and or but "
    "just uh um is are was were have has had get make take create my your our their".split()
)
HOLD_SEC = 1.5
AUTH_ERRORS = {"not_authorised": 401, "timelimit_exceeded": 402, "not_allowed": 403}


class SpeechmaticsError(RuntimeError):
    """Error message sent by the server inside an open session."""

    def __init__(self, error_type: str, reason: str) -> None:
        super().__init__(f"{error_type}: {reason}")
        self.error_type = error_type


class SpeechmaticsSTTClient:
    """Streams 16kHz PCM to Speechmatics; same interface as the Deepgram/AssemblyAI clients."""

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

        self._running = False
        self._main_task: asyncio.Task[None] | None = None
        self._latest_interim = ""
        self._held = ""  # Unfinished sentence waiting for the speaker to go on
        self._hold_task: asyncio.Task[None] | None = None
        self._billed_until = 0.0

    @property
    def pending_text(self) -> str:
        """Latest un-finalized live speech not yet flushed into TranscriptBuffer."""
        return self._latest_interim

    def clear_pending_text(self) -> None:
        self._latest_interim = ""

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        if not self._settings.speechmatics_api_key:
            raise RuntimeError("Thiếu SPEECHMATICS_API_KEY trong file .env.")
        self._running = True
        self._main_task = asyncio.create_task(
            self._supervisor(audio_queue), name=f"speechmatics-stt-{self._speaker}"
        )

    async def stop(self) -> None:
        self._running = False
        if self._main_task and not self._main_task.done():
            self._main_task.cancel()  # Leaving the ws context closes the session, which ends billing
            await asyncio.gather(self._main_task, return_exceptions=True)
        self._main_task = None
        self._latest_interim = ""

    def _start_message(self) -> dict:
        config: dict = {
            "language": self._settings.stt.language,
            "model": MODEL,
            "enable_partials": True,
            "emit_sentences": True,
        }
        terms = [t.strip() for t in self._glossary_terms if t.strip()][:MAX_VOCAB]
        if self._settings.stt.use_keyterms and terms:
            config["additional_vocab"] = terms
        return {
            "message": "StartRecognition",
            "audio_format": {
                "type": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self._settings.audio.sample_rate,
            },
            "transcription_config": config,
            "turn_config": {"min_turn_silence": MIN_TURN_SILENCE_SEC},
        }

    async def _supervisor(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        headers = {"Authorization": f"Bearer {self._settings.speechmatics_api_key}"}
        backoff = 1.0
        first_chunk: AudioChunk | None = None

        async with aiohttp.ClientSession() as http:
            while self._running:
                try:
                    await _invoke_callback(self._on_status, "Đang kết nối Speechmatics...")
                    async with http.ws_connect(
                        self._settings.stt.speechmatics_endpoint, headers=headers, heartbeat=20
                    ) as ws:
                        await ws.send_json(self._start_message())
                        await asyncio.wait_for(self._wait_started(ws), START_TIMEOUT_SEC)
                        backoff = 1.0
                        await _invoke_callback(self._on_status, "Đang nghe (Speechmatics)")
                        logger.info("Speechmatics connected [%s]", self._speaker)
                        await self._run_session(ws, audio_queue, first_chunk)
                    logger.info("Speechmatics session closed while idle [%s]", self._speaker)
                    first_chunk = await audio_queue.get()  # Reconnect only when there is sound again
                    continue
                except (aiohttp.WSServerHandshakeError, SpeechmaticsError) as exc:
                    status = (
                        exc.status
                        if isinstance(exc, aiohttp.WSServerHandshakeError)
                        else AUTH_ERRORS.get(exc.error_type, 0)
                    )
                    if status in (401, 402, 403):
                        logger.error(
                            "Speechmatics [%s] refused access (%d: %s). "
                            "Kiểm tra SPEECHMATICS_API_KEY trong .env và hạn mức trong portal.",
                            self._speaker,
                            status,
                            exc,
                        )
                        if self._on_auth_error is not None:
                            await _invoke_callback(self._on_auth_error, status)
                        else:
                            await _invoke_callback(
                                self._on_status, f"Lỗi Speechmatics Key ({status})"
                            )
                        return
                    error: Exception = exc
                except Exception as exc:
                    error = exc
                first_chunk = None
                logger.warning(
                    "Speechmatics [%s] disconnected (%s). Reconnecting in %.0fs...",
                    self._speaker,
                    error or type(error).__name__,
                    backoff,
                )
                await _invoke_callback(self._on_status, f"Đang nối lại Speechmatics ({backoff:.0f}s)...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    async def _wait_started(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for data in self._messages(ws):
            if data.get("message") == "RecognitionStarted":
                return
        raise ConnectionError("server closed the connection before the session started")

    async def _messages(self, ws: aiohttp.ClientWebSocketResponse):
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data.get("message") == "Error":
                raise SpeechmaticsError(str(data.get("type")), str(data.get("reason")))
            if data.get("message") == "Warning":
                logger.warning("Speechmatics [%s]: %s", self._speaker, data.get("reason"))
            yield data

    async def _run_session(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        audio_queue: asyncio.Queue[AudioChunk],
        first_chunk: AudioChunk | None,
    ) -> None:
        """Return after an idle close; raise when the connection drops or the server reports an error."""
        self._billed_until = time.monotonic()
        receiver = asyncio.create_task(self._receive(ws))
        sender = asyncio.create_task(self._send(ws, audio_queue, first_chunk))
        try:
            await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_COMPLETED)
            if receiver.done():
                receiver.result()
                raise ConnectionError("server closed the session")
            seq_no = sender.result()
            await ws.send_json({"message": "EndOfStream", "last_seq_no": seq_no})
            await asyncio.wait({receiver}, timeout=5.0)  # Last words still being transcribed
        finally:
            for task in (receiver, sender):
                task.cancel()
            await asyncio.gather(receiver, sender, return_exceptions=True)
            self._stop_hold_timer()
            await self._say("")
            self._bill_elapsed()
            self._latest_interim = ""

    def _bill_elapsed(self) -> None:
        """Count open-session time, the safe side: the docs do not say whether silence is billed."""
        now = time.monotonic()
        num_bytes = int((now - self._billed_until) * 32000.0)
        self._billed_until = now
        if self._on_audio_bytes is not None and num_bytes > 0:
            self._on_audio_bytes(num_bytes, self._speaker)

    async def _send(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        audio_queue: asyncio.Queue[AudioChunk],
        first_chunk: AudioChunk | None,
    ) -> int:
        """Send 80ms frames until there has been no audio for IDLE_CLOSE_SEC; return the frame count."""
        buf = bytearray(first_chunk.pcm if first_chunk is not None else b"")
        seq_no = 0
        last_audio = time.monotonic()

        while True:
            now = time.monotonic()
            if now - self._billed_until >= BILL_INTERVAL_SEC:
                self._bill_elapsed()
            idle = now - last_audio
            if idle >= IDLE_CLOSE_SEC:
                return seq_no

            # WASAPI loopback sends nothing during system silence (and nor does a paused capturer),
            # so add a little silence for the server to hear that the sentence has ended
            fill_silence = seq_no > 0 and idle <= IDLE_SILENCE_INJECT_SEC
            try:
                chunk = await asyncio.wait_for(audio_queue.get(), 0.08 if fill_silence else 1.0)
            except asyncio.TimeoutError:
                if not fill_silence:
                    continue
                buf.extend(SILENCE_FRAME_80MS[: TARGET_FRAME_BYTES_16K_MONO - len(buf)])
            else:
                if chunk.speaker != self._speaker:
                    continue
                last_audio = time.monotonic()
                buf.extend(chunk.pcm)

            while len(buf) >= TARGET_FRAME_BYTES_16K_MONO:
                await ws.send_bytes(bytes(buf[:TARGET_FRAME_BYTES_16K_MONO]))
                del buf[:TARGET_FRAME_BYTES_16K_MONO]
                seq_no += 1

    async def _receive(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        shown = 0  # Words of the current segment already sent out from the live text
        previous: list[str] = []
        async for data in self._messages(ws):
            kind = data.get("message")
            if kind == "EndOfTranscript":
                return
            if kind not in ("AddPartialSegment", "AddSegment"):
                continue
            words = ((data.get("segment") or {}).get("transcript") or "").split()
            if words:
                self._stop_hold_timer()  # The speaker went on, so more text is coming
            if kind == "AddPartialSegment":
                end = find_stable_cut(words, previous, shown)
                if end > shown:
                    await self._say(" ".join(words[shown:end]))
                shown, previous = end, words
                self._latest_interim = f"{self._held} {' '.join(words[shown:])}".strip()
                if self._latest_interim:
                    await _invoke_callback(self._on_interim, self._latest_interim, self._speaker)
                continue

            rest = " ".join(words[shown:])
            shown, previous = max(0, shown - len(words)), []
            self._latest_interim = ""
            if rest[-1:] in (".", "?") and rest.split()[-1][:-1].lower() in HANGING_WORDS:
                self._held = self._latest_interim = f"{self._held} {rest[:-1]}".strip()
                self._hold_task = asyncio.create_task(self._say_held_later())
            elif rest:
                await self._say(rest)

    async def _say(self, text: str) -> None:
        text, self._held = f"{self._held} {text}".strip(), ""
        if text:
            await _invoke_callback(self._on_utterance, text, self._speaker)

    async def _say_held_later(self) -> None:
        await asyncio.sleep(HOLD_SEC)
        self._latest_interim = ""
        await self._say("")

    def _stop_hold_timer(self) -> None:
        if self._hold_task is not None:
            self._hold_task.cancel()
            self._hold_task = None
