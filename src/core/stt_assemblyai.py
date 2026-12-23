"""AssemblyAI Universal-Streaming v3 WebSocket STT client with Deepgram-parity smooth streaming.

Key optimizations for smooth, low-latency real-time subtitles:
1. Continuous real-time 80ms PCM clock (no SilenceGate dropping — AssemblyAI bills by open
   session duration, and its neural endpointing requires real silence frames to detect pauses
   naturally in ~150-300ms without harsh ForceEndpoint cuts).
2. Progressive word_is_final + acoustic micro-pause (>=180ms gap) chunking during long
   non-stop monologues (YouTube / presenters), translating sentence-by-sentence while the
   speaker is still talking.
3. Smart carry-over tail (prevents awkward cutoffs like '... AWS. Not only' -> 'Không chỉ')
   with snappy 1.2s stale flush and zero duplicate emissions across unformatted/formatted turns.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from difflib import SequenceMatcher
import json
import logging
import time
from typing import Any
from urllib.parse import urlencode

import aiohttp

from src.audio.base import AudioChunk, SpeakerLabel
from src.config import Settings
from src.core.stt_deepgram import (
    _CLAUSE_BREAK_RE,
    _SENTENCE_END_RE,
    split_ready_and_tail,
)

logger = logging.getLogger(__name__)

UtteranceCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
InterimCallback = Callable[[str, SpeakerLabel], Awaitable[None] | None]
StatusCallback = Callable[[str], Awaitable[None] | None]
AudioBytesCallback = Callable[[int, SpeakerLabel], None]
AuthErrorCallback = Callable[[int], Awaitable[None] | None]

# AssemblyAI v3 binary frame sizing (50ms min = 1,600B, 1000ms max = 32,000B @ 16kHz int16 mono)
MIN_FRAME_BYTES_16K_MONO = 1600      # 50ms
TARGET_FRAME_BYTES_16K_MONO = 2560   # 80ms (2x 40ms capturer chunks)
SILENCE_FRAME_80MS = b"\x00" * TARGET_FRAME_BYTES_16K_MONO
IDLE_SILENCE_INJECT_SEC = 1.6        # Feed synthetic 80ms silence on WASAPI idle so turn closes naturally

# Progressive streaming & endpointing tuning (balanced against mid-phrase chops & run-on clumps)
UNFORMATTED_FALLBACK_SEC = 0.30      # Max wait for formatted Turn duplicate before flushing
STALE_TAIL_FLUSH_SEC = 2.0           # Hold short trailing fragments long enough for hesitant speakers
DEFAULT_MAX_TURN_SILENCE_MS = 850    # Avoid cutting turns on brief thinking pauses ("uh", "reaction")
PROGRESSIVE_MIN_WORDS_PUNCT = 4      # Flush immediately at . ? ! inside live turn
PROGRESSIVE_MIN_WORDS_GAP = 12       # Min finalized words before splitting at acoustic pause
PROGRESSIVE_GAP_MS = 360             # Millisecond silence gap required for mid-turn acoustic split
PROGRESSIVE_MIN_WORDS_CLAUSE = 14    # Split at comma/semicolon if no sentence end
PROGRESSIVE_HARD_CAP_WORDS = 22      # Hard cap for pause-less continuous speech
LONG_SENTENCE_SPLIT_WORDS = 22       # Split run-on formatted sentences at a natural clause break
MIN_CLAUSE_SPLIT_SIDE_WORDS = 8      # Keep both halves meaningful when splitting long sentences
MAX_KEYTERMS = 50

# Never cut a progressive/clause chunk right after a hanging preposition, article, conjunction, or filler
_DANGLING_TAIL_WORDS = frozenset(
    {
        "a", "an", "the",
        "to", "of", "in", "on", "at", "for", "with", "from", "by", "about", "into", "onto", "per",
        "that", "which", "who", "whom", "whose", "where", "when", "while", "if", "unless", "until",
        "because", "since", "as", "than", "whether",
        "and", "or", "but", "so", "nor", "yet",
        "just", "only", "also", "very", "really", "actually", "basically", "like",
        "uh", "um", "uhh", "umm", "er", "erm", "hmm",
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "can", "could", "will", "would", "should", "may", "might", "must",
        "do", "does", "did", "not",
        "my", "your", "his", "her", "its", "our", "their", "this", "these", "those",
        "i", "we", "you", "they", "he", "she", "it",
    }
)


# A live period before one of these is often taken back ("...add monitoring. So we know" -> "monitoring so")
_CONTINUATION_WORDS = frozenset({"and", "but", "or", "so", "because", "when", "which", "otherwise"})
EARLY_CUT_WORDS_AFTER = 3  # On real meetings 2 cut wrongly 3 times in 26, 3 only once in 20
_EDGE_PUNCT = ".,!?;:\"'()[]{}…—– "


def is_dangling_end_word(word: str) -> bool:
    """Return True if a word should not terminate a split phrase (e.g. 'to', 'the', 'uh', 'which')."""
    raw = word.strip()
    if not raw:
        return True
    # Punctuation-terminated words (. ? ! , ; :) are explicit phrase boundaries unless pure filler
    norm = raw.lower().strip(_EDGE_PUNCT)
    if not norm:
        return True
    if raw[-1] in ".?!":
        return False
    return norm in _DANGLING_TAIL_WORDS


def _adjust_cut_avoiding_dangling(
    words_text: list[str],
    proposed_cut: int,
    min_cut: int,
) -> int:
    """Walk proposed_cut backwards up to 4 words if it ends on a dangling word; return 0 if unsafe."""
    cut = min(proposed_cut, len(words_text))
    if cut < min_cut:
        return 0
    if not is_dangling_end_word(words_text[cut - 1]):
        return cut
    lower_bound = max(min_cut, cut - 4)
    for cand in range(cut - 1, lower_bound - 1, -1):
        if not is_dangling_end_word(words_text[cand - 1]):
            return cand
    return 0


def _split_long_sentence(sentence: str) -> list[str]:
    """Break a long run-on sentence (>=22 words) at natural clause boundaries."""
    words = sentence.split()
    if len(words) < LONG_SENTENCE_SPLIT_WORDS:
        return [sentence]

    results: list[str] = []
    remaining = sentence
    while len(remaining.split()) >= LONG_SENTENCE_SPLIT_WORDS:
        rem_words = remaining.split()
        target_mid = len(rem_words) // 2

        best_pos = -1
        best_dist = 10**9
        for m in _CLAUSE_BREAK_RE.finditer(remaining):
            left = remaining[: m.end()].strip()
            right = remaining[m.end() :].strip()
            left_words = left.split()
            right_words = right.split()
            if (
                len(left_words) >= MIN_CLAUSE_SPLIT_SIDE_WORDS
                and len(right_words) >= MIN_CLAUSE_SPLIT_SIDE_WORDS
                and not is_dangling_end_word(left_words[-1])
            ):
                dist = abs(len(left_words) - target_mid)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = m.end()

        if best_pos > 0:
            results.append(remaining[:best_pos].strip())
            remaining = remaining[best_pos:].strip()
        else:
            break

    if remaining:
        results.append(remaining)
    return results


def split_into_sentences(text: str, min_words_standalone: int = 4) -> list[str]:
    """Split a multi-sentence finalized block into balanced, scannable subtitle sentences.

    - Breaks long run-on sentences (>=22 words) at natural comma/clause boundaries.
    - Merges tiny trailing stubs (<4 words) only when the previous sentence is short (<14 words),
      preventing 'Okay.' from bloating an already-long 25-word sentence.
    """
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return []

    raw_sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END_RE.finditer(cleaned):
        seg = cleaned[start : m.end()].strip()
        if seg:
            raw_sentences.extend(_split_long_sentence(seg))
        start = m.end()
    rem = cleaned[start:].strip()
    if rem:
        raw_sentences.extend(_split_long_sentence(rem))

    if len(raw_sentences) <= 1:
        return raw_sentences

    merged: list[str] = []
    carry_short = ""
    for sent in raw_sentences:
        candidate = f"{carry_short} {sent}".strip() if carry_short else sent
        carry_short = ""
        if len(candidate.split()) < min_words_standalone:
            if merged and len(merged[-1].split()) < 14:
                merged[-1] = f"{merged[-1]} {candidate}"
            elif merged:
                # Keep short ack separate rather than bloating a long sentence
                merged.append(candidate)
            else:
                carry_short = candidate
        else:
            merged.append(candidate)

    if carry_short:
        if merged and len(merged[-1].split()) < 14:
            merged[-1] = f"{merged[-1]} {carry_short}"
        else:
            merged.append(carry_short)
    return merged


def _plain(words: list[str]) -> list[str]:
    return [w.strip(_EDGE_PUNCT).lower() for w in words]


def _same_words(a: list[str], b: list[str]) -> bool:
    return _plain(a) == _plain(b)


def find_stable_cut(words: list[str], previous: list[str], start: int) -> int:
    """End index of the last sentence in a live transcript that can be shown before the server confirms it.

    Models without `word_is_final` only confirm text seconds later (or at the end of a long turn), but a
    sentence rarely changes once a few words follow it and two updates in a row agree on it (the period
    itself may arrive with the second one). Returns `start` when there is none.
    """
    for end in range(len(words) - EARLY_CUT_WORDS_AFTER, start + 1, -1):
        if (
            _SENTENCE_END_RE.search(words[end - 1])
            and not is_dangling_end_word(words[end - 1].rstrip("."))
            and words[end].strip(_EDGE_PUNCT).lower() not in _CONTINUATION_WORDS
            and _same_words(words[start:end], previous[start:end])
        ):
            return end
    return start


def realign_consumed(words: list[str], shown_tail: list[str], consumed: int) -> int:
    """Where the text already shown ends now: the model may add or drop earlier words in a later update."""
    n = len(shown_tail)
    for end in sorted(range(n, len(words) + 1), key=lambda end: abs(end - consumed)):
        if _same_words(words[end - n : end], shown_tail):
            return end
    return min(consumed, len(words))


def find_returned_sentence(words: list[str], shown: list[str]) -> str:
    """A sentence inside `words` that was never shown: live text can lose one for a second, then get it back."""
    if not _same_words(words[-3:], shown[-3:]):
        return ""  # realign_consumed found no match, so the two can't be compared
    for _, i, j, start, end in SequenceMatcher(None, _plain(shown), _plain(words), autojunk=False).get_opcodes():
        # Fewer extra words are only a rewording ("that's" -> "that is")
        if (end - start) - (j - i) >= PROGRESSIVE_MIN_WORDS_PUNCT and _SENTENCE_END_RE.search(words[end - 1]):
            return " ".join(words[start:end])
    return ""


def extract_progressive_chunks(
    words: list[dict[str, Any]],
    consumed_count: int,
) -> tuple[list[str], int]:
    """Extract finalized sentence/phrase chunks from a live AssemblyAI Turn without ForceEndpoint.

    Uses contiguous `word_is_final=True` words plus millisecond timestamps (`start`/`end`) to
    detect natural sentence endings or meaningful acoustic pauses (>=360ms) while avoiding
    dangling cuts after prepositions/articles/conjunctions/fillers.
    """
    if not words or consumed_count >= len(words):
        return [], min(consumed_count, len(words))

    emitted: list[str] = []
    idx = consumed_count

    while idx < len(words):
        # Collect contiguous finalized words from current cursor
        final_slice: list[dict[str, Any]] = []
        for w in words[idx:]:
            if not w.get("word_is_final"):
                break
            final_slice.append(w)

        n = len(final_slice)
        if n < PROGRESSIVE_MIN_WORDS_PUNCT:
            break

        words_text = [(w.get("text") or "").strip() for w in final_slice]
        cut_len = 0

        # 1. Cut cleanly at sentence-ending punctuation (. ? !) inside finalized words
        for i in range(n - 1, PROGRESSIVE_MIN_WORDS_PUNCT - 1, -1):
            w_text = words_text[i]
            if w_text and _SENTENCE_END_RE.search(w_text):
                cut_len = i + 1
                break

        # 2. Cut at first meaningful acoustic pause (>=360ms gap) after >=12 words, avoiding dangling ends
        if cut_len == 0 and n >= PROGRESSIVE_MIN_WORDS_GAP + 1:
            for i in range(PROGRESSIVE_MIN_WORDS_GAP, n):
                prev_end = final_slice[i - 1].get("end")
                curr_start = final_slice[i].get("start")
                if prev_end is not None and curr_start is not None:
                    if (int(curr_start) - int(prev_end)) >= PROGRESSIVE_GAP_MS:
                        safe_cut = _adjust_cut_avoiding_dangling(
                            words_text, i, min_cut=MIN_CLAUSE_SPLIT_SIDE_WORDS
                        )
                        if safe_cut > 0:
                            cut_len = safe_cut
                            break

        # 3. Cut at clause break (comma/semicolon) if >=14 words, avoiding dangling ends
        if cut_len == 0 and n >= PROGRESSIVE_MIN_WORDS_CLAUSE:
            for i in range(n - 1, MIN_CLAUSE_SPLIT_SIDE_WORDS - 1, -1):
                w_text = words_text[i]
                if w_text and _CLAUSE_BREAK_RE.search(w_text):
                    if not is_dangling_end_word(w_text):
                        cut_len = i + 1
                        break

        # 4. Hard cap for pause-less continuous speech: pick widest breath gap in [10..22] avoiding dangling ends
        if cut_len == 0 and n >= PROGRESSIVE_HARD_CAP_WORDS:
            best_i = 0
            best_gap = -1
            for i in range(10, min(n, PROGRESSIVE_HARD_CAP_WORDS)):
                if is_dangling_end_word(words_text[i - 1]):
                    continue
                prev_end = final_slice[i - 1].get("end")
                curr_start = final_slice[i].get("start")
                gap = (
                    (int(curr_start) - int(prev_end))
                    if (prev_end is not None and curr_start is not None)
                    else 0
                )
                if gap > best_gap:
                    best_gap = gap
                    best_i = i
            if best_i <= 0:
                best_i = _adjust_cut_avoiding_dangling(
                    words_text, min(n, PROGRESSIVE_HARD_CAP_WORDS), min_cut=MIN_CLAUSE_SPLIT_SIDE_WORDS
                ) or min(18, n)
            cut_len = best_i

        if cut_len <= 0:
            break

        chunk_text = " ".join(w for w in words_text[:cut_len] if w).strip()
        idx += cut_len
        if chunk_text:
            emitted.append(chunk_text)

    return emitted, idx


async def _invoke_callback(cb: Callable | None, *args) -> None:
    if cb is None:
        return
    result = cb(*args)
    if asyncio.iscoroutine(result):
        await result


class AssemblyAISTTClient:
    """Streams continuous 16kHz PCM frames to AssemblyAI Universal-Streaming v3 WebSocket."""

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
        self._session_seconds_billed: float = 0.0
        self._running = False
        self._keyterms_disabled = False
        self._tuning_params_disabled = False
        self._main_task: asyncio.Task[None] | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._pending_tail: str = ""
        self._latest_interim: str = ""

    @property
    def bytes_sent(self) -> int:
        return self._bytes_sent

    @property
    def audio_seconds_sent(self) -> float:
        return self._session_seconds_billed or (self._bytes_sent / 32000.0)

    @property
    def pending_text(self) -> str:
        """Latest un-finalized live speech not yet flushed into TranscriptBuffer."""
        return (self._latest_interim or self._pending_tail).strip()

    def clear_pending_text(self) -> None:
        self._pending_tail = ""
        self._latest_interim = ""

    def _build_ws_url(self) -> str:
        stt = self._settings.stt
        audio = self._settings.audio
        params: list[tuple[str, str]] = [
            ("sample_rate", str(audio.sample_rate)),
            ("encoding", "pcm_s16le"),
            ("format_turns", "true"),
        ]
        if not self._tuning_params_disabled:
            params.append(("max_turn_silence", str(DEFAULT_MAX_TURN_SILENCE_MS)))
        if stt.assemblyai_model.strip():
            params.append(("speech_model", stt.assemblyai_model.strip()))
        if stt.use_keyterms and self._glossary_terms and not self._keyterms_disabled:
            cleaned_terms = [t.strip() for t in self._glossary_terms[:MAX_KEYTERMS] if t.strip()]
            if cleaned_terms:
                params.append(("keyterms_prompt", json.dumps(cleaned_terms)))
        base = stt.assemblyai_endpoint.strip() or "wss://streaming.assemblyai.com/v3/ws"
        return f"{base}?{urlencode(params)}"

    async def start(self, audio_queue: asyncio.Queue[AudioChunk]) -> None:
        if self._running:
            return
        if not self._settings.assemblyai_api_key:
            raise RuntimeError("Thiếu ASSEMBLYAI_API_KEY trong file .env.")
        self._running = True
        self._main_task = asyncio.create_task(
            self._connection_supervisor(audio_queue),
            name=f"assemblyai-stt-{self._speaker}",
        )

    async def stop(self) -> None:
        self._running = False
        if self._ws is not None and not self._ws.closed:
            try:
                # Always send Terminate so AssemblyAI immediately stops billing open session time
                await self._ws.send_str(json.dumps({"type": "Terminate"}))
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
        # AssemblyAI v3 takes raw API key in Authorization header (no Bearer/Token prefix)
        headers = {"Authorization": self._settings.assemblyai_api_key}

        async with aiohttp.ClientSession() as http:
            while self._running:
                ws_url = self._build_ws_url()
                session_start_mono = 0.0
                last_billed_mono = 0.0
                try:
                    await _invoke_callback(self._on_status, "Đang kết nối AssemblyAI...")
                    async with http.ws_connect(ws_url, headers=headers, heartbeat=20) as ws:
                        self._ws = ws
                        backoff = 1.0
                        session_start_mono = time.monotonic()
                        last_billed_mono = session_start_mono
                        await _invoke_callback(self._on_status, "Đang nghe (AssemblyAI)")
                        logger.info("AssemblyAI Streaming v3 connected [%s]", self._speaker)

                        def _bill_elapsed() -> None:
                            nonlocal last_billed_mono
                            now = time.monotonic()
                            dt = now - last_billed_mono
                            if dt > 0.0:
                                last_billed_mono = now
                                self._session_seconds_billed += dt
                                if self._on_audio_bytes is not None:
                                    self._on_audio_bytes(int(round(dt * 32000.0)), self._speaker)

                        sender_task = asyncio.create_task(
                            self._sender_loop(ws, audio_queue, _bill_elapsed),
                            name=f"aai-sender-{self._speaker}",
                        )
                        receiver_task = asyncio.create_task(
                            self._receiver_loop(ws),
                            name=f"aai-receiver-{self._speaker}",
                        )

                        done, pending = await asyncio.wait(
                            {sender_task, receiver_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        _bill_elapsed()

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
                            "AssemblyAI [%s] authentication/billing failed (HTTP %d). "
                            "Kiểm tra lại ASSEMBLYAI_API_KEY trong file .env.",
                            self._speaker,
                            exc.status,
                        )
                        if self._on_auth_error is not None:
                            await _invoke_callback(self._on_auth_error, exc.status)
                        else:
                            await _invoke_callback(
                                self._on_status, f"Lỗi AssemblyAI Key ({exc.status})"
                            )
                        break
                    if exc.status == 400 and (
                        (not self._keyterms_disabled and self._glossary_terms)
                        or not self._tuning_params_disabled
                    ):
                        logger.warning(
                            "AssemblyAI [%s] rejected optional query params (HTTP 400); retrying with minimal params.",
                            self._speaker,
                        )
                        self._keyterms_disabled = True
                        self._tuning_params_disabled = True
                        continue
                    logger.warning(
                        "AssemblyAI [%s] handshake failed (HTTP %d). Reconnecting in %.1fs...",
                        self._speaker,
                        exc.status,
                        backoff,
                    )
                    await _invoke_callback(self._on_status, f"Đang nối lại AAI ({backoff:.0f}s)...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                except Exception as exc:
                    if not self._running:
                        break
                    logger.warning(
                        "AssemblyAI [%s] disconnected (%s). Reconnecting in %.1fs...",
                        self._speaker,
                        exc,
                        backoff,
                    )
                    await _invoke_callback(self._on_status, f"Đang nối lại AAI ({backoff:.0f}s)...")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                finally:
                    self._ws = None
                    if session_start_mono > 0 and last_billed_mono > 0:
                        dt = time.monotonic() - last_billed_mono
                        if dt > 0.0:
                            self._session_seconds_billed += dt
                            if self._on_audio_bytes is not None:
                                self._on_audio_bytes(int(round(dt * 32000.0)), self._speaker)

    async def _sender_loop(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        audio_queue: asyncio.Queue[AudioChunk],
        bill_elapsed: Callable[[], None],
    ) -> None:
        """Stream continuous 80ms PCM frames (including silence) so AssemblyAI's neural EOT ticks smoothly."""
        pcm_buf = bytearray()
        last_speech_ts = 0.0
        last_bill_ts = time.monotonic()

        while self._running and not ws.closed:
            now = time.monotonic()
            if (now - last_bill_ts) >= 5.0:
                bill_elapsed()
                last_bill_ts = now

            in_post_speech_window = (
                last_speech_ts > 0.0 and (now - last_speech_ts) <= IDLE_SILENCE_INJECT_SEC
            )
            wait_timeout = 0.08 if in_post_speech_window else 1.0

            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                # On Windows WASAPI Loopback, OS stops callbacks during system silence;
                # feed gentle 80ms silence frames for ~1.6s so AssemblyAI detects pause naturally!
                if in_post_speech_window:
                    if pcm_buf:
                        if len(pcm_buf) < TARGET_FRAME_BYTES_16K_MONO:
                            pcm_buf.extend(b"\x00" * (TARGET_FRAME_BYTES_16K_MONO - len(pcm_buf)))
                        frame = bytes(pcm_buf[:TARGET_FRAME_BYTES_16K_MONO])
                        del pcm_buf[:TARGET_FRAME_BYTES_16K_MONO]
                    else:
                        frame = SILENCE_FRAME_80MS
                    await ws.send_bytes(frame)
                    self._bytes_sent += len(frame)
                continue

            if chunk.speaker != self._speaker:
                continue

            if chunk.is_speech:
                last_speech_ts = now

            # Forward ALL chunks (speech + silence) — AssemblyAI bills session time, not bytes,
            # and needs real silence PCM for smooth neural endpointing and unclipped word starts.
            pcm_buf.extend(chunk.pcm)
            while len(pcm_buf) >= TARGET_FRAME_BYTES_16K_MONO:
                frame = bytes(pcm_buf[:TARGET_FRAME_BYTES_16K_MONO])
                del pcm_buf[:TARGET_FRAME_BYTES_16K_MONO]
                await ws.send_bytes(frame)
                self._bytes_sent += len(frame)

    async def _receiver_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        emitted_turns: set[int] = set()
        consumed_by_turn: dict[int, int] = {}
        fallback_tasks: dict[int, asyncio.Task[None]] = {}
        carry_tail: list[str] = []
        previous_texts: list[str] = []
        shown: list[str] = []  # Words already shown from the current turn
        stale_tail_task: asyncio.Task[None] | None = None

        def _cancel_stale_tail() -> None:
            nonlocal stale_tail_task
            if stale_tail_task and not stale_tail_task.done():
                stale_tail_task.cancel()
            stale_tail_task = None

        async def _flush_carry_tail() -> None:
            _cancel_stale_tail()
            self._pending_tail = ""
            if not carry_tail:
                return
            combined = " ".join(carry_tail).strip()
            carry_tail.clear()
            for sent in split_into_sentences(combined):
                await _invoke_callback(self._on_utterance, sent, self._speaker)

        def _arm_stale_tail() -> None:
            nonlocal stale_tail_task
            _cancel_stale_tail()
            if not carry_tail:
                return

            async def _flush_after_delay() -> None:
                await asyncio.sleep(STALE_TAIL_FLUSH_SEC)
                await _flush_carry_tail()

            stale_tail_task = asyncio.create_task(_flush_after_delay())

        def _cancel_fallback(turn_order: int) -> None:
            task = fallback_tasks.pop(turn_order, None)
            if task and not task.done():
                task.cancel()

        def _prune_turn_maps(turn_order: int) -> None:
            if len(emitted_turns) > 500:
                min_keep = turn_order - 250
                emitted_turns.difference_update({t for t in emitted_turns if t < min_keep})
                for k in list(consumed_by_turn.keys()):
                    if k < min_keep:
                        consumed_by_turn.pop(k, None)

        async def _emit_progressive_chunk(chunk_text: str) -> None:
            """Emit a finalized progressive phrase merged cleanly with any carried-over tail."""
            combined = " ".join(carry_tail + [chunk_text]).strip()
            carry_tail.clear()
            self._pending_tail = ""
            _cancel_stale_tail()
            for sent in split_into_sentences(combined):
                await _invoke_callback(self._on_utterance, sent, self._speaker)

        async def _emit_final_turn(turn_order: int | None, text: str) -> None:
            cleaned = text.strip()
            if turn_order is not None:
                if turn_order in emitted_turns:
                    return
                emitted_turns.add(turn_order)
                _cancel_fallback(turn_order)
                _prune_turn_maps(turn_order)

            if not cleaned:
                if carry_tail:
                    _arm_stale_tail()
                return

            carry_tail.append(cleaned)
            full_text = " ".join(carry_tail).strip()
            word_count = len(full_text.split())

            # Check for sentence boundaries with trailing fragment (e.g. "... AWS. Not only")
            ready, remaining = split_ready_and_tail(
                carry_tail,
                speech_final=True,
                from_finalize=False,
            )

            # On end_of_turn, flush unpunctuated completed thoughts (>= 5 words and not ending on a
            # dangling preposition/article/conjunction); hold short or hanging stubs in carry_tail so
            # hesitant speech ("In which", "...related to the") merges cleanly with the next turn.
            full_words = full_text.split()
            if not ready and word_count >= 5 and not is_dangling_end_word(full_words[-1]):
                ready = full_text
                remaining = []

            carry_tail[:] = remaining
            self._pending_tail = " ".join(carry_tail).strip()
            self._latest_interim = ""

            if ready:
                _cancel_stale_tail()
                for sent in split_into_sentences(ready):
                    await _invoke_callback(self._on_utterance, sent, self._speaker)

            if carry_tail:
                _arm_stale_tail()
            else:
                _cancel_stale_tail()

        def _schedule_unformatted_fallback(turn_order: int, text: str) -> None:
            _cancel_fallback(turn_order)

            async def _delayed() -> None:
                await asyncio.sleep(UNFORMATTED_FALLBACK_SEC)
                await _emit_final_turn(turn_order, text)

            fallback_tasks[turn_order] = asyncio.create_task(_delayed())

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
                    if msg_type == "Begin":
                        logger.info(
                            "AssemblyAI session started [%s]: id=%s",
                            self._speaker,
                            data.get("id") or data.get("session_id"),
                        )
                    elif msg_type == "Turn":
                        transcript = (data.get("transcript") or "").strip()
                        words = data.get("words") or []
                        end_of_turn = bool(data.get("end_of_turn", False))
                        turn_is_formatted = bool(data.get("turn_is_formatted", False))
                        raw_order = data.get("turn_order")
                        turn_order = int(raw_order) if raw_order is not None else None

                        if turn_order is not None and turn_order in emitted_turns:
                            continue

                        consumed = consumed_by_turn.get(turn_order, 0) if turn_order is not None else 0
                        texts = [(w.get("text") or "").strip() for w in words]
                        if consumed > 0:
                            consumed = realign_consumed(texts, shown[-3:], consumed)
                            if returned := find_returned_sentence(texts[:consumed], shown):
                                shown = texts[:consumed]
                                await _invoke_callback(self._on_utterance, returned, self._speaker)

                        if not end_of_turn:
                            if carry_tail:
                                _arm_stale_tail()  # The speaker went on: keep waiting for the rest
                            # Progressive streaming inside long continuous turns (Deepgram-parity!)
                            if turn_order is not None and words:
                                if any(w.get("word_is_final") for w in words):
                                    prog_chunks, new_consumed = extract_progressive_chunks(words, consumed)
                                else:
                                    new_consumed = find_stable_cut(texts, previous_texts, consumed)
                                    prog_chunks = [" ".join(texts[consumed:new_consumed])]
                                previous_texts = texts
                                if new_consumed > consumed:
                                    shown = (shown if consumed else []) + texts[consumed:new_consumed]
                                    consumed_by_turn[turn_order] = consumed = new_consumed
                                    for p_chunk in prog_chunks:
                                        await _emit_progressive_chunk(p_chunk)

                            # Build crisp interim showing ONLY the un-emitted tail
                            if consumed > 0 and words:
                                live_tail = " ".join(
                                    (w.get("text") or "").strip()
                                    for w in words[consumed:]
                                    if (w.get("text") or "").strip()
                                ).strip()
                            else:
                                live_tail = transcript

                            preview = (
                                f"{' '.join(carry_tail)} {live_tail}".strip()
                                if carry_tail
                                else live_tail
                            )
                            self._latest_interim = preview
                            if preview:
                                await _invoke_callback(self._on_interim, preview, self._speaker)
                        else:
                            # End of turn: if we already streamed earlier words progressively,
                            # emit only the remaining unconsumed words immediately!
                            if consumed > 0 and words:
                                rem_text = " ".join(
                                    (w.get("text") or "").strip()
                                    for w in words[consumed:]
                                    if (w.get("text") or "").strip()
                                ).strip()
                                await _emit_final_turn(turn_order, rem_text)
                            elif turn_is_formatted or turn_order is None:
                                await _emit_final_turn(turn_order, transcript)
                            else:
                                # Wait briefly (0.25s) for formatted Turn to arrive with punctuation
                                preview = (
                                    f"{' '.join(carry_tail)} {transcript}".strip()
                                    if carry_tail
                                    else transcript
                                )
                                self._latest_interim = preview
                                if preview:
                                    await _invoke_callback(self._on_interim, preview, self._speaker)
                                _schedule_unformatted_fallback(turn_order, transcript)
                    elif msg_type == "Termination":
                        logger.info("AssemblyAI session terminated cleanly [%s]", self._speaker)
                        break
                    elif msg_type == "Error":
                        logger.error("AssemblyAI server error [%s]: %s", self._speaker, data)
                        raise RuntimeError(str(data.get("error") or data))
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            for task in list(fallback_tasks.values()):
                if not task.done():
                    task.cancel()
            fallback_tasks.clear()
            await _flush_carry_tail()
