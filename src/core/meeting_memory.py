"""Append-only Rolling Meeting Memory Manager.

Archives finalized utterances that age out of the live 90s TranscriptBuffer window
into concise English bullet points (~2-4 bullets per ~250-word / 3-4 minute segment).
Because earlier bullets are never rewritten, there is zero summary drift and minimal
LLM cost (~$0.005-$0.01/hour on Flash-Lite).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import time

from src.audio.base import SpeakerLabel

logger = logging.getLogger(__name__)

CompactFn = Callable[[str], Awaitable[str]]


@dataclass(slots=True)
class _RawTurn:
    text: str
    speaker: SpeakerLabel
    timestamp: float
    word_count: int


class MeetingMemoryManager:
    """Tracks aged-out meeting utterances and compacts them incrementally into bullets."""

    def __init__(
        self,
        window_sec: float = 90.0,
        min_words: int = 250,
        max_interval_sec: float = 240.0,
        min_interval_words: int = 60,
        max_bullets: int = 30,
    ) -> None:
        self._window_sec = max(15.0, float(window_sec))
        self._min_words = max(50, int(min_words))
        self._max_interval_sec = max(30.0, float(max_interval_sec))
        self._min_interval_words = max(20, int(min_interval_words))
        self._max_bullets = max(6, int(max_bullets))

        self._session_start_mono = time.monotonic()
        self._pending: list[_RawTurn] = []
        self._bullets: list[str] = []
        self._lock = asyncio.Lock()

    @property
    def bullet_count(self) -> int:
        return len(self._bullets)

    @property
    def pending_word_count(self) -> int:
        return sum(t.word_count for t in self._pending)

    def add(
        self,
        text: str,
        speaker: SpeakerLabel = "THEM",
        now: float | None = None,
    ) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        ts = time.monotonic() if now is None else now
        self._pending.append(
            _RawTurn(
                text=cleaned,
                speaker=speaker,
                timestamp=ts,
                word_count=len(cleaned.split()),
            )
        )

    def _select_aged_out(self, now: float) -> list[_RawTurn]:
        cutoff = now - self._window_sec
        return [t for t in self._pending if t.timestamp < cutoff]

    def should_compact(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        aged = self._select_aged_out(ts)
        if not aged:
            return False
        words = sum(t.word_count for t in aged)
        if words >= self._min_words:
            return True
        oldest_age = ts - aged[0].timestamp
        return words >= self._min_interval_words and oldest_age >= (
            self._window_sec + self._max_interval_sec
        )

    def _format_minute_span(self, start_ts: float, end_ts: float) -> str:
        s_min = max(0, int((start_ts - self._session_start_mono) // 60))
        e_min = max(s_min, int((end_ts - self._session_start_mono) // 60))
        return f"m{s_min}-m{e_min}" if e_min > s_min else f"m{s_min}"

    async def compact_if_ready(
        self,
        compact_fn: CompactFn,
        now: float | None = None,
    ) -> int:
        """Compact aged-out utterances into append-only bullets if threshold reached.

        Returns the number of new bullets appended (0 if skipped or failed).
        """
        async with self._lock:
            ts = time.monotonic() if now is None else now
            if not self.should_compact(now=ts):
                return 0
            aged = self._select_aged_out(ts)
            if not aged:
                return 0

            segment_text = "\n".join(f"[{t.speaker}]: {t.text}" for t in aged)
            span_label = self._format_minute_span(aged[0].timestamp, aged[-1].timestamp)
            count_to_remove = len(aged)

            try:
                raw_summary = await compact_fn(segment_text)
            except Exception as exc:
                logger.warning("Meeting memory compaction failed (will retry later): %s", exc)
                return 0

            new_bullets = parse_summary_bullets(raw_summary)
            if not new_bullets:
                # Still drop processed aged turns to avoid infinite retries on filler-only segments
                del self._pending[:count_to_remove]
                return 0

            tagged = [f"- [{span_label}] {b}" for b in new_bullets]
            self._bullets.extend(tagged)
            if len(self._bullets) > self._max_bullets:
                # Keep opening 3 context bullets + latest bullets
                keep_tail = self._max_bullets - 3
                self._bullets = self._bullets[:3] + self._bullets[-keep_tail:]

            del self._pending[:count_to_remove]
            logger.info(
                "Compacted %d aged utterances (%s) -> +%d bullets (total=%d)",
                count_to_remove,
                span_label,
                len(tagged),
                len(self._bullets),
            )
            return len(tagged)

    def format_for_advisor(self) -> str:
        """Return compacted meeting memory block for Advisor prompt (empty if none yet)."""
        return "\n".join(self._bullets)

    def clear(self) -> None:
        self._pending.clear()
        self._bullets.clear()
        self._session_start_mono = time.monotonic()


def parse_summary_bullets(raw_text: str, max_items: int = 6) -> list[str]:
    """Normalize LLM bullet output into clean single-line statements without leading markers."""
    bullets: list[str] = []
    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip leading markdown bullets (-, *, •) or numbered markers (1.)
        cleaned = line.lstrip("-*• ").strip()
        if len(cleaned) >= 3 and cleaned[0].isdigit() and cleaned[1] in ".)":
            cleaned = cleaned[2:].strip()
        if cleaned and not cleaned.startswith("#"):
            bullets.append(cleaned)
        if len(bullets) >= max_items:
            break
    return bullets
