"""Rolling transcript memory buffer for recent meeting context."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

from src.audio.base import SpeakerLabel


@dataclass(slots=True)
class TranscriptEntry:
    text: str
    speaker: SpeakerLabel
    timestamp: float


class TranscriptBuffer:
    """Keeps a sliding time window (default 90s) of finalized utterances in RAM."""

    def __init__(self, window_sec: float = 90.0, max_entries: int = 200) -> None:
        self._window_sec = window_sec
        self._entries: deque[TranscriptEntry] = deque(maxlen=max_entries)

    def add(
        self,
        text: str,
        speaker: SpeakerLabel = "THEM",
        now: float | None = None,
    ) -> TranscriptEntry | None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return None
        ts = time.monotonic() if now is None else now
        entry = TranscriptEntry(text=cleaned, speaker=speaker, timestamp=ts)
        self._entries.append(entry)
        self._prune(ts)
        return entry

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_sec
        while self._entries and self._entries[0].timestamp < cutoff:
            self._entries.popleft()

    def get_recent_entries(self, now: float | None = None) -> list[TranscriptEntry]:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return list(self._entries)

    def get_recent_transcript(self, now: float | None = None) -> str:
        entries = self.get_recent_entries(now=now)
        return "\n".join(f"[{e.speaker}]: {e.text}" for e in entries)

    def format_for_advisor(
        self,
        pending_text: str = "",
        pending_speaker: SpeakerLabel = "THEM",
        recent_focus_count: int = 3,
        now: float | None = None,
    ) -> tuple[str, str]:
        """Split rolling window into (earlier_context, latest_focus) including live pending speech.

        Prevents the Advisor from getting distracted by older questions in the 90s window and
        captures the exact question just asked even before Deepgram finalizes/flushes it.
        """
        entries = self.get_recent_entries(now=now)
        lines = [f"[{e.speaker}]: {e.text}" for e in entries]

        cleaned_pending = " ".join(pending_text.split()).strip()
        if cleaned_pending:
            last_text = entries[-1].text.strip().lower() if entries else ""
            if cleaned_pending.lower() != last_text:
                lines.append(f"[{pending_speaker} (vừa nói/chưa chốt)]: {cleaned_pending}")

        if not lines:
            return "", ""

        focus_n = max(1, recent_focus_count)
        if len(lines) <= focus_n:
            return "", "\n".join(lines)

        earlier = "\n".join(lines[:-focus_n])
        latest = "\n".join(lines[-focus_n:])
        return earlier, latest

    def get_recent_sentences(self, limit: int = 2, now: float | None = None) -> list[str]:
        entries = self.get_recent_entries(now=now)
        return [e.text for e in entries[-limit:]] if limit > 0 else []

    def get_recent_by_speaker(
        self,
        speaker: SpeakerLabel,
        limit: int = 2,
        now: float | None = None,
    ) -> list[str]:
        entries = [e.text for e in self.get_recent_entries(now=now) if e.speaker == speaker]
        return entries[-limit:] if limit > 0 else []

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        self._prune(time.monotonic())
        return len(self._entries)
