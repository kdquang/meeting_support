"""In-memory English meeting transcript store with on-demand non-destructive Markdown snapshot saving."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path

from src.audio.base import SpeakerLabel

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RecordedLine:
    timestamp: datetime
    speaker: SpeakerLabel
    text: str


class TranscriptRecorder:
    """Stores the full English meeting transcript in RAM and saves snapshots on demand.

    Calling save_snapshot() writes all utterances accumulated so far to a file named
    by the save date & time (meeting_YYYY-MM-DD_HH-MM-SS.md) without clearing or
    modifying any in-memory state.
    """

    def __init__(self, output_dir: Path, project_name: str = "") -> None:
        self._output_dir = output_dir
        self._project_name = project_name.strip()
        self._entries: list[RecordedLine] = []
        self._last_saved_path: Path | None = None
        self._last_saved_count: int = 0
        self._last_logged_count: int = 0

    def set_project(self, project_name: str) -> None:
        self._project_name = project_name.strip()

    @property
    def line_count(self) -> int:
        return len(self._entries)

    @property
    def has_unsaved_changes(self) -> bool:
        return len(self._entries) > self._last_saved_count

    @property
    def unlogged_count(self) -> int:
        return max(0, len(self._entries) - self._last_logged_count)

    @property
    def has_unlogged_changes(self) -> bool:
        return self.unlogged_count > 0

    @property
    def last_saved_path(self) -> Path | None:
        return self._last_saved_path

    def mark_logged(self) -> None:
        self._last_logged_count = len(self._entries)

    @staticmethod
    def _format_entries(entries: list[RecordedLine], max_chars: int = 40_000) -> str:
        if not entries:
            return ""
        lines = [
            f"[{e.timestamp.strftime('%H:%M')}] [{e.speaker}]: {e.text}"
            for e in entries
        ]
        joined = "\n".join(lines)
        if len(joined) <= max_chars:
            return joined
        return joined[-max_chars:]

    def get_full_transcript(self, max_chars: int = 40_000) -> str:
        """Return full recorded English meeting transcript formatted for summarization."""
        return self._format_entries(self._entries, max_chars=max_chars)

    def get_unlogged_transcript(self, max_chars: int = 40_000) -> str:
        """Return only utterances recorded since the last successful Summarize & Log."""
        if not self.has_unlogged_changes:
            return ""
        return self._format_entries(self._entries[self._last_logged_count :], max_chars=max_chars)

    def record(
        self,
        text: str,
        speaker: SpeakerLabel = "THEM",
        now: datetime | None = None,
    ) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        ts = now or datetime.now()
        self._entries.append(RecordedLine(timestamp=ts, speaker=speaker, text=cleaned))

    def save_snapshot(self, now: datetime | None = None) -> Path | None:
        """Write all recorded English utterances so far to a timestamped .md file.

        Does NOT clear or mutate the recorded state so you can save multiple times
        during the same meeting. Returns None if no utterances have been recorded yet.
        """
        if not self._entries:
            return None

        save_ts = now or datetime.now()
        self._output_dir.mkdir(parents=True, exist_ok=True)

        proj_prefix = f"meeting_{self._project_name}_" if self._project_name else "meeting_"
        base_name = f"{proj_prefix}{save_ts.strftime('%Y-%m-%d_%H-%M-%S')}"
        file_path = self._output_dir / f"{base_name}.md"
        suffix = 1
        while file_path.exists():
            file_path = self._output_dir / f"{base_name}_{suffix}.md"
            suffix += 1

        lines = [
            f"# Meeting Transcript — Saved {save_ts.strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"- Total utterances: {len(self._entries)}\n",
            "\n",
        ]
        for entry in self._entries:
            lines.append(
                f"- [{entry.timestamp.strftime('%H:%M:%S')}] **[{entry.speaker}]** {entry.text}\n"
            )

        file_path.write_text("".join(lines), encoding="utf-8")
        self._last_saved_path = file_path
        self._last_saved_count = len(self._entries)
        logger.info("Saved transcript snapshot (%d lines) -> %s", len(self._entries), file_path)
        return file_path

    def save_if_unsaved(self, now: datetime | None = None) -> Path | None:
        """Auto-save on exit only if there are new utterances since the last Save."""
        if not self.has_unsaved_changes:
            return None
        return self.save_snapshot(now=now)
