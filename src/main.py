"""Teams Copilot main entry point: PySide6 + qasync + Audio + Deepgram STT + Dual LLM + Trigger Server."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time

from PySide6.QtWidgets import QApplication
import qasync

from src.audio.base import AudioChunk, BaseAudioCapturer, SpeakerLabel
from src.audio.factory import create_audio_capturers
from src.config import Settings, load_settings
from src.core.llm_engine import DualLLMEngine
from src.core.stt_deepgram import DeepgramSTTClient
from src.core.transcript_buffer import TranscriptBuffer
from src.core.transcript_recorder import TranscriptRecorder
from src.core.trigger_server import TriggerServer
from src.ui.overlay import OverlayWindow
from src.ui.windows_hotkeys import WindowsHotkeyManager

logger = logging.getLogger("teams_copilot")


class TeamsCopilotApp:
    """Coordinates UI, Audio capture, Deepgram STT, Dual LLM Engine, and Local HTTP Trigger Server."""

    def __init__(self, settings: Settings, overlay: OverlayWindow) -> None:
        self._settings = settings
        self._overlay = overlay
        self._transcript_buffer = TranscriptBuffer(window_sec=settings.llm.transcript_window_sec)
        self._recorder = TranscriptRecorder(output_dir=settings.transcript_dir)
        self._llm = DualLLMEngine(settings, self._transcript_buffer)
        self._capturers: dict[SpeakerLabel, BaseAudioCapturer] = create_audio_capturers(
            settings.audio
        )
        self._audio_queues: dict[SpeakerLabel, asyncio.Queue[AudioChunk]] = {
            speaker: asyncio.Queue(maxsize=settings.audio.queue_maxsize)
            for speaker in self._capturers
        }
        self._paused = False
        self._last_suggest_ts = 0.0
        self._stt_clients: list[DeepgramSTTClient] = []
        self._trigger_server: TriggerServer | None = None
        self._win_hotkeys: WindowsHotkeyManager | None = None
        self._bg_tasks: set[asyncio.Task] = set()
        self._shutdown_done = False

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def start(self) -> None:
        self._overlay.set_status("Đang nạp tài liệu...", color="#F59E0B")
        await self._llm.initialize()
        ctx = self._llm.context_loader.context
        self._overlay.set_docs_count(ctx.doc_count, explicit_cache=ctx.explicit_cache_used)

        # Wire UI button signals
        self._overlay.suggest_requested.connect(lambda: self._spawn(self.trigger_suggestion()))
        self._overlay.pause_toggled.connect(self.toggle_pause)
        self._overlay.reload_requested.connect(lambda: self._spawn(self.reload_context()))
        self._overlay.save_requested.connect(self.save_transcript)

        # Register native Windows global hotkeys (automatic no-op on Linux/macOS)
        self._win_hotkeys = WindowsHotkeyManager(
            on_suggest=lambda: self._spawn(self.trigger_suggestion()),
            on_toggle_hide=self._overlay.toggle_visibility,
            on_toggle_pause=self.toggle_pause,
            on_save=self.save_transcript,
        )
        self._win_hotkeys.register()

        # Start Local HTTP Trigger Server
        self._trigger_server = TriggerServer(
            config=self._settings.app,
            on_suggest=self.trigger_suggestion,
            on_toggle_hide=self._overlay.toggle_visibility,
            on_toggle_pause=self.toggle_pause,
            on_reload_context=self.reload_context,
            on_save_transcript=self.save_transcript,
        )
        await self._trigger_server.start()

        # Start OS Audio Capturer(s) and isolated Deepgram Nova-3 STT client(s) per speaker
        for speaker, capturer in self._capturers.items():
            queue = self._audio_queues[speaker]
            await capturer.start(queue)
            client = DeepgramSTTClient(
                settings=self._settings,
                glossary_terms=ctx.glossary_terms,
                speaker=speaker,
                on_utterance=lambda text, spk: self._spawn(self._handle_utterance(text, spk)),
                on_status=self._handle_stt_status if speaker == "THEM" else None,
            )
            await client.start(queue)
            self._stt_clients.append(client)

        logger.info("Teams Copilot started successfully")

    def _handle_stt_status(self, status: str) -> None:
        if self._paused:
            return
        color = "#10B981" if "Đang nghe" in status else "#F59E0B"
        self._overlay.set_status(status, color=color)

    async def _handle_utterance(self, text: str, speaker: str) -> None:
        self._transcript_buffer.add(text, speaker=speaker)  # type: ignore[arg-type]
        self._recorder.record(text, speaker=speaker)  # type: ignore[arg-type]
        if speaker == "ME":
            # Own speech is recorded for 2-way suggestion context; no need to translate back
            return
        try:
            vi = await self._llm.translate_utterance(text)
            if vi:
                self._overlay.append_translation(vi, speaker=speaker)
        except Exception as exc:
            logger.warning("Translation failed: %s", exc)

    async def trigger_suggestion(self) -> None:
        now = time.monotonic()
        if (
            self._last_suggest_ts > 0.0
            and (now - self._last_suggest_ts) < self._settings.app.suggest_debounce_sec
        ):
            return
        self._last_suggest_ts = now

        self._overlay.begin_suggestion()
        try:
            await self._llm.generate_suggestions(
                on_chunk=self._overlay.append_suggestion_chunk,
            )
        except Exception as exc:
            logger.error("Suggestion failed: %s", exc)
            self._overlay.set_suggestion_error(str(exc))

    def toggle_pause(self) -> None:
        self._paused = not self._paused
        for capturer in self._capturers.values():
            if self._paused:
                capturer.pause()
            else:
                capturer.resume()
        self._overlay.set_paused_ui(self._paused)

    async def reload_context(self) -> None:
        self._overlay.set_status("Đang nạp lại tài liệu...", color="#38BDF8")
        try:
            count = await self._llm.reload_context()
            ctx = self._llm.context_loader.context
            self._overlay.set_docs_count(count, explicit_cache=ctx.explicit_cache_used)
            self._overlay.set_paused_ui(self._paused)
        except Exception as exc:
            logger.error("Reload context failed: %s", exc)
            self._overlay.set_status("Lỗi nạp tài liệu", color="#EF4444")

    def save_transcript(self) -> None:
        """Save a timestamped snapshot of all English utterances so far without losing any state."""
        try:
            saved_path = self._recorder.save_snapshot()
            self._overlay.show_save_feedback(
                filename=saved_path.name if saved_path else None,
                line_count=self._recorder.line_count,
            )
        except Exception as exc:
            logger.error("Failed saving transcript snapshot: %s", exc)
            self._overlay.set_status("Lỗi lưu hội thoại", color="#EF4444")

    async def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        logger.info("Shutting down Teams Copilot gracefully...")

        if self._win_hotkeys is not None:
            self._win_hotkeys.unregister()
            self._win_hotkeys = None

        if self._trigger_server is not None:
            await self._trigger_server.stop()

        for stt in self._stt_clients:
            await stt.stop()
        self._stt_clients.clear()

        for capturer in self._capturers.values():
            await capturer.stop()

        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)

        await self._llm.close()
        if self._settings.transcript.auto_save_on_exit:
            saved = self._recorder.save_if_unsaved()
            if saved:
                logger.info("Auto-saved unsaved transcript on exit -> %s", saved)
        logger.info("Teams Copilot shutdown complete")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
        datefmt="%H:%M:%S",
    )

    settings = load_settings()
    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)

    loop = qasync.QEventLoop(qt_app)
    asyncio.set_event_loop(loop)

    overlay = OverlayWindow()
    overlay.place_top_center()
    overlay.show()

    copilot = TeamsCopilotApp(settings, overlay)
    stop_event = asyncio.Event()

    def request_quit() -> None:
        stop_event.set()

    overlay.close_requested.connect(request_quit)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_quit)
        except NotImplementedError:
            pass

    async def runner() -> None:
        try:
            await copilot.start()
            await stop_event.wait()
        except Exception as exc:
            logger.exception("Fatal error in Teams Copilot: %s", exc)
            overlay.set_status("Lỗi khởi động", color="#EF4444")
            overlay.set_suggestion_error(str(exc))
            await stop_event.wait()
        finally:
            await copilot.shutdown()
            overlay.close()
            qt_app.quit()

    with loop:
        loop.run_until_complete(runner())
    return 0


if __name__ == "__main__":
    sys.exit(main())
