#!/usr/bin/env python3
"""Offline tests for the app's spending caps and for what the subtitle pane shows when translation fails.

    .venv/bin/python scripts/test_app_guards.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.core import llm_engine
from src.core.llm_engine import DualLLMEngine
from src.core.transcript_buffer import TranscriptBuffer
from src.core.usage_tracker import UsageTracker
from src.main import TeamsCopilotApp
from src.ui.overlay import OverlayWindow


def make_app(tmp: str, provider: str = "speechmatics", **attrs) -> TeamsCopilotApp:
    """The real app object without its window, audio, or network."""
    app = TeamsCopilotApp.__new__(TeamsCopilotApp)
    app._settings = Settings()
    app._usage = UsageTracker(Path(tmp), app._settings.pricing, app._settings.budget)
    app._overlay = MagicMock()
    app._tray = None
    app._capturers = {}
    app._stt_clients = {"THEM": MagicMock(active_provider=provider)}
    app._paused = app._translation_budget_blocked = False
    app._accepted_caps = set()
    app._spawn = lambda coro: coro.close()
    for name, value in attrs.items():
        setattr(app, name, value)
    return app


def test_caps() -> None:
    for provider in ("deepgram", "assemblyai", "speechmatics"):
        with tempfile.TemporaryDirectory() as tmp:
            app = make_app(tmp, provider)
            app.toggle_pause()
            app.toggle_pause()  # An ordinary pause and resume must leave the caps on
            app._refresh_budget_ui()
            assert not app._paused

            app._usage.add_stt_bytes(32000 * 3600 * 15, provider=provider)  # 15 hours: over $2
            app._refresh_budget_ui()
            assert app._paused, f"{provider} cap must pause the app"
            app.toggle_pause()  # Resume at the cap means "continue anyway"
            app._refresh_budget_ui()
            assert not app._paused

            app._usage._session_start_mono -= 121 * 60  # Another cap must still work
            app._refresh_budget_ui()
            assert app._paused, "session limit must pause the app"

    with tempfile.TemporaryDirectory() as tmp:  # A cap of a provider that is not in use
        app = make_app(tmp, "speechmatics")
        app._usage.add_stt_bytes(32000 * 3600 * 15, provider="assemblyai")
        app._refresh_budget_ui()
        assert not app._paused
    print("  [PASS] Caps pause the app, and a resume only skips the cap already reached")


class FakeModels:
    """Streams "VI <text>"; a sentence with "fail" raises, "slow" takes a while, "hang" never ends."""

    async def generate_content_stream(self, model, contents, config):
        text = contents.split("[NOW] ")[-1]
        if "fail" in text:
            raise RuntimeError("hhtech: tài khoản hết tiền (HTTP 402)")

        async def stream():
            yield SimpleNamespace(text="VI ")
            if "hang" in text or "slow" in text:
                await asyncio.sleep(60 if "hang" in text else 0.2)
            yield SimpleNamespace(text=text)

        return stream()


async def test_translation_lines() -> None:
    llm_engine.TRANSLATE_TIMEOUT_SEC = 0.6
    overlay = OverlayWindow()
    lines = lambda: overlay._translation_view.toPlainText().split("\n")  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
        engine = DualLLMEngine(Settings(), TranscriptBuffer(), client=client)
        app = make_app(
            tmp, _llm=engine, _transcript_buffer=MagicMock(), _recorder=MagicMock(), _overlay=overlay
        )
        said = ["one is slow", "two will fail", "three is fine", "four will hang", "okay"]
        async with asyncio.timeout(5):
            tasks = [asyncio.create_task(app._handle_utterance(text, "THEM")) for text in said]
            await asyncio.sleep(0.1)
            early = lines()
            await asyncio.gather(*tasks)

    assert early[0::2] == said, early  # Every English line is there at once, in speaking order
    assert early[1] == "• VI " and early[5] == "• VI three is fine" and early[9] == "• OK.", early
    done = lines()
    assert done[0::2] == said and len(done) == 10, done
    assert done[1] == "• VI one is slow" and done[5] == "• VI three is fine", done
    assert "hết tiền" in done[3] and done[7].startswith("• VI (không dịch được"), done
    print("  [PASS] A slow, failed or stuck sentence never blocks or mixes with the others")


async def test_ask_again() -> None:
    """A request the provider lost is sent again once, and both are paid for."""
    llm_engine.ASK_AGAIN_SEC, llm_engine.TRANSLATE_TIMEOUT_SEC = 0.1, 2.0
    calls: list[str] = []

    class LossyModels:
        async def generate_content_stream(self, model, contents, config):
            text = contents.split("[NOW] ")[-1]
            calls.append(text)
            nth = calls.count(text)

            async def stream():
                if "lost" in text and nth == 1:
                    await asyncio.sleep(60)
                if "slow" in text:
                    await asyncio.sleep(0.25 if nth == 1 else 0.05)
                if "broken" in text:
                    await asyncio.sleep(0.15 if nth == 1 else 0)
                    raise RuntimeError(f"failure {nth}")
                usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=10)
                yield SimpleNamespace(text=f"answer {nth}", usage_metadata=None)
                yield SimpleNamespace(text=".", usage_metadata=usage)

            return stream()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings()
        tracker = UsageTracker(Path(tmp), settings.pricing, settings.budget)
        client = SimpleNamespace(aio=SimpleNamespace(models=LossyModels()))
        engine = DualLLMEngine(settings, TranscriptBuffer(), client=client, usage_tracker=tracker)

        async def ask(text: str) -> tuple[str, int, int]:
            shown: list[str] = []
            calls.clear()
            before = tracker._session["gemini_translate_calls"]
            result = await engine.translate_utterance(text, on_chunk=shown.append)
            assert "".join(shown) == result, shown  # Never a mix of two answers
            return result, len(calls), tracker._session["gemini_translate_calls"] - before

        assert await ask("this is quick") == ("answer 1.", 1, 1)
        assert await ask("this got lost") == ("answer 2.", 2, 2)
        assert await ask("this is slow") == ("answer 2.", 2, 2)
        try:
            await ask("this is broken")
            raise AssertionError("must fail")
        except RuntimeError as exc:
            assert str(exc) == "failure 1" and len(calls) == 2
    assert len(asyncio.all_tasks()) == 1  # The losing request is not left running
    print("  [PASS] A lost request is asked again once, and its cost is counted")


async def test_pause_closes_sessions() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, _pause_lock=asyncio.Lock(), _shutdown_done=False)
        app._stt_clients = {"THEM": AsyncMock(active_provider="assemblyai", clear_pending_text=MagicMock())}
        app._capturers, app._audio_queues = {"THEM": MagicMock()}, {"THEM": asyncio.Queue()}
        app._spawn = asyncio.create_task
        stt = app._stt_clients["THEM"]
        app.toggle_pause()
        await asyncio.sleep(0.01)
        assert stt.stop.await_count == 1 and stt.start.await_count == 0
        app.toggle_pause()
        await asyncio.sleep(0.01)
        assert stt.start.await_count == 1
    print("  [PASS] Pause closes the STT session and resume opens it again")


if __name__ == "__main__":
    print("Running app guard tests...")
    qt_app = QApplication(sys.argv)
    failed = 0
    for test in (
        test_caps,
        lambda: asyncio.run(test_translation_lines()),
        lambda: asyncio.run(test_ask_again()),
        lambda: asyncio.run(test_pause_closes_sessions()),
    ):
        try:
            test()
        except (AssertionError, TimeoutError) as exc:
            failed += 1
            print(f"  [FAIL] {type(exc).__name__}: {exc}")
    print("\nFAILED" if failed else "\nALL APP GUARD TESTS PASSED!")
    sys.exit(1 if failed else 0)
