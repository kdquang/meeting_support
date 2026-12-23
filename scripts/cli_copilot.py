#!/usr/bin/env python3
"""Milestone 2 CLI Mode: Live System Audio -> Deepgram Nova-3 -> Dual Gemini Flash-Lite Engine.

Usage:
    # Run offline unit tests:
    .venv/bin/python scripts/cli_copilot.py --self-test

    # Run automated live API smoke test (measures Translator & Advisor latency + anti-hallucination):
    .venv/bin/python scripts/cli_copilot.py --smoke-api

    # Run full live CLI mode (play YouTube/Teams audio, press Enter for suggestions):
    .venv/bin/python scripts/cli_copilot.py
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import signal
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.base import AudioChunk
from src.audio.factory import create_audio_capturer
from src.config import load_settings
from src.core.context_loader import load_context_documents, load_glossary
from src.core.llm_engine import DualLLMEngine
from src.core.stt_factory import FailoverSTTClient, resolve_stt_providers
from src.core.transcript_buffer import TranscriptBuffer
from src.core.transcript_recorder import TranscriptRecorder

# ANSI colors for readable terminal output
C_RESET = "\033[0m"
C_DIM = "\033[2m"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_MAGENTA = "\033[95m"


def run_offline_self_test() -> int:
    print("Running Milestone 2 offline self-tests...")

    # 1. TranscriptBuffer rolling window & pruning
    buf = TranscriptBuffer(window_sec=90.0)
    buf.add("Old sentence from 2 minutes ago", speaker="THEM", now=10.0)
    buf.add("First recent question about ETL?", speaker="THEM", now=120.0)
    buf.add("We finished ingestion already.", speaker="ME", now=130.0)
    transcript = buf.get_recent_transcript(now=140.0)
    assert "Old sentence" not in transcript
    assert "[THEM]: First recent question about ETL?" in transcript
    assert "[ME]: We finished ingestion already." in transcript
    assert buf.get_recent_sentences(limit=2, now=140.0) == [
        "First recent question about ETL?",
        "We finished ingestion already.",
    ]
    print("  [PASS] TranscriptBuffer sliding window & speaker labeling verified")

    # 2. ContextLoader ordering (docs/* before today_update.md) & glossary loading
    with tempfile.TemporaryDirectory() as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "docs").mkdir()
        (ctx_dir / "docs" / "spec.md").write_text("Old deadline: Tuesday", encoding="utf-8")
        (ctx_dir / "today_update.md").write_text("New deadline: Thursday", encoding="utf-8")
        (ctx_dir / "glossary.txt").write_text("BigQuery\n# comment\nAirflow DAG\nbigquery\n", encoding="utf-8")

        combined, files = load_context_documents(ctx_dir)
        glossary = load_glossary(ctx_dir)
        assert files == ["docs/spec.md", "today_update.md"], f"Unexpected order: {files}"
        assert combined.index("Old deadline: Tuesday") < combined.index("New deadline: Thursday")
        assert glossary == ["BigQuery", "Airflow DAG"], f"Unexpected glossary: {glossary}"
    print("  [PASS] ContextLoader priority ordering & glossary deduplication verified")

    print("\nAll Milestone 2 offline self-tests PASSED!")
    return 0


async def run_smoke_api_test() -> int:
    """Live API smoke test using DualLLMEngine directly with a temporary sample context."""
    print("Running Milestone 2 live API smoke test (DualLLMEngine)...")
    settings = load_settings()

    with tempfile.TemporaryDirectory() as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "docs").mkdir()
        (ctx_dir / "docs" / "architecture_spec.md").write_text(
            "Project: Data Pipeline Migration.\nOld schedule: Transform query due Tuesday.\n",
            encoding="utf-8",
        )
        (ctx_dir / "today_update.md").write_text(
            "- Đã xong: Ingestion Postgres -> BigQuery (0 lỗi trong 3 ngày).\n"
            "- Đang làm: Tối ưu query Transform từ 45p xuống 15p, dự kiến merge thứ 5 (Thursday).\n"
            "- Blocker: Chờ team Infra cấp quyền IAM cho Airflow DAG backfill trên prod.\n",
            encoding="utf-8",
        )
        (ctx_dir / "glossary.txt").write_text("BigQuery\nAirflow DAG\nIAM\nETL\nbackfill\n", encoding="utf-8")

        settings.llm.context_dir = str(ctx_dir)
        buf = TranscriptBuffer(window_sec=settings.llm.transcript_window_sec)
        engine = DualLLMEngine(settings, buf)
        await engine.initialize()

        try:
            utterances = [
                "Hey team, quick check on the BigQuery ETL migration.",
                "Is the transform query optimization on track for Thursday, and are there any blockers with the Airflow DAG backfill?",
            ]
            for i, text in enumerate(utterances, start=1):
                buf.add(text, speaker="THEM")
                t0 = time.perf_counter()
                ttft = 0.0

                def _track(_chunk: str) -> None:
                    nonlocal ttft
                    if ttft == 0.0:
                        ttft = (time.perf_counter() - t0) * 1000

                vi = await engine.translate_utterance(text, on_chunk=_track)
                total = (time.perf_counter() - t0) * 1000
                print(f"\n[DỊCH #{i}] ({total:.0f}ms, TTFT={ttft:.0f}ms)")
                print(f"  EN: {text}")
                print(f"  VI: {vi}")

            # Grounded suggestion test
            t0 = time.perf_counter()
            ttft = 0.0

            def _track_s1(_chunk: str) -> None:
                nonlocal ttft
                if ttft == 0.0:
                    ttft = (time.perf_counter() - t0) * 1000

            print("\n[GỢI Ý #1 — Grounded Question]")
            s1 = await engine.generate_suggestions(on_chunk=_track_s1)
            print(s1)
            print(f"  Latency: TTFT={ttft:.0f}ms | Total={(time.perf_counter() - t0) * 1000:.0f}ms")

            # Unanswerable anti-hallucination test
            t0 = time.perf_counter()
            ttft = 0.0

            def _track_s2(_chunk: str) -> None:
                nonlocal ttft
                if ttft == 0.0:
                    ttft = (time.perf_counter() - t0) * 1000

            print("\n[GỢI Ý #2 — Unanswerable Question (Anti-hallucination)]")
            s2 = await engine.generate_suggestions(
                on_chunk=_track_s2,
                override_transcript="[THEM]: What is the exact Q4 Snowflake license budget approved by Finance?",
            )
            print(s2)
            print(f"  Latency: TTFT={ttft:.0f}ms | Total={(time.perf_counter() - t0) * 1000:.0f}ms")
        finally:
            await engine.close()

    print("\n[PASS] Milestone 2 live API smoke test PASSED!")
    return 0


async def run_live_cli() -> int:
    settings = load_settings()
    buf = TranscriptBuffer(window_sec=settings.llm.transcript_window_sec)
    recorder = TranscriptRecorder(output_dir=settings.transcript_dir)
    engine = DualLLMEngine(settings, buf)
    await engine.initialize()

    ctx = engine.context_loader.context
    print("=" * 70)
    print(f"{C_CYAN}TEAMS COPILOT — Milestone 2 CLI Mode{C_RESET}")
    print(f"  STT:         {resolve_stt_providers(settings)[0]} ({settings.stt.language})")
    print(f"  LLM:         {engine.provider_name}")
    print(
        f"  Context:     {ctx.doc_count} file(s) ({ctx.char_count:,} chars) | "
        f"Glossary: {len(ctx.glossary_terms)} term(s) | "
        f"Explicit Cache: {ctx.explicit_cache_used}"
    )
    if ctx.file_names:
        print(f"  Loaded docs: {', '.join(ctx.file_names)}")
    else:
        print(
            f"  {C_YELLOW}[Gợi ý] Chưa có file nào trong context/docs/ hoặc context/today_update.md.{C_RESET}\n"
            f"  {C_YELLOW}Hãy copy context/today_update.example.md -> context/today_update.md rồi bấm 'r' để nạp!{C_RESET}"
        )
    print("-" * 70)
    print("Phím tắt trong Terminal:")
    print("  [Enter] hoặc 's' -> Gợi ý 2 câu trả lời tiếng Anh từ tài liệu")
    print("  'p' + Enter      -> Tạm dừng / Tiếp tục nghe (Pause/Mute)")
    print("  'r' + Enter      -> Nạp lại tài liệu trong context/ (Reload Docs)")
    print("  'w' + Enter      -> Lưu snapshot hội thoại tiếng Anh (không mất state)")
    print("  'q' + Enter      -> Thoát an toàn (Graceful Shutdown)")
    print("=" * 70)

    audio_queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=settings.audio.queue_maxsize)
    capturer = create_audio_capturer(settings.audio)
    bg_tasks: set[asyncio.Task] = set()
    stop_event = asyncio.Event()

    def _spawn(coro) -> None:
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

    async def handle_utterance(text: str, speaker: str) -> None:
        buf.add(text, speaker=speaker)
        recorder.record(text, speaker=speaker)
        print(f"{C_DIM}[{speaker} EN] {text}{C_RESET}")
        try:
            vi = await engine.translate_utterance(text)
            if vi:
                # Translations can finish out of order, so repeat which sentence this one belongs to
                print(f"{C_CYAN}[DỊCH]{C_RESET} {vi}  {C_DIM}<- {text}{C_RESET}\n", flush=True)
        except Exception as exc:
            print(f"{C_YELLOW}[WARN] Translation error: {exc}{C_RESET}", flush=True)

    def handle_status(status: str) -> None:
        print(f"{C_MAGENTA}[STATUS] {status}{C_RESET}", flush=True)

    stt_client = FailoverSTTClient(
        settings=settings,
        glossary_terms=ctx.glossary_terms,
        speaker="THEM",
        on_utterance=lambda text, spk: _spawn(handle_utterance(text, spk)),
        on_status=handle_status,
    )

    async def trigger_suggest() -> None:
        print(f"\n{C_GREEN}{'=' * 20} [GỢI Ý TRẢ LỜI] {'=' * 20}{C_RESET}", flush=True)
        try:
            await engine.generate_suggestions(
                on_chunk=lambda chunk: print(f"{C_GREEN}{chunk}{C_RESET}", end="", flush=True)
            )
            print(f"\n{C_GREEN}{'=' * 57}{C_RESET}\n", flush=True)
        except Exception as exc:
            print(f"\n{C_YELLOW}[ERROR] Suggestion failed: {exc}{C_RESET}\n", flush=True)

    async def keyboard_loop() -> None:
        loop = asyncio.get_running_loop()
        while not stop_event.is_set():
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                stop_event.set()
                break
            cmd = line.strip().lower()
            if cmd in ("", "s"):
                _spawn(trigger_suggest())
            elif cmd == "p":
                if capturer.is_paused:
                    capturer.resume()
                    print(f"{C_MAGENTA}[STATUS] Tiếp tục nghe (Resumed){C_RESET}", flush=True)
                else:
                    capturer.pause()
                    print(f"{C_YELLOW}[STATUS] Đã tạm dừng nghe (Paused/Muted){C_RESET}", flush=True)
            elif cmd == "r":
                count = await engine.reload_context()
                print(f"{C_MAGENTA}[STATUS] Đã nạp lại {count} tài liệu từ context/{C_RESET}", flush=True)
            elif cmd == "w":
                saved = recorder.save_snapshot()
                if saved:
                    print(
                        f"{C_MAGENTA}[SAVED] Đã lưu {recorder.line_count} câu -> {saved}{C_RESET}",
                        flush=True,
                    )
                else:
                    print(f"{C_YELLOW}[SAVED] Chưa có câu hội thoại nào để lưu.{C_RESET}", flush=True)
            elif cmd == "q":
                stop_event.set()
                break

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await capturer.start(audio_queue)
    await stt_client.start(audio_queue)
    kb_task = asyncio.create_task(keyboard_loop(), name="cli-keyboard")

    try:
        await stop_event.wait()
    finally:
        print("\nĐang dừng ứng dụng an toàn (Graceful Shutdown)...")
        kb_task.cancel()
        await stt_client.stop()
        await capturer.stop()
        for task in list(bg_tasks):
            task.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        await engine.close()
        if settings.transcript.auto_save_on_exit:
            saved = recorder.save_if_unsaved()
            if saved:
                print(f"Đã tự động lưu hội thoại ({recorder.line_count} câu) tại: {saved}")
        print("Đã dừng sạch sẽ. Tạm biệt!")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Teams Copilot Milestone 2 CLI")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit tests")
    parser.add_argument("--smoke-api", action="store_true", help="Run automated live Gemini API smoke test")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s]: %(message)s",
    )

    if args.self_test:
        return run_offline_self_test()
    if args.smoke_api:
        return asyncio.run(run_smoke_api_test())
    return asyncio.run(run_live_cli())


if __name__ == "__main__":
    sys.exit(main())
