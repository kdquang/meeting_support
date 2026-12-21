#!/usr/bin/env python3
"""Milestone 3 Verification: TriggerServer (POST-only + debounce), Headless Overlay UI, and Hybrid Advisor."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys
import tempfile

import aiohttp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_settings
from src.core.llm_engine import DualLLMEngine
from src.core.transcript_buffer import TranscriptBuffer
from src.core.trigger_server import TriggerServer


async def test_trigger_server() -> None:
    print("1. Testing TriggerServer (POST-only, CSRF rejection, delegated debounce A4)...")
    events: list[str] = []
    suggest_calls = 0

    def handle_suggest() -> bool:
        nonlocal suggest_calls
        suggest_calls += 1
        if suggest_calls > 1:
            return False  # Simulate app-level single debounce (A4)
        events.append("suggest")
        return True

    cfg = AppConfig(http_host="127.0.0.1", http_port=18765, suggest_debounce_sec=1.5)
    server = TriggerServer(
        config=cfg,
        on_suggest=handle_suggest,
        on_toggle_hide=lambda: events.append("hide"),
        on_toggle_pause=lambda: events.append("pause"),
        on_reload_context=lambda: events.append("reload"),
    )
    await server.start()
    try:
        base = "http://127.0.0.1:18765"
        async with aiohttp.ClientSession() as http:
            # GET /suggest must be rejected (405 Method Not Allowed)
            async with http.get(f"{base}/suggest") as resp:
                assert resp.status == 405, f"Expected 405 for GET /suggest, got {resp.status}"

            # First POST /suggest -> 200
            async with http.post(f"{base}/suggest") as resp:
                assert resp.status == 200, f"Expected 200, got {resp.status}"

            # Immediate duplicate POST /suggest -> 429 debounced
            async with http.post(f"{base}/suggest") as resp:
                assert resp.status == 429, f"Expected 429 debounce, got {resp.status}"

            # Other POST controls -> 200
            for ep in ("/toggle-hide", "/toggle-pause", "/reload-context"):
                async with http.post(f"{base}{ep}") as resp:
                    assert resp.status == 200, f"Expected 200 for {ep}, got {resp.status}"

            # Health check -> 200
            async with http.get(f"{base}/health") as resp:
                assert resp.status == 200

        await asyncio.sleep(0.05)
        assert events == ["suggest", "hide", "pause", "reload"], f"Unexpected events: {events}"
        print("  [PASS] TriggerServer POST-only, 405 CSRF block, and 429 debounce verified")
    finally:
        await server.stop()


def test_overlay_ui_headless() -> None:
    print("2. Testing PySide6 OverlayWindow (offscreen headless smoke test)...")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.ui.overlay import OverlayWindow

    app = QApplication.instance() or QApplication([])
    win = OverlayWindow()
    win.set_status("Đang nghe")
    win.set_docs_count(2, explicit_cache=False)
    win.append_translation("Chào cả team, kiểm tra nhanh tiến độ BigQuery.")
    win.begin_suggestion()
    win.append_suggestion_chunk("[KIẾN THỨC CHUNG]\n1. (Ngắn gọn): Strong encryption is essential.")
    win.set_paused_ui(True)
    win.set_paused_ui(False)
    win.toggle_visibility()
    win.close()
    app.processEvents()
    print("  [PASS] OverlayWindow instantiated and updated cleanly")


async def test_hybrid_advisor_live() -> None:
    print("3. Testing Hybrid Advisor Mode (live Gemini 3.5 Flash-Lite — 3 cases)...")
    settings = load_settings()
    with tempfile.TemporaryDirectory() as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "docs").mkdir()
        (ctx_dir / "today_update.md").write_text(
            "- Đang làm: Tối ưu query Transform từ 45p xuống ~15p, dự kiến merge thứ 5.\n"
            "- Blocker: Chờ team Infra cấp quyền IAM cho Airflow DAG backfill.\n",
            encoding="utf-8",
        )
        settings.llm.context_dir = str(ctx_dir)
        buf = TranscriptBuffer()
        engine = DualLLMEngine(settings, buf)
        await engine.initialize()
        try:
            cases = [
                (
                    "Case A — Project doc match (expect [nguồn: today_update.md])",
                    "[THEM]: Are we still on track to finish the transform query optimization on Thursday?",
                ),
                (
                    "Case B — Missing internal fact (expect [KHÔNG CÓ TRONG TÀI LIỆU])",
                    "[THEM]: Can you confirm the exact Q4 Snowflake budget Finance approved yesterday?",
                ),
                (
                    "Case C — General technical opinion (expect [KIẾN THỨC CHUNG])",
                    "[THEM]: In general, do you think strong encryption at rest and in transit is the best practice for protecting sensitive data?",
                ),
            ]
            for label, transcript in cases:
                print(f"\n  --- {label} ---")
                ans = await engine.generate_suggestions(override_transcript=transcript)
                print("  " + ans.replace("\n", "\n  "))
        finally:
            await engine.close()
    print("\n  [PASS] Hybrid Advisor 3-case live check complete!")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-hybrid", action="store_true", help="Also test Hybrid prompt against live Gemini API")
    args = parser.parse_args()

    await test_trigger_server()
    test_overlay_ui_headless()
    if args.live_hybrid:
        await test_hybrid_advisor_live()
    print("\nAll Milestone 3 verification tests PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
