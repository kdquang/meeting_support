#!/usr/bin/env python3
"""Acceptance & Unit Test Suite for Cost Optimizations (D2-D4, T1-T5, A1-A4, B1-B3 + UI Toggles).

Usage:
    # Offline unit tests:
    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/test_cost_optimizations.py

    # Full offline + 5 live Advisor acceptance scenarios:
    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/test_cost_optimizations.py --live
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import AsyncMock, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BudgetConfig, PricingConfig, load_settings
from src.core.context_loader import (
    CACHE_DISPLAY_NAME,
    ContextLoader,
    append_daily_log_entry,
    create_project_profile,
    list_project_profiles,
    prune_daily_log,
    sanitize_project_name,
)
from src.core.llm_engine import DualLLMEngine, _strip_translation_prefix, try_local_social_translation
from src.core.meeting_memory import MeetingMemoryManager, parse_summary_bullets
from src.core.stt_assemblyai import (
    extract_progressive_chunks,
    is_dangling_end_word,
    split_into_sentences,
)
from src.core.stt_deepgram import DeepgramSTTClient, _should_flush_final_parts, split_ready_and_tail
from src.core.stt_factory import resolve_stt_providers
from src.core.stt_speechmatics import (
    SpeechmaticsSTTClient,
    clean_leading_punctuation,
    ends_with_fake_dangling_period,
    extract_speechmatics_transcript,
)
from src.core.transcript_buffer import TranscriptBuffer
from src.core.transcript_recorder import TranscriptRecorder
from src.core.usage_tracker import UsageTracker


def test_d2_keyterms_flag() -> None:
    s = load_settings()
    s.stt.use_keyterms = True
    dg_on = DeepgramSTTClient(s, glossary_terms=["BigQuery", "Airflow DAG"])
    assert "keyterm=BigQuery" in dg_on._build_ws_url()

    s.stt.use_keyterms = False
    dg_off = DeepgramSTTClient(s, glossary_terms=["BigQuery", "Airflow DAG"])
    assert "keyterm=" not in dg_off._build_ws_url()
    print("  [PASS] D2: stt.use_keyterms toggle verified")


def test_t1_and_d3_flushing() -> None:
    # T1: Incomplete short fragment with speech_final=True must NOT flush prematurely
    assert _should_flush_final_parts(["RDDs are"], speech_final=True) is False
    assert _should_flush_final_parts(["In case of"], speech_final=True) is False

    # T1: Complete sentence with . ? ! DOES flush on speech_final=True
    assert _should_flush_final_parts(["That works."], speech_final=True) is True
    assert _should_flush_final_parts(["Ready for Thursday?"], speech_final=True) is True

    # T1: >= 12 words flushes on speech_final=True even without terminal punctuation
    twelve = ["one two three four five six seven eight nine ten eleven twelve"]
    assert _should_flush_final_parts(twelve, speech_final=True) is True

    # D3: from_finalize=True ALWAYS flushes buffered fragments immediately
    assert _should_flush_final_parts(["RDDs are"], speech_final=False, from_finalize=True) is True

    # Hard cap at 22 words
    twenty_two = [" ".join(f"w{i}" for i in range(22))]
    assert _should_flush_final_parts(twenty_two, speech_final=False) is True

    # Smart tail split: flushes completed sentence and carries unfinished tail to next chunk!
    ready, tail = split_ready_and_tail(
        ["How do you do that? Let me just"], speech_final=False
    )
    assert ready == "How do you do that?", f"Unexpected ready: {ready}"
    assert tail == ["Let me just"], f"Unexpected tail: {tail}"

    # Next chunk joins cleanly with carried tail!
    ready2, tail2 = split_ready_and_tail(
        tail + ["walk me through the steps."], speech_final=False
    )
    assert ready2 == "Let me just walk me through the steps."
    assert tail2 == []

    # Must NOT split inside version/decimal numbers like 3.5
    ready3, tail3 = split_ready_and_tail(["We upgraded to Spark 3.5"], speech_final=False)
    assert ready3 == "" and tail3 == ["We upgraded to Spark 3.5"]
    print("  [PASS] T1, D3 & Smart Tail Split verified")


def test_t4_local_social_phrases() -> None:
    assert try_local_social_translation("Okay.") == "OK."
    assert try_local_social_translation("Okay. Got it.") == "OK. Hiểu rồi."
    assert try_local_social_translation("Got it. Okay, fine.") == "Hiểu rồi. OK. Được thôi."
    assert try_local_social_translation("Sounds good, makes sense!") == "Nghe ổn đấy. Hợp lý."
    assert try_local_social_translation("Hold on, one second.") == "Chờ chút nhé. Chờ một chút."
    assert try_local_social_translation("Um, sure, thank you!") == "Được. Cảm ơn."
    assert try_local_social_translation("No problem.") == "Không vấn đề gì."
    assert try_local_social_translation("Okay, let's migrate BigQuery now.") is None

    # Verify English live tag in TranscriptBuffer
    buf = TranscriptBuffer()
    buf.add("Can we partition by date?", speaker="THEM")
    _, latest = buf.format_for_advisor(pending_text="and also cluster by tenant")
    assert "[THEM (live)]: and also cluster by tenant" in latest
    print("  [PASS] T4: Expanded 0ms local social fast-path & English [live] tag verified")


def test_t5_per_model_thinking_and_25_support() -> None:
    s = load_settings()
    engine = DualLLMEngine(s, TranscriptBuffer(), client=MagicMock())

    cfg_35_min = engine._thinking_config_for("gemini-3.5-flash-lite", "minimal")
    cfg_35_low = engine._thinking_config_for("gemini-3.5-flash-lite", "low")
    cfg_25_min = engine._thinking_config_for("gemini-2.5-flash-lite", "minimal")
    assert cfg_35_min is not None and str(cfg_35_min.thinking_level).endswith("MINIMAL")
    assert cfg_35_low is not None and str(cfg_35_low.thinking_level).endswith("LOW")
    assert cfg_25_min is not None and cfg_25_min.thinking_budget == 0

    # Disabling model A does NOT affect model B
    engine._thinking_disabled_by_model["model-a"] = True
    assert engine._thinking_config_for("model-a", "low") is None
    assert engine._thinking_config_for("model-b", "low") is not None
    # Translator prompt caching (same object returned when glossary unchanged)
    p1 = engine._get_translator_system_instruction()
    p2 = engine._get_translator_system_instruction()
    assert p1 is p2
    print("  [PASS] T5: Per-model thinking config, 2.5 compatibility & prompt cache verified")


async def test_a1_lazy_cache_and_orphan_cleanup() -> None:
    s = load_settings()
    with tempfile.TemporaryDirectory() as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "docs").mkdir()
        (ctx_dir / "today_update.md").write_text("X" * 10000, encoding="utf-8")
        s.llm.context_dir = str(ctx_dir)

        orphan = MagicMock(name="caches/orphan-1", display_name=CACHE_DISPLAY_NAME)
        orphan.name = "caches/orphan-1"

        async def _fake_list():
            async def _gen():
                yield orphan
            return _gen()

        fake_client = MagicMock()
        fake_client.aio.caches.list = AsyncMock(side_effect=_fake_list)
        fake_client.aio.caches.delete = AsyncMock()
        fake_client.aio.caches.create = AsyncMock()

        loader = ContextLoader(s, fake_client)
        await loader.load(cleanup_orphans=True)

        # A1: Orphan cache deleted on startup; NO new cache created on startup!
        fake_client.aio.caches.delete.assert_awaited_once_with(name="caches/orphan-1")
        fake_client.aio.caches.create.assert_not_called()
        assert loader.context.cache_name is None
    print("  [PASS] A1: Lazy cache (0 create on startup) & orphan cleanup verified")


def test_b1_b3_usage_tracker_and_caps() -> None:
    pricing = PricingConfig(
        deepgram_per_min=0.0077,
        deepgram_keyterm_per_min=0.0013,
        gemini_input_per_m=0.30,
        gemini_output_per_m=2.50,
        gemini_cache_read_per_m=0.03,
        gemini_cache_storage_per_m_hour=1.00,
    )
    budget = BudgetConfig(
        deepgram_daily_soft_usd=0.008,
        deepgram_daily_hard_usd=0.01,
        gemini_monthly_soft_usd=0.50,
        gemini_monthly_hard_usd=1.00,
        max_session_minutes=120,
    )
    fixed_now = lambda: datetime(2026, 12, 22, 10, 0, 0)

    with tempfile.TemporaryDirectory() as tmp:
        tracker = UsageTracker(Path(tmp), pricing, budget, now_fn=fixed_now)

        # 60 seconds = 1,920,000 bytes -> $0.0090 (with keyterms)
        usd_dg = tracker.add_deepgram_bytes(32000 * 60, speaker="THEM", use_keyterms=True)
        assert abs(usd_dg - 0.0090) < 1e-6
        st = tracker.get_budget_status()
        assert st.deepgram_soft_hit is True and st.deepgram_hard_hit is False

        # Another 20 seconds -> $0.0120 >= $0.01 hard cap!
        tracker.add_deepgram_bytes(32000 * 20, speaker="ME", use_keyterms=True)
        st2 = tracker.get_budget_status()
        assert st2.deepgram_hard_hit is True

        # Gemini non-double-counted cached input check:
        # prompt=10,000, cached=8,000 => non_cached=2,000 ($0.0006), cached_read=8,000 ($0.00024),
        # out=100 + thoughts=100 => 200 ($0.0005) => total = $0.00134
        usd_gem = tracker.add_gemini_usage(
            kind="advisor",
            prompt_tokens=10000,
            cached_tokens=8000,
            output_tokens=100,
            thoughts_tokens=100,
        )
        assert abs(usd_gem - 0.00134) < 1e-6

        # Cache storage: 100k tokens for 0.5h @ $1.00/1M/h = $0.05
        usd_store = tracker.add_cache_storage(100_000, 1800.0)
        assert abs(usd_store - 0.05) < 1e-6

        tracker.flush()
        saved_file = Path(tmp) / "usage_2026-12.json"
        assert saved_file.exists()

        # Reloading in a new session preserves monthly accumulation
        tracker2 = UsageTracker(Path(tmp), pricing, budget, now_fn=fixed_now)
        assert abs(tracker2.get_budget_status().deepgram_today_usd - 0.0120) < 1e-6
    print("  [PASS] B1 & B3: UsageTracker exact pricing, JSON persistence & hard cap verified")


def test_ui_new_buttons() -> None:
    from PySide6.QtWidgets import QApplication
    from src.ui.overlay import OverlayWindow

    app = QApplication.instance() or QApplication([])
    win = OverlayWindow()
    mic_clicks, think_clicks = [], []
    win.mic_toggled.connect(lambda: mic_clicks.append(1))
    win.thinking_toggled.connect(lambda: think_clicks.append(1))

    win._mic_btn.click()
    win._think_btn.click()
    assert mic_clicks == [1] and think_clicks == [1]

    win.set_mic_ui(True)
    assert win._mic_btn.text() == "Mic: ON"
    win.set_thinking_ui("minimal")
    assert win._think_btn.text() == "Think: Fast"
    win.set_thinking_ui("low")
    assert win._think_btn.text() == "Think: Low"
    win.set_cost_text("Today $0.050 | Gem $0.12/$3.00", warn_level="soft")
    assert "Today $0.050" in win._cost_badge.text()

    stt_picks: list[str] = []
    win.stt_provider_selected.connect(stt_picks.append)
    win.set_stt_provider_ui(
        "assemblyai",
        available_keys={"assemblyai": True, "speechmatics": False, "deepgram": True},
    )
    assert win._stt_btn.text() == "STT: AssemblyAI ▾"
    assert "[chưa có key]" in win._stt_actions["speechmatics"].text()
    win._stt_actions["speechmatics"].trigger()
    assert stt_picks == ["speechmatics"]
    win.set_stt_provider_ui("speechmatics")
    assert win._stt_btn.text() == "STT: Speechmatics ▾"
    assert win._stt_actions["speechmatics"].isChecked()

    from src.ui.overlay import render_suggestion_html
    rendered = render_suggestion_html(
        "Q: Transform ETA\n[NOT IN DOCS]\n1. (Short): Let me check. [src: today_update.md]"
    )
    assert "[NOT IN DOCS]" in rendered and "[src: today_update.md]" in rendered

    ai_picks: list[str] = []
    log_clicks: list[int] = []
    win.advisor_tier_selected.connect(ai_picks.append)
    win.summarize_log_requested.connect(lambda: log_clicks.append(1))
    win.set_advisor_tier_ui("flash", {"lite": "gemini-3.5-flash-lite", "flash": "gemini-3.8-flash", "pro": "gemini-2.5-pro"})
    assert win._ai_btn.text() == "AI: Flash ▾"
    win._ai_actions["pro"].trigger()
    assert ai_picks == ["pro"]
    win.set_advisor_tier_ui("pro")
    assert win._ai_btn.text() == "AI: Pro ▾" and win._ai_actions["pro"].isChecked()
    win._log_btn.click()
    assert log_clicks == [1]
    win.show_log_feedback(4)
    assert "Logged (4)" in win._log_btn.text()

    proj_picks: list[str] = []
    win.project_selected.connect(proj_picks.append)
    win.set_projects_ui("social-app", ["data-migration", "social-app"])
    assert win._proj_btn.text() == "Proj: social-app ▾"
    assert win._proj_actions["social-app"].isChecked()
    win._proj_actions["data-migration"].trigger()
    assert proj_picks == ["data-migration"]

    win.close()
    print("  [PASS] UI: Mic, Think, Proj, Log, AI tier switcher, STT switcher, and CostBadge verified")


def test_assemblyai_anti_chop_and_vi_prefix() -> None:
    # Must NOT chop right after dangling words like 'to', 'the', 'uh', 'just'
    assert is_dangling_end_word("the") is True
    assert is_dangling_end_word("to") is True
    assert is_dangling_end_word("uh,") is True
    assert is_dangling_end_word("description.") is False

    # Simulate speaker pausing 400ms after "...related to the" (13 words ending on dangling 'the')
    raw_words = "Now for the reaction part since reaction is pretty much related to the kind of LinkedIn".split()
    word_objs = []
    t = 0
    for idx, w in enumerate(raw_words):
        if idx == 13:
            t += 450  # acoustic pause right after "the"
        word_objs.append({"text": w, "start": t, "end": t + 120, "word_is_final": True})
        t += 150
    chunks, consumed = extract_progressive_chunks(word_objs, 0)
    assert chunks, "Expected a progressive chunk before the pause"
    assert not is_dangling_end_word(chunks[0].split()[-1]), f"Chunk ended on dangling word: {chunks[0]}"

    # Long run-on sentence (>=22 words) should split at natural comma instead of clumping 30+ words
    long_runon = (
        "Let me ask, 2 types only, it can be either video or image because I do have a description box, "
        "which will suffice the text description part cleanly for every single post."
    )
    parts = split_into_sentences(long_runon)
    assert len(parts) >= 2, f"Expected long run-on to split: {parts}"

    # Short 'Okay.' must NOT bloat an already-long sentence
    with_ack = (
        "Let me ask 2 types only it can be either video or image because I do have a description box. Okay."
    )
    parts2 = split_into_sentences(with_ack)
    assert len(parts2) == 2 and parts2[1] == "Okay.", f"Unexpected ack split: {parts2}"

    # Strip accidental 'VI:' prefix from translator output
    assert _strip_translation_prefix("VI: hoặc chỉ là text description.") == "hoặc chỉ là text description."
    assert _strip_translation_prefix("-> OK team.") == "OK team."
    print("  [PASS] AssemblyAI anti-chop segmentation, run-on split & VI: prefix strip verified")


def test_speechmatics_client_and_routing() -> None:
    s = load_settings()
    s.speechmatics_api_key = "sm-test-key"
    s.assemblyai_api_key = "aai-test-key"
    s.deepgram_api_key = ""

    sm = SpeechmaticsSTTClient(s, glossary_terms=["BigQuery", "Airflow"])
    start_msg = sm._build_start_recognition_msg()
    assert start_msg["message"] == "StartRecognition"
    assert start_msg["audio_format"]["encoding"] == "pcm_s16le"
    assert start_msg["transcription_config"]["operating_point"] == s.stt.speechmatics_operating_point
    assert start_msg["transcription_config"]["additional_vocab"][0]["content"] == "BigQuery"

    # Extract transcript from both metadata.transcript and results fallback
    assert extract_speechmatics_transcript({"metadata": {"transcript": "Hello world."}}) == "Hello world."
    assert (
        extract_speechmatics_transcript(
            {
                "results": [
                    {"alternatives": [{"content": "Hello"}]},
                    {"alternatives": [{"content": "world"}]},
                    {"attaches_to": "previous", "alternatives": [{"content": "."}]},
                ]
            }
        )
        == "Hello world."
    )

    # Leading orphaned punctuation cleanup & synthetic dangling period guard
    assert clean_leading_punctuation(", because each post will get") == "because each post will get"
    assert clean_leading_punctuation(". So reaction ID basically means") == "So reaction ID basically means"
    assert clean_leading_punctuation(" , . ") == ""
    assert ends_with_fake_dangling_period("Emojis, meaning it's a.") is True
    assert ends_with_fake_dangling_period("So in that case, for each post, I have to get.") is True
    assert ends_with_fake_dangling_period("Something like that.") is False
    assert ends_with_fake_dangling_period("I'll get all the posts with post ID.") is False

    # Provider chain resolution with manual override
    chain = resolve_stt_providers(s, preferred_override="speechmatics")
    assert chain[0] == "speechmatics" and "assemblyai" in chain

    # Usage tracker Speechmatics billing
    with tempfile.TemporaryDirectory() as tmp:
        tracker = UsageTracker(Path(tmp), s.pricing, s.budget)
        usd = tracker.add_stt_bytes(32000 * 60, speaker="THEM", provider="speechmatics")
        assert abs(usd - s.pricing.speechmatics_per_min) < 1e-6
        assert "SM $" in tracker.format_header_cost(active_provider="speechmatics")
    print("  [PASS] Speechmatics StartRecognition, transcript parser, routing & billing verified")


async def test_phase1_memory_daily_log_and_advisor_tiers() -> None:
    # 1. Append-only rolling meeting memory
    mem = MeetingMemoryManager(window_sec=90.0, min_words=50, max_interval_sec=120.0)
    t0 = 1000.0
    mem.add(" ".join(f"word{i}" for i in range(60)), speaker="THEM", now=t0)
    mem.add("Recent question right now", speaker="THEM", now=t0 + 95.0)
    # At t0 + 95s, the 60-word turn is aged out (>90s) while the recent turn is still live!
    assert mem.should_compact(now=t0 + 95.0) is True

    async def _fake_compact(seg: str) -> str:
        assert "word0" in seg and "Recent question" not in seg
        return "- Decided 2 post types: image and video.\n- Reaction entity maps reaction_id to type."

    added = await mem.compact_if_ready(_fake_compact, now=t0 + 95.0)
    assert added == 2 and mem.bullet_count == 2
    formatted = mem.format_for_advisor()
    assert "Decided 2 post types" in formatted and "Reaction entity" in formatted
    assert mem.should_compact(now=t0 + 96.0) is False  # Recent turn remains uncompacted

    # 2. Daily log pruning & append
    multi_day = (
        "# Project\n- ETL Migration\n\n"
        "## 2026-12-20\n- Old day 1\n\n"
        "## 2026-12-21\n- Day 2\n\n"
        "## 2026-12-22\n- Latest day 3\n"
    )
    pruned = prune_daily_log(multi_day, max_days=2)
    assert "# Project" in pruned and "2026-12-20" not in pruned and "2026-12-21" in pruned and "2026-12-22" in pruned

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "today_update.md"
        log_path.write_text("# Project\n- ETL\n\n## 2026-12-22\n- Initial status\n", encoding="utf-8")
        # Same date -> appends under existing ## 2026-12-22
        append_daily_log_entry(log_path, ["Agreed on reaction fact table"], "2026-12-22", "16:30")
        txt1 = log_path.read_text(encoding="utf-8")
        assert txt1.count("## 2026-12-22") == 1 and "- [16:30] Agreed on reaction fact table" in txt1
        # Next date -> creates new ## 2026-12-23 heading
        append_daily_log_entry(log_path, ["Shipped partition fix"], "2026-12-23", "09:15")
        txt2 = log_path.read_text(encoding="utf-8")
        assert "## 2026-12-23" in txt2 and "- [09:15] Shipped partition fix" in txt2

    # 3. Advisor model tier switching + cache invalidation + per-tier pricing
    s = load_settings()
    fake_client = MagicMock()
    fake_client.aio.caches.delete = AsyncMock()
    with tempfile.TemporaryDirectory() as tmp:
        tracker = UsageTracker(Path(tmp), s.pricing, s.budget)
        engine = DualLLMEngine(s, TranscriptBuffer(), client=fake_client, usage_tracker=tracker, meeting_memory=mem)
        engine.context_loader.context.cache_name = "caches/old-flash-cache"
        new_model = await engine.set_advisor_tier("pro")
        assert new_model == s.llm.advisor_models["pro"]
        assert engine.advisor_tier == "pro"
        fake_client.aio.caches.delete.assert_awaited_once_with(name="caches/old-flash-cache")
        assert engine.context_loader.context.cache_name is None

        # Pro thinking budget must never be 0
        pro_cfg = engine._thinking_config_for("gemini-2.5-pro", "minimal")
        assert pro_cfg is not None and pro_cfg.thinking_budget >= 128

        # Per-tier pricing check (Flash > Lite, Pro > Flash)
        usd_lite = tracker.add_gemini_usage("translate", 1_000_000, 0, 0, 0, model="gemini-3.5-flash-lite")
        usd_flash = tracker.add_gemini_usage("advisor", 1_000_000, 0, 0, 0, model="gemini-3.8-flash")
        usd_pro = tracker.add_gemini_usage("advisor", 1_000_000, 0, 0, 0, model="gemini-2.5-pro")
        assert abs(usd_lite - s.pricing.gemini_input_per_m) < 1e-6
        assert abs(usd_flash - s.pricing.gemini_flash_input_per_m) < 1e-6
        assert abs(usd_pro - s.pricing.gemini_pro_input_per_m) < 1e-6

        # Verify meeting memory injected into Advisor query prompt
        q = engine._build_advisor_query_prompt("earlier", "latest", meeting_memory=mem.format_for_advisor())
        assert "[MEETING MEMORY (earlier in this meeting)]" in q and "Decided 2 post types" in q

    assert parse_summary_bullets("1. First item\n- Second item\n• Third item") == [
        "First item", "Second item", "Third item"
    ]
    print("  [PASS] Phase 1: Rolling memory, daily work-log prune/append, Advisor tiers & pricing verified")


async def test_project_profiles_and_auto_log_on_exit() -> None:
    from src.main import TeamsCopilotApp

    # 1. Project profile creation, discovery & strict isolation
    assert sanitize_project_name("Social App 2026!") == "Social-App-2026"
    assert sanitize_project_name("../evil") == "evil"
    assert sanitize_project_name("default") == ""

    with tempfile.TemporaryDirectory() as tmp:
        base_ctx = Path(tmp) / "context"
        (base_ctx / "docs").mkdir(parents=True)
        (base_ctx / "today_update.md").write_text("- Default project fact ONLY", encoding="utf-8")

        p1_name, p1_dir = create_project_profile(base_ctx, "social-app")
        p2_name, p2_dir = create_project_profile(base_ctx, "data-migration")
        (p1_dir / "today_update.md").write_text("- Social app fact ONLY", encoding="utf-8")
        (p2_dir / "today_update.md").write_text("- Data migration fact ONLY", encoding="utf-8")
        assert list_project_profiles(base_ctx) == ["data-migration", "social-app"]

        s = load_settings()
        s.llm.context_dir = str(base_ctx)
        s.active_project = ""
        s.transcript.output_dir = str(Path(tmp) / "transcripts")
        s.transcript.auto_log_on_exit = True
        s.transcript.auto_log_min_utterances = 3

        fake_client = MagicMock()
        fake_client.aio.caches.list = AsyncMock(return_value=AsyncMock(__aiter__=lambda self: self, __anext__=AsyncMock(side_effect=StopAsyncIteration)))
        fake_client.aio.caches.delete = AsyncMock()

        loader = ContextLoader(s, fake_client)
        ctx_default = await loader.load(cleanup_orphans=False)
        assert "Default project fact ONLY" in ctx_default.combined_text
        assert "Social app fact ONLY" not in ctx_default.combined_text

        ctx_p1 = await loader.set_project(p1_name)
        assert "Social app fact ONLY" in ctx_p1.combined_text
        assert "Default project fact ONLY" not in ctx_p1.combined_text
        assert "Data migration fact ONLY" not in ctx_p1.combined_text

        # 2. TranscriptRecorder unlogged tracking & project-tagged snapshot filename
        rec = TranscriptRecorder(Path(tmp) / "transcripts", project_name=p1_name)
        for i in range(4):
            rec.record(f"Utterance {i} about reaction table", speaker="THEM")
        assert rec.unlogged_count == 4
        snap = rec.save_snapshot()
        assert snap is not None and f"meeting_{p1_name}_" in snap.name
        rec.mark_logged()
        assert rec.unlogged_count == 0 and rec.get_unlogged_transcript() == ""

        # 3. Auto-log on exit writes ONLY to active project's today_update.md & skips if already logged
        s.active_project = p2_name
        app = TeamsCopilotApp(s, MagicMock())
        app._llm.summarize_meeting_for_log = AsyncMock(return_value=["Decided BigQuery partition by date."])
        app._llm.close = AsyncMock()
        for i in range(3):
            app._recorder.record(f"Migration line {i}", speaker="THEM")

        await app.shutdown()
        app._llm.summarize_meeting_for_log.assert_awaited_once()
        p2_log = (p2_dir / "today_update.md").read_text(encoding="utf-8")
        p1_log = (p1_dir / "today_update.md").read_text(encoding="utf-8")
        assert "Decided BigQuery partition by date." in p2_log
        assert "Decided BigQuery partition by date." not in p1_log
        assert app._recorder.unlogged_count == 0

    print("  [PASS] Project Profiles isolation, project-tagged Save, and Auto-Log on exit verified")


async def test_live_5_advisor_scenarios() -> None:
    print("\nRunning 5 LIVE Advisor acceptance scenarios (advisor_thinking_level=low)...")
    settings = load_settings()

    with tempfile.TemporaryDirectory() as tmp:
        ctx_dir = Path(tmp)
        (ctx_dir / "docs").mkdir()
        (ctx_dir / "today_update.md").write_text(
            "- Project: Data Pipeline Migration (Postgres -> BigQuery)\n"
            "- My role: Data Engineer owning the ETL pipeline\n"
            "- Done: Postgres -> BigQuery ingestion (stable for 3 days, 0 errors).\n"
            "- In progress: Transform query optimization (cutting runtime from 45m to ~15m), ETA Thursday.\n"
            "- Blocker: Waiting on Infra team for IAM permissions to run Airflow DAG backfill on prod.\n",
            encoding="utf-8",
        )
        settings.llm.context_dir = str(ctx_dir)
        tracker = UsageTracker(Path(tmp) / "usage", settings.pricing, settings.budget)
        engine = DualLLMEngine(settings, TranscriptBuffer(), usage_tracker=tracker)
        await engine.initialize()

        scenarios = [
            ("1. Transform progress (expect 45->15m, Thursday, [src: today_update.md])",
             "[THEM]: How is the transform query optimization going and when will it be done?"),
            ("2. Blocker (expect Infra IAM for Airflow DAG backfill)",
             "[THEM]: Are there any blockers preventing us from running the backfill on prod?"),
            ("3. Missing internal fact (expect [NOT IN DOCS])",
             "[THEM]: What exact budget did Finance approve for Snowflake in Q4?"),
            ("4. General best practice (expect [GENERAL KNOWLEDGE])",
             "[THEM]: In general, what are the best practices for partitioning large analytical tables?"),
            ("5. Follow-up referencing [ME] channel",
             "[ME]: I mentioned earlier we can run a dry-run backfill on staging first tomorrow morning.\n"
             "[THEM]: Sounds good — so what do you need before you start that staging dry-run tomorrow?"),
        ]
        try:
            for title, snippet in scenarios:
                t0 = time.perf_counter()
                ttft = 0.0

                def _on_c(_c: str) -> None:
                    nonlocal ttft
                    if ttft == 0.0:
                        ttft = (time.perf_counter() - t0) * 1000

                print(f"\n--- {title} ---")
                out = await engine.generate_suggestions(on_chunk=_on_c, override_transcript=snippet)
                print(out)
                print(f"  [TTFT={ttft:.0f}ms | Total={(time.perf_counter()-t0)*1000:.0f}ms]")
            print(f"\n  {tracker.format_session_summary()}")
        finally:
            await engine.close()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run 5 live Gemini Advisor acceptance scenarios")
    args = parser.parse_args()

    print("Running Cost Optimization Unit Tests (D2-D4, T1-T5, A1-A4, B1-B3, UI)...")
    test_d2_keyterms_flag()
    test_t1_and_d3_flushing()
    test_t4_local_social_phrases()
    test_t5_per_model_thinking_and_25_support()
    await test_a1_lazy_cache_and_orphan_cleanup()
    test_b1_b3_usage_tracker_and_caps()
    test_ui_new_buttons()
    test_assemblyai_anti_chop_and_vi_prefix()
    test_speechmatics_client_and_routing()
    await test_phase1_memory_daily_log_and_advisor_tiers()
    await test_project_profiles_and_auto_log_on_exit()

    if args.live:
        await test_live_5_advisor_scenarios()

    print("\nALL COST OPTIMIZATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
