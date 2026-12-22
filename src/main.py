"""Teams Copilot main entry point: PySide6 + qasync + Audio + Deepgram STT + Dual LLM + Usage Guardrails."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import logging
import signal
import sys
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import qasync

from src.audio.base import AudioChunk, BaseAudioCapturer, SpeakerLabel
from src.audio.factory import create_speaker_capturer
from src.config import EnvSecrets, Settings, load_settings
from src.core.context_loader import (
    append_daily_log_entry,
    create_project_profile,
    list_project_profiles,
    sanitize_project_name,
)
from src.core.llm_engine import ADVISOR_TIERS, AdvisorTierName, DualLLMEngine
from src.core.meeting_memory import MeetingMemoryManager
from src.core.stt_factory import (
    ALL_STT_PROVIDERS,
    FailoverSTTClient,
    STT_PROVIDER_LABELS,
    STTProviderName,
    get_provider_key_env_name,
    has_provider_key,
)
from src.core.transcript_buffer import TranscriptBuffer
from src.core.transcript_recorder import TranscriptRecorder
from src.core.trigger_server import TriggerServer
from src.core.usage_tracker import UsageTracker
from src.ui.overlay import OverlayWindow
from src.ui.tray import CopilotSystemTray
from src.ui.windows_hotkeys import WindowsHotkeyManager

logger = logging.getLogger("teams_copilot")


class TeamsCopilotApp:
    """Coordinates UI, Audio capture (THEM + live-toggleable ME), STT, Dual LLM, UsageTracker & Triggers."""

    def __init__(
        self,
        settings: Settings,
        overlay: OverlayWindow,
        tray: CopilotSystemTray | None = None,
    ) -> None:
        self._settings = settings
        self._overlay = overlay
        self._tray = tray
        self._transcript_buffer = TranscriptBuffer(window_sec=settings.llm.transcript_window_sec)
        self._meeting_memory = MeetingMemoryManager(
            window_sec=settings.llm.transcript_window_sec,
            min_words=settings.llm.memory_compact_min_words,
            max_interval_sec=settings.llm.memory_compact_interval_sec,
        )
        self._recorder = TranscriptRecorder(
            output_dir=settings.transcript_dir,
            project_name=settings.active_project,
        )
        self._usage = UsageTracker(
            usage_dir=settings.usage_dir,
            pricing=settings.pricing,
            budget=settings.budget,
        )
        self._llm = DualLLMEngine(
            settings,
            self._transcript_buffer,
            usage_tracker=self._usage,
            meeting_memory=self._meeting_memory,
        )

        self._capturers: dict[SpeakerLabel, BaseAudioCapturer] = {}
        self._audio_queues: dict[SpeakerLabel, asyncio.Queue[AudioChunk]] = {}
        self._stt_clients: dict[SpeakerLabel, FailoverSTTClient] = {}

        self._paused = False
        self._mic_enabled = False
        self._mic_lock = asyncio.Lock()
        self._pause_lock = asyncio.Lock()
        self._stt_switch_lock = asyncio.Lock()
        self._log_lock = asyncio.Lock()
        self._project_lock = asyncio.Lock()
        self._selected_stt_provider: STTProviderName | None = None
        self._budget_override_active = False
        self._translation_budget_blocked = False
        self._last_suggest_ts = 0.0
        self._active_suggest_task: asyncio.Task | None = None
        self._suggest_seq: int = 0

        self._trigger_server: TriggerServer | None = None
        self._win_hotkeys: WindowsHotkeyManager | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task] = set()
        self._shutdown_done = False

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _start_speaker_pipeline(self, speaker: SpeakerLabel) -> None:
        if speaker in self._capturers:
            return
        ctx = self._llm.context_loader.context
        queue: asyncio.Queue[AudioChunk] = asyncio.Queue(
            maxsize=self._settings.audio.queue_maxsize
        )
        capturer = create_speaker_capturer(self._settings.audio, speaker)
        if self._paused:
            capturer.pause()
        await capturer.start(queue)

        stt_client = FailoverSTTClient(
            settings=self._settings,
            glossary_terms=ctx.glossary_terms,
            speaker=speaker,
            on_utterance=lambda text, spk: self._spawn(self._handle_utterance(text, spk)),
            on_interim=self._handle_interim if speaker == "THEM" else None,
            on_status=self._handle_stt_status if speaker == "THEM" else None,
            on_audio_bytes=self._handle_audio_bytes,
            on_provider_changed=self._handle_stt_provider_changed if speaker == "THEM" else None,
            provider_override=self._selected_stt_provider,
        )
        if not self._paused:
            await stt_client.start(queue)
        else:
            # Keep WebSocket closed while paused to prevent idle STT billing/timeouts
            if speaker == "THEM":
                self._handle_stt_provider_changed(stt_client.active_provider)

        self._audio_queues[speaker] = queue
        self._capturers[speaker] = capturer
        self._stt_clients[speaker] = stt_client

    async def _stop_speaker_pipeline(self, speaker: SpeakerLabel) -> None:
        stt = self._stt_clients.pop(speaker, None)
        if stt is not None:
            await stt.stop()
        cap = self._capturers.pop(speaker, None)
        if cap is not None:
            await cap.stop()
        self._audio_queues.pop(speaker, None)

    async def start(self) -> None:
        if self._tray is not None:
            self._overlay.status_changed.connect(self._tray.set_status)
        self._overlay.set_status("Đang nạp tài liệu...", color="#F59E0B")
        await self._llm.initialize(background_orphan_cleanup=True)
        ctx = self._llm.context_loader.context
        self._overlay.set_docs_count(
            ctx.doc_count,
            explicit_cache=ctx.explicit_cache_used,
            est_tokens=ctx.est_tokens,
        )
        self._overlay.set_thinking_ui(self._llm.advisor_thinking_level)
        self._overlay.set_advisor_tier_ui(
            self._llm.advisor_tier,
            model_map=self._settings.llm.advisor_models,
        )
        self._refresh_projects_ui()
        self._overlay.set_mic_ui(False)
        self._refresh_budget_ui()

        # Wire UI button signals (try_trigger_suggestion is sync & spawns its own managed task)
        self._overlay.suggest_requested.connect(self.try_trigger_suggestion)
        self._overlay.hint_submitted.connect(
            lambda hint: self.try_trigger_suggestion(user_hint=hint, bypass_debounce=bool(hint))
        )
        self._overlay.pause_toggled.connect(self.toggle_pause)
        self._overlay.reload_requested.connect(lambda: self._spawn(self.reload_context()))
        self._overlay.save_requested.connect(self.save_transcript)
        self._overlay.summarize_log_requested.connect(
            lambda: self._spawn(self.summarize_and_log_meeting())
        )
        self._overlay.mic_toggled.connect(lambda: self._spawn(self.toggle_mic()))
        self._overlay.thinking_toggled.connect(self.toggle_thinking)
        self._overlay.advisor_tier_selected.connect(
            lambda tier: self._spawn(self.switch_advisor_tier(tier))
        )
        self._overlay.project_selected.connect(
            lambda proj: self._spawn(self.switch_project(proj))
        )
        self._overlay.project_create_requested.connect(
            lambda name: self._spawn(self.create_and_switch_project(name))
        )
        self._overlay.stt_provider_selected.connect(
            lambda provider: self._spawn(self.switch_stt_provider(provider))
        )

        if self._tray is not None:
            self._tray.set_advisor_tier(self._llm.advisor_tier)
            self._tray.toggle_visibility_requested.connect(self._overlay.toggle_visibility)
            self._tray.suggest_requested.connect(self.try_trigger_suggestion)
            self._tray.pause_toggled.connect(self.toggle_pause)
            self._tray.mic_toggled.connect(lambda: self._spawn(self.toggle_mic()))
            self._tray.stt_provider_selected.connect(
                lambda provider: self._spawn(self.switch_stt_provider(provider))
            )
            self._tray.advisor_tier_selected.connect(
                lambda tier: self._spawn(self.switch_advisor_tier(tier))
            )
            self._tray.project_selected.connect(
                lambda proj: self._spawn(self.switch_project(proj))
            )
            self._tray.summarize_log_requested.connect(
                lambda: self._spawn(self.summarize_and_log_meeting())
            )
            self._tray.save_requested.connect(self.save_transcript)
            self._tray.reload_requested.connect(lambda: self._spawn(self.reload_context()))

        # Register native Windows global hotkeys (automatic no-op on Linux/macOS)
        self._win_hotkeys = WindowsHotkeyManager(
            on_suggest=self.try_trigger_suggestion,
            on_toggle_hide=self._overlay.toggle_visibility,
            on_toggle_pause=self.toggle_pause,
            on_save=self.save_transcript,
        )
        self._win_hotkeys.register()

        # Start Local HTTP Trigger Server (A4: shares single debounce via try_trigger_suggestion)
        self._trigger_server = TriggerServer(
            config=self._settings.app,
            on_suggest=self.try_trigger_suggestion,
            on_toggle_hide=self._overlay.toggle_visibility,
            on_toggle_pause=self.toggle_pause,
            on_reload_context=self.reload_context,
            on_save_transcript=self.save_transcript,
        )
        await self._trigger_server.start()

        # Always start system loopback (THEM); optionally start mic (ME) if enabled in config.yaml
        await self._start_speaker_pipeline("THEM")
        if self._settings.audio.capture_mic:
            await self.toggle_mic()

        # Warm up Gemini HTTP/2 + TLS in background
        self._spawn(self._llm.warmup())

        # Start periodic cost persistence & budget guardrails watchdog (B2/B3)
        self._watchdog_task = asyncio.create_task(
            self._budget_watchdog_loop(), name="budget-watchdog"
        )
        logger.info("Teams Copilot started successfully")

    def _handle_audio_bytes(
        self,
        num_bytes: int,
        speaker: SpeakerLabel,
        provider: STTProviderName = "deepgram",
    ) -> None:
        self._usage.add_stt_bytes(
            num_bytes=num_bytes,
            speaker=speaker,
            provider=provider,
            use_keyterms=self._settings.stt.use_keyterms,
        )

    def _handle_interim(self, text: str, speaker: str) -> None:
        if self._paused or speaker != "THEM":
            return
        self._overlay.set_interim_text(text)

    def _handle_stt_status(self, status: str) -> None:
        if self._paused:
            return
        if "Lỗi" in status:
            self._overlay.set_status(status, color="#EF4444")
            return
        st = self._usage.get_budget_status()
        if (
            st.deepgram_soft_hit
            or st.assemblyai_soft_hit
            or st.speechmatics_soft_hit
            or st.gemini_soft_hit
        ):
            self._overlay.set_status(status, color="#F59E0B")
        else:
            color = "#10B981" if "Đang nghe" in status else "#F59E0B"
            self._overlay.set_status(status, color=color)

    def _provider_key_availability(self) -> dict[str, bool]:
        return {p: has_provider_key(self._settings, p) for p in ALL_STT_PROVIDERS}

    def _handle_stt_provider_changed(self, provider: STTProviderName) -> None:
        self._overlay.set_stt_provider_ui(provider, available_keys=self._provider_key_availability())
        if self._tray is not None:
            self._tray.set_stt_provider(provider)
        self._refresh_budget_ui()

    async def switch_stt_provider(self, provider: str) -> None:
        """Live-switch active STT model (AssemblyAI / Speechmatics / Deepgram) from the UI."""
        if provider not in ALL_STT_PROVIDERS:
            return
        target: STTProviderName = provider  # type: ignore[assignment]
        async with self._stt_switch_lock:
            them_stt = self._stt_clients.get("THEM")
            current = them_stt.active_provider if them_stt is not None else self._selected_stt_provider
            if not has_provider_key(self._settings, target):
                # Hot-reload .env secrets in case the user just pasted a new key without restarting
                try:
                    fresh = EnvSecrets()
                    self._settings.deepgram_api_key = fresh.deepgram_api_key.strip()
                    self._settings.assemblyai_api_key = fresh.assemblyai_api_key.strip()
                    self._settings.speechmatics_api_key = fresh.speechmatics_api_key.strip()
                except Exception:
                    pass
            if not has_provider_key(self._settings, target):
                env_name = get_provider_key_env_name(target)
                self._overlay.set_status(f"Thiếu {env_name} trong .env", color="#EF4444")
                if current is not None:
                    self._overlay.set_stt_provider_ui(
                        current, available_keys=self._provider_key_availability()
                    )
                    if self._tray is not None:
                        self._tray.set_stt_provider(current)
                return

            if current == target and self._selected_stt_provider == target:
                self._overlay.set_stt_provider_ui(
                    target, available_keys=self._provider_key_availability()
                )
                return

            self._selected_stt_provider = target
            self._overlay.clear_interim_text()
            self._overlay.set_stt_provider_ui(target, available_keys=self._provider_key_availability())
            if self._tray is not None:
                self._tray.set_stt_provider(target)

            try:
                for stt in list(self._stt_clients.values()):
                    await stt.switch_provider(target)
                self._refresh_budget_ui()
                logger.info("Switched active STT provider to %s", STT_PROVIDER_LABELS[target])
            except Exception as exc:
                logger.error("Failed switching STT provider to %s: %s", target, exc)
                self._overlay.set_status(f"Lỗi chuyển {STT_PROVIDER_LABELS[target]}", color="#EF4444")

    async def _maybe_compact_memory(self) -> None:
        if self._translation_budget_blocked or not self._meeting_memory.should_compact():
            return
        added = await self._meeting_memory.compact_if_ready(self._llm.compact_meeting_segment)
        if added > 0:
            self._refresh_budget_ui()

    async def _handle_utterance(self, text: str, speaker: str) -> None:
        self._transcript_buffer.add(text, speaker=speaker)  # type: ignore[arg-type]
        self._meeting_memory.add(text, speaker=speaker)  # type: ignore[arg-type]
        self._recorder.record(text, speaker=speaker)  # type: ignore[arg-type]
        if self._meeting_memory.should_compact():
            self._spawn(self._maybe_compact_memory())
        if speaker == "ME":
            # Own speech is recorded for 2-way suggestion context & Save; no need to translate
            return

        if self._translation_budget_blocked:
            self._overlay.set_interim_text(text)
            return

        self._overlay.set_interim_text(text)

        def _on_vi_start() -> None:
            self._overlay.clear_interim_text()
            self._overlay.begin_translation_line(speaker=speaker, source_en=text)

        try:
            await self._llm.translate_utterance(
                text,
                on_start=_on_vi_start,
                on_chunk=self._overlay.append_translation_chunk,
            )
            self._refresh_budget_ui()
        except Exception as exc:
            logger.warning("Translation failed: %s", exc)

    def try_trigger_suggestion(
        self,
        user_hint: str = "",
        bypass_debounce: bool = False,
    ) -> bool:
        """Single-source-of-truth debounce & stale-task cancellation for Suggest (A4)."""
        effective_hint = user_hint.strip() or self._overlay.consume_hint_text()
        now = time.monotonic()
        if (
            not bypass_debounce
            and not effective_hint
            and self._last_suggest_ts > 0.0
            and (now - self._last_suggest_ts) < self._settings.app.suggest_debounce_sec
        ):
            return False
        self._last_suggest_ts = now

        # Cancel any stale in-flight suggestion so chunks never interleave in UI
        self._suggest_seq += 1
        my_seq = self._suggest_seq
        prev_task = self._active_suggest_task
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        task = self._spawn(
            self._run_suggestion(my_seq=my_seq, user_hint=effective_hint, prev_task=prev_task)
        )
        self._active_suggest_task = task
        return True

    async def _run_suggestion(
        self,
        my_seq: int,
        user_hint: str = "",
        prev_task: asyncio.Task | None = None,
    ) -> None:
        if prev_task is not None and not prev_task.done():
            try:
                await prev_task
            except (asyncio.CancelledError, Exception):
                pass

        if my_seq != self._suggest_seq:
            return

        them_stt = self._stt_clients.get("THEM")
        pending_them = "" if (self._paused or them_stt is None) else them_stt.pending_text

        self._overlay.begin_suggestion(hint=user_hint)
        meta_holder: dict = {}

        def _on_chunk(chunk: str) -> None:
            if my_seq == self._suggest_seq:
                self._overlay.append_suggestion_chunk(chunk)

        def _on_meta(meta: dict) -> None:
            meta_holder.update(meta)

        try:
            await self._llm.generate_suggestions(
                on_chunk=_on_chunk,
                pending_utterance=pending_them,
                user_hint=user_hint,
                on_meta=_on_meta,
            )
            if my_seq != self._suggest_seq:
                return

            meta_text = ""
            if meta_holder:
                sec = float(meta_holder.get("total_ms", 0.0)) / 1000.0
                tier_lbl = str(meta_holder.get("tier", self._llm.advisor_tier)).capitalize()
                lvl = "Low" if meta_holder.get("level") == "low" else "Fast"
                parts = [f"{sec:.1f}s", tier_lbl, lvl]
                mem_cnt = int(meta_holder.get("memory_bullets", 0) or 0)
                if mem_cnt > 0:
                    parts.append(f"Mem:{mem_cnt}")
                if meta_holder.get("explicit_cache"):
                    parts.append("Cached")
                if meta_holder.get("reloaded"):
                    parts.append("Reloaded")
                meta_text = " • ".join(parts)

            self._overlay.finish_suggestion(meta_text=meta_text)
            ctx = self._llm.context_loader.context
            self._overlay.set_docs_count(
                ctx.doc_count,
                explicit_cache=ctx.explicit_cache_used,
                est_tokens=ctx.est_tokens,
            )
            self._refresh_budget_ui()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if my_seq == self._suggest_seq:
                logger.error("Suggestion failed: %s", exc)
                self._overlay.set_suggestion_error(str(exc))

    async def toggle_mic(self) -> None:
        """Dynamically enable/disable local microphone capture (channel ME) from the UI header."""
        async with self._mic_lock:
            if self._mic_enabled:
                await self._stop_speaker_pipeline("ME")
                self._mic_enabled = False
                self._overlay.set_mic_ui(False)
                if self._tray is not None:
                    self._tray.set_mic(False)
                logger.info("Microphone capture (ME) disabled")
            else:
                try:
                    await self._start_speaker_pipeline("ME")
                    self._mic_enabled = True
                    self._overlay.set_mic_ui(True)
                    if self._tray is not None:
                        self._tray.set_mic(True)
                    logger.info("Microphone capture (ME) enabled")
                except Exception as exc:
                    logger.error("Failed enabling microphone capture: %s", exc)
                    self._overlay.set_status("Lỗi bật Mic", color="#EF4444")

    def toggle_thinking(self) -> None:
        """Switch Advisor thinking level between 'low' and 'minimal' from the UI header."""
        new_level = self._llm.toggle_advisor_thinking_level()
        self._overlay.set_thinking_ui(new_level)

    async def switch_advisor_tier(self, tier: str) -> None:
        """Live-switch Advisor Gemini tier ('lite' | 'flash' | 'pro') from Overlay or Tray."""
        if tier not in ADVISOR_TIERS:
            return
        target: AdvisorTierName = tier  # type: ignore[assignment]
        try:
            model_name = await self._llm.set_advisor_tier(target)
            self._overlay.set_advisor_tier_ui(target, model_map=self._settings.llm.advisor_models)
            if self._tray is not None:
                self._tray.set_advisor_tier(target)
            ctx = self._llm.context_loader.context
            self._overlay.set_docs_count(
                ctx.doc_count,
                explicit_cache=ctx.explicit_cache_used,
                est_tokens=ctx.est_tokens,
            )
            logger.info("UI switched Advisor model -> %s (%s)", target, model_name)
        except Exception as exc:
            logger.error("Failed switching Advisor tier to %s: %s", tier, exc)
            self._overlay.set_status("Lỗi chuyển model AI", color="#EF4444")

    def _refresh_projects_ui(self) -> None:
        projects = list_project_profiles(self._settings.base_context_path)
        active = self._settings.active_project.strip()
        if active and active not in projects:
            projects = sorted(projects + [active])
        self._overlay.set_projects_ui(active, projects)
        if self._tray is not None:
            self._tray.set_projects(active, projects)

    async def switch_project(self, project_name: str) -> None:
        """Switch active project profile so Advisor & Log use ONLY that project's context folder."""
        target = project_name.strip()
        async with self._project_lock:
            label = target or "Default"
            self._overlay.set_status(f"Đang nạp dự án {label}...", color="#38BDF8")
            try:
                ctx = await self._llm.context_loader.set_project(target)
                self._recorder.set_project(target)
                self._refresh_projects_ui()
                self._overlay.set_docs_count(
                    ctx.doc_count,
                    explicit_cache=ctx.explicit_cache_used,
                    est_tokens=ctx.est_tokens,
                )
                self._overlay.set_paused_ui(self._paused)
                logger.info(
                    "Switched active project -> %s (%d docs, ~%d tokens)",
                    label,
                    ctx.doc_count,
                    ctx.est_tokens,
                )
            except Exception as exc:
                logger.error("Failed switching project to %s: %s", label, exc)
                self._overlay.set_status("Lỗi chuyển dự án", color="#EF4444")

    async def create_and_switch_project(self, raw_name: str) -> None:
        """Create a new isolated project folder under context/projects/ and switch to it."""
        try:
            proj_name, proj_dir = create_project_profile(
                self._settings.base_context_path, raw_name
            )
        except ValueError as exc:
            self._overlay.set_status(str(exc), color="#EF4444")
            return
        logger.info("Created new project profile '%s' -> %s", proj_name, proj_dir)
        await self.switch_project(proj_name)

    async def summarize_and_log_meeting(self, auto_on_exit: bool = False) -> int:
        """Summarize unlogged utterances and append concise bullets to active project's today_update.md."""
        async with self._log_lock:
            if auto_on_exit:
                min_lines = self._settings.transcript.auto_log_min_utterances
                if self._recorder.unlogged_count < min_lines:
                    logger.debug(
                        "Skipping auto-log on exit (%d < %d unlogged utterances)",
                        self._recorder.unlogged_count,
                        min_lines,
                    )
                    return 0

            transcript = self._recorder.get_unlogged_transcript()
            if not transcript:
                if not auto_on_exit:
                    self._overlay.show_log_feedback(0)
                return 0

            if not auto_on_exit:
                self._overlay.set_log_busy(True)
            else:
                self._overlay.set_status("Đang tự động log...", color="#F59E0B")

            try:
                coro = self._llm.summarize_meeting_for_log(transcript)
                if auto_on_exit:
                    bullets = await asyncio.wait_for(
                        coro, timeout=self._settings.transcript.auto_log_timeout_sec
                    )
                else:
                    bullets = await coro

                if not bullets:
                    if not auto_on_exit:
                        self._overlay.show_log_feedback(0)
                    return 0

                now = datetime.now()
                today_path = self._settings.context_path / "today_update.md"
                append_daily_log_entry(
                    today_path,
                    bullets=bullets,
                    date_str=now.strftime("%Y-%m-%d"),
                    meeting_label=now.strftime("%H:%M"),
                )
                self._recorder.mark_logged()

                if not auto_on_exit:
                    count = await self._llm.reload_context()
                    ctx = self._llm.context_loader.context
                    self._overlay.set_docs_count(
                        count,
                        explicit_cache=ctx.explicit_cache_used,
                        est_tokens=ctx.est_tokens,
                    )
                    self._refresh_budget_ui()
                    self._overlay.show_log_feedback(len(bullets))
                    proj_tag = self._settings.active_project or "Default"
                    preview_lines = [
                        f"Q: Logged {len(bullets)} bullets -> {proj_tag}/today_update.md ({now.strftime('%Y-%m-%d %H:%M')})"
                    ]
                    preview_lines.extend(f"- {b}" for b in bullets)
                    self._overlay.begin_suggestion()
                    self._overlay.append_suggestion_chunk("\n".join(preview_lines))
                    self._overlay.finish_suggestion(meta_text="Logged ✓")

                logger.info(
                    "Appended %d meeting summary bullets (%s) -> %s",
                    len(bullets),
                    "auto-exit" if auto_on_exit else "manual",
                    today_path,
                )
                return len(bullets)
            except asyncio.TimeoutError:
                logger.warning(
                    "Auto-log on exit timed out after %.1fs; continuing shutdown",
                    self._settings.transcript.auto_log_timeout_sec,
                )
                return 0
            except Exception as exc:
                logger.error("Summarize & Log failed: %s", exc)
                if not auto_on_exit:
                    self._overlay.show_log_feedback(None, error=str(exc))
                return 0

    @staticmethod
    def _drain_audio_queue(queue: asyncio.Queue[AudioChunk] | None) -> None:
        if queue is None:
            return
        while not queue.empty():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _sync_stt_pause_state(self) -> None:
        """Close STT WebSockets on Pause (stops session billing) and reconnect on Resume."""
        async with self._pause_lock:
            if self._shutdown_done:
                return
            if self._paused:
                for speaker, stt in list(self._stt_clients.items()):
                    try:
                        await stt.stop()
                    except Exception as exc:
                        logger.debug("Ignoring STT stop error on pause [%s]: %s", speaker, exc)
                    self._drain_audio_queue(self._audio_queues.get(speaker))
                logger.info("Paused STT sessions cleanly (WebSockets closed)")
            else:
                for speaker, stt in list(self._stt_clients.items()):
                    queue = self._audio_queues.get(speaker)
                    if queue is None:
                        continue
                    self._drain_audio_queue(queue)
                    try:
                        await stt.start(queue)
                    except Exception as exc:
                        logger.error("Failed resuming STT [%s]: %s", speaker, exc)
                        if speaker == "THEM":
                            self._overlay.set_status("Lỗi nối lại STT", color="#EF4444")
                logger.info("Resumed STT sessions cleanly")

    def toggle_pause(self, auto_reason: str | None = None) -> None:
        if auto_reason is not None:
            # Forced auto-pause by budget/session guardrail
            self._paused = True
        else:
            self._paused = not self._paused
            if not self._paused:
                # User explicitly clicked Resume -> allow continuing past soft/hard limit
                self._budget_override_active = True

        for speaker, capturer in self._capturers.items():
            if self._paused:
                capturer.pause()
                self._drain_audio_queue(self._audio_queues.get(speaker))
            else:
                self._drain_audio_queue(self._audio_queues.get(speaker))
                capturer.resume()
        if self._paused:
            self._overlay.clear_interim_text()
            for stt in self._stt_clients.values():
                stt.clear_pending_text()
        self._overlay.set_paused_ui(self._paused, reason=auto_reason)
        if self._tray is not None:
            self._tray.set_paused(self._paused)
        self._spawn(self._sync_stt_pause_state())

    async def reload_context(self) -> None:
        self._overlay.set_status("Đang nạp lại tài liệu...", color="#38BDF8")
        try:
            count = await self._llm.reload_context()
            ctx = self._llm.context_loader.context
            self._refresh_projects_ui()
            self._overlay.set_docs_count(
                count,
                explicit_cache=ctx.explicit_cache_used,
                est_tokens=ctx.est_tokens,
            )
            self._overlay.set_paused_ui(self._paused)
        except Exception as exc:
            logger.error("Reload context failed: %s", exc)
            self._overlay.set_status("Lỗi nạp tài liệu", color="#EF4444")

    def save_transcript(self) -> None:
        try:
            saved_path = self._recorder.save_snapshot()
            self._overlay.show_save_feedback(
                filename=saved_path.name if saved_path else None,
                line_count=self._recorder.line_count,
            )
        except Exception as exc:
            logger.error("Failed saving transcript snapshot: %s", exc)
            self._overlay.set_status("Lỗi lưu hội thoại", color="#EF4444")

    def _refresh_budget_ui(self) -> None:
        st = self._usage.get_budget_status()
        them_stt = self._stt_clients.get("THEM")
        active_provider = them_stt.active_provider if them_stt is not None else None
        cost_text = self._usage.format_header_cost(active_provider=active_provider)
        cost_tip = self._usage.format_cost_tooltip()

        if st.gemini_hard_hit:
            self._translation_budget_blocked = True
            self._overlay.set_cost_text(
                f"{cost_text} (Dịch tắt: chạm trần)",
                warn_level="hard",
                tooltip=cost_tip,
            )
        elif (
            st.deepgram_hard_hit
            or st.assemblyai_hard_hit
            or st.speechmatics_hard_hit
            or st.session_limit_hit
        ):
            self._overlay.set_cost_text(cost_text, warn_level="hard", tooltip=cost_tip)
        elif (
            st.deepgram_soft_hit
            or st.assemblyai_soft_hit
            or st.speechmatics_soft_hit
            or st.gemini_soft_hit
        ):
            self._overlay.set_cost_text(cost_text, warn_level="soft", tooltip=cost_tip)
            if not self._paused:
                self._overlay.set_status(f"Cảnh báo ngân sách (${st.today_total_usd:.2f})", color="#F59E0B")
        else:
            self._overlay.set_cost_text(cost_text, warn_level="normal", tooltip=cost_tip)

        # B3: Auto-pause on active STT provider daily hard cap or max_session_minutes unless manually resumed
        if not self._paused and not self._budget_override_active:
            if st.deepgram_hard_hit and active_provider == "deepgram":
                reason = f"Tạm dừng: chạm trần Deepgram (${st.deepgram_today_usd:.2f})"
                logger.warning(reason)
                self.toggle_pause(auto_reason=reason)
            elif st.assemblyai_hard_hit and active_provider == "assemblyai":
                reason = f"Tạm dừng: chạm trần AssemblyAI (${st.assemblyai_today_usd:.2f})"
                logger.warning(reason)
                self.toggle_pause(auto_reason=reason)
            elif st.speechmatics_hard_hit and active_provider == "speechmatics":
                reason = f"Tạm dừng: chạm trần Speechmatics (${st.speechmatics_today_usd:.2f})"
                logger.warning(reason)
                self.toggle_pause(auto_reason=reason)
            elif st.session_limit_hit:
                reason = f"Tạm dừng: quá {int(self._settings.budget.max_session_minutes)}p"
                logger.warning(reason)
                self.toggle_pause(auto_reason=reason)

    async def _budget_watchdog_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(5.0)
                self._refresh_budget_ui()
                self._usage.flush()
                if self._meeting_memory.should_compact():
                    self._spawn(self._maybe_compact_memory())
        except asyncio.CancelledError:
            raise

    async def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        logger.info("Shutting down Teams Copilot gracefully...")

        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass

        if self._win_hotkeys is not None:
            self._win_hotkeys.unregister()
            self._win_hotkeys = None

        if self._trigger_server is not None:
            await self._trigger_server.stop()

        for speaker in list(self._capturers.keys()):
            await self._stop_speaker_pipeline(speaker)

        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)

        # Auto-log meeting summary to active project's today_update.md if user forgot to click Log
        if self._settings.transcript.auto_log_on_exit:
            await self.summarize_and_log_meeting(auto_on_exit=True)

        await self._llm.close()
        self._usage.flush()
        logger.info(self._usage.format_session_summary())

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

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project", type=str, default="", help="Project profile name under context/projects/")
    cli_args, qt_argv = parser.parse_known_args(sys.argv[1:])

    settings = load_settings()
    if cli_args.project.strip():
        proj = sanitize_project_name(cli_args.project)
        if proj:
            settings.active_project = proj
    qt_app = QApplication([sys.argv[0], *qt_argv])
    qt_app.setQuitOnLastWindowClosed(False)

    loop = qasync.QEventLoop(qt_app)
    asyncio.set_event_loop(loop)

    overlay = OverlayWindow()
    overlay.place_top_center()
    overlay.show()

    tray = CopilotSystemTray(parent=qt_app)
    copilot = TeamsCopilotApp(settings, overlay, tray=tray)
    stop_event = asyncio.Event()

    def request_quit() -> None:
        if not stop_event.is_set():
            stop_event.set()

    overlay.close_requested.connect(request_quit)
    tray.quit_requested.connect(request_quit)

    # POSIX signal handlers vs Windows fallback (SIGINT/SIGBREAK + lightweight Qt wakeup timer)
    win_signal_timer: QTimer | None = None
    posix_signals_installed = False
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_quit)
            posix_signals_installed = True
        except NotImplementedError:
            pass

    if not posix_signals_installed:
        def _win_sig_handler(_signum, _frame) -> None:
            try:
                loop.call_soon_threadsafe(request_quit)
            except RuntimeError:
                pass

        signal.signal(signal.SIGINT, _win_sig_handler)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _win_sig_handler)
        # Keep Python interpreter waking up briefly so Ctrl+C fires inside Qt's C++ event loop
        win_signal_timer = QTimer()
        win_signal_timer.setInterval(250)
        win_signal_timer.timeout.connect(lambda: None)
        win_signal_timer.start()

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
            if win_signal_timer is not None:
                win_signal_timer.stop()
            await copilot.shutdown()
            tray.cleanup()
            overlay.close()
            qt_app.quit()

    with loop:
        loop.run_until_complete(runner())
    return 0


if __name__ == "__main__":
    sys.exit(main())
