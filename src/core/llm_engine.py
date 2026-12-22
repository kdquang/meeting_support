"""Dual LLM Engine: pipelined Translator (T2-T5) + Lazy-Cached Advisor (A1-A3) + Usage Tracking (B1)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
import re
import time
from typing import Any, Literal

from google import genai
from google.genai import types

from src.config import Settings
from src.core.context_loader import ContextLoader
from src.core.meeting_memory import MeetingMemoryManager, parse_summary_bullets
from src.core.prompts import (
    build_advisor_system_prompt,
    build_meeting_log_prompt,
    build_memory_compactor_prompt,
    build_translator_prompt,
)
from src.core.transcript_buffer import TranscriptBuffer
from src.core.usage_tracker import UsageTracker

logger = logging.getLogger(__name__)

TextChunkCallback = Callable[[str], Awaitable[None] | None]
StartLineCallback = Callable[[], Awaitable[None] | None]
MetaCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
ThinkingLevelName = Literal["minimal", "low"]
AdvisorTierName = Literal["lite", "flash", "pro"]
ADVISOR_TIERS: tuple[AdvisorTierName, ...] = ("lite", "flash", "pro")


def _afc_disabled_config() -> Any:
    """Disable unused Automatic Function Calling to avoid SDK overhead and log noise."""
    afc_cls = getattr(types, "AutomaticFunctionCallingConfig", None)
    return afc_cls(disable=True) if afc_cls is not None else None

# Pure vocal fillers skipped entirely (0 API calls)
TRIVIAL_FILLERS = frozenset(
    {
        "um",
        "uh",
        "uhh",
        "umm",
        "hmm",
        "hm",
        "mhm",
        "mm",
        "ah",
        "er",
        "erm",
        "huh",
        "uh-huh",
        "mm-hmm",
    }
)

# T4: Local social-phrase fast-path dictionary (0ms latency, 0 Gemini API calls)
LOCAL_PHRASE_TRANSLATIONS: dict[str, str] = {
    "okay": "OK",
    "ok": "OK",
    "okay fine": "OK, được thôi",
    "ok fine": "OK, được thôi",
    "fine": "Được thôi",
    "got it": "Hiểu rồi",
    "i got it": "Mình hiểu rồi",
    "sure": "Được",
    "of course": "Tất nhiên rồi",
    "yeah": "Ừ",
    "yes": "Ừ",
    "yep": "Ừ",
    "yup": "Ừ",
    "no": "Không",
    "nope": "Không",
    "right": "Đúng rồi",
    "that's right": "Đúng rồi",
    "exactly": "Chính xác",
    "correct": "Đúng rồi",
    "true": "Đúng vậy",
    "alright": "Được rồi",
    "all right": "Được rồi",
    "sounds good": "Nghe ổn đấy",
    "makes sense": "Hợp lý",
    "that makes sense": "Hợp lý đấy",
    "fair enough": "Cũng hợp lý",
    "good point": "Ý hay đấy",
    "good question": "Câu hỏi hay đấy",
    "thank you": "Cảm ơn",
    "thanks": "Cảm ơn",
    "thank you so much": "Cảm ơn nhiều nhé",
    "thanks a lot": "Cảm ơn nhiều",
    "you're welcome": "Không có gì",
    "no problem": "Không vấn đề gì",
    "no worries": "Không sao đâu",
    "my bad": "Lỗi mình",
    "sorry": "Xin lỗi",
    "excuse me": "Xin lỗi",
    "one second": "Chờ một chút",
    "one moment": "Chờ một chút",
    "hold on": "Chờ chút nhé",
    "just a second": "Chờ một giây nhé",
    "just a moment": "Chờ một chút nhé",
    "go ahead": "Cứ tiếp tục đi",
    "please go ahead": "Mời bạn tiếp tục",
    "hello": "Xin chào",
    "hi": "Chào bạn",
    "hey": "Chào bạn",
    "good morning": "Chào buổi sáng",
    "good afternoon": "Chào buổi chiều",
    "good evening": "Chào buổi tối",
    "bye": "Tạm biệt",
    "goodbye": "Tạm biệt",
    "see you": "Hẹn gặp lại",
    "see you later": "Hẹn gặp lại sau nhé",
}

_CLAUSE_SPLIT_RE = re.compile(r"[.?!,;]+")
_TRANSLATION_PREFIX_RE = re.compile(r"^\s*(?:VI|Vi|vi|Vietnamese|->)\s*:?\s+")


def _strip_translation_prefix(text: str) -> str:
    """Remove accidental 'VI:' / '->' label prefix echoed by fast LLM models."""
    return _TRANSLATION_PREFIX_RE.sub("", text, count=1)


def is_trivial_filler(text: str) -> bool:
    """Return True if the utterance is solely a non-semantic vocal filler."""
    normalized = text.strip().lower().strip(".,!?…\"' ")
    if not normalized:
        return True
    words = normalized.split()
    return all(w.strip(".,!?…\"'") in TRIVIAL_FILLERS for w in words)


def try_local_social_translation(text: str) -> str | None:
    """Translate simple social phrases locally without calling Gemini (T4).

    Applies ONLY when every non-empty clause in the utterance is in
    LOCAL_PHRASE_TRANSLATIONS or TRIVIAL_FILLERS (e.g. 'Okay. Got it.' -> 'OK. Hiểu rồi.').
    Returns None if any clause needs real LLM translation.
    """
    raw_clauses = [c.strip(" \"'…") for c in _CLAUSE_SPLIT_RE.split(text)]
    non_empty = [c for c in raw_clauses if c]
    if not non_empty:
        return None

    translated_clauses: list[str] = []
    for clause in non_empty:
        norm = " ".join(clause.lower().split())
        if norm in LOCAL_PHRASE_TRANSLATIONS:
            translated_clauses.append(LOCAL_PHRASE_TRANSLATIONS[norm])
        elif is_trivial_filler(norm):
            continue
        else:
            return None

    if not translated_clauses:
        return None
    return ". ".join(translated_clauses) + "."


def _truncate_words(text: str, max_words: int = 25) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[-max_words:])


async def _emit(cb: TextChunkCallback | None, text: str) -> None:
    if cb is None:
        return
    res = cb(text)
    if asyncio.iscoroutine(res):
        await res


async def _emit_start(cb: StartLineCallback | None) -> None:
    if cb is None:
        return
    res = cb()
    if asyncio.iscoroutine(res):
        await res


class DualLLMEngine:
    """Runs pipelined Translator (auto) and Lazy-Cached Advisor (manual) with usage tracking."""

    def __init__(
        self,
        settings: Settings,
        transcript_buffer: TranscriptBuffer,
        client: genai.Client | None = None,
        usage_tracker: UsageTracker | None = None,
        meeting_memory: MeetingMemoryManager | None = None,
        max_concurrent_translations: int = 3,
    ) -> None:
        if client is None and not settings.gemini_api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env.")
        self._settings = settings
        self._client = client or genai.Client(api_key=settings.gemini_api_key)
        self._transcript_buffer = transcript_buffer
        self._usage_tracker = usage_tracker
        self._meeting_memory = meeting_memory
        self._context_loader = ContextLoader(settings, self._client, usage_tracker=usage_tracker)

        self._translate_sem = asyncio.Semaphore(max_concurrent_translations)
        self._prev_emit_done: asyncio.Event | None = None
        self._suggest_lock = asyncio.Lock()

        # T5: Per-model thinking disable map (never cross-contaminates translator vs advisor)
        self._thinking_disabled_by_model: dict[str, bool] = {}
        # A2: Runtime-toggleable advisor thinking level ("low" | "minimal")
        self._advisor_thinking_level: ThinkingLevelName = settings.llm.advisor_thinking_level
        # Runtime-selectable advisor model tier ("lite" | "flash" | "pro")
        self._advisor_tier: AdvisorTierName = self._detect_advisor_tier(settings.llm.advisor_model)
        # Cached translator system prompt (rebuilt only when glossary changes)
        self._translator_prompt_key: tuple[str, ...] | None = None
        self._translator_prompt_cached: str = ""

    def _detect_advisor_tier(self, model_name: str) -> AdvisorTierName:
        presets = self._settings.llm.advisor_models
        for tier in ADVISOR_TIERS:
            if presets.get(tier) == model_name:
                return tier
        low = (model_name or "").lower()
        if "pro" in low:
            return "pro"
        if "lite" in low:
            return "lite"
        return "flash"

    @property
    def context_loader(self) -> ContextLoader:
        return self._context_loader

    @property
    def advisor_thinking_level(self) -> ThinkingLevelName:
        return self._advisor_thinking_level

    @property
    def advisor_tier(self) -> AdvisorTierName:
        return self._advisor_tier

    @property
    def advisor_model(self) -> str:
        return self._settings.llm.advisor_model

    async def set_advisor_tier(self, tier: AdvisorTierName) -> str:
        """Switch Advisor model tier live ('lite' | 'flash' | 'pro') and invalidate mismatched cache."""
        if tier not in ADVISOR_TIERS:
            raise ValueError(f"Unsupported advisor tier: {tier}")
        target_model = self._settings.llm.advisor_models.get(tier) or self._settings.llm.advisor_model
        if target_model == self._settings.llm.advisor_model and self._advisor_tier == tier:
            return target_model
        async with self._suggest_lock:
            self._advisor_tier = tier
            self._settings.llm.advisor_model = target_model
            await self._context_loader.invalidate_cache()
        logger.info("Advisor model tier switched -> %s (%s)", tier, target_model)
        return target_model

    def set_advisor_thinking_level(self, level: ThinkingLevelName) -> None:
        self._advisor_thinking_level = level
        logger.info("Advisor thinking level set to: %s", level)

    def toggle_advisor_thinking_level(self) -> ThinkingLevelName:
        new_level: ThinkingLevelName = "minimal" if self._advisor_thinking_level == "low" else "low"
        self.set_advisor_thinking_level(new_level)
        return new_level

    async def initialize(self, background_orphan_cleanup: bool = False) -> None:
        await self._context_loader.load(
            cleanup_orphans=True,
            background_orphan_cleanup=background_orphan_cleanup,
        )

    async def warmup(self) -> None:
        """Warm up TLS/HTTP2 connection to Gemini right at startup."""
        t0 = time.perf_counter()
        try:
            model = self._settings.llm.translator_model
            config = types.GenerateContentConfig(
                max_output_tokens=1,
                temperature=0.0,
                thinking_config=self._thinking_config_for(model, level="minimal"),
                automatic_function_calling=_afc_disabled_config(),
            )
            await self._client.aio.models.generate_content(
                model=model,
                contents="ok",
                config=config,
            )
            logger.info("Gemini connection warmed up in %.0fms", (time.perf_counter() - t0) * 1000)
        except Exception as exc:
            logger.debug("Warmup skipped/ignored: %s", exc)

    async def reload_context(self) -> int:
        ctx = await self._context_loader.reload()
        return ctx.doc_count

    async def close(self) -> None:
        await self._context_loader.cleanup()
        try:
            await self._client.aio.aclose()
        except Exception as exc:
            logger.debug("Ignoring client close error: %s", exc)

    def _thinking_config_for(
        self,
        model: str,
        level: ThinkingLevelName,
    ) -> types.ThinkingConfig | None:
        """Build per-model ThinkingConfig (T5/A2): 2.5 uses thinking_budget, 3.x uses thinking_level."""
        if self._thinking_disabled_by_model.get(model, False):
            return None
        if "2.5" in model:
            if "pro" in model.lower():
                budget = 128 if level == "minimal" else 1024
            else:
                budget = 0 if level == "minimal" else 512
            return types.ThinkingConfig(thinking_budget=budget)
        lvl_enum = (
            types.ThinkingLevel.MINIMAL if level == "minimal" else types.ThinkingLevel.LOW
        )
        return types.ThinkingConfig(thinking_level=lvl_enum)

    async def _stream_with_fallback(
        self,
        kind: Literal["translate", "advisor"],
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        on_chunk: TextChunkCallback | None = None,
        retries_left: int = 2,
    ) -> tuple[str, float, float, int]:
        """Stream response, handling per-model thinking rejection (T5) & transient 503."""
        t0 = time.perf_counter()
        ttft_ms = 0.0
        parts: list[str] = []
        usage = None

        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config,
            )
            async for chunk in stream:
                if chunk.text:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    parts.append(chunk.text)
                    await _emit(on_chunk, chunk.text)
                if getattr(chunk, "usage_metadata", None) is not None:
                    usage = chunk.usage_metadata
        except Exception as exc:
            err_lower = str(exc).lower()
            # T5: Only disable thinking for THIS model when the error explicitly mentions "thinking"
            if config.thinking_config is not None and "thinking" in err_lower:
                logger.info("Model %s rejected thinking_config; disabling for this model only.", model)
                self._thinking_disabled_by_model[model] = True
                config.thinking_config = None
                return await self._stream_with_fallback(
                    kind, model, contents, config, on_chunk=on_chunk, retries_left=retries_left
                )
            if retries_left > 0 and ("503" in err_lower or "unavailable" in err_lower) and not parts:
                delay = 0.8 * (3 - retries_left)
                logger.warning(
                    "Transient 503 on %s (%s); retrying in %.1fs (%d left)...",
                    model,
                    kind,
                    delay,
                    retries_left,
                )
                await asyncio.sleep(delay)
                return await self._stream_with_fallback(
                    kind, model, contents, config, on_chunk=on_chunk, retries_left=retries_left - 1
                )
            raise

        total_ms = (time.perf_counter() - t0) * 1000
        thoughts_tok = 0
        if usage is not None:
            prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            thoughts_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
            if self._usage_tracker is not None:
                self._usage_tracker.add_gemini_usage(
                    kind=kind,
                    prompt_tokens=prompt_tok,
                    cached_tokens=cached_tok,
                    output_tokens=out_tok,
                    thoughts_tokens=thoughts_tok,
                    model=model,
                )

        return "".join(parts).strip(), ttft_ms, total_ms, thoughts_tok

    def _get_translator_system_instruction(self) -> str:
        glossary = self._context_loader.context.glossary_terms
        key = tuple(glossary)
        if key != self._translator_prompt_key:
            self._translator_prompt_cached = build_translator_prompt(glossary)
            self._translator_prompt_key = key
        return self._translator_prompt_cached

    def _build_translation_request(self, cleaned: str) -> tuple[str, types.GenerateContentConfig]:
        """Always include last THEM utterance (max 25 words) as [PREV] context (T2)."""
        recent_them = self._transcript_buffer.get_recent_by_speaker("THEM", limit=2)
        prev_candidates = [s for s in recent_them if s != cleaned]
        if prev_candidates:
            prev_text = _truncate_words(prev_candidates[-1], max_words=25)
            user_prompt = f"[PREV] {prev_text}\n[NOW] {cleaned}"
        else:
            user_prompt = f"[NOW] {cleaned}"

        model = self._settings.llm.translator_model
        system_instruction = self._get_translator_system_instruction()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            max_output_tokens=160,
            thinking_config=self._thinking_config_for(model, level="minimal"),
            automatic_function_calling=_afc_disabled_config(),
        )
        return user_prompt, config

    async def translate_utterance(
        self,
        utterance: str,
        on_chunk: TextChunkCallback | None = None,
        on_start: StartLineCallback | None = None,
    ) -> str:
        """Translate a finalized English utterance (local fast-path T4 or pipelined LLM T2/T3)."""
        cleaned = utterance.strip()
        if not cleaned or is_trivial_filler(cleaned):
            return ""

        # Reserve chronological emission slot synchronously before any await
        prev_done = self._prev_emit_done
        my_done = asyncio.Event()
        self._prev_emit_done = my_done

        # T4: Zero-latency local social phrase translation (still respects chronological order)
        local_vi = try_local_social_translation(cleaned)
        if local_vi is not None:
            try:
                if prev_done is not None and not prev_done.is_set():
                    await prev_done.wait()
                await _emit_start(on_start)
                await _emit(on_chunk, local_vi)
                return local_vi
            finally:
                my_done.set()

        user_prompt, config = self._build_translation_request(cleaned)
        pending_chunks: list[str] = []
        started = False
        first_chunk_checked = False

        async def _emit_ordered(chunk_text: str) -> None:
            nonlocal started, first_chunk_checked
            if not first_chunk_checked:
                chunk_text = _strip_translation_prefix(chunk_text)
                if not chunk_text:
                    return
                first_chunk_checked = True
            if prev_done is not None and not prev_done.is_set():
                pending_chunks.append(chunk_text)
                return
            if not started:
                started = True
                await _emit_start(on_start)
                if pending_chunks:
                    for buffered in pending_chunks:
                        await _emit(on_chunk, buffered)
                    pending_chunks.clear()
            await _emit(on_chunk, chunk_text)

        try:
            async with self._translate_sem:
                translated, ttft_ms, total_ms, thoughts_tok = await self._stream_with_fallback(
                    kind="translate",
                    model=self._settings.llm.translator_model,
                    contents=user_prompt,
                    config=config,
                    on_chunk=_emit_ordered,
                )

            if prev_done is not None and not prev_done.is_set():
                await prev_done.wait()

            if pending_chunks:
                if not started:
                    started = True
                    await _emit_start(on_start)
                for buffered in pending_chunks:
                    await _emit(on_chunk, buffered)
                pending_chunks.clear()

            logger.debug(
                "Translated in %.0fms (TTFT=%.0fms, thoughts=%d): %s",
                total_ms,
                ttft_ms,
                thoughts_tok,
                translated,
            )
            return translated
        finally:
            my_done.set()

    def _build_advisor_query_prompt(
        self,
        earlier_context: str,
        latest_focus: str,
        user_hint: str = "",
        meeting_memory: str = "",
    ) -> str:
        sections: list[str] = []
        if meeting_memory:
            sections.append(f"[MEETING MEMORY (earlier in this meeting)]:\n{meeting_memory}")
        if earlier_context:
            sections.append(
                f"[CONTEXT (last {self._settings.llm.transcript_window_sec}s)]:\n"
                f"{earlier_context}"
            )
        if latest_focus:
            sections.append(f"[LATEST]:\n{latest_focus}")
        cleaned_hint = " ".join(user_hint.split()).strip()
        if cleaned_hint:
            sections.append(f"[MY INTENT]:\n{cleaned_hint}")
        sections.append("Suggest 2 natural spoken English replies now.")
        return "\n\n".join(sections)

    async def compact_meeting_segment(self, segment_text: str) -> str:
        """Compact an aged-out meeting segment into 2-4 concise English bullets using Flash-Lite."""
        model = self._settings.llm.translator_model
        config = types.GenerateContentConfig(
            system_instruction=build_memory_compactor_prompt(),
            temperature=0.1,
            max_output_tokens=180,
            thinking_config=self._thinking_config_for(model, level="minimal"),
            automatic_function_calling=_afc_disabled_config(),
        )
        text, _ttft, _total, _thoughts = await self._stream_with_fallback(
            kind="translate",
            model=model,
            contents=segment_text,
            config=config,
            on_chunk=None,
        )
        return text

    async def summarize_meeting_for_log(self, transcript_text: str) -> list[str]:
        """Summarize the full meeting transcript into 3-6 concise English bullets for today_update.md."""
        cleaned = transcript_text.strip()
        if not cleaned:
            return []
        model = (
            self._settings.llm.advisor_models.get("flash")
            or self._settings.llm.advisor_model
            or self._settings.llm.translator_model
        )
        config = types.GenerateContentConfig(
            system_instruction=build_meeting_log_prompt(),
            temperature=0.15,
            max_output_tokens=360,
            thinking_config=self._thinking_config_for(model, level="minimal"),
            automatic_function_calling=_afc_disabled_config(),
        )
        text, _ttft, _total, _thoughts = await self._stream_with_fallback(
            kind="advisor",
            model=model,
            contents=cleaned,
            config=config,
            on_chunk=None,
        )
        return parse_summary_bullets(text, max_items=6)

    async def generate_suggestions(
        self,
        on_chunk: TextChunkCallback | None = None,
        override_transcript: str | None = None,
        pending_utterance: str = "",
        user_hint: str = "",
        on_meta: MetaCallback | None = None,
    ) -> str:
        """Generate 2 English reply suggestions grounded in docs, live speech & optional user hint."""
        cleaned_hint = " ".join(user_hint.split()).strip()
        if override_transcript is not None:
            earlier_ctx = ""
            latest_focus = override_transcript.strip()
        else:
            earlier_ctx, latest_focus = self._transcript_buffer.format_for_advisor(
                pending_text=pending_utterance,
                pending_speaker="THEM",
                recent_focus_count=3,
            )

        if not latest_focus and not cleaned_hint:
            notice = "(Chưa có đoạn hội thoại gần đây để gợi ý trả lời)"
            await _emit(on_chunk, notice)
            return notice

        async with self._suggest_lock:
            # Auto-reload if user edited context/today_update.md or docs/ mid-meeting
            reloaded = await self._context_loader.ensure_fresh_before_suggest()
            # A1: Lazy cache — first call uses inline & starts background cache; later calls use cache
            cache_name = await self._context_loader.ensure_cache_fresh()
            ctx = self._context_loader.context
            model = self._settings.llm.advisor_model
            thinking_cfg = self._thinking_config_for(model, level=self._advisor_thinking_level)

            memory_block = (
                self._meeting_memory.format_for_advisor()
                if self._meeting_memory is not None
                else ""
            )
            query_prompt = self._build_advisor_query_prompt(
                earlier_context=earlier_ctx,
                latest_focus=latest_focus,
                user_hint=cleaned_hint,
                meeting_memory=memory_block,
            )

            afc_cfg = _afc_disabled_config()
            if cache_name:
                config = types.GenerateContentConfig(
                    cached_content=cache_name,
                    temperature=0.2,
                    max_output_tokens=1024,
                    thinking_config=thinking_cfg,
                    automatic_function_calling=afc_cfg,
                )
                contents: Any = query_prompt
            else:
                config = types.GenerateContentConfig(
                    system_instruction=build_advisor_system_prompt(),
                    temperature=0.2,
                    max_output_tokens=1024,
                    thinking_config=thinking_cfg,
                    automatic_function_calling=afc_cfg,
                )
                if ctx.combined_text:
                    # Separate static docs Part from dynamic query Part to maximize Implicit Caching
                    contents = [
                        types.Part.from_text(text=ctx.combined_text),
                        types.Part.from_text(text=query_prompt),
                    ]
                else:
                    contents = f"=== NO PROJECT DOCS LOADED ===\n\n{query_prompt}"

            result, ttft_ms, total_ms, thoughts_tok = await self._stream_with_fallback(
                kind="advisor",
                model=model,
                contents=contents,
                config=config,
                on_chunk=on_chunk,
            )
            log_fn = logger.warning if ttft_ms > 2500.0 else logger.info
            log_fn(
                "Advisor ready in %.0fms (TTFT=%.0fms, level=%s, thoughts=%d, explicit_cache=%s, reloaded=%s)",
                total_ms,
                ttft_ms,
                self._advisor_thinking_level,
                thoughts_tok,
                bool(cache_name),
                reloaded,
            )
            if on_meta is not None:
                meta_res = on_meta(
                    {
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                        "level": self._advisor_thinking_level,
                        "tier": self._advisor_tier,
                        "model": model,
                        "memory_bullets": (
                            self._meeting_memory.bullet_count if self._meeting_memory is not None else 0
                        ),
                        "explicit_cache": bool(cache_name),
                        "thoughts_tokens": thoughts_tok,
                        "reloaded": reloaded,
                    }
                )
                if asyncio.iscoroutine(meta_res):
                    await meta_res
            return result
