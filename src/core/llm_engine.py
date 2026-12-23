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

from src.config import LLMModelPrice, Settings
from src.core.context_loader import ContextLoader
from src.core.llm_providers import create_llm_backend
from src.core.prompts import build_advisor_system_prompt, build_translator_prompt
from src.core.transcript_buffer import TranscriptBuffer
from src.core.usage_tracker import UsageTracker

logger = logging.getLogger(__name__)

TextChunkCallback = Callable[[str], Awaitable[None] | None]
StartLineCallback = Callable[[], Awaitable[None] | None]
MetaCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
ThinkingLevelName = Literal["minimal", "low"]


def _afc_disabled_config() -> Any:
    """Disable unused Automatic Function Calling to avoid SDK overhead and log noise."""
    afc_cls = getattr(types, "AutomaticFunctionCallingConfig", None)
    return afc_cls(disable=True) if afc_cls is not None else None

# One sentence, all retries included
TRANSLATE_TIMEOUT_SEC = 20.0
# HHTECH loses requests in waves (11 of 30 measured), while asking again usually answers in 2-3s
ASK_AGAIN_SEC = 5.0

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
# The colon is required: "Vi phạm SLA" is a real sentence
_TRANSLATION_PREFIX_RE = re.compile(r"^\s*(?:(?:VI|Vietnamese)\s*:|->)\s*", re.IGNORECASE)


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
        max_concurrent_translations: int = 6,
    ) -> None:
        self.provider_name = "gemini"
        self._model_prices: dict[str, LLMModelPrice] = {}
        if client is None:
            backend = create_llm_backend(settings)
            client = backend.client
            self.provider_name = backend.name
            self._model_prices = backend.prices
            # The engine and ContextLoader read model names from settings, so give them the backend's
            llm_cfg = settings.llm.model_copy(
                update={
                    "translator_model": backend.translator_model,
                    "advisor_model": backend.advisor_model,
                }
            )
            settings = settings.model_copy(update={"llm": llm_cfg})
            logger.info(
                "LLM provider: %s (translate=%s, suggest=%s)",
                backend.name,
                backend.translator_model,
                backend.advisor_model,
            )
        self._settings = settings
        self._client = client
        self._transcript_buffer = transcript_buffer
        self._usage_tracker = usage_tracker
        self._context_loader = ContextLoader(settings, self._client, usage_tracker=usage_tracker)

        self._translate_sem = asyncio.Semaphore(max_concurrent_translations)
        self._suggest_lock = asyncio.Lock()

        # T5: Per-model thinking disable map (never cross-contaminates translator vs advisor)
        self._thinking_disabled_by_model: dict[str, bool] = {}
        # A2: Runtime-toggleable advisor thinking level ("low" | "minimal")
        self._advisor_thinking_level: ThinkingLevelName = settings.llm.advisor_thinking_level
        # Cached translator system prompt (rebuilt only when glossary changes)
        self._translator_prompt_key: tuple[str, ...] | None = None
        self._translator_prompt_cached: str = ""

    @property
    def context_loader(self) -> ContextLoader:
        return self._context_loader

    @property
    def advisor_thinking_level(self) -> ThinkingLevelName:
        return self._advisor_thinking_level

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
        """Warm up the connection to the LLM provider right at startup."""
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
            logger.info(
                "%s connection warmed up in %.0fms", self.provider_name, (time.perf_counter() - t0) * 1000
            )
        except Exception as exc:
            # Not fatal, but this is the first sign of a wrong key, model name or base_url
            logger.warning("LLM warmup failed: %s", exc)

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
            budget = 0 if level == "minimal" else 512
            return types.ThinkingConfig(thinking_budget=budget)
        lvl_enum = (
            types.ThinkingLevel.MINIMAL if level == "minimal" else types.ThinkingLevel.LOW
        )
        return types.ThinkingConfig(thinking_level=lvl_enum)

    async def _stream_first_answer(
        self,
        kind: Literal["translate", "advisor"],
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        on_chunk: TextChunkCallback | None = None,
    ) -> tuple[str, float, float, int]:
        """Stream the response; without any text after ASK_AGAIN_SEC, ask once more and keep the first to answer."""
        tasks: list[asyncio.Task] = []
        winner: asyncio.Task | None = None

        async def _emit_winner(chunk_text: str) -> None:
            nonlocal winner
            winner = winner or asyncio.current_task()
            if winner is asyncio.current_task():
                await _emit(on_chunk, chunk_text)

        def _ask() -> None:
            stream = self._stream_with_fallback(
                kind, model, contents, config, on_chunk=_emit_winner, billed_calls=lambda: len(tasks)
            )
            tasks.append(asyncio.create_task(stream))

        try:
            _ask()
            await asyncio.wait(tasks, timeout=ASK_AGAIN_SEC)
            if winner is None and not tasks[0].done():
                logger.info("%s: no answer after %.0fs, asking again (%s)", model, ASK_AGAIN_SEC, kind)
                _ask()
            waiting = set(tasks)
            while waiting and (winner is None or winner in waiting):
                _, waiting = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            return (winner or tasks[0]).result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _stream_with_fallback(
        self,
        kind: Literal["translate", "advisor"],
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        on_chunk: TextChunkCallback | None = None,
        retries_left: int = 2,
        billed_calls: Callable[[], int] = lambda: 1,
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
                    kind, model, contents, config, on_chunk, retries_left, billed_calls
                )
            transient = (
                getattr(exc, "transient", False) or "503" in err_lower or "unavailable" in err_lower
            )
            if retries_left > 0 and transient and not parts:
                delay = 0.8 * (3 - retries_left)
                logger.warning(
                    "Transient error on %s (%s); retrying in %.1fs (%d left)...",
                    model,
                    kind,
                    delay,
                    retries_left,
                )
                await asyncio.sleep(delay)
                return await self._stream_with_fallback(
                    kind, model, contents, config, on_chunk, retries_left - 1, billed_calls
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
                for _ in range(billed_calls()):  # A dropped duplicate request may still be billed
                    self._usage_tracker.add_gemini_usage(
                        kind=kind,
                        prompt_tokens=prompt_tok,
                        cached_tokens=cached_tok,
                        output_tokens=out_tok,
                        thoughts_tokens=thoughts_tok,
                        price=self._model_prices.get(model),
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
        """Translate a finalized English utterance (local fast-path T4 or pipelined LLM T2/T3).

        Translations of several sentences run at once and may finish in any order: `on_start` fires right
        away, in speaking order, so the caller can open a line for each sentence and fill it in later.
        """
        cleaned = utterance.strip()
        if not cleaned or is_trivial_filler(cleaned):
            return ""
        await _emit_start(on_start)

        # T4: Zero-latency local social phrase translation
        local_vi = try_local_social_translation(cleaned)
        if local_vi is not None:
            await _emit(on_chunk, local_vi)
            return local_vi

        user_prompt, config = self._build_translation_request(cleaned)
        started = False

        async def _emit_clean(chunk_text: str) -> None:
            nonlocal started
            if not started:
                chunk_text = _strip_translation_prefix(chunk_text)
            if chunk_text:
                started = True
                await _emit(on_chunk, chunk_text)

        async with asyncio.timeout(TRANSLATE_TIMEOUT_SEC):
            async with self._translate_sem:
                translated, ttft_ms, total_ms, thoughts_tok = await self._stream_first_answer(
                    kind="translate",
                    model=self._settings.llm.translator_model,
                    contents=user_prompt,
                    config=config,
                    on_chunk=_emit_clean,
                )
        logger.debug(
            "Translated in %.0fms (TTFT=%.0fms, thoughts=%d): %s",
            total_ms,
            ttft_ms,
            thoughts_tok,
            translated,
        )
        return _strip_translation_prefix(translated)

    def _build_advisor_query_prompt(
        self,
        earlier_context: str,
        latest_focus: str,
        user_hint: str = "",
    ) -> str:
        sections: list[str] = []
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

            query_prompt = self._build_advisor_query_prompt(
                earlier_context=earlier_ctx,
                latest_focus=latest_focus,
                user_hint=cleaned_hint,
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

            result, ttft_ms, total_ms, thoughts_tok = await self._stream_first_answer(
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
                        "explicit_cache": bool(cache_name),
                        "thoughts_tokens": thoughts_tok,
                        "reloaded": reloaded,
                    }
                )
                if asyncio.iscoroutine(meta_res):
                    await meta_res
            return result
