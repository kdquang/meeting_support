"""Dual LLM Engine: low-latency auto Translator + Context-Grounded Advisor."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
import time

from google import genai
from google.genai import types

from src.config import Settings
from src.core.context_loader import ContextLoader
from src.core.prompts import build_advisor_system_prompt, build_translator_prompt
from src.core.transcript_buffer import TranscriptBuffer

logger = logging.getLogger(__name__)

TextChunkCallback = Callable[[str], Awaitable[None] | None]


async def _emit(cb: TextChunkCallback | None, text: str) -> None:
    if cb is None:
        return
    res = cb(text)
    if asyncio.iscoroutine(res):
        await res


class DualLLMEngine:
    """Runs independent Translator (auto) and Advisor (manual + cached docs) on Gemini Flash-Lite."""

    def __init__(
        self,
        settings: Settings,
        transcript_buffer: TranscriptBuffer,
        client: genai.Client | None = None,
    ) -> None:
        if client is None and not settings.gemini_api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env.")
        self._settings = settings
        self._client = client or genai.Client(api_key=settings.gemini_api_key)
        self._transcript_buffer = transcript_buffer
        self._context_loader = ContextLoader(settings, self._client)

        # Serialize translations in chronological order so subtitle lines never interleave
        self._translate_lock = asyncio.Lock()
        self._suggest_lock = asyncio.Lock()
        # Disable thinking by default for ultra-low latency; auto-fallback if model rejects it
        self._use_zero_thinking = True

    @property
    def context_loader(self) -> ContextLoader:
        return self._context_loader

    async def initialize(self) -> None:
        await self._context_loader.load()

    async def reload_context(self) -> int:
        ctx = await self._context_loader.reload()
        return ctx.doc_count

    async def close(self) -> None:
        await self._context_loader.cleanup()
        try:
            await self._client.aio.aclose()
        except Exception as exc:
            logger.debug("Ignoring client close error: %s", exc)

    def _thinking_config(self) -> types.ThinkingConfig | None:
        if not self._use_zero_thinking:
            return None
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)

    async def _stream_with_thinking_fallback(
        self,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
        on_chunk: TextChunkCallback | None = None,
    ) -> tuple[str, float, float]:
        """Stream response, automatically retrying without thinking_config if unsupported."""
        t0 = time.perf_counter()
        ttft_ms = 0.0
        parts: list[str] = []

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
        except Exception as exc:
            err_lower = str(exc).lower()
            if config.thinking_config is not None and (
                "thinking" in err_lower or "invalid_argument" in err_lower or "400" in err_lower
            ):
                logger.info("Model %s rejected thinking_config; disabling override.", model)
                self._use_zero_thinking = False
                config.thinking_config = None
                return await self._stream_with_thinking_fallback(model, contents, config, on_chunk)
            raise

        total_ms = (time.perf_counter() - t0) * 1000
        return "".join(parts).strip(), ttft_ms, total_ms

    async def translate_utterance(
        self,
        utterance: str,
        on_chunk: TextChunkCallback | None = None,
    ) -> str:
        """Translate a finalized English utterance to concise Vietnamese (no heavy docs attached)."""
        cleaned = utterance.strip()
        if not cleaned:
            return ""

        async with self._translate_lock:
            recent = self._transcript_buffer.get_recent_sentences(limit=3)
            # Exclude the current utterance if already appended at the tail
            prev_sentences = [s for s in recent[:-1] if s != cleaned][-2:] if recent else []

            if prev_sentences:
                context_hint = " | ".join(prev_sentences)
                user_prompt = (
                    f"Ngữ cảnh câu trước (chỉ để hiểu đại từ, KHÔNG dịch lại): {context_hint}\n"
                    f"Câu cần dịch: {cleaned}"
                )
            else:
                user_prompt = cleaned

            system_instruction = build_translator_prompt(
                self._context_loader.context.glossary_terms
            )
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                max_output_tokens=220,
                thinking_config=self._thinking_config(),
            )

            translated, ttft_ms, total_ms = await self._stream_with_thinking_fallback(
                model=self._settings.llm.translator_model,
                contents=user_prompt,
                config=config,
                on_chunk=on_chunk,
            )
            logger.debug(
                "Translated in %.0fms (TTFT=%.0fms): %s",
                total_ms,
                ttft_ms,
                translated,
            )
            return translated

    async def generate_suggestions(
        self,
        on_chunk: TextChunkCallback | None = None,
        override_transcript: str | None = None,
    ) -> str:
        """Generate 2 English reply suggestions grounded in loaded project docs & recent transcript."""
        transcript = (
            override_transcript.strip()
            if override_transcript is not None
            else self._transcript_buffer.get_recent_transcript()
        )
        if not transcript:
            notice = "(Chưa có đoạn hội thoại gần đây để gợi ý trả lời)"
            await _emit(on_chunk, notice)
            return notice

        async with self._suggest_lock:
            ctx = self._context_loader.context
            query_prompt = (
                f"Đoạn hội thoại gần nhất ({self._settings.llm.transcript_window_sec}s):\n"
                f"{transcript}\n\n"
                "Hãy đề xuất 2 phương án trả lời tiếng Anh cho tôi ngay bây giờ."
            )

            if ctx.cache_name:
                config = types.GenerateContentConfig(
                    cached_content=ctx.cache_name,
                    temperature=0.2,
                    max_output_tokens=320,
                    thinking_config=self._thinking_config(),
                )
                contents = query_prompt
            else:
                config = types.GenerateContentConfig(
                    system_instruction=build_advisor_system_prompt(),
                    temperature=0.2,
                    max_output_tokens=320,
                    thinking_config=self._thinking_config(),
                )
                if ctx.combined_text:
                    # Keep document block as a stable prefix so Gemini implicit caching can kick in
                    contents = f"{ctx.combined_text}\n\n{query_prompt}"
                else:
                    contents = (
                        "=== CHƯA NẠP TÀI LIỆU DỰ ÁN NÀO ===\n\n"
                        f"{query_prompt}"
                    )

            result, ttft_ms, total_ms = await self._stream_with_thinking_fallback(
                model=self._settings.llm.advisor_model,
                contents=contents,
                config=config,
                on_chunk=on_chunk,
            )
            logger.info(
                "Advisor suggestion ready in %.0fms (TTFT=%.0fms, explicit_cache=%s)",
                total_ms,
                ttft_ms,
                ctx.explicit_cache_used,
            )
            return result
