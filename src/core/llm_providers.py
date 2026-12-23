"""Pluggable LLM backends: Gemini (google-genai) or any OpenAI-compatible API (OpenAI, HHTECH, ...).

`OpenAICompatClient` exposes the small part of `genai.Client` that DualLLMEngine uses
(`client.aio.models.generate_content[_stream]`), so the engine does not care which backend is active.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
from dataclasses import dataclass, field
import json
import logging
from types import SimpleNamespace
from typing import Any

import aiohttp
from google import genai
from google.genai import types

from src.config import LLMModelPrice, Settings, is_api_key_configured

logger = logging.getLogger(__name__)

# Lowest to highest; a server that refuses one level is retried with the next one up
REASONING_EFFORTS = ("none", "minimal", "low")
# Reasoning tokens count against the output limit, so leave room for them unless reasoning is off
REASONING_HEADROOM_TOKENS = 1024
# Optional parameters some servers/models refuse. "temperature" goes first because its error text
# may also mention reasoning.
OPTIONAL_PARAMS = (
    "temperature",
    "reasoning_effort",
    "stream_options",
    "max_completion_tokens",
    "max_tokens",
)
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
STATUS_HINTS = {
    401: "API key không đúng",
    402: "tài khoản hết tiền",
    403: "API key không có quyền dùng model này",
    404: "sai base_url hoặc tên model",
    429: "gọi quá nhanh hoặc hết hạn mức",
}


class LLMApiError(RuntimeError):
    """Error from an OpenAI-compatible server, worded so it can be shown in the UI."""

    def __init__(self, message: str, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(slots=True)
class LLMBackend:
    name: str
    client: Any
    translator_model: str
    advisor_model: str
    prices: dict[str, LLMModelPrice] = field(default_factory=dict)


def resolve_llm_provider(settings: Settings) -> str:
    """Return the backend to use: `llm.provider`, or with "auto" the first one that has a key."""
    llm = settings.llm
    env_names = {name: cfg.api_key_env for name, cfg in llm.providers.items()}
    env_names["gemini"] = "GEMINI_API_KEY"
    ready = [n for n in llm.providers if is_api_key_configured(settings.llm_api_keys.get(n, ""))]
    if is_api_key_configured(settings.gemini_api_key):
        ready.append("gemini")

    if llm.provider == "auto":
        if not ready:
            raise RuntimeError(
                f"Chưa có key AI. Điền ít nhất một key trong file .env: {', '.join(env_names.values())}."
            )
        return ready[0]
    if llm.provider not in ready:
        raise RuntimeError(f"Thiếu {env_names[llm.provider]} trong file .env.")
    return llm.provider


def create_llm_backend(settings: Settings) -> LLMBackend:
    name = resolve_llm_provider(settings)
    if name == "gemini":
        return LLMBackend(
            name=name,
            client=genai.Client(api_key=settings.gemini_api_key),
            translator_model=settings.llm.translator_model,
            advisor_model=settings.llm.advisor_model,
        )

    cfg = settings.llm.providers[name]
    for model in sorted({cfg.translator_model, cfg.advisor_model} - set(cfg.prices)):
        logger.warning(
            "No price for %s in llm.providers.%s.prices; costs will use the Gemini prices.", model, name
        )
    return LLMBackend(
        name=name,
        client=OpenAICompatClient(
            name=name,
            base_url=cfg.base_url,
            api_key=settings.llm_api_keys[name],
            timeout_sec=cfg.timeout_sec,
        ),
        translator_model=cfg.translator_model,
        advisor_model=cfg.advisor_model,
        prices=cfg.prices,
    )


def _wanted_effort(thinking: types.ThinkingConfig | None) -> str | None:
    if thinking is None:
        return None
    if thinking.thinking_budget == 0 or thinking.thinking_level == types.ThinkingLevel.MINIMAL:
        return "none"
    return "low"


def _to_gemini_usage(usage: dict[str, Any]) -> SimpleNamespace:
    """Map OpenAI usage to Gemini field names (OpenAI counts reasoning inside completion_tokens)."""
    completion = int(usage.get("completion_tokens") or 0)
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return SimpleNamespace(
        prompt_token_count=int(usage.get("prompt_tokens") or 0),
        cached_content_token_count=cached,
        candidates_token_count=max(0, completion - reasoning),
        thoughts_token_count=reasoning,
    )


class OpenAICompatClient:
    """Streams `/chat/completions` from any OpenAI-compatible server."""

    supports_context_cache = False  # No Gemini-style explicit cache; prompts are always sent inline

    def __init__(self, name: str, base_url: str, api_key: str, timeout_sec: float = 25.0) -> None:
        self.aio = self.models = self
        self._name = name
        self._url = f"{base_url}/chat/completions"
        self._api_key = api_key
        self._timeout_sec = timeout_sec
        self._session: aiohttp.ClientSession | None = None
        # Parameters each model has refused, so later calls do not repeat the failed attempt
        self._refused: dict[str, set[str]] = {}

    async def generate_content(self, model: str, contents: Any, config: Any) -> SimpleNamespace:
        parts = [c.text or "" async for c in self._stream(model, contents, config)]
        return SimpleNamespace(text="".join(parts))

    async def generate_content_stream(
        self, model: str, contents: Any, config: Any
    ) -> AsyncIterator[SimpleNamespace]:
        return self._stream(model, contents, config)

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=aiohttp.ClientTimeout(
                    total=self._timeout_sec * 4, sock_connect=10, sock_read=self._timeout_sec
                ),
                # Outlive normal pauses in speech so the next subtitle skips the TLS handshake
                connector=aiohttp.TCPConnector(keepalive_timeout=75),
            )
        return self._session

    def _build_payload(self, model: str, contents: Any, config: Any) -> dict[str, Any]:
        refused = self._refused.setdefault(model, set())
        user_text = contents if isinstance(contents, str) else "\n\n".join(p.text for p in contents)
        messages = [{"role": "user", "content": user_text}]
        if config.system_instruction:
            messages.insert(0, {"role": "system", "content": config.system_instruction})
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}

        if "stream_options" not in refused:
            payload["stream_options"] = {"include_usage": True}
        if "temperature" not in refused and config.temperature is not None:
            payload["temperature"] = config.temperature

        wanted = _wanted_effort(config.thinking_config)
        levels = REASONING_EFFORTS[REASONING_EFFORTS.index(wanted) :] if wanted else ()
        effort = next((e for e in levels if f"reasoning_effort={e}" not in refused), None)
        if effort is not None:
            payload["reasoning_effort"] = effort

        limit_param = "max_tokens" if "max_completion_tokens" in refused else "max_completion_tokens"
        if limit_param not in refused:
            headroom = 0 if effort == "none" else REASONING_HEADROOM_TOKENS
            payload[limit_param] = max(16, config.max_output_tokens or 1024) + headroom
        return payload

    def _learn_refused_param(self, model: str, payload: dict[str, Any], error: str) -> bool:
        """Remember which optional parameter the server refused. True means a retry is worthwhile."""
        error = error.lower()
        for param in OPTIONAL_PARAMS:
            keyword = "reasoning" if param == "reasoning_effort" else param
            if param in payload and keyword in error:
                refused = f"{param}={payload[param]}" if param == "reasoning_effort" else param
                self._refused[model].add(refused)
                logger.info("%s: %s refused %s; retrying without it.", self._name, model, refused)
                return True
        return False

    def _error_text(self, body: str) -> str:
        try:
            error = json.loads(body)["error"]
            text = str(error.get("message") or error) if isinstance(error, dict) else str(error)
        except (ValueError, KeyError, TypeError):
            text = body
        # Servers may echo the key back; never let it reach the UI or logs
        return " ".join(text.replace(self._api_key, "***").split())[:200]

    async def _stream(
        self, model: str, contents: Any, config: Any
    ) -> AsyncIterator[SimpleNamespace]:
        try:
            while True:  # Ends because each retry removes one more optional parameter
                payload = self._build_payload(model, contents, config)
                deadline = asyncio.get_running_loop().time() + self._timeout_sec
                # No redirects: the key must only ever go to the configured host
                async with self._http().post(self._url, json=payload, allow_redirects=False) as resp:
                    if resp.status == 200:
                        async for chunk in self._read_events(resp, payload, deadline):
                            yield chunk
                        return
                    status, error = resp.status, self._error_text(await resp.text(errors="replace"))
                if status in (400, 422) and self._learn_refused_param(model, payload, error):
                    continue
                hint = STATUS_HINTS.get(status, "máy chủ AI báo lỗi")
                raise LLMApiError(
                    f"{self._name}: {hint} (HTTP {status}, model {model}). {error}",
                    transient=status in TRANSIENT_STATUSES,
                )
        except asyncio.TimeoutError as exc:
            raise LLMApiError(
                f"{self._name}: model {model} không phản hồi trong {self._timeout_sec:.0f} giây."
            ) from exc
        except aiohttp.ClientError as exc:
            raise LLMApiError(f"{self._name}: mất kết nối ({exc}).", transient=True) from exc

    async def _read_events(
        self, resp: aiohttp.ClientResponse, payload: dict[str, Any], deadline: float
    ) -> AsyncIterator[SimpleNamespace]:
        usage: dict[str, Any] | None = None
        finish_reason = ""
        other_text = ""
        out_chars = 0

        while True:
            # Only real text extends the deadline: keep-alive pings reset sock_read, so a stuck model
            # would otherwise block the subtitles for as long as the server keeps pinging
            async with asyncio.timeout_at(deadline):
                raw = await resp.content.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                if line and not line.startswith((":", "event:", "id:", "retry:")):
                    other_text = (other_text + line)[:2000]
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                # Drain the end of the response so the connection can be reused
                with contextlib.suppress(asyncio.TimeoutError):
                    async with asyncio.timeout(0.5):
                        await resp.content.read()
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if event.get("error"):
                raise LLMApiError(f"{self._name}: {self._error_text(data)}")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                text = (choice.get("delta") or {}).get("content")
                if text:
                    deadline = asyncio.get_running_loop().time() + self._timeout_sec
                    out_chars += len(text)
                    yield SimpleNamespace(text=text, usage_metadata=None)

        if out_chars == 0:
            detail = self._error_text(other_text) or f"finish_reason={finish_reason or 'không rõ'}"
            raise LLMApiError(f"{self._name}: model {payload['model']} trả về rỗng. {detail}")
        if usage is None:
            # Without usage the monthly budget cap would never trigger, so estimate on the high side
            in_chars = sum(len(m["content"]) for m in payload["messages"])
            usage = {"prompt_tokens": in_chars // 3, "completion_tokens": out_chars // 2}
        yield SimpleNamespace(text=None, usage_metadata=_to_gemini_usage(usage))
