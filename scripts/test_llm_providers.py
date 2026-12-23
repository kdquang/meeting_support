#!/usr/bin/env python3
"""Offline tests for pluggable LLM providers, using a fake OpenAI-compatible server on localhost.

    .venv/bin/python scripts/test_llm_providers.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time

from aiohttp import web

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from src.config import BudgetConfig, LLMConfig, PricingConfig, Settings, load_settings
from src.core.llm_engine import DualLLMEngine
from src.core.llm_providers import LLMApiError, resolve_llm_provider
from src.core.transcript_buffer import TranscriptBuffer
from src.core.usage_tracker import UsageTracker

KEY = "sk-test-secret-123"


class FakeServer:
    """Records requests; `script` holds one handler result per expected request."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.auth: list[str] = []
        self.script: list = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(await request.json())
        self.auth.append(request.headers.get("Authorization", ""))
        step = self.script.pop(0) if self.script else {"text": ["Xin ", "chào"]}
        if "status" in step:
            return web.json_response({"error": {"message": step["error"]}}, status=step["status"])
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if step.get("hang"):
            await asyncio.sleep(30)
        for _ in range(step.get("pings", 0)):  # Keep-alive comments while the model is stuck
            await resp.write(b": ping\n\n")
            await asyncio.sleep(0.5)
        events = [{"choices": [{"delta": {"content": t}}]} for t in step["text"]]
        if step.get("usage", True):
            events.append(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1000,
                        "prompt_tokens_details": {"cached_tokens": 400},
                        "completion_tokens": 100,
                        "completion_tokens_details": {"reasoning_tokens": 30},
                    },
                }
            )
        for event in events:
            await resp.write(f"data: {json.dumps(event)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp


def make_settings(base_url: str, context_dir: str, timeout_sec: float = 3.0) -> Settings:
    prices = {
        "small": {"input_per_m": 1.0, "output_per_m": 10.0, "cached_per_m": 0.1},
        "big": {"input_per_m": 2.0, "output_per_m": 20.0},
    }
    provider = {
        "base_url": base_url,
        "api_key_env": "FAKE_API_KEY",
        "translator_model": "small",
        "advisor_model": "big",
        "timeout_sec": timeout_sec,
        "prices": prices,
    }
    llm = {"provider": "fake", "providers": {"fake": provider}, "context_dir": context_dir}
    return Settings(llm=llm, llm_api_keys={"fake": KEY})


def test_provider_selection() -> None:
    real = load_settings().llm  # The shipped config.yaml must stay valid
    assert list(real.providers) == ["openai", "hhtech"]

    def pick(provider: str = "auto", gemini: str = "", **keys: str) -> str:
        llm = real.model_copy(update={"provider": provider})
        return resolve_llm_provider(Settings(llm=llm, gemini_api_key=gemini, llm_api_keys=keys))

    assert pick(hhtech="k") == "hhtech"
    assert pick(openai="k") == "openai"
    assert pick(openai="k", hhtech="k") == "openai"
    assert pick(openai="your_openai_api_key_here", hhtech="k") == "hhtech"  # Placeholder ignored
    assert pick(gemini="k") == "gemini"
    assert pick("hhtech", openai="k", hhtech="k") == "hhtech"
    for args, expected in (({}, "HHTECH_API_KEY"), ({"provider": "openai", "hhtech": "k"}, "OPENAI_API_KEY")):
        try:
            pick(**args)
            raise AssertionError("missing key must fail")
        except RuntimeError as exc:
            assert expected in str(exc)

    good = real.providers["hhtech"].model_dump()
    for bad in (
        {"provider": "typo"},
        {"providers": {"x": {**good, "base_url": "http://example.com/v1"}}},  # Key over plain HTTP
        {"providers": {"gemini": good}},
    ):
        try:
            LLMConfig(**bad)
            raise AssertionError(f"must be rejected: {bad}")
        except ValidationError:
            pass
    print("  [PASS] Provider selection, placeholder keys, and config validation verified")


async def test_translate_and_suggest(server: FakeServer, base_url: str, tmp: str) -> None:
    (Path(tmp) / "today_update.md").write_text("Ingestion done. " * 800, encoding="utf-8")  # > cache_min_chars
    tracker = UsageTracker(Path(tmp) / "usage", PricingConfig(), BudgetConfig())
    engine = DualLLMEngine(make_settings(base_url, tmp), TranscriptBuffer(), usage_tracker=tracker)
    await engine.initialize()
    try:
        assert await engine.translate_utterance("We need to migrate the database.") == "Xin chào"
        req = server.requests[-1]
        assert server.auth[-1] == f"Bearer {KEY}"
        assert req["model"] == "small" and req["reasoning_effort"] == "none"
        assert req["max_completion_tokens"] == 160 and req["temperature"] == 0.1
        assert [m["role"] for m in req["messages"]] == ["system", "user"]
        # 600 fresh input, 400 cached, 100 output (70 text + 30 reasoning)
        first_cost = (600 * 1.0 + 400 * 0.1 + 100 * 10.0) / 1e6
        assert abs(tracker.get_budget_status().gemini_today_usd - first_cost) < 1e-9

        for _ in range(2):  # Second call would use an explicit cache on Gemini; here it must stay inline
            assert await engine.generate_suggestions(override_transcript="Is ingestion done?") == "Xin chào"
        req = server.requests[-1]
        assert req["model"] == "big" and req["reasoning_effort"] == "low"
        assert "Ingestion done." in req["messages"][1]["content"]
        assert "Is ingestion done?" in req["messages"][1]["content"]
        assert engine.context_loader.context.cache_name is None

        before = tracker.get_budget_status().gemini_today_usd
        server.script = [{"text": ["Không có usage"], "usage": False}]
        await engine.translate_utterance("The server sent no usage data.")
        assert tracker.get_budget_status().gemini_today_usd > before
    finally:
        await engine.close()
    print("  [PASS] Translate, suggest, per-model cost, and missing-usage estimate verified")


async def test_refused_params(server: FakeServer, base_url: str, tmp: str) -> None:
    engine = DualLLMEngine(make_settings(base_url, tmp), TranscriptBuffer())
    try:
        server.requests.clear()
        server.script = [
            {"status": 400, "error": "Unsupported value: 'temperature' does not support 0.1"},
            {"status": 400, "error": "Invalid reasoning effort 'none'"},
            {"status": 400, "error": "Unrecognized request argument: max_completion_tokens"},
        ]
        assert await engine.translate_utterance("This server is picky about parameters.") == "Xin chào"
        assert len(server.requests) == 4
        assert await engine.translate_utterance("It should remember the refusals.") == "Xin chào"
        assert len(server.requests) == 5
        req = server.requests[-1]
        assert "temperature" not in req and "max_completion_tokens" not in req
        assert req["reasoning_effort"] == "minimal" and req["max_tokens"] == 160 + 1024
    finally:
        await engine.close()
    print("  [PASS] Refused parameters are dropped once and remembered")


async def test_errors(server: FakeServer, base_url: str, tmp: str) -> None:
    engine = DualLLMEngine(make_settings(base_url, tmp), TranscriptBuffer())
    try:
        server.requests.clear()
        server.script = [{"status": 502, "error": "bad gateway"}]
        assert await engine.translate_utterance("Retry after a gateway error.") == "Xin chào"
        assert len(server.requests) == 2

        server.script = [{"status": 401, "error": f"Incorrect API key: {KEY}"}]
        try:
            await engine.translate_utterance("The key is wrong.")
            raise AssertionError("401 must raise")
        except LLMApiError as exc:
            assert "401" in str(exc) and "API key không đúng" in str(exc) and KEY not in str(exc)

        server.script = [{"text": []}]
        try:
            await engine.translate_utterance("The answer is empty.")
            raise AssertionError("empty answer must raise")
        except LLMApiError as exc:
            assert "rỗng" in str(exc)

        # A stalled call must time out and must not block the next subtitle, even when the server
        # keeps the connection busy with pings
        for stall in ({"hang": True}, {"text": ["Quá muộn"], "pings": 20}):
            shown: list[str] = []
            server.script = [stall]
            t0 = time.monotonic()
            stalled = asyncio.create_task(engine.translate_utterance("This one stalls forever."))
            await asyncio.sleep(0.2)
            assert await engine.translate_utterance("This one still appears.", on_chunk=shown.append)
            assert "".join(shown) == "Xin chào" and time.monotonic() - t0 < 6.0, stall
            assert isinstance((await asyncio.gather(stalled, return_exceptions=True))[0], LLMApiError)
    finally:
        await engine.close()
    print("  [PASS] Retry, key redaction, empty answer, and timeout verified")


async def main() -> int:
    print("Running LLM provider tests...")
    test_provider_selection()
    # Each test has its own server so they can run at the same time
    runners = []

    async def run(test) -> None:
        server = FakeServer()
        app = web.Application()
        app.router.add_post("/v1/chat/completions", server.handle)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        runners.append(runner)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        with tempfile.TemporaryDirectory() as tmp:
            await test(server, f"http://127.0.0.1:{port}/v1", tmp)

    try:
        await asyncio.gather(run(test_translate_and_suggest), run(test_refused_params), run(test_errors))
    finally:
        await asyncio.gather(*(r.cleanup() for r in runners))
    print("\nALL LLM PROVIDER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
