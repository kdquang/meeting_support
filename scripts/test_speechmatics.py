#!/usr/bin/env python3
"""Offline tests for the Speechmatics STT client, using a fake server on localhost.

    .venv/bin/python scripts/test_speechmatics.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
import time

from aiohttp import WSMsgType, web

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.base import AudioChunk
from src.config import BudgetConfig, PricingConfig, Settings, load_settings
from src.core import stt_speechmatics
from src.core.stt_factory import FailoverSTTClient, resolve_stt_providers
from src.core.usage_tracker import UsageTracker

KEY = "sm-test-key"


class FakeServer:
    """Speaks the Agent STT protocol: one final segment after every 5 audio frames."""

    def __init__(self) -> None:
        self.starts: list[dict] = []
        self.auth: list[str] = []
        self.ended: list[tuple[int, int]] = []  # (frames received, last_seq_no) per clean close
        self.script: list[str] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        step = self.script.pop(0) if self.script else ""
        self.auth.append(request.headers.get("Authorization", ""))
        if step == "http401":
            return web.Response(status=401)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.starts.append(await ws.receive_json())
        if step:
            await ws.send_json({"message": "Error", "type": step, "reason": "scripted"})
            return ws
        await ws.send_json({"message": "RecognitionStarted", "id": "x"})
        frames = 0
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                assert len(msg.data) == 2560
                frames += 1
                meta = {"start_time": 0.0, "end_time": 1.0}
                if frames % 5 == 3:
                    seg = {"transcript": "We need to"}
                    await ws.send_json({"message": "AddPartialSegment", "segment": seg, "metadata": meta})
                elif frames % 5 == 0:
                    seg = {"transcript": f"Sentence {frames // 5}."}
                    await ws.send_json({"message": "AddSegment", "segment": seg, "metadata": meta})
            elif msg.type == WSMsgType.TEXT:
                self.ended.append((frames, msg.json()["last_seq_no"]))
                seg = {"transcript": "Last words."}
                await ws.send_json({"message": "AddSegment", "segment": seg, "metadata": {}})
                await ws.send_json({"message": "EndOfTranscript"})
                break
        return ws


def make_settings(url: str = "", **stt) -> Settings:
    stt = {"provider": "speechmatics", "fallback_provider": "none", "speechmatics_endpoint": url, **stt}
    return Settings(stt=stt, speechmatics_api_key=KEY)


async def wait_for(condition, timeout: float = 6.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


async def speak(queue: asyncio.Queue, chunks: int) -> None:
    for _ in range(chunks):
        await queue.put(AudioChunk(pcm=b"\x01\x02" * 640))
        await asyncio.sleep(0.005)


def test_provider_selection() -> None:
    assert load_settings().stt.provider == "speechmatics"  # The shipped config.yaml must stay valid

    def pick(provider: str, fallback: str = "none", **keys: str) -> list[str]:
        stt = {"provider": provider, "fallback_provider": fallback}
        return resolve_stt_providers(Settings(stt=stt, **{f"{k}_api_key": v for k, v in keys.items()}))

    dg, aai, sm = {"deepgram": "k"}, {"assemblyai": "k"}, {"speechmatics": "k"}
    assert pick("speechmatics", "assemblyai", **sm, **aai) == ["speechmatics", "assemblyai"]
    assert pick("speechmatics", "assemblyai", **aai) == ["assemblyai"]
    assert pick("speechmatics", "assemblyai", speechmatics="your_key_here", **aai) == ["assemblyai"]
    assert pick("speechmatics") == ["speechmatics"]
    assert pick("deepgram", "assemblyai", **dg, **aai) == ["deepgram", "assemblyai"]
    assert pick("deepgram", "assemblyai", **aai) == ["assemblyai"]
    assert pick("deepgram", "none", **aai) == ["deepgram"]
    assert pick("assemblyai", "deepgram", **dg) == ["deepgram"]
    assert pick("auto", **dg, **aai, **sm) == ["speechmatics", "assemblyai", "deepgram"]
    assert pick("auto") == ["speechmatics"]
    print("  [PASS] Provider order and fallback verified")


def test_costs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        budget = BudgetConfig(speechmatics_daily_soft_usd=0.1, speechmatics_daily_hard_usd=0.2)
        tracker = UsageTracker(Path(tmp), PricingConfig(speechmatics_per_min=0.0034), budget)
        assert tracker.format_header_cost("speechmatics").startswith("SM $0.000 | ")
        tracker.add_stt_bytes(32000 * 3600, provider="speechmatics")
        st = tracker.get_budget_status()
        assert abs(st.speechmatics_today_usd - 0.204) < 1e-9 and st.today_total_usd == st.speechmatics_today_usd
        assert st.speechmatics_hard_hit and st.stt_hard_hit and not st.assemblyai_hard_hit
        assert "Speechmatics: THEM=60.00m" in tracker.format_session_summary()
        assert "Total=$0.2040" in tracker.format_session_summary()
    print("  [PASS] Speechmatics cost and daily cap verified")


async def test_sentences_and_idle(server: FakeServer, url: str) -> None:
    said: list[str] = []
    interim: list[str] = []
    billed = [0]
    client = stt_speechmatics.SpeechmaticsSTTClient(
        make_settings(url),
        glossary_terms=["BigQuery", " ", "SLA"],
        on_utterance=lambda t, s: said.append(t),
        on_interim=lambda t, s: interim.append(t),
        on_audio_bytes=lambda n, s: billed.__setitem__(0, billed[0] + n),
    )
    queue: asyncio.Queue = asyncio.Queue()
    t0 = time.monotonic()
    await client.start(queue)
    await speak(queue, 20)  # 20 chunks of 40ms = 10 frames
    await wait_for(lambda: said[:2] == ["Sentence 1.", "Sentence 2."])
    assert interim and server.auth == [f"Bearer {KEY}"]
    config = server.starts[0]["transcription_config"]
    assert config["additional_vocab"] == ["BigQuery", "SLA"] and config["emit_sentences"] is True
    assert server.starts[0]["turn_config"] == {"min_turn_silence": 0.6}

    # No audio: the session must end by itself, keep the last words, and stop billing
    await wait_for(lambda: server.ended)
    frames, last_seq = server.ended[0]
    assert frames == last_seq > 10  # Includes the silence that lets the sentence end
    await wait_for(lambda: said[-1] == "Last words.")
    await asyncio.sleep(0.2)
    open_sec, billed_sec = time.monotonic() - t0, billed[0] / 32000
    await asyncio.sleep(0.5)
    assert billed[0] / 32000 == billed_sec and 1.5 < billed_sec <= open_sec
    assert len(server.starts) == 1

    said.clear()
    await speak(queue, 10)  # Sound again: a new session, and its first chunk is not lost
    await wait_for(lambda: said == ["Sentence 1."])
    assert len(server.starts) == 2
    t0 = time.monotonic()
    await client.stop()
    assert time.monotonic() - t0 < 2.0
    print("  [PASS] Sentences, idle close, billing stop, and reconnect on sound verified")


async def test_early_and_held_sentences() -> None:
    """Live text gives finished sentences early; a sentence cut off by a hesitation waits for its rest."""
    stt_speechmatics.HOLD_SEC = 0.1
    said: list[str] = []
    client = stt_speechmatics.SpeechmaticsSTTClient(make_settings(), on_utterance=lambda t, s: said.append(t))

    async def play(*steps) -> list[str]:
        said.clear()

        async def messages(_ws):
            for step in steps:
                if isinstance(step, float):
                    await asyncio.sleep(step)
                    continue
                kind = "AddPartialSegment" if step.startswith("~") else "AddSegment"
                yield {"message": kind, "segment": {"transcript": step.lstrip("~")}}

        client._messages = messages
        await client._receive(None)
        return said

    early = ("~It went fine.", "~It went fine. We are", "~It went fine. We are all done")
    assert await play(*early) == ["It went fine."]  # Before the server confirms it
    assert await play(*early, "It went fine.", "~We are all done", "We are all done.") == [
        "It went fine.",
        "We are all done.",
    ]
    # The server may join what was already shown with the rest
    assert await play(*early, "It went fine, we are all done.") == ["It went fine.", "we are all done."]
    assert await play("The problem is.", 0.05, "~That", 0.2, "That it is late.") == [
        "The problem is That it is late."
    ]
    assert await play("The problem is.", 0.05) == [] and client.pending_text == "The problem is"
    await asyncio.sleep(0.1)
    assert said == ["The problem is"] and client.pending_text == ""  # Nobody went on
    print("  [PASS] Early sentences and hesitations verified")


async def test_errors(server: FakeServer, url: str) -> None:
    said: list[str] = []
    status: list[str] = []
    server.script = ["quota_exceeded"]
    client = FailoverSTTClient(
        make_settings(url), on_utterance=lambda t, s: said.append(t), on_status=status.append
    )
    queue: asyncio.Queue = asyncio.Queue()
    await client.start(queue)
    await wait_for(lambda: len(server.starts) == 2)  # Temporary error: tries again
    await speak(queue, 10)
    await wait_for(lambda: said == ["Sentence 1."])
    await client.stop()

    for bad, shown in (
        ("http401", "Lỗi Speechmatics Key (401)"),
        ("not_authorised", "Lỗi Speechmatics Key (401)"),
        ("timelimit_exceeded", "Lỗi Speechmatics hết hạn mức (402)"),
    ):
        server.script = [bad]
        status.clear()
        await client.start(asyncio.Queue())
        await wait_for(lambda: shown in status)
        await client.stop()
    assert all(KEY not in s for s in status)
    print("  [PASS] Retry after a temporary error and wrong-key message verified")


async def main() -> int:
    print("Running Speechmatics tests...")
    test_provider_selection()
    test_costs()
    await test_early_and_held_sentences()
    stt_speechmatics.IDLE_CLOSE_SEC = 2.0
    runners = []

    async def run(test) -> None:
        server = FakeServer()
        app = web.Application()
        app.router.add_get("/v2/agent", server.handle)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        runners.append(runner)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        await test(server, f"ws://127.0.0.1:{runner.addresses[0][1]}/v2/agent")

    try:
        await asyncio.gather(run(test_sentences_and_idle), run(test_errors))
    finally:
        await asyncio.gather(*(r.cleanup() for r in runners))
    print("\nALL SPEECHMATICS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
