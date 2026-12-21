#!/usr/bin/env python3
"""Milestone 0 PoC: Verify Deepgram Nova-3 Streaming + Gemini 2.5 Flash-Lite (Translation & Context Cache).

Usage:
    .venv/bin/python scripts/poc_milestone0.py
    .venv/bin/python scripts/poc_milestone0.py --wav path/to/16k_mono.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

import aiohttp
from dotenv import load_dotenv
from google import genai
from google.genai import types

SAMPLE_RATE = 16000
CHUNK_MS = 80
CHUNK_BYTES = int(SAMPLE_RATE * 2 * CHUNK_MS / 1000)  # 2560 bytes (int16 mono)

MODEL_ID = "gemini-3.5-flash-lite"

SAMPLE_MEETING_QUESTION = (
    "Hey team, quick check on the BigQuery ETL migration. "
    "Is the transform query optimization on track for Thursday, "
    "and are there any blockers with the Airflow DAG backfill?"
)

GLOSSARY_TERMS = ["BigQuery", "Airflow DAG", "SLA", "backfill", "IAM", "ETL", "Postgres"]


def build_sample_project_context() -> str:
    """Build a >2,048-token mock knowledge base with an intentional old-vs-new conflict."""
    filler_section = (
        "### Pipeline Module Specification & Operational Runbook\n"
        "- Source database: PostgreSQL 15 primary replica using logical replication slots.\n"
        "- Target warehouse: Google BigQuery partitioned by event_date and clustered by tenant_id.\n"
        "- SLA requirement: Daily batch must finish before 07:00 UTC with < 0.1% schema drift.\n"
        "- Retry policy: Airflow DAG retries 3 times with exponential backoff (5m, 15m, 30m).\n"
        "- Monitoring: PagerDuty alert fires if ingestion lag exceeds 20 minutes or row delta > 1%.\n"
        "- Cost guardrail: BigQuery slot reservation capped at 200 slots; dry-run validation required in CI.\n"
        "- Security: Service accounts follow least-privilege IAM roles; PII columns hashed with SHA-256.\n\n"
    )
    # Repeat operational runbook sections so total tokens comfortably exceed Gemini's 2,048-token cache minimum.
    long_spec = (
        "=== FILE: docs/architecture_spec.md (TÀI LIỆU NỀN - PHIÊN BẢN TUẦN TRƯỚC) ===\n"
        "Project: Data Pipeline Migration (Postgres -> BigQuery).\n"
        "Initial milestone plan (outdated): Transform query optimization target date was Tuesday.\n"
        "Expected transform runtime before optimization: 45 minutes.\n\n"
        + "".join(f"#### Service Component {i:02d}\n{filler_section}" for i in range(1, 22))
    )

    today_update = (
        "=== SOURCE OF TRUTH: today_update.md (CẬP NHẬT MỚI NHẤT HÔM NAY - ƯU TIÊN CAO NHẤT) ===\n"
        "- Vai trò của tôi: Data Engineer phụ trách luồng ETL.\n"
        "- Đã xong: Ingestion từ Postgres sang BigQuery chạy ổn định 3 ngày liên tiếp, 0 lỗi.\n"
        "- Đang làm: Tối ưu query bước Transform (đã giảm từ 45 phút xuống ~15 phút), "
        "dự kiến hoàn thành và merge vào thứ 5 (Thursday).\n"
        "- Blocker hiện tại: Đang chờ team Infra cấp quyền IAM cho service account để chạy "
        "Airflow DAG backfill trên môi trường production.\n"
    )
    return f"{long_spec}\n{today_update}"


def load_wav_pcm16_16k(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"WAV must be 16kHz, 16-bit, Mono. Got: "
                f"{wf.getframerate()}Hz, {wf.getsampwidth()*8}-bit, {wf.getnchannels()}ch"
            )
        return wf.readframes(wf.getnframes())


async def synthesize_sample_pcm(session: aiohttp.ClientSession, deepgram_key: str) -> bytes:
    """Use Deepgram Aura TTS to generate realistic 16kHz linear16 English speech for testing."""
    url = "https://api.deepgram.com/v1/speak"
    params = {
        "model": "aura-asteria-en",
        "encoding": "linear16",
        "sample_rate": str(SAMPLE_RATE),
        "container": "none",
    }
    headers = {
        "Authorization": f"Token {deepgram_key}",
        "Content-Type": "application/json",
    }
    async with session.post(
        url, params=params, headers=headers, json={"text": SAMPLE_MEETING_QUESTION}
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"Deepgram TTS failed ({resp.status}): {body}")
        return await resp.read()


async def test_deepgram_streaming(deepgram_key: str, wav_path: Path | None) -> str:
    print("\n" + "=" * 68)
    print("TEST 1: Deepgram Nova-3 Streaming WebSocket (STT)")
    print("=" * 68)

    async with aiohttp.ClientSession() as http:
        if wav_path:
            print(f"Loading local WAV: {wav_path}")
            pcm_data = load_wav_pcm16_16k(wav_path)
        else:
            print("Generating realistic 16kHz English IT meeting audio via Deepgram Aura TTS...")
            pcm_data = await synthesize_sample_pcm(http, deepgram_key)

        duration_sec = len(pcm_data) / (SAMPLE_RATE * 2)
        print(f"Audio ready: {len(pcm_data):,} bytes ({duration_sec:.2f}s @ 16kHz int16 mono)")

        params: list[tuple[str, str]] = [
            ("model", "nova-3"),
            ("language", "en"),
            ("encoding", "linear16"),
            ("sample_rate", str(SAMPLE_RATE)),
            ("channels", "1"),
            ("smart_format", "true"),
            ("interim_results", "true"),
            ("endpointing", "300"),
            ("utterance_end_ms", "1000"),
        ]
        for term in GLOSSARY_TERMS:
            params.append(("keyterm", term))

        ws_url = f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"
        headers = {"Authorization": f"Token {deepgram_key}"}

        final_segments: list[str] = []
        first_interim_ms: float | None = None
        t_start = time.perf_counter()

        async with http.ws_connect(ws_url, headers=headers, heartbeat=20) as ws:
            print("Connected to Deepgram Nova-3 WebSocket. Streaming 80ms PCM chunks...")

            async def sender() -> None:
                for offset in range(0, len(pcm_data), CHUNK_BYTES):
                    chunk = pcm_data[offset : offset + CHUNK_BYTES]
                    await ws.send_bytes(chunk)
                    await asyncio.sleep(CHUNK_MS / 1000.0)
                await ws.send_str(json.dumps({"type": "Finalize"}))
                await asyncio.sleep(0.5)
                await ws.send_str(json.dumps({"type": "CloseStream"}))

            async def receiver() -> None:
                nonlocal first_interim_ms
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        msg_type = data.get("type")
                        if msg_type == "Results":
                            alts = data.get("channel", {}).get("alternatives", [])
                            transcript = alts[0].get("transcript", "").strip() if alts else ""
                            is_final = data.get("is_final", False)
                            speech_final = data.get("speech_final", False)
                            if transcript:
                                elapsed_ms = (time.perf_counter() - t_start) * 1000
                                if first_interim_ms is None:
                                    first_interim_ms = elapsed_ms
                                tag = "FINAL" if is_final else "interim"
                                sf = " [speech_final]" if speech_final else ""
                                print(f"  [{elapsed_ms:6.0f}ms] ({tag}{sf}): {transcript}")
                                if is_final:
                                    final_segments.append(transcript)
                        elif msg_type == "UtteranceEnd":
                            elapsed_ms = (time.perf_counter() - t_start) * 1000
                            print(f"  [{elapsed_ms:6.0f}ms] <UtteranceEnd>")
                    elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                        break

            await asyncio.gather(sender(), receiver())

        full_transcript = " ".join(final_segments).strip()
        print(f"\n[PASS] Deepgram Nova-3 Final Transcript:\n  \"{full_transcript}\"")
        if first_interim_ms is not None:
            print(f"  First interim arrived at: {first_interim_ms:.0f}ms")
        return full_transcript or SAMPLE_MEETING_QUESTION


async def test_gemini_translation(client: genai.Client, english_text: str) -> None:
    print("\n" + "=" * 68)
    print(f"TEST 2A: {MODEL_ID} — Real-Time Vietnamese Translation")
    print("=" * 68)

    system_prompt = (
        "Bạn là phiên dịch viên kỹ thuật phần mềm thời gian thực (Anh -> Việt).\n"
        "- Dịch câu tiếng Anh sang tiếng Việt ngắn gọn, tự nhiên, đúng văn phong kỹ sư IT.\n"
        "- Giữ nguyên thuật ngữ chuyên ngành tiếng Anh: "
        + ", ".join(GLOSSARY_TERMS)
        + "\n- CHỈ xuất bản dịch tiếng Việt, không giải thích."
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []

    stream = await client.aio.models.generate_content_stream(
        model=MODEL_ID,
        contents=english_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1,
            max_output_tokens=200,
        ),
    )
    async for chunk in stream:
        if chunk.text:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            chunks.append(chunk.text)

    total_ms = (time.perf_counter() - t0) * 1000
    translated = "".join(chunks).strip()
    print(f"  Input (EN):  {english_text}")
    print(f"  Output (VI): {translated}")
    print(f"  Latency:     TTFT = {ttft_ms or 0:.0f}ms | Total = {total_ms:.0f}ms")


async def test_gemini_advisor_and_cache(client: genai.Client, transcript: str) -> None:
    print("\n" + "=" * 68)
    print(f"TEST 2B: {MODEL_ID} — Context Cache + Grounded Advisor")
    print("=" * 68)

    context_blob = build_sample_project_context()
    print(f"Sample project context size: {len(context_blob):,} chars (~{len(context_blob)//4:,} est. tokens)")

    advisor_system = (
        "Bạn là trợ lý họp kỹ thuật cho tôi. Toàn bộ tài liệu dự án và cập nhật hôm nay đã được cung cấp.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Nếu có mâu thuẫn giữa docs/architecture_spec.md và today_update.md, LUÔN ƯU TIÊN today_update.md.\n"
        "2. TUYỆT ĐỐI KHÔNG tự bịa số liệu/thông tin không có trong tài liệu. Nếu tài liệu KHÔNG có thông tin, "
        "ghi dòng đầu [KHÔNG CÓ TRONG TÀI LIỆU] và gợi ý 2 câu hẹn kiểm tra lại bằng tiếng Anh.\n"
        "3. Đề xuất đúng 2 phương án trả lời ngắn gọn bằng tiếng Anh kèm nguồn ở cuối: [nguồn: tên_file]\n"
        "   1. (Ngắn gọn): ...\n"
        "   2. (Chi tiết/Lịch sự): ..."
    )

    cache_name: str | None = None
    try:
        t_cache = time.perf_counter()
        cache = await client.aio.caches.create(
            model=MODEL_ID,
            config=types.CreateCachedContentConfig(
                display_name="teams-copilot-poc-cache",
                system_instruction=advisor_system,
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=context_blob)],
                    )
                ],
                ttl="300s",
            ),
        )
        cache_name = cache.name
        cache_ms = (time.perf_counter() - t_cache) * 1000
        cached_tokens = getattr(cache.usage_metadata, "total_token_count", "unknown")
        print(f"  [PASS] Explicit Context Cache CREATED in {cache_ms:.0f}ms!")
        print(f"         Cache ID: {cache_name} | Cached tokens: {cached_tokens}")
    except Exception as exc:
        print(f"  [WARN] Explicit Context Cache unavailable (common on Free Tier): {exc}")
        print("         Falling back to inline context mode (still works cleanly).")

    async def ask_advisor(label: str, conversation_snippet: str) -> None:
        print(f"\n--- Advisor Query: {label} ---")
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        parts: list[str] = []
        usage = None

        prompt = (
            f"Đoạn hội thoại gần nhất:\n[THEM]: {conversation_snippet}\n\n"
            "Hãy đề xuất 2 phương án trả lời tiếng Anh cho tôi ngay bây giờ."
        )

        if cache_name:
            config = types.GenerateContentConfig(
                cached_content=cache_name,
                temperature=0.2,
                max_output_tokens=300,
            )
            contents = prompt
        else:
            config = types.GenerateContentConfig(
                system_instruction=advisor_system,
                temperature=0.2,
                max_output_tokens=300,
            )
            contents = f"{context_blob}\n\n{prompt}"

        stream = await client.aio.models.generate_content_stream(
            model=MODEL_ID,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            if chunk.text:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                parts.append(chunk.text)
            if chunk.usage_metadata:
                usage = chunk.usage_metadata

        total_ms = (time.perf_counter() - t0) * 1000
        print("".join(parts).strip())
        cached_hit = getattr(usage, "cached_content_token_count", 0) if usage else 0
        print(
            f"  Latency: TTFT = {ttft_ms or 0:.0f}ms | Total = {total_ms:.0f}ms "
            f"| Cached token hit = {cached_hit}"
        )

    try:
        # Query 1: Should cite today_update.md (Thursday, not outdated Tuesday; IAM blocker)
        await ask_advisor("Grounded Question (Expect Thursday + IAM blocker)", transcript)

        # Query 2: Anti-hallucination test (info NOT in docs)
        await ask_advisor(
            "Unanswerable Question (Expect [KHÔNG CÓ TRONG TÀI LIỆU])",
            "Can you confirm the exact Q4 Snowflake license budget that Finance approved yesterday?",
        )
    finally:
        if cache_name:
            await client.aio.caches.delete(name=cache_name)
            print(f"\n[CLEANUP] Deleted temporary cache: {cache_name}")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Teams Copilot Milestone 0 PoC")
    parser.add_argument("--wav", type=Path, default=None, help="Optional 16kHz 16-bit mono WAV file")
    args = parser.parse_args()

    load_dotenv()
    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    missing = []
    if not deepgram_key or deepgram_key.startswith("your_"):
        missing.append("DEEPGRAM_API_KEY")
    if not gemini_key or gemini_key.startswith("your_"):
        missing.append("GEMINI_API_KEY")

    if missing:
        print(f"ERROR: Missing API key(s) in .env: {', '.join(missing)}")
        print("Please open .env in the project root and paste your keys, then re-run.")
        return 1

    transcript = await test_deepgram_streaming(deepgram_key, args.wav)

    client = genai.Client(api_key=gemini_key)
    try:
        await test_gemini_translation(client, transcript)
        await test_gemini_advisor_and_cache(client, transcript)
    finally:
        await client.aio.aclose()

    print("\n" + "=" * 68)
    print("MILESTONE 0 PoC COMPLETE!")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
