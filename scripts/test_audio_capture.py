#!/usr/bin/env python3
"""Milestone 1 Test Script: Record N seconds of system audio to 16kHz Mono WAV & verify audio pipeline.

Usage:
    .venv/bin/python scripts/test_audio_capture.py --self-test
    .venv/bin/python scripts/test_audio_capture.py --seconds 5 --output test_capture.wav
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import sys
import time
import wave

import numpy as np

# Ensure project root is on sys.path when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.base import AudioChunk, SilenceGate, compute_rms_int16, push_drop_oldest
from src.audio.factory import create_audio_capturer
from src.config import load_settings


def run_self_test() -> int:
    """Offline unit verification of config, RMS SilenceGate, bounded drop-oldest queue, and factory."""
    print("Running Milestone 1 offline self-tests...")

    # 1. Config loader check
    settings = load_settings()
    assert settings.audio.sample_rate == 16000
    assert settings.audio.channels == 1
    assert settings.audio.chunk_bytes == settings.audio.chunk_samples * settings.audio.channels * 2
    assert settings.llm.translator_model == "gemini-3.5-flash-lite"
    print(f"  [PASS] Config loaded: {settings.audio.sample_rate}Hz, {settings.audio.chunk_ms}ms ({settings.audio.chunk_bytes}B)")

    # 2. RMS & SilenceGate check (with hangover window)
    gate = SilenceGate(rms_threshold=120.0, hangover_sec=1.5)
    silent_pcm = np.zeros(1280, dtype="<i2").tobytes()
    loud_pcm = (np.sin(np.linspace(0, 20 * np.pi, 1280)) * 4000).astype("<i2").tobytes()

    rms0, active0 = gate.evaluate(silent_pcm, now=0.0)
    assert rms0 == 0.0 and active0 is False

    rms1, active1 = gate.evaluate(loud_pcm, now=1.0)
    assert rms1 > 2000.0 and active1 is True

    # Within hangover (1.0 + 1.0 = 2.0 <= 1.0 + 1.5)
    rms2, active2 = gate.evaluate(silent_pcm, now=2.0)
    assert rms2 == 0.0 and active2 is True

    # Past hangover (1.0 + 2.0 = 3.0 > 1.0 + 1.5)
    rms3, active3 = gate.evaluate(silent_pcm, now=3.0)
    assert rms3 == 0.0 and active3 is False
    print(f"  [PASS] RMS & SilenceGate hangover verified (loud RMS={rms1:.1f})")

    # 3. Bounded drop-oldest queue check
    q: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=3)
    for i in range(5):
        dropped = push_drop_oldest(q, AudioChunk(pcm=bytes([i]), rms=float(i)))
        if i < 3:
            assert not dropped
        else:
            assert dropped
    remaining = [q.get_nowait().pcm[0] for _ in range(3)]
    assert remaining == [2, 3, 4], f"Expected [2, 3, 4], got {remaining}"
    print("  [PASS] Bounded drop-oldest queue verified")

    # 4. Platform factory check
    capturer = create_audio_capturer(settings.audio)
    assert capturer is not None
    print(f"  [PASS] Platform factory created: {type(capturer).__name__}")

    print("\nAll Milestone 1 self-tests PASSED!")
    return 0


async def record_live_audio(seconds: float, output_path: Path, speaker_filter: str) -> int:
    settings = load_settings()
    capturer = create_audio_capturer(settings.audio)
    queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=settings.audio.queue_maxsize)

    print(f"Starting {type(capturer).__name__} for {seconds:.1f}s...")
    print("Hãy bật một đoạn YouTube / video tiếng Anh ngay bây giờ để kiểm tra thu âm hệ thống!")

    await capturer.start(queue)
    frames: list[bytes] = []
    speech_chunks = 0
    total_chunks = 0
    max_rms = 0.0
    t0 = time.monotonic()

    try:
        while (time.monotonic() - t0) < seconds:
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            if chunk.speaker != speaker_filter:
                continue

            frames.append(chunk.pcm)
            total_chunks += 1
            if chunk.is_speech:
                speech_chunks += 1
            if chunk.rms > max_rms:
                max_rms = chunk.rms

            # Compact live VU meter every ~3 chunks (~240ms)
            if total_chunks % 3 == 0:
                elapsed = time.monotonic() - t0
                bars = min(30, int(chunk.rms / 200))
                tag = "SPEECH " if chunk.is_speech else "silence"
                print(
                    f"  [{elapsed:4.1f}s/{seconds:4.1f}s] {tag} | RMS={chunk.rms:6.1f} | "
                    f"{'#' * bars:<30}"
                )
    finally:
        await capturer.stop()

    if not frames:
        print("\n[FAIL] Không thu được chunk âm thanh nào! Kiểm tra lại PipeWire/PulseAudio hoặc BlackHole.")
        return 1

    pcm_all = b"".join(frames)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(settings.audio.channels)
        wf.setsampwidth(2)
        wf.setframerate(settings.audio.sample_rate)
        wf.writeframes(pcm_all)

    recorded_sec = len(pcm_all) / (settings.audio.sample_rate * settings.audio.channels * 2)
    print("\n" + "=" * 64)
    print(f"[PASS] Đã ghi xong: {output_path}")
    print(
        f"  Thời lượng: {recorded_sec:.2f}s | Chunks: {total_chunks} "
        f"(speech={speech_chunks}, dropped={capturer.dropped_chunks}) | Max RMS: {max_rms:.1f}"
    )
    if max_rms < 10.0:
        print(
            "  [WARN] Tín hiệu gần như im lặng (Max RMS < 10). "
            "Đảm bảo bạn đang phát âm thanh trên đúng Output device!"
        )
    else:
        print(
            f"  Mẹo test end-to-end với Deepgram + Gemini:\n"
            f"    .venv/bin/python scripts/poc_milestone0.py --wav {output_path}"
        )
    print("=" * 64)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Teams Copilot Milestone 1 Audio Capture Test")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit checks only")
    parser.add_argument("--seconds", type=float, default=5.0, help="Recording duration in seconds")
    parser.add_argument("--output", type=Path, default=Path("test_capture.wav"), help="Output WAV path")
    parser.add_argument("--speaker", choices=["THEM", "ME"], default="THEM", help="Channel to save")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    return asyncio.run(record_live_audio(args.seconds, args.output, args.speaker))


if __name__ == "__main__":
    sys.exit(main())
