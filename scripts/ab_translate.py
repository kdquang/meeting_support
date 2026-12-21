#!/usr/bin/env python3
"""A/B Translation Comparison Script (T2 + T3 acceptance check).

Reads finalized [THEM] English utterances from transcripts/*.md (or sample IT sentences if empty),
translates each sentence with the OLD verbose Vietnamese prompt vs NEW compact EN prompt (T2 + T3),
measures input token savings & latency, and writes a side-by-side Markdown table.

Usage:
    .venv/bin/python scripts/ab_translate.py --limit 10 --output ab_translation_report.md
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from google import genai
from google.genai import types

from src.config import load_settings
from src.core.context_loader import load_glossary
from src.core.llm_engine import _truncate_words, is_trivial_filler, try_local_social_translation
from src.core.prompts import build_translator_prompt

LINE_RE = re.compile(r"^- \[\d{2}:\d{2}:\d{2}\] \*\*\[THEM\]\*\* (.+)$")

SAMPLE_SENTENCES = [
    "Alright team, let's walk through the production migration plan for this week.",
    "First, we noticed that the BigQuery transform job is still taking around forty five minutes during peak hours, which puts us really close to our 7AM say window.",
    "Second, if we partition the staging tables by event date and cluster by ten and we should be able to bring the runtime down to under fifteen minutes.",
    "Before we merge this on Thursday, can someone confirm whether Infra has already granted the IAM permission for the Airflow DAG backfill?",
    "Okay. Got it.",
    "Also, it keeps failing on the retry step whenever the schema changes.",
]


def build_old_translator_prompt(glossary_terms: list[str]) -> str:
    glossary_block = ", ".join(glossary_terms) if glossary_terms else "BigQuery, Airflow, ETL, SLA, IAM"
    return (
        "Bạn là phiên dịch viên họp kỹ thuật IT thời gian thực (Anh -> Việt).\n"
        "Phong cách dịch:\n"
        "- Dịch tự nhiên, ngắn gọn như kỹ sư phần mềm Việt Nam nói chuyện trong buổi họp (tránh dịch cứng như 'đội ngũ', 'di chuyển dữ liệu', 'ngày sự kiện').\n"
        "- Giữ nguyên tiếng Anh các từ IT quen thuộc: team, migrate, deploy, merge, query, job, pipeline, partition, cluster, staging, production, table, schema, blocker, ticket, sprint, release, runtime, SLA, và danh sách thuật ngữ bên dưới.\n"
        "- Luôn viết số bằng chữ số (15 phút, 45 phút, 7h sáng) thay vì viết bằng chữ.\n"
        "- Nếu STT nghe nhầm nhẹ ở thuật ngữ kỹ thuật (ví dụ 'say window' -> 'SLA window', 'ten and' -> 'tenant'), tự sửa theo ngữ cảnh.\n"
        "- Bỏ từ đệm (um, uh, you know, like). CHỈ xuất đúng bản dịch tiếng Việt trên 1 dòng, không giải thích.\n\n"
        "Ví dụ chuẩn:\n"
        "EN: Alright team, let's walk through the production migration plan for this week.\n"
        "VI: OK team, cùng xem qua kế hoạch migrate production tuần này nhé.\n"
        "EN: If we partition the staging tables by event date, we can bring runtime under fifteen minutes.\n"
        "VI: Nếu partition các bảng staging theo event_date, ta có thể giảm runtime xuống dưới 15 phút.\n\n"
        f"Thuật ngữ dự án cần giữ nguyên: {glossary_block}"
    )


def collect_sentences(transcript_dir: Path, limit: int) -> list[str]:
    sentences: list[str] = []
    if transcript_dir.exists():
        for md in sorted(transcript_dir.glob("*.md")):
            for line in md.read_text(encoding="utf-8", errors="replace").splitlines():
                m = LINE_RE.match(line.strip())
                if m:
                    sentences.append(m.group(1).strip())
                    if len(sentences) >= limit:
                        return sentences
    return sentences if sentences else SAMPLE_SENTENCES[:limit]


async def call_once(
    client: genai.Client,
    model: str,
    system_instruction: str,
    contents: str,
) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    thinking_cfg = (
        types.ThinkingConfig(thinking_budget=0)
        if "2.5" in model
        else types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    )
    resp = await client.aio.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            max_output_tokens=160,
            thinking_config=thinking_cfg,
        ),
    )
    ms = (time.perf_counter() - t0) * 1000
    prompt_tok = int(getattr(getattr(resp, "usage_metadata", None), "prompt_token_count", 0) or 0)
    return (resp.text or "").strip().replace("\n", " "), prompt_tok, ms


async def main() -> int:
    parser = argparse.ArgumentParser(description="A/B compare Old vs New (T2+T3+T4) translator prompts")
    parser.add_argument("--limit", type=int, default=12, help="Max utterances to compare")
    parser.add_argument("--output", type=Path, default=Path("ab_translation_report.md"))
    parser.add_argument("--model", type=str, default=None, help="Override translator model ID")
    args = parser.parse_args()

    settings = load_settings()
    model = args.model or settings.llm.translator_model
    glossary = load_glossary(settings.context_path)
    sentences = collect_sentences(settings.transcript_dir, args.limit)

    old_sys = build_old_translator_prompt(glossary)
    new_sys = build_translator_prompt(glossary)

    client = genai.Client(api_key=settings.gemini_api_key)
    rows: list[str] = [
        f"# A/B Translation Comparison (`{model}`)\n",
        f"- Sentences compared: {len(sentences)}\n",
        f"- Old system prompt length: {len(old_sys)} chars | New system prompt length: {len(new_sys)} chars\n\n",
        "| # | English ([THEM]) | Old Prompt (VI) | New Prompt T2+T3+T4 (VI) | Prompt Tokens (Old -> New) |\n",
        "| :--- | :--- | :--- | :--- | :--- |\n",
    ]

    old_tok_sum = 0
    new_tok_sum = 0
    prev_sentence: str | None = None

    try:
        for idx, text in enumerate(sentences, start=1):
            if is_trivial_filler(text):
                continue

            old_vi, old_tok, _ = await call_once(client, model, old_sys, text)
            old_tok_sum += old_tok

            local_vi = try_local_social_translation(text)
            if local_vi is not None:
                new_vi = f"{local_vi} *(local T4, 0 tok)*"
                new_tok = 0
            else:
                new_contents = (
                    f"[PREV] {_truncate_words(prev_sentence, 25)}\n[NOW] {text}"
                    if prev_sentence
                    else f"[NOW] {text}"
                )
                new_vi, new_tok, _ = await call_once(client, model, new_sys, new_contents)
                new_tok_sum += new_tok

            prev_sentence = text
            esc = lambda s: s.replace("|", "\\|")
            rows.append(
                f"| {idx} | {esc(text)} | {esc(old_vi)} | {esc(new_vi)} | {old_tok} -> {new_tok} |\n"
            )
            print(f"[{idx}/{len(sentences)}] {old_tok} -> {new_tok} tok | NEW: {new_vi}")
    finally:
        await client.aio.aclose()

    pct = (1.0 - (new_tok_sum / old_tok_sum)) * 100.0 if old_tok_sum > 0 else 0.0
    rows.append(
        f"\n**Total input tokens:** Old = `{old_tok_sum}` vs New = `{new_tok_sum}` "
        f"(**{pct:+.1f}% savings**)\n"
    )
    args.output.write_text("".join(rows), encoding="utf-8")
    print(f"\nSaved A/B report to {args.output} (Input token savings: {pct:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
