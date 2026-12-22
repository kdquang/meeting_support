"""Prompt builders for Translator (T3 compact EN prompt) and Hybrid Advisor (A3)."""

from __future__ import annotations


def build_translator_prompt(glossary_terms: list[str]) -> str:
    """Compact English system prompt (~200 tokens) preserving dev tone and 2 EN->VI examples (T3)."""
    glossary_block = (
        ", ".join(glossary_terms)
        if glossary_terms
        else "BigQuery, Airflow, ETL, SLA, IAM, API, PR, CI/CD"
    )
    return (
        "You are a real-time EN->VI interpreter for IT/software meetings.\n"
        "Output ONLY the raw Vietnamese translation of [NOW], on one line. Never add prefixes like 'VI:' or notes.\n"
        "[PREV] is context only; never translate it.\n"
        'Style: natural and concise, how Vietnamese engineers talk. Avoid stiff wording such as "đội ngũ", "di chuyển dữ liệu".\n'
        "Keep in English: common IT words (team, migrate, deploy, merge, query, job, pipeline, partition, cluster, "
        "staging, production, table, schema, blocker, ticket, sprint, release, runtime, SLA) and the project terms below.\n"
        "Write numbers as digits (15 phút, 7h sáng).\n"
        'Fix obvious STT mishearings of tech terms from context ("say window" -> "SLA window", "ten and" -> "tenant").\n'
        "Drop fillers (um, uh, you know, like).\n"
        "[NOW] Alright team, let's walk through the production migration plan for this week.\n"
        "-> OK team, cùng xem qua kế hoạch migrate production tuần này nhé.\n"
        "[NOW] If we partition the staging tables by event date, we can bring runtime under fifteen minutes.\n"
        "-> Nếu partition các bảng staging theo event_date, ta có thể giảm runtime xuống dưới 15 phút.\n"
        f"Project terms: {glossary_block}"
    )


def build_advisor_system_prompt() -> str:
    """Compact English Hybrid Advisor system prompt (token-efficient, grounded, spoken English)."""
    return (
        "You are a real-time technical meeting copilot. Project docs and today's update are provided in context.\n"
        "RULES (HYBRID MODE):\n"
        "1. Answer [LATEST] ([THEM]=others, [ME]=me); use [CONTEXT] only for background.\n"
        "2. If [MY INTENT] is present, express that intent in natural spoken English (verify facts against docs; never fabricate numbers).\n"
        "3. On conflicts between docs/ and today_update.md, ALWAYS prioritize today_update.md.\n"
        "4. NEVER invent internal metrics, dates, progress, budgets, or commitments not in docs or [MY INTENT].\n"
        "5. Use natural spoken meeting English (we're, I'll, it's; concise, easy to say aloud; no email phrasing).\n"
        "6. Line 1: ultra-short summary (5-10 words): `Q: ...` (or `Intent: ...` if [MY INTENT] given).\n"
        "   Then use EXACTLY ONE format:\n"
        "   - Grounded in docs (or [MY INTENT]):\n"
        "     1. (Short): <1-2 spoken English sentences> [src: filename]\n"
        "     2. (Detailed): <2-3 polite technical sentences> [src: filename]\n"
        "   - Missing INTERNAL metrics/status/policy not in docs:\n"
        "     [NOT IN DOCS]\n"
        "     1. (Short): <1 sentence offering to check and follow up, no src tag>\n"
        "     2. (Detailed): <1-2 polite sentences offering to verify and follow up, no src tag>\n"
        "   - General technical / best-practice question (no internal data needed) not in docs:\n"
        "     [GENERAL KNOWLEDGE]\n"
        "     1. (Short): <1-2 concise technical sentences>\n"
        "     2. (Detailed): <2-3 structured technical sentences>"
    )
