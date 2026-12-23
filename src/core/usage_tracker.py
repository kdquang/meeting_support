"""Real-time Deepgram & Gemini usage tracker with monthly JSON persistence and budget guardrails (B1/B3)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import time
from typing import Any, Literal

from src.audio.base import SpeakerLabel
from src.config import BudgetConfig, LLMModelPrice, PricingConfig

logger = logging.getLogger(__name__)

# 16kHz * 16-bit (2 bytes) * 1 channel = 32,000 bytes per second
BYTES_PER_SECOND_16K_MONO = 32000.0


STTProvider = Literal["deepgram", "assemblyai", "speechmatics"]


@dataclass(slots=True)
class BudgetStatus:
    deepgram_today_usd: float
    assemblyai_today_usd: float
    speechmatics_today_usd: float
    gemini_today_usd: float
    today_total_usd: float
    deepgram_month_usd: float
    assemblyai_month_usd: float
    speechmatics_month_usd: float
    gemini_month_usd: float
    session_minutes: float
    deepgram_soft_hit: bool
    deepgram_hard_hit: bool
    assemblyai_soft_hit: bool
    assemblyai_hard_hit: bool
    speechmatics_soft_hit: bool
    speechmatics_hard_hit: bool
    session_limit_hit: bool
    gemini_soft_hit: bool
    gemini_hard_hit: bool

    @property
    def stt_soft_hit(self) -> bool:
        return self.deepgram_soft_hit or self.assemblyai_soft_hit or self.speechmatics_soft_hit

    @property
    def stt_hard_hit(self) -> bool:
        return self.deepgram_hard_hit or self.assemblyai_hard_hit or self.speechmatics_hard_hit


def _empty_day_record() -> dict[str, Any]:
    return {
        "deepgram_them_sec": 0.0,
        "deepgram_me_sec": 0.0,
        "deepgram_usd": 0.0,
        "assemblyai_them_sec": 0.0,
        "assemblyai_me_sec": 0.0,
        "assemblyai_usd": 0.0,
        "speechmatics_them_sec": 0.0,
        "speechmatics_me_sec": 0.0,
        "speechmatics_usd": 0.0,
        "gemini_translate_calls": 0,
        "gemini_advisor_calls": 0,
        "gemini_input_tokens": 0,
        "gemini_cached_read_tokens": 0,
        "gemini_output_tokens": 0,
        "gemini_thoughts_tokens": 0,
        "gemini_translate_usd": 0.0,
        "gemini_advisor_usd": 0.0,
        "gemini_cache_storage_usd": 0.0,
        "gemini_usd": 0.0,
    }


class UsageTracker:
    """Tracks Deepgram audio seconds and Gemini token/cache costs across session, day, and month."""

    def __init__(
        self,
        usage_dir: Path,
        pricing: PricingConfig,
        budget: BudgetConfig,
        now_fn=datetime.now,
    ) -> None:
        self._usage_dir = usage_dir
        self._pricing = pricing
        self._budget = budget
        self._now_fn = now_fn
        self.llm_label = "Gemini"  # Shown in the UI; "gemini_*" fields hold the cost of any LLM provider
        self._session_start_mono = time.monotonic()

        self._month_key: str = ""
        self._month_data: dict[str, dict[str, Any]] = {}
        self._dirty = False

        # Session-only counters for clean shutdown summary
        self._session = _empty_day_record()
        self._ensure_month_loaded()

    def _month_file(self, month_key: str) -> Path:
        return self._usage_dir / f"usage_{month_key}.json"

    def _ensure_month_loaded(self) -> tuple[str, str]:
        now = self._now_fn()
        month_key = now.strftime("%Y-%m")
        day_key = now.strftime("%Y-%m-%d")

        if month_key != self._month_key:
            if self._month_key and self._dirty:
                self.flush()
            self._month_key = month_key
            self._month_data = {}
            path = self._month_file(month_key)
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self._month_data = raw
                except Exception as exc:
                    logger.warning("Failed loading usage file %s: %s", path, exc)

        if day_key not in self._month_data:
            self._month_data[day_key] = _empty_day_record()
        return month_key, day_key

    def add_deepgram_bytes(
        self,
        num_bytes: int,
        speaker: SpeakerLabel = "THEM",
        use_keyterms: bool = True,
    ) -> float:
        """Record actual PCM bytes sent to Deepgram and return incremental USD cost."""
        if num_bytes <= 0:
            return 0.0
        _, day_key = self._ensure_month_loaded()
        sec = num_bytes / BYTES_PER_SECOND_16K_MONO
        rate_per_min = self._pricing.deepgram_per_min + (
            self._pricing.deepgram_keyterm_per_min if use_keyterms else 0.0
        )
        usd = (sec / 60.0) * rate_per_min

        sec_field = "deepgram_them_sec" if speaker == "THEM" else "deepgram_me_sec"
        for bucket in (self._month_data[day_key], self._session):
            bucket[sec_field] = float(bucket.get(sec_field, 0.0)) + sec
            bucket["deepgram_usd"] = float(bucket.get("deepgram_usd", 0.0)) + usd

        self._dirty = True
        return usd

    def _add_session_bytes(self, provider: str, num_bytes: int, speaker: SpeakerLabel) -> float:
        """Record open-session time, expressed as 16kHz PCM bytes."""
        if num_bytes <= 0:
            return 0.0
        _, day_key = self._ensure_month_loaded()
        sec = num_bytes / BYTES_PER_SECOND_16K_MONO
        usd = (sec / 60.0) * getattr(self._pricing, f"{provider}_per_min")

        sec_field = f"{provider}_{'them' if speaker == 'THEM' else 'me'}_sec"
        usd_field = f"{provider}_usd"
        for bucket in (self._month_data[day_key], self._session):
            bucket[sec_field] = float(bucket.get(sec_field, 0.0)) + sec
            bucket[usd_field] = float(bucket.get(usd_field, 0.0)) + usd

        self._dirty = True
        return usd

    def add_stt_bytes(
        self,
        num_bytes: int,
        speaker: SpeakerLabel = "THEM",
        provider: STTProvider = "deepgram",
        use_keyterms: bool = True,
    ) -> float:
        if provider != "deepgram":
            return self._add_session_bytes(provider, num_bytes, speaker)
        return self.add_deepgram_bytes(
            num_bytes=num_bytes,
            speaker=speaker,
            use_keyterms=use_keyterms,
        )

    def add_gemini_usage(
        self,
        kind: Literal["translate", "advisor"],
        prompt_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        thoughts_tokens: int,
        price: LLMModelPrice | None = None,
    ) -> float:
        """Record LLM token usage without double-counting cached tokens inside prompt_tokens.

        `price` is the model's own price; without it the Gemini prices from `pricing:` apply.
        """
        if price is None:
            price = LLMModelPrice(
                input_per_m=self._pricing.gemini_input_per_m,
                output_per_m=self._pricing.gemini_output_per_m,
                cached_per_m=self._pricing.gemini_cache_read_per_m,
            )
        cached_rate = price.input_per_m if price.cached_per_m is None else price.cached_per_m
        _, day_key = self._ensure_month_loaded()
        prompt_tok = max(0, int(prompt_tokens or 0))
        cached_tok = max(0, int(cached_tokens or 0))
        non_cached_input = max(0, prompt_tok - cached_tok)
        out_tok = max(0, int(output_tokens or 0))
        think_tok = max(0, int(thoughts_tokens or 0))

        usd = (
            (non_cached_input / 1_000_000.0) * price.input_per_m
            + (cached_tok / 1_000_000.0) * cached_rate
            + ((out_tok + think_tok) / 1_000_000.0) * price.output_per_m
        )

        call_field = "gemini_translate_calls" if kind == "translate" else "gemini_advisor_calls"
        usd_field = "gemini_translate_usd" if kind == "translate" else "gemini_advisor_usd"

        for bucket in (self._month_data[day_key], self._session):
            bucket[call_field] = int(bucket.get(call_field, 0)) + 1
            bucket["gemini_input_tokens"] = int(bucket.get("gemini_input_tokens", 0)) + non_cached_input
            bucket["gemini_cached_read_tokens"] = int(bucket.get("gemini_cached_read_tokens", 0)) + cached_tok
            bucket["gemini_output_tokens"] = int(bucket.get("gemini_output_tokens", 0)) + out_tok
            bucket["gemini_thoughts_tokens"] = int(bucket.get("gemini_thoughts_tokens", 0)) + think_tok
            bucket[usd_field] = float(bucket.get(usd_field, 0.0)) + usd
            bucket["gemini_usd"] = float(bucket.get("gemini_usd", 0.0)) + usd

        self._dirty = True
        return usd

    def add_cache_storage(self, cached_tokens: int, duration_sec: float) -> float:
        """Record Gemini Context Cache storage cost = tokens * hours * rate."""
        if cached_tokens <= 0 or duration_sec <= 0:
            return 0.0
        _, day_key = self._ensure_month_loaded()
        hours = duration_sec / 3600.0
        usd = (cached_tokens / 1_000_000.0) * hours * self._pricing.gemini_cache_storage_per_m_hour

        for bucket in (self._month_data[day_key], self._session):
            bucket["gemini_cache_storage_usd"] = float(bucket.get("gemini_cache_storage_usd", 0.0)) + usd
            bucket["gemini_usd"] = float(bucket.get("gemini_usd", 0.0)) + usd

        self._dirty = True
        return usd

    def get_budget_status(self) -> BudgetStatus:
        _, day_key = self._ensure_month_loaded()
        day = self._month_data[day_key]
        dg_today = float(day.get("deepgram_usd", 0.0))
        aai_today = float(day.get("assemblyai_usd", 0.0))
        sm_today = float(day.get("speechmatics_usd", 0.0))
        gem_today = float(day.get("gemini_usd", 0.0))
        dg_month = sum(float(rec.get("deepgram_usd", 0.0)) for rec in self._month_data.values())
        aai_month = sum(float(rec.get("assemblyai_usd", 0.0)) for rec in self._month_data.values())
        sm_month = sum(float(rec.get("speechmatics_usd", 0.0)) for rec in self._month_data.values())
        gem_month = sum(float(rec.get("gemini_usd", 0.0)) for rec in self._month_data.values())
        session_min = (time.monotonic() - self._session_start_mono) / 60.0

        return BudgetStatus(
            deepgram_today_usd=dg_today,
            assemblyai_today_usd=aai_today,
            speechmatics_today_usd=sm_today,
            gemini_today_usd=gem_today,
            today_total_usd=dg_today + aai_today + sm_today + gem_today,
            deepgram_month_usd=dg_month,
            assemblyai_month_usd=aai_month,
            speechmatics_month_usd=sm_month,
            gemini_month_usd=gem_month,
            session_minutes=session_min,
            deepgram_soft_hit=dg_today >= self._budget.deepgram_daily_soft_usd,
            deepgram_hard_hit=dg_today >= self._budget.deepgram_daily_hard_usd,
            assemblyai_soft_hit=aai_today >= self._budget.assemblyai_daily_soft_usd,
            assemblyai_hard_hit=aai_today >= self._budget.assemblyai_daily_hard_usd,
            speechmatics_soft_hit=sm_today >= self._budget.speechmatics_daily_soft_usd,
            speechmatics_hard_hit=sm_today >= self._budget.speechmatics_daily_hard_usd,
            session_limit_hit=session_min >= self._budget.max_session_minutes,
            gemini_soft_hit=gem_month >= self._budget.gemini_monthly_soft_usd,
            gemini_hard_hit=gem_month >= self._budget.gemini_monthly_hard_usd,
        )

    def format_header_cost(
        self,
        active_provider: STTProvider | None = None,
    ) -> str:
        st = self.get_budget_status()
        label = "Gem" if self.llm_label == "Gemini" else self.llm_label
        gem_part = f"{label} ${st.gemini_month_usd:.2f}/${self._budget.gemini_monthly_hard_usd:.2f}"
        stt = {
            "speechmatics": ("SM", st.speechmatics_today_usd),
            "assemblyai": ("AAI", st.assemblyai_today_usd),
            "deepgram": ("DG", st.deepgram_today_usd),
        }
        name = active_provider or next((n for n, (_, usd) in stt.items() if usd > 0), "deepgram")
        stt_part = f"{stt[name][0]} ${stt[name][1]:.3f}"
        return f"{stt_part} | {gem_part} | Today ${st.today_total_usd:.3f}"

    def format_cost_tooltip(self) -> str:
        st = self.get_budget_status()
        return (
            f"AssemblyAI:   Hôm nay ${st.assemblyai_today_usd:.4f} / ${self._budget.assemblyai_daily_hard_usd:.2f} | "
            f"Tháng ${st.assemblyai_month_usd:.4f}\n"
            f"Speechmatics: Hôm nay ${st.speechmatics_today_usd:.4f} / ${self._budget.speechmatics_daily_hard_usd:.2f} | "
            f"Tháng ${st.speechmatics_month_usd:.4f}\n"
            f"Deepgram:     Hôm nay ${st.deepgram_today_usd:.4f} / ${self._budget.deepgram_daily_hard_usd:.2f} | "
            f"Tháng ${st.deepgram_month_usd:.4f}\n"
            f"{self.llm_label + ':':<14}Hôm nay ${st.gemini_today_usd:.4f} | "
            f"Tháng ${st.gemini_month_usd:.4f} / ${self._budget.gemini_monthly_hard_usd:.2f}\n"
            f"Tổng hôm nay: ${st.today_total_usd:.4f}"
        )

    def format_session_summary(self) -> str:
        s = self._session
        them_min = float(s["deepgram_them_sec"]) / 60.0
        me_min = float(s["deepgram_me_sec"]) / 60.0
        other_usd = 0.0
        other_part = ""
        for key, label in (("assemblyai", "AssemblyAI"), ("speechmatics", "Speechmatics")):
            usd = float(s[f"{key}_usd"])
            other_usd += usd
            if usd > 0:
                other_part += (
                    f"{label}: THEM={s[f'{key}_them_sec'] / 60.0:.2f}m "
                    f"ME={s[f'{key}_me_sec'] / 60.0:.2f}m (${usd:.4f}) | "
                )
        return (
            f"Session usage summary | "
            f"Deepgram: THEM={them_min:.2f}m ME={me_min:.2f}m (${s['deepgram_usd']:.4f}) | "
            f"{other_part}"
            f"{self.llm_label}: translate={s['gemini_translate_calls']} (${s['gemini_translate_usd']:.4f}), "
            f"advisor={s['gemini_advisor_calls']} (${s['gemini_advisor_usd']:.4f}), "
            f"cache_storage=${s['gemini_cache_storage_usd']:.4f}, "
            f"thoughts={s['gemini_thoughts_tokens']} tok | "
            f"Total=${s['deepgram_usd'] + other_usd + s['gemini_usd']:.4f}"
        )

    def flush(self) -> None:
        if not self._dirty or not self._month_key:
            return
        try:
            self._usage_dir.mkdir(parents=True, exist_ok=True)
            path = self._month_file(self._month_key)
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(self._month_data, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            tmp_path.replace(path)
            self._dirty = False
        except Exception as exc:
            logger.warning("Failed saving usage file: %s", exc)
