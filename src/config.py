"""Configuration loader combining config.yaml and .env secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppConfig(BaseModel):
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8765, ge=1024, le=65535)
    suggest_debounce_sec: float = Field(default=2.5, ge=0.0)


class AudioConfig(BaseModel):
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    channels: int = Field(default=1, ge=1, le=2)
    chunk_ms: int = Field(default=40, ge=20, le=200)
    queue_maxsize: int = Field(default=100, ge=5, le=500)
    silence_rms_threshold: float = Field(default=120.0, ge=0.0)
    silence_hangover_sec: float = Field(default=0.6, ge=0.0)
    capture_mic: bool = False
    linux_monitor_device: str = "@DEFAULT_MONITOR@"
    linux_mic_device: str = "@DEFAULT_SOURCE@"
    macos_device_keyword: str = "BlackHole 2ch"
    windows_device_keyword: str = ""

    @property
    def chunk_samples(self) -> int:
        return int(self.sample_rate * self.chunk_ms / 1000)

    @property
    def chunk_bytes(self) -> int:
        # 16-bit signed PCM = 2 bytes per sample per channel
        return self.chunk_samples * self.channels * 2


class STTConfig(BaseModel):
    provider: Literal["deepgram", "assemblyai", "speechmatics", "auto"] = "speechmatics"
    fallback_provider: Literal["none", "assemblyai", "deepgram", "speechmatics"] = "assemblyai"
    model: str = "nova-3"
    assemblyai_model: str = ""
    assemblyai_endpoint: str = "wss://streaming.assemblyai.com/v3/ws"
    speechmatics_endpoint: str = "wss://global.rt.speechmatics.com/v2/agent"
    language: str = "en"
    use_keyterms: bool = True
    endpointing_ms: int = Field(default=200, ge=100, le=5000)
    utterance_end_ms: int = Field(default=1000, ge=500, le=5000)
    keepalive_sec: float = Field(default=5.0, ge=1.0, le=15.0)


class LLMModelPrice(BaseModel):
    """USD per 1M tokens."""

    input_per_m: float = Field(ge=0.0)
    output_per_m: float = Field(ge=0.0)
    cached_per_m: float | None = Field(default=None, ge=0.0)  # None = same as input


class LLMProviderConfig(BaseModel):
    """One OpenAI-compatible server (OpenAI itself or a third-party gateway)."""

    base_url: str
    api_key_env: str  # Name of the .env variable holding the key, never the key itself
    translator_model: str
    advisor_model: str
    timeout_sec: float = Field(default=25.0, ge=3.0, le=120.0)
    prices: dict[str, LLMModelPrice] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _require_https(cls, value: str) -> str:
        url = value.strip().rstrip("/").removesuffix("/chat/completions")
        parts = urlsplit(url)
        is_local = parts.hostname in ("127.0.0.1", "localhost", "::1")
        if not parts.hostname or not (parts.scheme == "https" or (parts.scheme == "http" and is_local)):
            raise ValueError("base_url phải bắt đầu bằng https:// (http:// chỉ dùng cho localhost)")
        return url


class LLMConfig(BaseModel):
    provider: str = "auto"  # "auto" | "gemini" | a name in `providers`
    providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)
    translator_model: str = "gemini-3.5-flash-lite"
    advisor_model: str = "gemini-3.5-flash-lite"
    advisor_thinking_level: Literal["minimal", "low"] = "low"
    transcript_window_sec: int = Field(default=90, ge=15, le=600)
    cache_ttl_sec: int = Field(default=2700, ge=300, le=86400)
    cache_min_chars: int = Field(default=8500, ge=1000)
    context_dir: str = "context"

    @model_validator(mode="after")
    def _check_provider(self) -> LLMConfig:
        reserved = {"auto", "gemini"}
        if reserved & set(self.providers):
            raise ValueError('llm.providers không được đặt tên "auto" hoặc "gemini"')
        allowed = [*sorted(reserved), *self.providers]
        if self.provider not in allowed:
            raise ValueError(f"llm.provider phải là một trong: {', '.join(allowed)}")
        return self


class TranscriptConfig(BaseModel):
    output_dir: str = "transcripts"
    auto_save_on_exit: bool = True


class BudgetConfig(BaseModel):
    deepgram_daily_soft_usd: float = Field(default=1.50, ge=0.0)
    deepgram_daily_hard_usd: float = Field(default=2.00, ge=0.0)
    assemblyai_daily_soft_usd: float = Field(default=1.50, ge=0.0)
    assemblyai_daily_hard_usd: float = Field(default=2.00, ge=0.0)
    speechmatics_daily_soft_usd: float = Field(default=1.50, ge=0.0)
    speechmatics_daily_hard_usd: float = Field(default=2.00, ge=0.0)
    gemini_monthly_soft_usd: float = Field(default=2.50, ge=0.0)
    gemini_monthly_hard_usd: float = Field(default=3.00, ge=0.0)
    max_session_minutes: float = Field(default=120.0, ge=1.0)


class PricingConfig(BaseModel):
    deepgram_per_min: float = Field(default=0.0077, ge=0.0)
    deepgram_keyterm_per_min: float = Field(default=0.0013, ge=0.0)
    assemblyai_per_min: float = Field(default=0.0075, ge=0.0)  # $0.45/hr, AssemblyAI's default model
    speechmatics_per_min: float = Field(default=0.0034, ge=0.0)  # $0.20/hr linden-1
    gemini_input_per_m: float = Field(default=0.30, ge=0.0)
    gemini_output_per_m: float = Field(default=2.50, ge=0.0)
    gemini_cache_read_per_m: float = Field(default=0.03, ge=0.0)
    gemini_cache_storage_per_m_hour: float = Field(default=1.00, ge=0.0)


def is_api_key_configured(key: str) -> bool:
    cleaned = (key or "").strip()
    return bool(cleaned) and not cleaned.lower().startswith("your_")


class EnvSecrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""
    speechmatics_api_key: str = Field(default="", repr=False)
    gemini_api_key: str = ""


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    transcript: TranscriptConfig = Field(default_factory=TranscriptConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""
    speechmatics_api_key: str = Field(default="", repr=False)
    gemini_api_key: str = ""
    llm_api_keys: dict[str, str] = Field(default_factory=dict, repr=False)  # provider name -> key
    project_root: Path = PROJECT_ROOT

    @property
    def context_path(self) -> Path:
        path = Path(self.llm.context_dir)
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def transcript_dir(self) -> Path:
        path = Path(self.transcript.output_dir)
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def usage_dir(self) -> Path:
        return self.project_root / "usage"


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load YAML configuration merged with secrets from .env / environment variables."""
    yaml_path = Path(config_path) if config_path else (PROJECT_ROOT / "config.yaml")
    raw_yaml: dict = {}
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_yaml = loaded

    secrets = EnvSecrets()
    settings = Settings(
        **raw_yaml,
        deepgram_api_key=secrets.deepgram_api_key.strip(),
        assemblyai_api_key=secrets.assemblyai_api_key.strip(),
        speechmatics_api_key=secrets.speechmatics_api_key.strip(),
        gemini_api_key=secrets.gemini_api_key.strip(),
        project_root=PROJECT_ROOT,
    )
    # Provider key names come from config.yaml, so EnvSecrets cannot declare them up front
    env = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
    settings.llm_api_keys = {
        name: (env.get(cfg.api_key_env) or "").strip() for name, cfg in settings.llm.providers.items()
    }
    return settings
