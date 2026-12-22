"""Configuration loader combining config.yaml and .env secrets."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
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
    provider: Literal["deepgram", "assemblyai", "speechmatics", "auto"] = "assemblyai"
    fallback_provider: Literal["none", "assemblyai", "deepgram", "speechmatics"] = "speechmatics"
    model: str = "nova-3"
    assemblyai_model: str = ""
    assemblyai_endpoint: str = "wss://streaming.assemblyai.com/v3/ws"
    speechmatics_endpoint: str = "wss://global.rt.speechmatics.com/v2/"
    speechmatics_operating_point: Literal["standard", "enhanced"] = "enhanced"
    speechmatics_max_delay: float = Field(default=1.6, ge=0.7, le=4.0)
    language: str = "en"
    use_keyterms: bool = True
    endpointing_ms: int = Field(default=200, ge=100, le=5000)
    utterance_end_ms: int = Field(default=1000, ge=500, le=5000)
    keepalive_sec: float = Field(default=5.0, ge=1.0, le=15.0)


class LLMConfig(BaseModel):
    translator_model: str = "gemini-3.5-flash-lite"
    advisor_model: str = "gemini-3.8-flash"
    advisor_models: dict[str, str] = Field(
        default_factory=lambda: {
            "lite": "gemini-3.5-flash-lite",
            "flash": "gemini-3.8-flash",
            "pro": "gemini-2.5-pro",
        }
    )
    advisor_thinking_level: Literal["minimal", "low"] = "low"
    transcript_window_sec: int = Field(default=90, ge=15, le=600)
    memory_compact_min_words: int = Field(default=250, ge=50, le=2000)
    memory_compact_interval_sec: float = Field(default=240.0, ge=30.0, le=1200.0)
    today_log_max_days: int = Field(default=14, ge=1, le=90)
    cache_ttl_sec: int = Field(default=2700, ge=300, le=86400)
    cache_min_chars: int = Field(default=8500, ge=1000)
    context_dir: str = "context"
    default_project: str = ""


class TranscriptConfig(BaseModel):
    output_dir: str = "transcripts"
    auto_save_on_exit: bool = True
    auto_log_on_exit: bool = True
    auto_log_min_utterances: int = Field(default=8, ge=1, le=200)
    auto_log_timeout_sec: float = Field(default=8.0, ge=2.0, le=30.0)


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
    assemblyai_per_min: float = Field(default=0.0025, ge=0.0)  # $0.15/hr Universal-Streaming
    speechmatics_per_min: float = Field(default=0.0067, ge=0.0)  # ~$0.40/hr Realtime Enhanced
    gemini_input_per_m: float = Field(default=0.30, ge=0.0)
    gemini_output_per_m: float = Field(default=2.50, ge=0.0)
    gemini_flash_input_per_m: float = Field(default=0.75, ge=0.0)
    gemini_flash_output_per_m: float = Field(default=3.75, ge=0.0)
    gemini_pro_input_per_m: float = Field(default=2.00, ge=0.0)
    gemini_pro_output_per_m: float = Field(default=12.00, ge=0.0)
    gemini_cache_read_per_m: float = Field(default=0.03, ge=0.0)
    gemini_cache_storage_per_m_hour: float = Field(default=1.00, ge=0.0)


class EnvSecrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""
    speechmatics_api_key: str = ""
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
    speechmatics_api_key: str = ""
    gemini_api_key: str = ""
    active_project: str = ""
    project_root: Path = PROJECT_ROOT

    @property
    def base_context_path(self) -> Path:
        path = Path(self.llm.context_dir)
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def projects_root(self) -> Path:
        return self.base_context_path / "projects"

    @property
    def context_path(self) -> Path:
        proj = self.active_project.strip()
        if proj:
            return self.projects_root / proj
        return self.base_context_path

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
    if not settings.active_project and settings.llm.default_project.strip():
        settings.active_project = settings.llm.default_project.strip()
    return settings
