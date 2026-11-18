from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "HNUE AI Academic Advisor"
    database_url: str = f"sqlite:///{(ROOT / 'advisor.db').as_posix()}"
    database_password_file: Path | None = None
    knowledge_database_url: str | None = None
    knowledge_database_password_file: Path | None = None
    cors_origins: str = "http://localhost:5173"
    google_api_key: str = ""
    google_genai_use_vertexai: bool = False
    google_cloud_project: str = ""
    google_cloud_location: str = "global"
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_routing_model: str = Field(default="gemini-3.1-flash-lite", min_length=1)
    gemini_thinking_level: Literal["low", "medium", "high"] = "medium"
    gemini_tool_timeout_seconds: int = 120
    gemini_final_timeout_seconds: int = 60
    gemini_routing_timeout_seconds: int = Field(default=15, gt=0, le=60)
    dialogue_router_provider: Literal["gemini", "local"] = "gemini"
    local_router_url: str = "http://127.0.0.1:18749"
    local_router_model: str = Field(default="hnue-router-qwen8b-epoch2", min_length=1)
    # v2 = prompt/wire the epoch-2 LoRA was trained on; v3 = merged Qwen3-8B v3 router (app/services/router_v3.py)
    local_router_contract: Literal["v2", "v3"] = "v2"
    local_router_token_file: Path | None = None
    # Older configurations may request more; the client always caps each attempt at 15s.
    local_router_timeout_seconds: float = Field(default=15, gt=0, le=300)
    local_router_fallback_timeout_seconds: float = Field(default=30, gt=0, le=30)
    local_router_context_tokens: int = Field(default=8192, ge=2048, le=131072)
    local_router_python_dispatch: bool = True
    # Candidate local-only context path; enable after real model validation.
    local_router_context_selection: bool = False
    local_router_context_relations: bool = True
    local_router_context_turns: int = Field(default=8, ge=1, le=32)
    local_router_context_timeout_seconds: float = Field(default=15, gt=0, le=30)
    local_router_adapter_id: int = Field(default=0, ge=0, le=16)
    conversation_router_history_tokens: int = Field(default=6000, ge=512, le=32000)
    conversation_answer_history_tokens: int = Field(default=10000, ge=512, le=64000)
    conversation_router_input_tokens: int = Field(default=48000, ge=2000, le=128000)
    conversation_summary_input_tokens: int = Field(default=32000, ge=4000, le=128000)
    conversation_summary_timeout_seconds: float = Field(default=30, gt=0, le=60)
    conversation_context_guard: bool = False
    conversation_context_selection: bool = False
    conversation_context_selection_timeout_seconds: float = Field(default=30, gt=0, le=60)
    conversation_context_selection_thinking_level: Literal["low", "medium", "high"] = "medium"
    # Per-user chat quota: a rolling window, every request counts, ADMIN is exempt.
    chat_turn_limit: int = Field(default=50, ge=1, le=10000)
    chat_quota_window_hours: int = Field(default=24, ge=1, le=24 * 31)
    # Google accounts outside @hnue.edu.vn (user 15/11/2026): same rolling window, smaller limit.
    chat_turn_limit_external: int = Field(default=5, ge=1, le=10000)
    # Optional list prices (USD per 1M tokens) for the admin cost estimate; unset means no cost is shown.
    gemini_price_input_per_million: float | None = Field(default=None, ge=0)
    gemini_price_output_per_million: float | None = Field(default=None, ge=0)
    # Optional spending cap per Vietnam calendar day (USD); needs the two prices above. Admins are never blocked.
    gemini_daily_budget_usd: float | None = Field(default=None, gt=0)

    @field_validator("gemini_price_input_per_million", "gemini_price_output_per_million",
                     "gemini_daily_budget_usd", mode="before")
    @classmethod
    def _blank_price_is_unset(cls, value):
        # Compose passes an empty string when the operator has not set a price.
        return None if isinstance(value, str) and not value.strip() else value
    app_admin_username: str = ""
    app_admin_password: SecretStr = SecretStr("")
    app_session_hours: int = Field(default=12, ge=1, le=168)
    google_oauth_client_id: str = ""
    hnue_username: str = ""
    hnue_password: SecretStr = SecretStr("")
    dtdh_username: str = ""
    dtdh_password: SecretStr = SecretStr("")
    dtdh_api_base_url: str = "https://uisapi.hnue.edu.vn/api/"
    dtdh_web_base_url: str = "https://dtdh.hnue.edu.vn/"
    dtdh_api_key: SecretStr = SecretStr("")
    dtdh_client_id: str = "tmu"
    dtdh_timeout_seconds: float = Field(default=30, ge=5, le=120)
    notice_lookback_days: int = Field(default=30, ge=1, le=365)
    notice_crawl_interval_minutes: int = Field(default=1440, ge=5, le=10080)
    notice_send_on_initial_sync: bool = False
    notice_delivery_max_age_days: int = Field(default=7, ge=1, le=90)
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = ""
    smtp_password: SecretStr = SecretStr("")
    smtp_from_email: str = ""
    smtp_starttls: bool = True
    smtp_ssl: bool = False
    knowledge_rag_path: Path = ROOT / "data/hnue_knowledge/rag.sqlite3"
    knowledge_asset_path: Path = ROOT / "data/hnue_knowledge/table-assets"
    knowledge_retrieval_mode: Literal["lexical", "vector", "hybrid"] = "lexical"
    knowledge_embedding_model_path: Path | None = None
    knowledge_embedding_model_id: str | None = None
    knowledge_embedding_max_tokens: int = Field(default=128, ge=1, le=4096)
    knowledge_reranker_model_path: Path | None = None
    knowledge_reranker_model_id: str | None = None
    knowledge_inference_url: str | None = None
    knowledge_inference_token_file: Path | None = None
    knowledge_inference_timeout_seconds: float = Field(default=120, gt=0, le=300)
    # Secrets mounted as files, so they do not show up in the container's environment.
    hnue_password_file: Path | None = None
    dtdh_api_key_file: Path | None = None
    # The interactive API pages describe every endpoint; only turn them on while developing.
    api_docs_enabled: bool = False
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    @model_validator(mode="after")
    def _read_secret_files(self):
        for path, field in ((self.hnue_password_file, "hnue_password"), (self.dtdh_api_key_file, "dtdh_api_key")):
            value = path.read_text(encoding="utf-8").strip() if path else ""
            if value:
                setattr(self, field, SecretStr(value))
        return self

    @property
    def database_connection_url(self):
        from sqlalchemy.engine import make_url
        url = make_url(self.database_url)
        if self.database_password_file:
            url = url.set(password=self.database_password_file.read_text().strip())
        return url

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def portal_username(self) -> str:
        return self.dtdh_username.strip() or self.hnue_username.strip()

    @property
    def portal_password(self) -> str:
        explicit = self.dtdh_password.get_secret_value()
        return explicit or self.hnue_password.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
