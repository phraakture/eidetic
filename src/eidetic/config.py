from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "openrouter"]


class EideticSettings(BaseSettings):
    """Configuration for Eidetic, loaded from environment / `.env`.

    Env var names are prefixed with `EIDETIC_` to avoid collisions with the
    OpenAI SDK or other libraries that read `OPENAI_API_KEY` directly.
    Copy `.env.example` to `.env` and the settings model loads it automatically.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="EIDETIC_",
        extra="ignore",
    )

    # --- API keys ---
    openai_api_key: str = ""
    openrouter_api_key: str = ""

    # --- Provider selection ---
    llm_provider: LLMProvider = "openai"
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # --- Database ---
    database_url: str = ""

    # --- Behaviour ---
    debug: bool = False
    request_id: str = ""

    # --- Bubbles & connections ---
    # Bubbles older than this many days are eligible for expiry. 0 = never expire.
    bubble_ttl_days: int = 30
    # Minimum cosine similarity for linking a bubble to a semantic fact.
    connection_threshold: float = 0.6
    # Hard cap on the number of connections stored per bubble.
    max_connections_per_bubble: int = 5
    # How many connected bubbles to include in `search()` results beyond the
    # top-k matches. 0 disables connection expansion.
    search_connection_expansion: int = 3

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_dir = Path.home() / ".eidetic"
        db_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite+aiosqlite:///{db_dir / 'eidetic.db'}"

    @property
    def is_sqlite(self) -> bool:
        return self.resolved_database_url.startswith("sqlite")

    @property
    def effective_openai_key(self) -> str:
        return self.openai_api_key or self.openrouter_api_key

    @property
    def llm_api_key(self) -> str:
        if self.llm_provider == "openrouter":
            return self.openrouter_api_key
        return self.openai_api_key

    @property
    def llm_base_url(self) -> str | None:
        if self.llm_provider == "openrouter":
            return "https://openrouter.ai/api/v1"
        return None

    def validate_required(self) -> None:
        missing: list[str] = []
        if not self.openai_api_key and self.llm_provider == "openai":
            missing.append("EIDETIC_OPENAI_API_KEY")
        if not self.openrouter_api_key and self.llm_provider == "openrouter":
            missing.append("EIDETIC_OPENROUTER_API_KEY")
        if missing:
            msg = " | ".join(missing)
            raise RuntimeError(f"Missing required environment variables: {msg}")
