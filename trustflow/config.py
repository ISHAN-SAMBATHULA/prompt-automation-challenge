"""Validated application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Demo mode is safe and works without external credentials."""

    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_model: str = Field(default="gemini-4-hydrogen", min_length=3, max_length=80)
    demo_mode: bool = Field(default=True, validation_alias=AliasChoices("USE_DEMO_MODE", "DEMO_MODE"))
    max_input_chars: int = Field(default=2500, ge=100, le=10000)
    retry_attempts: int = Field(default=3, ge=1, le=5)
    retry_min_seconds: float = Field(default=1.0, ge=0.1, le=10.0)
    retry_max_seconds: float = Field(default=6.0, ge=1.0, le=30.0)
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def api_key_value(self) -> str | None:
        """Return the configured key only when explicitly requested by the LLM adapter."""
        return self.google_api_key.get_secret_value() if self.google_api_key else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings object for the current process."""
    return Settings()
