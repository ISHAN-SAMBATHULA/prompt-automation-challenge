"""
Configuration Management for Prompt Automation Challenge.
Uses pydantic-settings to validate and securely load environment variables.
"""

import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from src.exceptions import ConfigurationError


class AppSettings(BaseSettings):
    """Application settings and LLM parameters."""

    # Google Gemini Configuration
    google_api_key: Optional[str] = Field(
        default=None,
        alias="GOOGLE_API_KEY",
        description="Google Gemini API key from AI Studio"
    )
    gemini_model: str = Field(
        default="gemini-1.5-flash",
        alias="GEMINI_MODEL",
        description="Default Gemini model (e.g., gemini-1.5-flash, gemini-1.5-pro)"
    )
    fallback_model: str = Field(
        default="gemini-1.5-flash",
        alias="FALLBACK_MODEL",
        description="Fallback model if primary reaches quota"
    )

    # Inference Hyperparameters
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=4096, ge=512, le=8192)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)

    # Resilience & Exponential Backoff
    max_retries: int = Field(default=3, ge=1, le=10)
    retry_min_seconds: float = Field(default=2.0, ge=0.5)
    retry_max_seconds: float = Field(default=10.0, ge=1.0)
    request_timeout_seconds: float = Field(default=45.0, ge=5.0)

    # Application Behavior
    log_level: str = Field(default="INFO")
    enable_rich_console: bool = Field(default=True)
    strict_security: bool = Field(default=True)
    export_format: str = Field(default="markdown")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def validate_api_key(self) -> str:
        """
        Validates presence of GOOGLE_API_KEY. Checks both the settings and os.environ.
        Raises ConfigurationError if absent.
        """
        key = self.google_api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key or key == "AIzaSyYourGeminiApiKeyHere":
            raise ConfigurationError(
                "GOOGLE_API_KEY is missing or unconfigured. "
                "Please configure your API key in '.env' or export GOOGLE_API_KEY. "
                "Get a free key at: https://aistudio.google.com/",
                config_key="GOOGLE_API_KEY",
            )
        return key

    def is_api_key_configured(self) -> bool:
        """Non-throwing check for API key presence."""
        key = self.google_api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        return bool(key and key != "AIzaSyYourGeminiApiKeyHere")


# Global configuration singleton
settings = AppSettings()
