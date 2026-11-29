"""
LLM Factory and Resilience Manager.
Initializes ChatGoogleGenerativeAI instances with exponential backoff retry decorators.
"""

import logging
from typing import Any, Type, TypeVar
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from src.config import settings
from src.exceptions import ModelInferenceError, RateLimitExceededError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def create_gemini_chat_model(
    model_name: str = None,
    temperature: float = None,
    streaming: bool = False,
) -> ChatGoogleGenerativeAI:
    """
    Instantiates a ChatGoogleGenerativeAI client with validated settings.
    """
    api_key = settings.validate_api_key()
    selected_model = model_name or settings.gemini_model
    temp = settings.temperature if temperature is None else temperature

    logger.debug("Initializing ChatGoogleGenerativeAI with model=%s, temp=%.2f", selected_model, temp)

    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=api_key,
        temperature=temp,
        max_output_tokens=settings.max_output_tokens,
        top_p=settings.top_p,
        timeout=settings.request_timeout_seconds,
        streaming=streaming,
    )


def execute_with_retry(func: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Executes a callable with exponential backoff retries for transient errors.
    """
    @retry(
        reraise=True,
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(
            multiplier=1,
            min=settings.retry_min_seconds,
            max=settings.retry_max_seconds,
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def _wrapper() -> Any:
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            err_msg = str(exc)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                logger.warning("Rate limit hit from Gemini API: %s", err_msg)
                raise RateLimitExceededError(f"Gemini API rate limit exceeded: {err_msg}") from exc
            logger.error("Inference execution failure: %s", err_msg)
            raise ModelInferenceError(f"Model inference failed: {err_msg}") from exc

    return _wrapper()
