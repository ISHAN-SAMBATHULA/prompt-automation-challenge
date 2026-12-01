"""
LLM Factory and Resilience Manager.
Initializes ChatGoogleGenerativeAI instances with LangChain LCEL fallbacks,
selective exponential backoff retries (sync & async), and crystal-clear error classification.
"""

import logging
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel, SecretStr, ValidationError
from tenacity import (
    AsyncRetrying,
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
    before_sleep_log,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings
from src.security import default_guardrail
from src.exceptions import (
    PromptAutomationError,
    ConfigurationError,
    ModelInferenceError,
    ModelTimeoutError,
    RateLimitExceededError,
    StructuredParsingError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def create_gemini_chat_model(
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    streaming: bool = False,
) -> ChatGoogleGenerativeAI:
    """
    Instantiates a ChatGoogleGenerativeAI client with validated settings.
    """
    api_key = settings.validate_api_key()
    selected_model = model_name or settings.gemini_model
    temp = settings.temperature if temperature is None else temperature

    logger.debug(
        "Initializing ChatGoogleGenerativeAI with model=%s, temp=%.2f",
        selected_model,
        temp,
    )

    return ChatGoogleGenerativeAI(
        model=selected_model,
        api_key=SecretStr(api_key),
        temperature=temp,
        max_tokens=settings.max_output_tokens,
        top_p=settings.top_p,
        request_timeout=settings.request_timeout_seconds,
        retries=0,  # Retries are managed explicitly via selective tenacity backoff
        streaming=streaming,
    )


def build_structured_lcel_chain(
    system_prompt: str,
    human_prompt: str,
    output_schema: Type[T],
    llm: Optional[BaseChatModel] = None,
) -> Runnable:
    """
    Builds a modern LangChain LCEL pipeline (`prompt | structured_llm`) with
    optional automatic model fallback via LangChain `.with_fallbacks(...)`.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt),
    ])

    primary_model = llm or create_gemini_chat_model()
    structured_llm = primary_model.with_structured_output(output_schema)

    if llm is None and settings.fallback_model and settings.fallback_model != settings.gemini_model:
        fallback_model = create_gemini_chat_model(model_name=settings.fallback_model)
        structured_fallback = fallback_model.with_structured_output(output_schema)
        structured_llm = structured_llm.with_fallbacks([structured_fallback])

    return prompt | structured_llm


def _is_retryable_exception(exc: BaseException) -> bool:
    """
    Determines whether an exception represents a transient failure safe to retry.
    Never retries permanent errors (ConfigurationError, SecurityViolationError,
    ComplianceViolationError, StructuredParsingError).
    """
    if isinstance(exc, (RateLimitExceededError, ModelTimeoutError)):
        return True
    if isinstance(exc, ModelInferenceError):
        return exc.is_transient
    return False


def _classify_inference_exception(
    exc: Exception, model_name: Optional[str] = None
) -> PromptAutomationError:
    """
    Maps raw provider/validation exceptions to explicit domain exceptions
    while masking any potential secrets in error strings.
    """
    if isinstance(exc, PromptAutomationError):
        return exc

    safe_msg = default_guardrail.mask_secrets(str(exc))
    lower_msg = safe_msg.lower()

    if isinstance(exc, ValidationError):
        return StructuredParsingError(
            f"LLM output failed Pydantic schema validation: {safe_msg}",
            validation_errors=exc.errors(),
            cause=exc,
        )

    if isinstance(exc, TimeoutError) or "timed out" in lower_msg or "deadline_exceeded" in lower_msg:
        return ModelTimeoutError(
            f"Gemini API request timed out after {settings.request_timeout_seconds}s: {safe_msg}",
            timeout_seconds=settings.request_timeout_seconds,
            model_name=model_name or settings.gemini_model,
            cause=exc,
        )

    if "429" in safe_msg or "resource_exhausted" in lower_msg or "quota" in lower_msg:
        return RateLimitExceededError(
            f"Gemini API rate limit exceeded: {safe_msg}",
            service="Google Gemini",
            cause=exc,
        )

    if (
        "401" in safe_msg
        or "403" in safe_msg
        or "api_key_invalid" in lower_msg
        or "permission_denied" in lower_msg
    ):
        return ConfigurationError(
            f"Gemini API authentication failed (invalid or unauthorized credentials): {safe_msg}",
            config_key="GOOGLE_API_KEY",
            cause=exc,
        )

    return ModelInferenceError(
        f"Model inference failed: {safe_msg}",
        model_name=model_name or settings.gemini_model,
        is_transient=True,
        cause=exc,
    )


def execute_with_retry(func: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Executes a synchronous callable with selective exponential backoff retries
    for transient rate-limit, timeout, and network errors. Non-transient errors fail fast.
    """
    @retry(
        reraise=True,
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(
            multiplier=1,
            min=settings.retry_min_seconds,
            max=settings.retry_max_seconds,
        ),
        retry=retry_if_exception(_is_retryable_exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def _wrapper() -> Any:
        try:
            return func(*args, **kwargs)
        except PromptAutomationError:
            raise
        except Exception as exc:
            classified = _classify_inference_exception(exc)
            logger.error(
                "Classified inference exception [%s]: %s",
                classified.error_code,
                classified.message,
            )
            raise classified from exc

    return _wrapper()


async def aexecute_with_retry(func: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Executes an asynchronous callable with selective exponential backoff retries
    for transient rate-limit, timeout, and network errors.
    """
    async for attempt in AsyncRetrying(
        reraise=True,
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(
            multiplier=1,
            min=settings.retry_min_seconds,
            max=settings.retry_max_seconds,
        ),
        retry=retry_if_exception(_is_retryable_exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    ):
        with attempt:
            try:
                return await func(*args, **kwargs)
            except PromptAutomationError:
                raise
            except Exception as exc:
                classified = _classify_inference_exception(exc)
                logger.error(
                    "Classified async inference exception [%s]: %s",
                    classified.error_code,
                    classified.message,
                )
                raise classified from exc


def invoke_chain_safely(
    chain: Runnable,
    inputs: Dict[str, Any],
    callback: Optional[BaseCallbackHandler] = None,
) -> Any:
    """
    Shared synchronous LCEL invocation helper attaching optional LangChain callbacks
    and executing under selective exponential backoff resilience.
    """
    if callback is not None:
        return execute_with_retry(chain.invoke, inputs, config={"callbacks": [callback]})
    return execute_with_retry(chain.invoke, inputs)


async def ainvoke_chain_safely(
    chain: Runnable,
    inputs: Dict[str, Any],
    callback: Optional[BaseCallbackHandler] = None,
) -> Any:
    """
    Shared asynchronous LCEL invocation helper attaching optional LangChain callbacks
    and executing under selective exponential backoff resilience.
    """
    if callback is not None:
        return await aexecute_with_retry(chain.ainvoke, inputs, config={"callbacks": [callback]})
    return await aexecute_with_retry(chain.ainvoke, inputs)
