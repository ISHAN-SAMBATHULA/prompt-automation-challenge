"""
Performance and Telemetry Callback Handlers for LangChain.
Monitors execution latency, token throughput, and model invocation states.
"""

import time
import logging
from typing import Any, Dict, List, Optional
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)


class PerformanceTrackingCallback(BaseCallbackHandler):
    """
    Custom LangChain callback that measures exact inference latency and
    records token usage for telemetry tracking.
    """

    def __init__(self) -> None:
        super().__init__()
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.latency_seconds: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.model_name: str = "unknown"

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        """Called when LLM begins processing."""
        self.start_time = time.perf_counter()
        self.model_name = serialized.get("name", "Gemini-LLM")
        logger.debug("LLM invocation started for model: %s", self.model_name)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Called when LLM finishes processing."""
        self.end_time = time.perf_counter()
        self.latency_seconds = round(self.end_time - self.start_time, 3)

        # Extract token usage if provided by the provider
        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage", {})
        self.prompt_tokens = usage.get("prompt_tokens", 0)
        self.completion_tokens = usage.get("completion_tokens", 0)
        self.total_tokens = usage.get("total_tokens", self.prompt_tokens + self.completion_tokens)

        logger.info(
            "LLM Invocation Finished -> Latency: %.3fs | Prompt Tokens: %d | Completion Tokens: %d",
            self.latency_seconds,
            self.prompt_tokens,
            self.completion_tokens,
        )

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Called when LLM encounters an exception."""
        self.end_time = time.perf_counter()
        self.latency_seconds = round(self.end_time - self.start_time, 3)
        logger.error("LLM Invocation Failed after %.3fs: %s", self.latency_seconds, str(error))
