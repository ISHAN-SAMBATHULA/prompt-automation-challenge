"""
Performance and Telemetry Callback Handlers for LangChain.
High-resolution nanosecond-precision inference latency, token throughput,
and model invocation state tracking.
"""

import time
import logging
from typing import Any, Dict, List, Optional
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.utils.telemetry import now_ns, ns_to_ms, ns_to_s

logger = logging.getLogger(__name__)


class PerformanceTrackingCallback(BaseCallbackHandler):
    """
    Custom LangChain callback that measures exact inference latency with
    high-resolution nanosecond timers, tracks CPU time, and computes token throughput.
    """

    def __init__(self) -> None:
        super().__init__()
        self.start_time_ns: int = 0
        self.end_time_ns: int = 0
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.latency_seconds: float = 0.0
        self.latency_ms: float = 0.0
        self.start_cpu: float = 0.0
        self.cpu_time_ms: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.tokens_per_second: float = 0.0
        self.ttft_ms: Optional[float] = None
        self.first_token_seen: bool = False
        self.model_name: str = "unknown"

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        """Called when LLM begins processing."""
        self.start_time_ns = now_ns()
        self.start_time = time.perf_counter()
        self.start_cpu = time.process_time()
        self.first_token_seen = False
        self.ttft_ms = None
        self.model_name = serialized.get("name", "Gemini-LLM")
        logger.debug("LLM invocation started for model: %s", self.model_name)

    def on_llm_new_token(
        self,
        token: Any,
        *,
        chunk: Optional[Any] = None,
        run_id: Optional[Any] = None,
        parent_run_id: Optional[Any] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Any:
        """Called on new token stream for latency tracking (TTFT)."""
        if not self.first_token_seen and self.start_time_ns > 0:
            self.first_token_seen = True
            self.ttft_ms = ns_to_ms(now_ns() - self.start_time_ns)
            logger.debug("First token received at %.2f ms", self.ttft_ms)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Called when LLM finishes processing."""
        self.end_time_ns = now_ns()
        self.end_time = time.perf_counter()
        elapsed_ns = max(0, self.end_time_ns - self.start_time_ns)

        self.latency_seconds = ns_to_s(elapsed_ns)
        self.latency_ms = ns_to_ms(elapsed_ns)
        self.cpu_time_ms = round((time.process_time() - self.start_cpu) * 1000.0, 3)

        # Extract token usage if provided by the provider
        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage", {})
        self.prompt_tokens = usage.get("prompt_tokens", 0)
        self.completion_tokens = usage.get("completion_tokens", 0)
        self.total_tokens = usage.get(
            "total_tokens", self.prompt_tokens + self.completion_tokens
        )

        if self.latency_seconds > 0 and self.total_tokens > 0:
            self.tokens_per_second = round(
                self.total_tokens / self.latency_seconds, 2
            )

        logger.info(
            "LLM Finished -> Latency: %.3fs (%.2fms) | Tokens: %d | Throughput: %.1f tok/s",
            self.latency_seconds,
            self.latency_ms,
            self.total_tokens,
            self.tokens_per_second,
        )

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Called when LLM encounters an exception."""
        self.end_time_ns = now_ns()
        self.end_time = time.perf_counter()
        elapsed_ns = max(0, self.end_time_ns - self.start_time_ns)
        self.latency_seconds = ns_to_s(elapsed_ns)
        self.latency_ms = ns_to_ms(elapsed_ns)
        logger.error(
            "LLM Invocation Failed after %.3fs (%.2fms): %s",
            self.latency_seconds,
            self.latency_ms,
            str(error),
        )

    def get_metrics(self) -> Dict[str, Any]:
        """Returns structured dictionary of invocation performance metrics."""
        return {
            "model_name": self.model_name,
            "latency_seconds": self.latency_seconds,
            "latency_ms": self.latency_ms,
            "cpu_time_ms": self.cpu_time_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "tokens_per_second": self.tokens_per_second,
            "ttft_ms": self.ttft_ms,
        }
