"""
Performance and Telemetry Callback Handler for LangChain.
Thread-safe, per-run_id isolated nanosecond latency and token throughput tracking.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.utils.telemetry import now_ns, ns_to_ms, ns_to_s

logger = logging.getLogger(__name__)


@dataclass
class _RunTimingContext:
    run_key: str
    model_name: str
    start_time_ns: int
    latency_seconds: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float = 0.0
    ttft_ms: Optional[float] = None
    first_token_seen: bool = False


class PerformanceTrackingCallback(BaseCallbackHandler):
    """Thread-safe LangChain callback isolating concurrent invocations by run_id."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._active_runs: Dict[str, _RunTimingContext] = {}
        self._completed_runs: Dict[str, _RunTimingContext] = {}

        self.start_time_ns: int = 0
        self.latency_seconds: float = 0.0
        self.latency_ms: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.tokens_per_second: float = 0.0
        self.ttft_ms: Optional[float] = None
        self.first_token_seen: bool = False
        self.model_name: str = "unknown"

    @staticmethod
    def _resolve_run_key(run_id: Optional[Any]) -> str:
        return str(run_id) if run_id is not None else f"thread-{threading.get_ident()}"

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        run_key = self._resolve_run_key(run_id)
        model_name = serialized.get("name", "Gemini-LLM")
        start_wall = now_ns()

        ctx = _RunTimingContext(run_key=run_key, model_name=model_name, start_time_ns=start_wall)
        with self._lock:
            self._active_runs[run_key] = ctx
            self.start_time_ns = start_wall
            self.first_token_seen = False
            self.ttft_ms = None
            self.model_name = model_name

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
        run_key = self._resolve_run_key(run_id)
        current_ns = now_ns()
        with self._lock:
            ctx = self._active_runs.get(run_key)
            if ctx is not None and not ctx.first_token_seen:
                ctx.first_token_seen = True
                ctx.ttft_ms = ns_to_ms(max(0, current_ns - ctx.start_time_ns))
                self.first_token_seen = True
                self.ttft_ms = ctx.ttft_ms

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        end_wall = now_ns()
        run_key = self._resolve_run_key(run_id)
        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage", {})
        p_tokens = int(usage.get("prompt_tokens", 0))
        c_tokens = int(usage.get("completion_tokens", 0))
        t_tokens = int(usage.get("total_tokens", p_tokens + c_tokens))

        with self._lock:
            ctx = self._active_runs.pop(run_key, None) or _RunTimingContext(
                run_key=run_key,
                model_name=self.model_name,
                start_time_ns=self.start_time_ns or end_wall,
            )
            elapsed_ns = max(0, end_wall - ctx.start_time_ns)
            ctx.latency_seconds = ns_to_s(elapsed_ns)
            ctx.latency_ms = ns_to_ms(elapsed_ns)
            ctx.prompt_tokens = p_tokens
            ctx.completion_tokens = c_tokens
            ctx.total_tokens = t_tokens
            if ctx.latency_seconds > 0 and t_tokens > 0:
                ctx.tokens_per_second = round(t_tokens / ctx.latency_seconds, 2)

            self._completed_runs[run_key] = ctx
            self.latency_seconds = ctx.latency_seconds
            self.latency_ms = ctx.latency_ms
            self.prompt_tokens = ctx.prompt_tokens
            self.completion_tokens = ctx.completion_tokens
            self.total_tokens = ctx.total_tokens
            self.tokens_per_second = ctx.tokens_per_second
            self.ttft_ms = ctx.ttft_ms
            self.first_token_seen = ctx.first_token_seen

        logger.info(
            "LLM Finished [run=%s] -> %.3fms | Tokens=%d | Throughput=%.1f tok/s",
            run_key,
            ctx.latency_ms,
            ctx.total_tokens,
            ctx.tokens_per_second,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        end_wall = now_ns()
        run_key = self._resolve_run_key(run_id)
        with self._lock:
            ctx = self._active_runs.pop(run_key, None)
            if ctx is not None:
                elapsed_ns = max(0, end_wall - ctx.start_time_ns)
                ctx.latency_seconds = ns_to_s(elapsed_ns)
                ctx.latency_ms = ns_to_ms(elapsed_ns)
                self._completed_runs[run_key] = ctx
                self.latency_seconds = ctx.latency_seconds
                self.latency_ms = ctx.latency_ms

    def get_run_metrics(self, run_id: Any) -> Optional[Dict[str, Any]]:
        """Returns isolated telemetry metrics for a specific run_id."""
        run_key = self._resolve_run_key(run_id)
        with self._lock:
            ctx = self._completed_runs.get(run_key) or self._active_runs.get(run_key)
            if ctx is None:
                return None
            return {
                "run_key": ctx.run_key,
                "model_name": ctx.model_name,
                "latency_seconds": ctx.latency_seconds,
                "latency_ms": ctx.latency_ms,
                "prompt_tokens": ctx.prompt_tokens,
                "completion_tokens": ctx.completion_tokens,
                "total_tokens": ctx.total_tokens,
                "tokens_per_second": ctx.tokens_per_second,
                "ttft_ms": ctx.ttft_ms,
            }

    def get_metrics(self) -> Dict[str, Any]:
        """Returns summary metrics for the most recently completed invocation."""
        with self._lock:
            return {
                "model_name": self.model_name,
                "latency_seconds": self.latency_seconds,
                "latency_ms": self.latency_ms,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "tokens_per_second": self.tokens_per_second,
                "ttft_ms": self.ttft_ms,
            }
