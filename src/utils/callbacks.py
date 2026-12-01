"""
Performance and Telemetry Callback Handlers for LangChain.
Thread-safe, per-run_id isolated nanosecond-precision inference latency,
thread-local CPU time, TTFT streaming metrics, and token throughput tracking.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.utils.telemetry import now_ns, thread_now_ns, ns_to_ms, ns_to_s

logger = logging.getLogger(__name__)


@dataclass
class _RunTimingContext:
    """Isolated timing state for a single concurrent LLM invocation."""
    run_key: str
    thread_id: int
    model_name: str
    start_time_ns: int
    start_thread_cpu_ns: int
    end_time_ns: int = 0
    end_thread_cpu_ns: int = 0
    latency_seconds: float = 0.0
    latency_ms: float = 0.0
    thread_cpu_time_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float = 0.0
    ttft_ms: Optional[float] = None
    first_token_seen: bool = False


class PerformanceTrackingCallback(BaseCallbackHandler):
    """
    Thread-safe LangChain callback that measures inference latency per run_id using
    monotonic nanosecond timers (perf_counter_ns) and per-thread CPU clocks (thread_time_ns).
    Safe to share across concurrent threads, batch(), and abatch() pipelines.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._active_runs: Dict[str, _RunTimingContext] = {}
        self._completed_runs: Dict[str, _RunTimingContext] = {}

        # Latest run convenience attributes (updated atomically under lock)
        self.start_time_ns: int = 0
        self.end_time_ns: int = 0
        self.latency_seconds: float = 0.0
        self.latency_ms: float = 0.0
        self.cpu_time_ms: float = 0.0
        self.thread_cpu_time_ms: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.tokens_per_second: float = 0.0
        self.ttft_ms: Optional[float] = None
        self.first_token_seen: bool = False
        self.model_name: str = "unknown"

    @staticmethod
    def _resolve_run_key(run_id: Optional[Any]) -> str:
        """Resolves a deterministic isolation key from LangChain run_id or thread ID."""
        if run_id is not None:
            return str(run_id)
        return f"thread-{threading.get_ident()}"

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Called when LLM begins processing; records isolated nanosecond start state."""
        run_key = self._resolve_run_key(run_id)
        model_name = serialized.get("name", "Gemini-LLM")
        start_wall = now_ns()
        start_cpu = thread_now_ns()

        ctx = _RunTimingContext(
            run_key=run_key,
            thread_id=threading.get_ident(),
            model_name=model_name,
            start_time_ns=start_wall,
            start_thread_cpu_ns=start_cpu,
        )

        with self._lock:
            self._active_runs[run_key] = ctx
            self.start_time_ns = start_wall
            self.first_token_seen = False
            self.ttft_ms = None
            self.model_name = model_name

        logger.debug("LLM invocation started [run=%s, model=%s]", run_key, model_name)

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
        """Called on new token stream for thread-isolated Time To First Token (TTFT)."""
        run_key = self._resolve_run_key(run_id)
        current_ns = now_ns()

        with self._lock:
            ctx = self._active_runs.get(run_key)
            if ctx is not None and not ctx.first_token_seen and ctx.start_time_ns > 0:
                ctx.first_token_seen = True
                ctx.ttft_ms = ns_to_ms(max(0, current_ns - ctx.start_time_ns))
                self.first_token_seen = True
                self.ttft_ms = ctx.ttft_ms
                logger.debug("First token received [run=%s] at %.3f ms", run_key, ctx.ttft_ms)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Called when LLM finishes processing; computes nanosecond latency and throughput."""
        end_wall = now_ns()
        end_cpu = thread_now_ns()
        run_key = self._resolve_run_key(run_id)

        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage", {})
        p_tokens = int(usage.get("prompt_tokens", 0))
        c_tokens = int(usage.get("completion_tokens", 0))
        t_tokens = int(usage.get("total_tokens", p_tokens + c_tokens))

        with self._lock:
            ctx = self._active_runs.pop(run_key, None)
            if ctx is None:
                ctx = _RunTimingContext(
                    run_key=run_key,
                    thread_id=threading.get_ident(),
                    model_name=self.model_name,
                    start_time_ns=self.start_time_ns or end_wall,
                    start_thread_cpu_ns=end_cpu,
                )

            elapsed_ns = max(0, end_wall - ctx.start_time_ns)
            elapsed_cpu_ns = max(0, end_cpu - ctx.start_thread_cpu_ns)

            ctx.end_time_ns = end_wall
            ctx.end_thread_cpu_ns = end_cpu
            ctx.latency_seconds = ns_to_s(elapsed_ns)
            ctx.latency_ms = ns_to_ms(elapsed_ns)
            ctx.thread_cpu_time_ms = ns_to_ms(elapsed_cpu_ns)
            ctx.prompt_tokens = p_tokens
            ctx.completion_tokens = c_tokens
            ctx.total_tokens = t_tokens

            if ctx.latency_seconds > 0 and t_tokens > 0:
                ctx.tokens_per_second = round(t_tokens / ctx.latency_seconds, 2)

            self._completed_runs[run_key] = ctx

            # Sync latest-run properties atomically
            self.end_time_ns = end_wall
            self.latency_seconds = ctx.latency_seconds
            self.latency_ms = ctx.latency_ms
            self.cpu_time_ms = ctx.thread_cpu_time_ms
            self.thread_cpu_time_ms = ctx.thread_cpu_time_ms
            self.prompt_tokens = ctx.prompt_tokens
            self.completion_tokens = ctx.completion_tokens
            self.total_tokens = ctx.total_tokens
            self.tokens_per_second = ctx.tokens_per_second
            self.ttft_ms = ctx.ttft_ms
            self.first_token_seen = ctx.first_token_seen

        logger.info(
            "LLM Finished [run=%s] -> Wall: %.3fms | ThreadCPU: %.3fms | Tokens: %d | Throughput: %.1f tok/s",
            run_key,
            ctx.latency_ms,
            ctx.thread_cpu_time_ms,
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
        """Called when LLM encounters an exception."""
        end_wall = now_ns()
        end_cpu = thread_now_ns()
        run_key = self._resolve_run_key(run_id)

        with self._lock:
            ctx = self._active_runs.pop(run_key, None)
            if ctx is not None:
                elapsed_ns = max(0, end_wall - ctx.start_time_ns)
                elapsed_cpu_ns = max(0, end_cpu - ctx.start_thread_cpu_ns)
                ctx.end_time_ns = end_wall
                ctx.end_thread_cpu_ns = end_cpu
                ctx.latency_seconds = ns_to_s(elapsed_ns)
                ctx.latency_ms = ns_to_ms(elapsed_ns)
                ctx.thread_cpu_time_ms = ns_to_ms(elapsed_cpu_ns)
                self._completed_runs[run_key] = ctx

                self.end_time_ns = end_wall
                self.latency_seconds = ctx.latency_seconds
                self.latency_ms = ctx.latency_ms
                self.cpu_time_ms = ctx.thread_cpu_time_ms
                self.thread_cpu_time_ms = ctx.thread_cpu_time_ms

        logger.error(
            "LLM Invocation Failed [run=%s] after %.3fs (%.2fms): %s",
            run_key,
            self.latency_seconds,
            self.latency_ms,
            str(error),
        )

    def get_run_metrics(self, run_id: Any) -> Optional[Dict[str, Any]]:
        """Returns isolated telemetry metrics for a specific concurrent run_id."""
        run_key = self._resolve_run_key(run_id)
        with self._lock:
            ctx = self._completed_runs.get(run_key) or self._active_runs.get(run_key)
            if ctx is None:
                return None
            return {
                "run_key": ctx.run_key,
                "thread_id": ctx.thread_id,
                "model_name": ctx.model_name,
                "latency_seconds": ctx.latency_seconds,
                "latency_ms": ctx.latency_ms,
                "cpu_time_ms": ctx.thread_cpu_time_ms,
                "thread_cpu_time_ms": ctx.thread_cpu_time_ms,
                "prompt_tokens": ctx.prompt_tokens,
                "completion_tokens": ctx.completion_tokens,
                "total_tokens": ctx.total_tokens,
                "tokens_per_second": ctx.tokens_per_second,
                "ttft_ms": ctx.ttft_ms,
            }

    def get_all_run_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Returns a thread-safe snapshot of metrics for all completed runs."""
        with self._lock:
            return {
                key: {
                    "run_key": ctx.run_key,
                    "thread_id": ctx.thread_id,
                    "model_name": ctx.model_name,
                    "latency_seconds": ctx.latency_seconds,
                    "latency_ms": ctx.latency_ms,
                    "thread_cpu_time_ms": ctx.thread_cpu_time_ms,
                    "prompt_tokens": ctx.prompt_tokens,
                    "completion_tokens": ctx.completion_tokens,
                    "total_tokens": ctx.total_tokens,
                    "tokens_per_second": ctx.tokens_per_second,
                    "ttft_ms": ctx.ttft_ms,
                }
                for key, ctx in self._completed_runs.items()
            }

    def get_metrics(self) -> Dict[str, Any]:
        """Returns structured dictionary of latest invocation performance metrics."""
        with self._lock:
            return {
                "model_name": self.model_name,
                "latency_seconds": self.latency_seconds,
                "latency_ms": self.latency_ms,
                "cpu_time_ms": self.cpu_time_ms,
                "thread_cpu_time_ms": self.thread_cpu_time_ms,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "tokens_per_second": self.tokens_per_second,
                "ttft_ms": self.ttft_ms,
            }
