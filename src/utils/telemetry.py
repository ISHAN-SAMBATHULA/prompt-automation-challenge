"""
Lightweight High-Precision Telemetry Module.
Uses monotonic nanosecond timers (time.perf_counter_ns) with zero heap-tracing
or background-thread overhead for fast, thread-safe execution profiling.
"""

import time
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, Optional

from src.models import ExecutionTelemetry


def now_ns() -> int:
    """Returns monotonic wall-clock timestamp in nanoseconds."""
    return time.perf_counter_ns()


def ns_to_ms(nanoseconds: int) -> float:
    """Converts nanoseconds to milliseconds rounded to 3 decimal places."""
    return round(nanoseconds / 1_000_000.0, 3)


def ns_to_s(nanoseconds: int) -> float:
    """Converts nanoseconds to seconds rounded to 4 decimal places."""
    return round(nanoseconds / 1_000_000_000.0, 4)


class StageTracker:
    """Thread-safe granular stage latency tracker using monotonic nanosecond timers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stages_ms: Dict[str, float] = {}

    @contextmanager
    def measure(self, stage_name: str) -> Generator[None, None, None]:
        """Measures execution duration of a named stage in milliseconds."""
        start_ns = now_ns()
        try:
            yield
        finally:
            elapsed_ms = ns_to_ms(max(0, now_ns() - start_ns))
            with self._lock:
                self._stages_ms[stage_name] = elapsed_ms

    def record_stage(self, stage_name: str, duration_ms: float) -> None:
        """Thread-safely records a stage duration in milliseconds."""
        with self._lock:
            self._stages_ms[stage_name] = round(max(0.0, duration_ms), 3)

    def get_stages(self) -> Dict[str, float]:
        """Returns a thread-safe snapshot of stage latencies."""
        with self._lock:
            return dict(self._stages_ms)


class ExecutionProfiler:
    """Zero-overhead context profiler measuring wall-clock latency and token throughput."""

    def __init__(self, task_name: str, model_name: str = "unknown") -> None:
        self.task_name = task_name
        self.model_name = model_name
        self.stage_tracker = StageTracker()
        self.start_ns: int = 0
        self.end_ns: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.ttft_ms: Optional[float] = None
        self.status: str = "SUCCESS"
        self.error_message: Optional[str] = None
        self.metadata: Dict[str, Any] = {}

    def __enter__(self) -> "ExecutionProfiler":
        self.start_ns = now_ns()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_ns = now_ns()
        if exc_type is not None:
            self.status = "FAILED"
            self.error_message = str(exc_val)
            self.metadata["error_type"] = exc_type.__name__
            if hasattr(exc_val, "error_code"):
                self.metadata["error_code"] = exc_val.error_code

    def set_tokens(
        self, prompt_tokens: int, completion_tokens: int, total_tokens: Optional[int] = None
    ) -> None:
        """Records prompt, completion, and total token counts."""
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = (
            total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        )

    def set_ttft(self, ttft_ms: Optional[float]) -> None:
        """Records Time-To-First-Token in milliseconds."""
        self.ttft_ms = round(ttft_ms, 3) if ttft_ms is not None else None

    def to_telemetry(self) -> ExecutionTelemetry:
        """Builds an ExecutionTelemetry record from measured timing and token metrics."""
        elapsed_ns = max(0, self.end_ns - self.start_ns)
        elapsed_sec = ns_to_s(elapsed_ns)
        elapsed_ms = ns_to_ms(elapsed_ns)

        tokens_per_sec: Optional[float] = None
        if self.total_tokens > 0 and elapsed_sec > 0:
            tokens_per_sec = round(self.total_tokens / elapsed_sec, 2)

        return ExecutionTelemetry(
            task_name=self.task_name,
            execution_time_seconds=elapsed_sec,
            execution_time_ms=elapsed_ms,
            model_name=self.model_name,
            total_tokens=self.total_tokens if self.total_tokens > 0 else None,
            prompt_tokens=self.prompt_tokens if self.prompt_tokens > 0 else None,
            completion_tokens=self.completion_tokens if self.completion_tokens > 0 else None,
            tokens_per_second=tokens_per_sec,
            ttft_ms=self.ttft_ms,
            status=self.status,  # type: ignore[arg-type]
            error_message=self.error_message,
            stage_latencies_ms=self.stage_tracker.get_stages(),
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            metadata=dict(self.metadata),
        )
