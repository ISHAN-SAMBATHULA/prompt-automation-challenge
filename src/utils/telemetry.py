"""
High-Performance Telemetry and Execution Profiling Module.
Provides nanosecond-precision execution tracking, granular stage breakdown,
non-blocking thread-safe telemetry queues, and memory/CPU profiling.
"""

import time
import tracemalloc
import logging
import threading
from queue import Queue, Empty
from typing import Dict, Any, Optional, List, Generator, Union, Callable
from contextlib import contextmanager
from datetime import datetime, timezone

from src.models import ExecutionTelemetry, ExternalServiceCallRecord

logger = logging.getLogger(__name__)


def now_ns() -> int:
    """Returns current high-resolution timestamp in nanoseconds."""
    return time.perf_counter_ns()


def ns_to_ms(nanoseconds: int) -> float:
    """Converts nanoseconds to milliseconds rounded to 3 decimal places."""
    return round(nanoseconds / 1_000_000.0, 3)


def ns_to_s(nanoseconds: int) -> float:
    """Converts nanoseconds to seconds rounded to 4 decimal places."""
    return round(nanoseconds / 1_000_000_000.0, 4)


class StageTracker:
    """
    Granular stage latency tracker recording time spent in:
    - prompt_formatting
    - security_validation
    - compliance_verification
    - model_invocation
    - output_parsing
    """

    def __init__(self) -> None:
        self.stage_latencies_ms: Dict[str, float] = {}

    @contextmanager
    def measure(self, stage_name: str) -> Generator[None, None, None]:
        """Context manager measuring execution duration of a named stage in ms."""
        start_ns = now_ns()
        try:
            yield
        finally:
            elapsed_ns = now_ns() - start_ns
            self.stage_latencies_ms[stage_name] = ns_to_ms(elapsed_ns)

    def record_stage(self, stage_name: str, duration_ms: float) -> None:
        """Manually records a stage duration in milliseconds."""
        self.stage_latencies_ms[stage_name] = round(duration_ms, 3)

    def get_stages(self) -> Dict[str, float]:
        """Returns a copy of recorded stage latencies."""
        return dict(self.stage_latencies_ms)


class TelemetryBuffer:
    """
    Thread-safe, non-blocking telemetry buffer for ultra-low latency event logging.
    Hot path uses O(1) non-blocking queue operations.
    Supports asynchronous periodic background flushing to avoid blocking caller threads.
    """

    def __init__(self, maxsize: int = 10000) -> None:
        self._queue: Queue[Dict[str, Any]] = Queue(maxsize=maxsize)
        self._flusher_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._persisted_records: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, event: Union[Dict[str, Any], ExecutionTelemetry]) -> bool:
        """
        Records a telemetry event without blocking. Drops if buffer is saturated
        to guarantee zero latency impact on the critical execution path.
        """
        data: Dict[str, Any]
        if hasattr(event, "model_dump"):
            data = event.model_dump()  # type: ignore[union-attr]
        elif isinstance(event, dict):
            data = event
        else:
            data = dict(event)

        try:
            self._queue.put_nowait(data)
            return True
        except Exception:
            logger.warning("TelemetryBuffer queue saturated; dropping event.")
            return False

    def flush(self) -> List[Dict[str, Any]]:
        """Drains and returns all queued telemetry records in batch."""
        records: List[Dict[str, Any]] = []
        while True:
            try:
                record = self._queue.get_nowait()
                records.append(record)
                self._queue.task_done()
            except Empty:
                break
        return records

    def start_background_flusher(
        self,
        interval_seconds: float = 1.0,
        callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    ) -> None:
        """Starts a background daemon thread that periodically drains the buffer."""
        if self._flusher_thread and self._flusher_thread.is_alive():
            return

        self._stop_event.clear()

        def _worker() -> None:
            while not self._stop_event.is_set():
                time.sleep(interval_seconds)
                drained = self.flush()
                if drained:
                    with self._lock:
                        self._persisted_records.extend(drained)
                    if callback:
                        try:
                            callback(drained)
                        except Exception as exc:
                            logger.error("Error in background telemetry callback: %s", exc)

        self._flusher_thread = threading.Thread(target=_worker, daemon=True)
        self._flusher_thread.start()

    def stop_background_flusher(self) -> None:
        """Signals background flusher to stop and drains remaining events."""
        self._stop_event.set()
        if self._flusher_thread and self._flusher_thread.is_alive():
            self._flusher_thread.join(timeout=2.0)
        remaining = self.flush()
        with self._lock:
            self._persisted_records.extend(remaining)

    def size(self) -> int:
        """Returns approximate count of queued events."""
        return self._queue.qsize()

    def clear(self) -> None:
        """Empties the buffer."""
        self.flush()
        with self._lock:
            self._persisted_records.clear()


# Global default telemetry buffer
global_telemetry_buffer = TelemetryBuffer()


class ExecutionProfiler:
    """
    High-precision task execution profiler with resource monitoring:
    - Nanosecond timing via time.perf_counter_ns()
    - Process CPU time via time.process_time()
    - Peak memory delta via tracemalloc
    - Token throughput calculation
    """

    def __init__(self, task_name: str, model_name: str = "unknown") -> None:
        self.task_name = task_name
        self.model_name = model_name
        self.stage_tracker = StageTracker()
        self.start_ns: int = 0
        self.end_ns: int = 0
        self.start_cpu_sec: float = 0.0
        self.end_cpu_sec: float = 0.0
        self.peak_memory_mb: Optional[float] = None
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.ttft_ms: Optional[float] = None
        self.status: str = "SUCCESS"
        self.error_message: Optional[str] = None
        self.external_service_calls: List[ExternalServiceCallRecord] = []
        self._tracemalloc_started: bool = False

    def __enter__(self) -> "ExecutionProfiler":
        self.start_ns = now_ns()
        self.start_cpu_sec = time.process_time()

        if not tracemalloc.is_tracing():
            try:
                tracemalloc.start()
                self._tracemalloc_started = True
            except Exception:
                self._tracemalloc_started = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_ns = now_ns()
        self.end_cpu_sec = time.process_time()

        if tracemalloc.is_tracing():
            try:
                _, peak = tracemalloc.get_traced_memory()
                self.peak_memory_mb = round(peak / (1024 * 1024), 3)
                if self._tracemalloc_started:
                    tracemalloc.stop()
            except Exception:
                self.peak_memory_mb = None

        if exc_type is not None:
            self.status = "FAILED"
            self.error_message = str(exc_val)

    def set_tokens(
        self, prompt_tokens: int, completion_tokens: int, total_tokens: Optional[int] = None
    ) -> None:
        """Sets recorded token counts."""
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = (
            total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        )

    def set_ttft(self, ttft_ms: Optional[float]) -> None:
        """Sets Time-To-First-Token in milliseconds."""
        self.ttft_ms = round(ttft_ms, 3) if ttft_ms is not None else None

    def add_external_call(self, record: ExternalServiceCallRecord) -> None:
        """Records an external service call under this task."""
        self.external_service_calls.append(record)

    def to_telemetry(self) -> ExecutionTelemetry:
        """Constructs an ExecutionTelemetry model from recorded profiling data."""
        elapsed_ns = max(0, self.end_ns - self.start_ns)
        elapsed_sec = ns_to_s(elapsed_ns)
        elapsed_ms = ns_to_ms(elapsed_ns)
        cpu_time_ms = round((self.end_cpu_sec - self.start_cpu_sec) * 1000.0, 3)

        tokens_per_sec: Optional[float] = None
        if self.total_tokens > 0 and elapsed_sec > 0:
            tokens_per_sec = round(self.total_tokens / elapsed_sec, 2)

        telemetry = ExecutionTelemetry(
            task_name=self.task_name,
            execution_time_seconds=elapsed_sec,
            model_name=self.model_name,
            total_tokens=self.total_tokens if self.total_tokens > 0 else None,
            prompt_tokens=self.prompt_tokens if self.prompt_tokens > 0 else None,
            completion_tokens=self.completion_tokens if self.completion_tokens > 0 else None,
            status=self.status,  # type: ignore[arg-type]
            error_message=self.error_message,
            execution_time_ms=elapsed_ms,
            cpu_time_ms=cpu_time_ms,
            memory_peak_mb=self.peak_memory_mb,
            tokens_per_second=tokens_per_sec,
            ttft_ms=self.ttft_ms,
            stage_latencies_ms=self.stage_tracker.get_stages(),
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            external_service_calls=self.external_service_calls,
        )

        # Async non-blocking log to global buffer
        global_telemetry_buffer.record(telemetry.model_dump())
        return telemetry
