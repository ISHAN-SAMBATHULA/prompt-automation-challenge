"""
High-Performance Telemetry and Execution Profiling Module.
Provides nanosecond-precision execution tracking, thread-local CPU clocks,
thread-safe granular stage tracking, non-blocking telemetry queues,
and reference-counted memory profiling safe for multi-threaded workloads.
"""

import time
import tracemalloc
import logging
import threading
from queue import Queue, Empty, Full
from typing import Dict, Any, Optional, List, Generator, Union, Callable
from contextlib import contextmanager
from datetime import datetime, timezone

from src.models import ExecutionTelemetry, ExternalServiceCallRecord
from src.exceptions import TelemetryError

logger = logging.getLogger(__name__)


def now_ns() -> int:
    """Returns monotonic wall-clock timestamp in nanoseconds (system-wide)."""
    return time.perf_counter_ns()


def thread_now_ns() -> int:
    """
    Returns thread-specific CPU execution time in nanoseconds via time.thread_time_ns().
    Isolates per-thread CPU measurements from concurrent background threads.
    """
    return time.thread_time_ns()


def process_now_ns() -> int:
    """Returns process-wide CPU execution time in nanoseconds."""
    return time.process_time_ns()


def ns_to_ms(nanoseconds: int) -> float:
    """Converts nanoseconds to milliseconds rounded to 3 decimal places."""
    return round(nanoseconds / 1_000_000.0, 3)


def ns_to_s(nanoseconds: int) -> float:
    """Converts nanoseconds to seconds rounded to 4 decimal places."""
    return round(nanoseconds / 1_000_000_000.0, 4)


class _TracemallocManager:
    """
    Thread-safe, reference-counted manager for Python's global tracemalloc state.
    Prevents concurrent profilers from prematurely stopping tracemalloc while
    another thread is still measuring memory allocations.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._refcount = 0
        self._started_by_manager = False

    def acquire(self) -> bool:
        """Acquires a tracing reference, starting tracemalloc if inactive."""
        with self._lock:
            if self._refcount == 0 and not tracemalloc.is_tracing():
                try:
                    tracemalloc.start()
                    self._started_by_manager = True
                except RuntimeError as exc:
                    logger.warning("Failed to start tracemalloc: %s", exc)
                    return False
            self._refcount += 1
            return True

    def get_memory_stats(self) -> Optional[float]:
        """Safely reads peak traced memory in MB under lock."""
        with self._lock:
            if not tracemalloc.is_tracing():
                return None
            try:
                _, peak = tracemalloc.get_traced_memory()
                return round(peak / (1024 * 1024), 3)
            except RuntimeError as exc:
                logger.warning("Failed to read tracemalloc stats: %s", exc)
                return None

    def release(self) -> None:
        """Releases a tracing reference, stopping tracemalloc only when refcount reaches zero."""
        with self._lock:
            if self._refcount > 0:
                self._refcount -= 1
            if self._refcount == 0 and self._started_by_manager and tracemalloc.is_tracing():
                try:
                    tracemalloc.stop()
                except RuntimeError as exc:
                    logger.warning("Failed to stop tracemalloc cleanly: %s", exc)
                finally:
                    self._started_by_manager = False


_tracemalloc_manager = _TracemallocManager()


class StageTracker:
    """
    Thread-safe granular stage latency tracker recording wall-clock and
    thread-local CPU nanosecond durations for:
    - security_validation
    - prompt_formatting
    - compliance_verification
    - model_invocation
    - output_parsing
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stage_latencies_ms: Dict[str, float] = {}
        self.stage_cpu_latencies_ms: Dict[str, float] = {}

    @contextmanager
    def measure(self, stage_name: str) -> Generator[None, None, None]:
        """
        Thread-safe context manager measuring both wall-clock duration and
        current-thread CPU time of a named stage in milliseconds.
        """
        if not stage_name or not stage_name.strip():
            raise TelemetryError(
                "Stage name cannot be empty when measuring execution stage.",
                component="StageTracker",
            )
        start_wall_ns = now_ns()
        start_thread_ns = thread_now_ns()
        try:
            yield
        finally:
            elapsed_wall_ns = max(0, now_ns() - start_wall_ns)
            elapsed_thread_ns = max(0, thread_now_ns() - start_thread_ns)
            with self._lock:
                self.stage_latencies_ms[stage_name] = ns_to_ms(elapsed_wall_ns)
                self.stage_cpu_latencies_ms[stage_name] = ns_to_ms(elapsed_thread_ns)

    def record_stage(
        self, stage_name: str, duration_ms: float, cpu_duration_ms: Optional[float] = None
    ) -> None:
        """Thread-safely records a stage duration in milliseconds."""
        if not stage_name or not stage_name.strip():
            raise TelemetryError(
                "Stage name cannot be empty when recording stage duration.",
                component="StageTracker",
            )
        with self._lock:
            self.stage_latencies_ms[stage_name] = round(max(0.0, duration_ms), 3)
            if cpu_duration_ms is not None:
                self.stage_cpu_latencies_ms[stage_name] = round(max(0.0, cpu_duration_ms), 3)

    def get_stages(self) -> Dict[str, float]:
        """Returns a thread-safe snapshot of recorded wall-clock stage latencies."""
        with self._lock:
            return dict(self.stage_latencies_ms)

    def get_stage_cpu_latencies(self) -> Dict[str, float]:
        """Returns a thread-safe snapshot of recorded thread-CPU stage latencies."""
        with self._lock:
            return dict(self.stage_cpu_latencies_ms)


class TelemetryBuffer:
    """
    Thread-safe, non-blocking telemetry buffer for ultra-low latency event logging.
    Hot path uses O(1) non-blocking queue operations.
    Supports asynchronous periodic background flushing without busy-sleeping.
    """

    def __init__(self, maxsize: int = 10000) -> None:
        if maxsize <= 0:
            raise TelemetryError(
                f"TelemetryBuffer maxsize must be positive, got {maxsize}.",
                component="TelemetryBuffer",
                details={"maxsize": maxsize},
            )
        self._queue: Queue[Dict[str, Any]] = Queue(maxsize=maxsize)
        self._flusher_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._persisted_records: List[Dict[str, Any]] = []
        self._dropped_count: int = 0
        self._lock = threading.Lock()

    def record(self, event: Union[Dict[str, Any], ExecutionTelemetry]) -> bool:
        """
        Records a telemetry event without blocking. Drops gracefully if buffer is
        saturated to guarantee zero latency impact on the critical execution path.
        """
        data: Dict[str, Any]
        if isinstance(event, ExecutionTelemetry):
            data = event.model_dump()
        elif isinstance(event, dict):
            data = dict(event)
        else:
            raise TelemetryError(
                f"Unsupported telemetry event type '{type(event).__name__}'; "
                "expected dict or ExecutionTelemetry.",
                component="TelemetryBuffer",
                details={"received_type": type(event).__name__},
            )

        data.setdefault("_enqueued_ns", now_ns())
        data.setdefault("_thread_id", threading.get_ident())

        try:
            self._queue.put_nowait(data)
            return True
        except Full:
            with self._lock:
                self._dropped_count += 1
            logger.warning(
                "TelemetryBuffer queue saturated (maxsize=%d); dropping event cleanly.",
                self._queue.maxsize,
            )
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
        if interval_seconds <= 0:
            raise TelemetryError(
                f"Flusher interval_seconds must be positive, got {interval_seconds}.",
                component="TelemetryBuffer",
                details={"interval_seconds": interval_seconds},
            )

        with self._lock:
            if self._flusher_thread and self._flusher_thread.is_alive():
                return
            self._stop_event.clear()

            def _worker() -> None:
                # Event.wait wakes immediately upon stop_background_flusher()
                while not self._stop_event.wait(timeout=interval_seconds):
                    self._drain_to_persistence(callback)

            self._flusher_thread = threading.Thread(
                target=_worker, name="telemetry-flusher", daemon=True
            )
            self._flusher_thread.start()

    def _drain_to_persistence(
        self, callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None
    ) -> None:
        """Flushes queued records into local store and invokes optional callback."""
        drained = self.flush()
        if not drained:
            return
        with self._lock:
            self._persisted_records.extend(drained)
        if callback:
            try:
                callback(drained)
            except Exception as exc:
                logger.error("Error in background telemetry callback: %s", exc, exc_info=True)

    def stop_background_flusher(self) -> None:
        """Signals background flusher to stop immediately and drains remaining events."""
        self._stop_event.set()
        thread = self._flusher_thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        remaining = self.flush()
        if remaining:
            with self._lock:
                self._persisted_records.extend(remaining)

    def size(self) -> int:
        """Returns approximate count of queued events."""
        return self._queue.qsize()

    def dropped_count(self) -> int:
        """Returns total number of events dropped due to buffer saturation."""
        with self._lock:
            return self._dropped_count

    def get_persisted_records(self) -> List[Dict[str, Any]]:
        """Returns a thread-safe copy of records persisted by the background flusher."""
        with self._lock:
            return list(self._persisted_records)

    def clear(self) -> None:
        """Empties the queue, persisted records, and dropped counter."""
        self.flush()
        with self._lock:
            self._persisted_records.clear()
            self._dropped_count = 0


# Global default telemetry buffer
global_telemetry_buffer = TelemetryBuffer()


class ExecutionProfiler:
    """
    High-precision task execution profiler designed for multi-threaded safety:
    - Monotonic wall-clock timing via time.perf_counter_ns()
    - Thread-isolated CPU timing via time.thread_time_ns()
    - Process-wide CPU timing via time.process_time_ns()
    - Reference-counted peak memory tracking via _TracemallocManager
    - Token throughput calculation
    """

    def __init__(self, task_name: str, model_name: str = "unknown") -> None:
        self.task_name = task_name
        self.model_name = model_name
        self.stage_tracker = StageTracker()
        self.thread_id: int = threading.get_ident()
        self.start_ns: int = 0
        self.end_ns: int = 0
        self.start_thread_cpu_ns: int = 0
        self.end_thread_cpu_ns: int = 0
        self.start_process_cpu_ns: int = 0
        self.end_process_cpu_ns: int = 0
        self.peak_memory_mb: Optional[float] = None
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.ttft_ms: Optional[float] = None
        self.status: str = "SUCCESS"
        self.error_message: Optional[str] = None
        self.metadata: Dict[str, Any] = {}
        self.external_service_calls: List[ExternalServiceCallRecord] = []
        self._tracemalloc_acquired: bool = False
        self._lock = threading.Lock()

    def __enter__(self) -> "ExecutionProfiler":
        self.thread_id = threading.get_ident()
        self._tracemalloc_acquired = _tracemalloc_manager.acquire()
        self.start_process_cpu_ns = process_now_ns()
        self.start_thread_cpu_ns = thread_now_ns()
        self.start_ns = now_ns()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_ns = now_ns()
        self.end_thread_cpu_ns = thread_now_ns()
        self.end_process_cpu_ns = process_now_ns()

        if self._tracemalloc_acquired:
            self.peak_memory_mb = _tracemalloc_manager.get_memory_stats()
            _tracemalloc_manager.release()
            self._tracemalloc_acquired = False

        if exc_type is not None:
            self.status = "FAILED"
            self.error_message = str(exc_val)
            self.metadata["error_type"] = exc_type.__name__
            if hasattr(exc_val, "error_code"):
                self.metadata["error_code"] = exc_val.error_code

    def set_tokens(
        self, prompt_tokens: int, completion_tokens: int, total_tokens: Optional[int] = None
    ) -> None:
        """Thread-safely sets recorded token counts."""
        with self._lock:
            self.prompt_tokens = prompt_tokens
            self.completion_tokens = completion_tokens
            self.total_tokens = (
                total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
            )

    def set_ttft(self, ttft_ms: Optional[float]) -> None:
        """Thread-safely sets Time-To-First-Token in milliseconds."""
        with self._lock:
            self.ttft_ms = round(ttft_ms, 3) if ttft_ms is not None else None

    def add_external_call(self, record: ExternalServiceCallRecord) -> None:
        """Thread-safely records an external service call under this task."""
        with self._lock:
            self.external_service_calls.append(record)

    def to_telemetry(self) -> ExecutionTelemetry:
        """Constructs an ExecutionTelemetry model from recorded profiling data."""
        with self._lock:
            elapsed_ns = max(0, self.end_ns - self.start_ns)
            elapsed_sec = ns_to_s(elapsed_ns)
            elapsed_ms = ns_to_ms(elapsed_ns)

            thread_cpu_ns = max(0, self.end_thread_cpu_ns - self.start_thread_cpu_ns)
            process_cpu_ns = max(0, self.end_process_cpu_ns - self.start_process_cpu_ns)
            thread_cpu_ms = ns_to_ms(thread_cpu_ns)
            process_cpu_ms = ns_to_ms(process_cpu_ns)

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
                cpu_time_ms=process_cpu_ms,
                thread_cpu_time_ms=thread_cpu_ms,
                thread_id=self.thread_id,
                memory_peak_mb=self.peak_memory_mb,
                tokens_per_second=tokens_per_sec,
                ttft_ms=self.ttft_ms,
                stage_latencies_ms=self.stage_tracker.get_stages(),
                stage_cpu_latencies_ms=self.stage_tracker.get_stage_cpu_latencies(),
                timestamp_iso=datetime.now(timezone.utc).isoformat(),
                metadata=dict(self.metadata),
                external_service_calls=list(self.external_service_calls),
            )

        # Async non-blocking log to global buffer
        global_telemetry_buffer.record(telemetry)
        return telemetry
