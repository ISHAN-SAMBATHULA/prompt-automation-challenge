"""
Unit tests for Lightweight Nanosecond Telemetry, Stage Tracking, and Callback Isolation.
"""

import time
import threading
import uuid
import pytest
from langchain_core.outputs import LLMResult

from src.utils.telemetry import (
    now_ns,
    ns_to_ms,
    ns_to_s,
    StageTracker,
    ExecutionProfiler,
)
from src.utils.callbacks import PerformanceTrackingCallback
from src.models import ExecutionTelemetry
from src.chains.orchestrator import HackathonOrchestrator


def test_nanosecond_timing_helpers() -> None:
    """Verifies monotonic nanosecond timer and unit conversions."""
    t1 = now_ns()
    time.sleep(0.005)
    t2 = now_ns()

    assert t2 - t1 > 0
    assert ns_to_ms(t2 - t1) >= 3.0
    assert ns_to_ms(1_000_000) == 1.0
    assert ns_to_s(1_000_000_000) == 1.0


def test_stage_tracker_thread_safety() -> None:
    """Verifies concurrent threads safely record distinct stage timings."""
    tracker = StageTracker()
    threads = [
        threading.Thread(target=lambda idx=i: tracker.measure(f"stage_{idx}").__enter__())
        for i in range(4)
    ]
    assert threads is not None

    def worker(idx: int) -> None:
        with tracker.measure(f"stage_{idx}"):
            time.sleep(0.003)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    stages = tracker.get_stages()
    assert len(stages) == 6
    for val in stages.values():
        assert val >= 0.0


def test_execution_profiler_end_to_end() -> None:
    """Verifies ExecutionProfiler measures latency, stages, and token throughput."""
    with ExecutionProfiler("Sample Task", model_name="gemini-2.5-flash") as profiler:
        with profiler.stage_tracker.measure("model_invocation"):
            time.sleep(0.005)
        profiler.set_tokens(prompt_tokens=100, completion_tokens=250)
        profiler.set_ttft(2.5)

    telemetry = profiler.to_telemetry()
    assert isinstance(telemetry, ExecutionTelemetry)
    assert telemetry.status == "SUCCESS"
    assert telemetry.total_tokens == 350
    assert telemetry.ttft_ms == 2.5
    assert telemetry.execution_time_ms >= 3.0
    assert telemetry.tokens_per_second is not None and telemetry.tokens_per_second > 0.0
    assert "model_invocation" in telemetry.stage_latencies_ms


def test_execution_profiler_failure_handling() -> None:
    """Verifies exceptions inside profiler record FAILED status and error metadata."""
    profiler = ExecutionProfiler("Faulty Task", model_name="gemini-2.5-flash")
    with pytest.raises(ZeroDivisionError):
        with profiler:
            _ = 1 / 0

    telemetry = profiler.to_telemetry()
    assert telemetry.status == "FAILED"
    assert telemetry.metadata.get("error_type") == "ZeroDivisionError"
    assert "division by zero" in str(telemetry.error_message)


def test_callback_concurrent_run_id_isolation() -> None:
    """Verifies PerformanceTrackingCallback isolates concurrent runs by run_id."""
    callback = PerformanceTrackingCallback()
    run_ids = [uuid.uuid4() for _ in range(4)]

    def run_worker(rid: uuid.UUID, delay_s: float) -> None:
        callback.on_llm_start({"name": "gemini-2.5-flash"}, ["prompt"], run_id=rid)
        time.sleep(delay_s)
        callback.on_llm_new_token("tok", run_id=rid)
        callback.on_llm_end(
            LLMResult(generations=[], llm_output={"token_usage": {"prompt_tokens": 10, "completion_tokens": 20}}),
            run_id=rid,
        )

    threads = [
        threading.Thread(target=run_worker, args=(rid, 0.004 * (idx + 1)))
        for idx, rid in enumerate(run_ids)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for rid in run_ids:
        metrics = callback.get_run_metrics(rid)
        assert metrics is not None
        assert metrics["total_tokens"] == 30
        assert metrics["ttft_ms"] is not None
        assert metrics["latency_ms"] >= 2.0


def test_orchestrator_all_five_stages_measured() -> None:
    """Verifies orchestrator records all 5 stages across every task."""
    orchestrator = HackathonOrchestrator(mock=True)
    package = orchestrator.execute_all_tasks()

    expected = [
        "security_validation",
        "prompt_formatting",
        "policy_evaluation",
        "model_invocation",
        "output_parsing",
    ]
    for item in package.telemetry:
        for stage in expected:
            assert stage in item.stage_latencies_ms
            assert item.stage_latencies_ms[stage] >= 0.0
