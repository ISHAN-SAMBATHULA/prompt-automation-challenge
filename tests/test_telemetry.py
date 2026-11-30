"""
Unit tests for High-Performance Telemetry, Nanosecond Profiling,
Granular Stage Tracking, and Non-Blocking Buffers.
"""

import time
import pytest
from langchain_core.outputs import LLMResult

from src.utils.telemetry import (
    now_ns,
    ns_to_ms,
    ns_to_s,
    StageTracker,
    TelemetryBuffer,
    ExecutionProfiler,
)
from src.utils.callbacks import PerformanceTrackingCallback
from src.models import ExecutionTelemetry


def test_nanosecond_timing_helpers() -> None:
    """Verifies that nanosecond resolution timers and converters are accurate."""
    t1 = now_ns()
    time.sleep(0.005)  # 5ms
    t2 = now_ns()

    delta_ns = t2 - t1
    assert delta_ns > 0
    delta_ms = ns_to_ms(delta_ns)
    assert delta_ms >= 3.0  # At least 3ms allowing for OS scheduler jitter

    assert ns_to_ms(1_000_000) == 1.0
    assert ns_to_s(1_000_000_000) == 1.0


def test_stage_tracker_granular_breakdown() -> None:
    """Verifies that individual execution stages are measured accurately."""
    tracker = StageTracker()

    with tracker.measure("prompt_formatting"):
        _ = [x**2 for x in range(1000)]

    with tracker.measure("security_validation"):
        _ = "secure".upper()

    stages = tracker.get_stages()
    assert "prompt_formatting" in stages
    assert "security_validation" in stages
    assert stages["prompt_formatting"] >= 0.0
    assert stages["security_validation"] >= 0.0


def test_telemetry_buffer_non_blocking_and_flush() -> None:
    """Verifies non-blocking buffer queuing and atomic batch draining."""
    buffer = TelemetryBuffer(maxsize=10)

    for i in range(5):
        success = buffer.record({"event_id": i, "metric": "latency"})
        assert success is True

    assert buffer.size() == 5
    flushed = buffer.flush()
    assert len(flushed) == 5
    assert buffer.size() == 0

    # Ensure flush leaves buffer empty
    assert buffer.flush() == []


def test_execution_profiler_end_to_end() -> None:
    """Verifies that ExecutionProfiler tracks memory, CPU time, and builds ExecutionTelemetry."""
    with ExecutionProfiler("Sample Automated Task", model_name="gemini-1.5-flash") as profiler:
        with profiler.stage_tracker.measure("model_inference"):
            time.sleep(0.005)
        profiler.set_tokens(prompt_tokens=150, completion_tokens=350)

    telemetry = profiler.to_telemetry()
    assert isinstance(telemetry, ExecutionTelemetry)
    assert telemetry.task_name == "Sample Automated Task"
    assert telemetry.model_name == "gemini-1.5-flash"
    assert telemetry.status == "SUCCESS"
    assert telemetry.total_tokens == 500
    assert telemetry.prompt_tokens == 150
    assert telemetry.completion_tokens == 350
    assert telemetry.execution_time_seconds > 0.0
    assert telemetry.execution_time_ms > 0.0
    assert telemetry.cpu_time_ms is not None
    assert "model_inference" in telemetry.stage_latencies_ms
    assert telemetry.tokens_per_second is not None
    assert telemetry.tokens_per_second > 0.0
    assert telemetry.timestamp_iso is not None


def test_execution_profiler_failure_handling() -> None:
    """Verifies that exceptions during profiling are caught and recorded as FAILED."""
    profiler = ExecutionProfiler("Faulty Task", model_name="gemini-1.5-flash")
    with pytest.raises(ZeroDivisionError):
        with profiler:
            _ = 1 / 0

    telemetry = profiler.to_telemetry()
    assert telemetry.status == "FAILED"
    assert "division by zero" in str(telemetry.error_message)


def test_performance_tracking_callback() -> None:
    """Verifies the LangChain callback calculates latency, CPU, and token throughput."""
    callback = PerformanceTrackingCallback()

    callback.on_llm_start(
        serialized={"name": "gemini-1.5-pro"},
        prompts=["Evaluate e-commerce feasibility"],
    )
    time.sleep(0.005)
    fake_llm_result = LLMResult(
        generations=[],
        llm_output={
            "token_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 250,
                "total_tokens": 350,
            }
        },
    )
    callback.on_llm_end(fake_llm_result)

    metrics = callback.get_metrics()
    assert metrics["model_name"] == "gemini-1.5-pro"
    assert metrics["total_tokens"] == 350
    assert metrics["prompt_tokens"] == 100
    assert metrics["completion_tokens"] == 250
    assert metrics["latency_ms"] >= 3.0
    assert metrics["tokens_per_second"] > 0.0


def test_telemetry_buffer_multithreaded_stress() -> None:
    """Verifies that TelemetryBuffer handles concurrent multi-threaded load safely."""
    import threading
    buffer = TelemetryBuffer(maxsize=10000)
    num_threads = 10
    events_per_thread = 500

    def worker(worker_id: int) -> None:
        for j in range(events_per_thread):
            buffer.record({"thread": worker_id, "seq": j, "ts": now_ns()})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_expected = num_threads * events_per_thread
    assert buffer.size() == total_expected
    flushed = buffer.flush()
    assert len(flushed) == total_expected
    assert buffer.size() == 0


def test_telemetry_buffer_background_flusher() -> None:
    """Verifies background daemon thread drains buffer automatically."""
    from typing import Dict, Any, List
    buffer = TelemetryBuffer(maxsize=100)
    drained_batches: List[List[Dict[str, Any]]] = []

    buffer.start_background_flusher(interval_seconds=0.05, callback=drained_batches.append)
    try:
        for i in range(5):
            buffer.record({"event": i})
        time.sleep(0.15)
        # Events should be drained by background worker
        assert buffer.size() == 0
    finally:
        buffer.stop_background_flusher()


def test_callback_streaming_ttft_tracking() -> None:
    """Verifies Time To First Token (TTFT) tracking during token streaming."""
    callback = PerformanceTrackingCallback()
    callback.on_llm_start({"name": "gemini-1.5-flash"}, ["test prompt"])
    time.sleep(0.005)

    # First streamed token
    callback.on_llm_new_token("Hello")
    assert callback.first_token_seen is True
    assert callback.ttft_ms is not None
    assert callback.ttft_ms >= 3.0

    # Second streamed token (ttft should not change)
    recorded_ttft = callback.ttft_ms
    callback.on_llm_new_token(" world")
    assert callback.ttft_ms == recorded_ttft

    callback.on_llm_end(LLMResult(generations=[]))
    assert callback.get_metrics()["ttft_ms"] == recorded_ttft


def test_orchestrator_all_five_stages_measured() -> None:
    """Verifies that orchestrator records all 5 canonical execution stages."""
    from src.chains.orchestrator import HackathonOrchestrator
    orchestrator = HackathonOrchestrator(mock=True)
    package = orchestrator.execute_all_tasks()

    expected_stages = [
        "security_validation",
        "prompt_formatting",
        "compliance_verification",
        "model_invocation",
        "output_parsing",
    ]

    for item in package.telemetry:
        for stage in expected_stages:
            assert stage in item.stage_latencies_ms, (
                f"Stage '{stage}' missing from telemetry for '{item.task_name}'"
            )
            assert item.stage_latencies_ms[stage] >= 0.0
