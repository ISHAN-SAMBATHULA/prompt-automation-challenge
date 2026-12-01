"""
Unit tests for the interactive dashboard module (app.py).
Verifies orchestration wrappers, telemetry row formatting, and invalid-task error handling
without requiring a live Streamlit server.
"""

import pytest
import app as dashboard_app


def test_dashboard_suite_and_telemetry_rows() -> None:
    """Verifies dashboard suite execution and telemetry table transformation."""
    package = dashboard_app.execute_dashboard_suite(mock_mode=True, concurrent=True)
    assert package.overall_status == "ALL_TASKS_COMPLETED_SUCCESSFULLY"

    rows = dashboard_app.build_telemetry_rows(package)
    assert len(rows) == 3
    for row in rows:
        assert row["Status"] == "MOCKED"
        assert row["Wall Latency (ms)"] >= 0.0
        assert "security_validation" in row["Stages"]


def test_dashboard_single_task_routing_and_validation() -> None:
    """Verifies single-task routing for Tasks 1-3 and explicit error on invalid task IDs."""
    r1 = dashboard_app.execute_single_dashboard_task(1, mock_mode=True)
    r2 = dashboard_app.execute_single_dashboard_task(2, mock_mode=True)
    r3 = dashboard_app.execute_single_dashboard_task(3, mock_mode=True)

    assert r1.task_id == "Task-1"
    assert len(r2.pros) == 5
    assert len(r3.ai_vs_quantum_comparison) == 5

    with pytest.raises(ValueError):
        dashboard_app.execute_single_dashboard_task(99, mock_mode=True)
