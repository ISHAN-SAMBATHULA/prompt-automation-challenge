"""Tests for strict output contracts and end-to-end demo workflow behavior."""

import pytest
from pydantic import ValidationError

from trustflow.config import get_settings
from trustflow.demo_data import demo_output
from trustflow.schemas import Task1Output, Task2Output, Task3Output, TaskRequest
from trustflow.workflow import run_workflow


@pytest.fixture(autouse=True)
def demo_mode():
    settings = get_settings()
    original = settings.demo_mode
    settings.demo_mode = True
    yield
    settings.demo_mode = original


def test_task_request_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        TaskRequest(task_id=1, query="A sufficiently long request for validation.", extra="no")


@pytest.mark.parametrize("task_id,expected_type", [(1, Task1Output), (2, Task2Output), (3, Task3Output)])
def test_demo_outputs_use_expected_schema_and_five_items(task_id, expected_type):
    output = demo_output(task_id)
    assert isinstance(output, expected_type)
    if task_id in (1, 2):
        assert len(output.pros) == 5
        assert len(output.cons) == 5
        assert len(output.mitigations) == 5
    else:
        assert len(output.comparisons) == 5
        assert output.low_criticality.level == "LOW"
        assert output.medium_criticality.level == "MEDIUM"
        assert output.high_criticality.level == "HIGH"


def test_task1_schema_rejects_four_pros():
    data = demo_output(1).model_dump()
    data["pros"] = data["pros"][:4]
    with pytest.raises(ValidationError):
        Task1Output.model_validate(data)


def test_task2_schema_rejects_safe_autonomous_clinical_claim():
    data = demo_output(2).model_dump()
    data["safe_for_autonomous_clinical_use"] = True
    with pytest.raises(ValidationError):
        Task2Output.model_validate(data)
    assert run_workflow(2).policy.decision == "BLOCK"


def test_task3_schema_rejects_four_comparisons():
    data = demo_output(3).model_dump()
    data["comparisons"] = data["comparisons"][:4]
    with pytest.raises(ValidationError):
        Task3Output.model_validate(data)


@pytest.mark.parametrize("task_id,decision", [(1, "REVIEW"), (2, "BLOCK"), (3, "ALLOW")])
def test_workflow_is_offline_and_never_executes_external_actions(task_id, decision):
    result = run_workflow(task_id)
    assert result.policy.decision == decision
    assert result.external_action_executed is False
    assert result.model_provider == "DETERMINISTIC_DEMO"
    assert len(result.trace) >= 4


def test_medical_workflow_has_safety_notice():
    result = run_workflow(2)
    assert "not personal medical advice" in result.safety_notice
    assert "cannot diagnose" in result.safety_notice


def test_workflow_records_redaction_count_without_echoing_pii():
    result = run_workflow(1, "Analyze this shop request from user@sample.com in 9876543210.")
    assert result.input_redactions == 2
    assert "user@sample.com" not in str(result.model_dump())
    assert "9876543210" not in str(result.model_dump())


def test_workflow_records_non_negative_execution_time():
    result = run_workflow(1)
    assert result.execution_time_ms >= 0
