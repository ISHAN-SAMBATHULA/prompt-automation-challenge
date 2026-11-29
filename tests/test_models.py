"""
Unit tests for Pydantic v2 schemas and validation constraints.
"""

import pytest
from pydantic import ValidationError
from src.models import (
    Task1EcommerceOutput,
    Task2MedicalOutput,
    Task3QuantumOutput,
    EcommerceTaskSpec,
    RiskFactor,
    MitigationAction,
    CriticalityAssessment,
    TechComparisonPoint,
)
from src.chains.task1_ecommerce import get_task1_mock_output
from src.chains.task2_medical import get_task2_mock_output
from src.chains.task3_quantum import get_task3_mock_output


def test_task1_mock_schema_valid() -> None:
    """Verifies that Task 1 mock output complies with Pydantic model."""
    output = get_task1_mock_output()
    assert isinstance(output, Task1EcommerceOutput)
    assert output.task_id == "Task-1"
    assert output.is_automation_possible is True
    assert output.is_risk_mitigable is True
    assert len(output.automated_tasks) >= 3
    assert len(output.identified_risks) >= 3
    assert len(output.mitigation_framework) >= 3


def test_task2_exact_five_bullets_constraint() -> None:
    """Verifies that Task 2 strictly enforces exactly 5 Pros and 5 Cons."""
    valid_output = get_task2_mock_output()
    assert len(valid_output.pros) == 5
    assert len(valid_output.cons) == 5

    # Test failure when pros count != 5
    with pytest.raises(ValidationError) as excinfo:
        Task2MedicalOutput(
            task_id="Task-2",
            is_possible=True,
            is_safe_standalone=False,
            safety_context="Context",
            pros=["Pro 1", "Pro 2", "Pro 3"],  # Only 3
            cons=["Con 1", "Con 2", "Con 3", "Con 4", "Con 5"],
            clinical_risks=[
                RiskFactor(risk_title="R1", severity="High", likelihood="Medium", impact_description="I1"),
                RiskFactor(risk_title="R2", severity="High", likelihood="Medium", impact_description="I2"),
                RiskFactor(risk_title="R3", severity="High", likelihood="Medium", impact_description="I3"),
            ],
            is_risk_mitigable=True,
            mitigation_framework=[
                MitigationAction(strategy_title="M1", target_risk="R1", technical_implementation="T1", governance_role="G1"),
                MitigationAction(strategy_title="M2", target_risk="R2", technical_implementation="T2", governance_role="G2"),
                MitigationAction(strategy_title="M3", target_risk="R3", technical_implementation="T3", governance_role="G3"),
            ],
            executive_summary="Summary",
        )
    assert "Task 2 requires EXACTLY 5 Pros bullet points" in str(excinfo.value)


def test_task3_exact_five_comparison_points_constraint() -> None:
    """Verifies that Task 3 strictly enforces exactly 5 tech comparison points."""
    valid_output = get_task3_mock_output()
    assert len(valid_output.ai_vs_quantum_comparison) == 5
    assert len(valid_output.criticality_breakdown) == 3

    # Test failure when comparison points count != 5
    with pytest.raises(ValidationError) as excinfo:
        Task3QuantumOutput(
            task_id="Task-3",
            is_automation_possible_overall=True,
            criticality_breakdown=[
                CriticalityAssessment(criticality_level="Low", is_applicable=False, quantum_readiness="Not Recommended", technical_rationale="R", example_use_cases=["U"]),
                CriticalityAssessment(criticality_level="Medium", is_applicable=True, quantum_readiness="Emerging (NISQ)", technical_rationale="R", example_use_cases=["U"]),
                CriticalityAssessment(criticality_level="High", is_applicable=True, quantum_readiness="High Advantage (FTQC)", technical_rationale="R", example_use_cases=["U"]),
            ],
            ai_vs_quantum_comparison=[
                TechComparisonPoint(comparison_dimension="D1", ai_perspective="A", quantum_perspective="Q", key_differentiator="K")
            ],  # Only 1 instead of 5
            nisq_vs_fault_tolerant_timeline="Timeline",
            executive_summary="Summary",
        )
    assert "Task 3 requires EXACTLY 5 comparison points" in str(excinfo.value)
