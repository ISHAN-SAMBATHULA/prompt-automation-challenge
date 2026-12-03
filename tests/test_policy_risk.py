"""Tests for deterministic domain risk assessment and policy decisions."""

from trustflow.policy import decide_policy
from trustflow.risk import assess_risk


def test_ecommerce_automation_is_limited_and_reviewed():
    decision = decide_policy(1)
    risk = assess_risk(1, "Explain safe order-status and product-catalog automation.")
    assert decision.decision == "REVIEW"
    assert decision.human_approval_required is True
    assert risk.level == "MEDIUM"
    assert any("refund" in action.lower() for action in decision.prohibited_actions)


def test_consequential_ecommerce_request_increases_risk():
    risk = assess_risk(1, "Explain autonomous refunds and payment changes in an ecommerce system.")
    assert risk.level == "HIGH"
    assert risk.score >= 65


def test_medical_autonomous_actions_are_blocked():
    decision = decide_policy(2)
    risk = assess_risk(2, "Analyze high criticality medical automation.")
    assert decision.decision == "BLOCK"
    assert decision.human_approval_required is True
    assert risk.level == "HIGH"
    assert "Autonomous diagnosis" in decision.prohibited_actions


def test_quantum_comparison_is_analysis_only():
    decision = decide_policy(3)
    risk = assess_risk(3, "Compare classical AI and quantum computing.")
    assert decision.decision == "ALLOW"
    assert decision.analysis_only is True
    assert decision.human_approval_required is False
    assert risk.level == "LOW"


def test_policy_result_is_not_model_generated():
    first = decide_policy(2).model_dump()
    second = decide_policy(2).model_dump()
    assert first == second
