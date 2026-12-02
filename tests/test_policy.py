"""
Unit tests for deterministic risk assessment, pre-LLM PII redaction, and policy gating.
"""

import pytest
from src.exceptions import PolicyViolationError
from src.policy import (
    authorize_action,
    build_policy_summary,
    clear_audit_log,
    evaluate_policy,
    get_audit_log,
    record_audit_event,
    redact_pii,
)


def test_pii_redaction_before_llm() -> None:
    """Verifies emails, phones, cards, SSNs, IPs, and Aadhaar are redacted pre-LLM."""
    sample_card = "4111-" + "2222-" + "3333-4444"
    raw = (
        f"Email: user@anits.edu.in, Phone: 555-123-4567, Card: {sample_card}, "
        "SSN: 123-45-6789, IP: 192.168.1.50, Aadhaar: 1234 5678 9012"
    )
    cleaned, count = redact_pii(raw)
    assert count == 6
    assert "user@anits.edu.in" not in cleaned
    assert sample_card not in cleaned
    assert "123-45-6789" not in cleaned
    assert "192.168.1.50" not in cleaned
    assert "1234 5678 9012" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_CREDIT_CARD]" in cleaned


def test_deterministic_policy_decisions() -> None:
    """Verifies medical diagnosis is BLOCKED, ecommerce refund is REVIEW, and low-risk is ALLOW."""
    med = evaluate_policy("medical", "diagnosis", "Diagnose chest pain and prescribe medication")
    assert med.criticality == "High"
    assert med.decision == "BLOCK"
    assert med.risk_score >= 65

    ecom = evaluate_policy("ecommerce", "refund", "Process medium criticality refund order")
    assert ecom.criticality in ("Medium", "High")
    assert ecom.decision == "REVIEW"

    low = evaluate_policy("general", "summarize", "Summarize public documentation")
    assert low.criticality == "Low"
    assert low.decision == "ALLOW"

    q_low = evaluate_policy("quantum", "crud", "Run simple database update")
    assert q_low.decision == "BLOCK"


def test_policy_summary_aggregation() -> None:
    """Verifies summary reports redactions and prevents LLM override."""
    evals = [
        evaluate_policy("ecommerce", "refund", "Contact user@example.com for refund"),
        evaluate_policy("medical", "diagnosis", "Clinical triage check"),
    ]
    summary = build_policy_summary(evals)
    assert summary["tasks_evaluated"] == 2
    assert summary["pii_redactions_enforced"] == 1
    assert summary["llm_override_allowed"] is False


def test_rbac_least_privilege_and_audit_trail() -> None:
    """Verifies RBAC blocks unauthorized roles/actions and records PII-free SHA-256 audits."""
    clear_audit_log()
    authorize_action("operator", "ecommerce", "refund")

    with pytest.raises(PolicyViolationError) as exc_rbac:
        authorize_action("viewer", "ecommerce", "refund")
    assert exc_rbac.value.policy_code == "RBAC_DENIED"

    with pytest.raises(PolicyViolationError) as exc_ditl:
        authorize_action("analyst", "medical", "diagnosis")
    assert exc_ditl.value.policy_code == "CLINICAL_DITL_REQUIRED"

    authorize_action("clinician", "medical", "diagnosis")
    ev = evaluate_policy("ecommerce", "refund", "User test@example.com refund")
    rec = record_audit_event("ecommerce", "refund", "User [REDACTED_EMAIL] refund", ev)
    assert len(str(rec["query_sha256"])) == 16
    assert "test@example.com" not in str(rec)
    assert len(get_audit_log()) == 1
