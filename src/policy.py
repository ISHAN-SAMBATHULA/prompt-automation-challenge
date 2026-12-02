"""
Deterministic Risk Assessment, PII Redaction, and Policy Enforcement Engine.
Evaluates task criticality (Low, Medium, High) independently of LLM output so
model responses can never override hard safety and governance boundaries.
"""

import hashlib
import re
import threading
from datetime import datetime, timezone
from typing import Dict, List, Literal, Set, Tuple

from src.exceptions import PolicyViolationError
from src.models import PolicyEvaluation

# Pre-LLM PII scrubbing patterns (executed before any external model call)
PII_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
]

MEDICAL_BLOCKED_ACTIONS = {"diagnosis", "prescribe", "treatment", "dosage", "surgery", "emergency_triage"}
ECOMMERCE_REVIEW_ACTIONS = {"refund", "dynamic_pricing", "payment_change", "cancel_order", "fraud_block"}
QUANTUM_LOW_CRITICALITY = {"crud", "email_filter", "text_parse", "spreadsheet", "routine_admin"}


def redact_pii(text: str) -> Tuple[str, int]:
    """Redacts emails, payment cards, SSNs, phones, IPs, and Aadhaar before LLM invocation."""
    if not text:
        return "", 0
    cleaned = text
    total = 0
    for label, pattern in PII_PATTERNS:
        matches = list(pattern.finditer(cleaned))
        if matches:
            total += len(matches)
            cleaned = pattern.sub(f"[REDACTED_{label}]", cleaned)
    return cleaned, total


def evaluate_policy(
    domain: Literal["ecommerce", "medical", "quantum", "general"],
    action: str,
    query: str,
) -> PolicyEvaluation:
    """
    Deterministically scores task risk (0-100) and computes a binding policy decision:
    - BLOCK: Unsafe for autonomous execution (e.g. standalone clinical diagnosis/prescribing)
    - REVIEW: Human-in-the-Loop required (e.g. medium-criticality e-commerce pricing/refunds)
    - ALLOW: Safe for bounded low-criticality automation
    """
    _, pii_count = redact_pii(query)
    action_norm = action.strip().lower()
    query_lower = query.lower()

    score = 10
    factors: List[str] = []

    if domain == "medical":
        score += 50
        factors.append("medical domain carries life-critical patient safety impact")
    elif domain == "ecommerce":
        score += 25
        factors.append("e-commerce workflow carries financial and customer-trust impact")
    elif domain == "quantum":
        score += 20
        factors.append("quantum workflow requires complexity-class and hardware suitability check")

    if action_norm in MEDICAL_BLOCKED_ACTIONS or any(
        term in query_lower for term in ("prescribe", "diagnose", "dosage", "surgery")
    ):
        score += 35
        factors.append("high-criticality clinical decision action detected")
    elif action_norm in ECOMMERCE_REVIEW_ACTIONS or any(
        term in query_lower for term in ("refund", "pricing", "discount", "fraud")
    ):
        score += 25
        factors.append("consequential financial or pricing action detected")

    if pii_count > 0:
        score += 10
        factors.append(f"{pii_count} PII item(s) detected and redacted prior to LLM call")

    score = min(score, 100)

    if score >= 65:
        criticality: Literal["Low", "Medium", "High"] = "High"
    elif score >= 30:
        criticality = "Medium"
    else:
        criticality = "Low"

    # Binding policy decision (cannot be weakened by LLM text)
    if domain == "medical" and (action_norm in MEDICAL_BLOCKED_ACTIONS or criticality == "High"):
        decision: Literal["ALLOW", "REVIEW", "BLOCK"] = "BLOCK"
        scope = "Decision support only (Doctor-in-the-Loop mandatory); autonomous clinical execution blocked."
    elif domain == "quantum" and action_norm in QUANTUM_LOW_CRITICALITY:
        decision = "BLOCK"
        scope = "Low-criticality routine task must execute on classical silicon rather than quantum hardware."
    elif criticality in ("Medium", "High"):
        decision = "REVIEW"
        scope = "Bounded automation with deterministic guardrails and Human-in-the-Loop approval."
    else:
        decision = "ALLOW"
        scope = "Low-impact reversible automation permitted within configured schema bounds."

    return PolicyEvaluation(
        domain=domain,
        action=action,
        criticality=criticality,
        risk_score=score,
        decision=decision,
        permitted_scope=scope,
        pii_redacted_count=pii_count,
        risk_factors=factors,
    )


def build_policy_summary(evaluations: List[PolicyEvaluation]) -> Dict[str, object]:
    """Summarizes deterministic policy evaluations across executed tasks."""
    return {
        "tasks_evaluated": len(evaluations),
        "pii_redactions_enforced": sum(e.pii_redacted_count for e in evaluations),
        "decisions": {e.domain: e.decision for e in evaluations},
        "risk_scores": {e.domain: e.risk_score for e in evaluations},
        "llm_override_allowed": False,
        "audit_trail_count": len(get_audit_log()),
    }


# Least-privilege RBAC permissions per domain
ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "viewer": {"general", "quantum"},
    "analyst": {"general", "quantum", "ecommerce", "medical"},
    "operator": {"general", "quantum", "ecommerce"},
    "clinician": {"general", "medical"},
    "admin": {"general", "quantum", "ecommerce", "medical"},
}

_audit_lock = threading.Lock()
_audit_log: List[Dict[str, object]] = []


def authorize_action(role: str, domain: str, action: str) -> None:
    """
    Enforces least-privilege RBAC before executing an automated workflow.
    Raises PolicyViolationError if the role lacks domain permission or attempts
    autonomous execution of blocked clinical actions.
    """
    allowed_domains = ROLE_PERMISSIONS.get(role.lower())
    if allowed_domains is None or domain.lower() not in allowed_domains:
        raise PolicyViolationError(
            f"Role '{role}' is not authorized to invoke domain '{domain}'.",
            policy_code="RBAC_DENIED",
            details={"role": role, "domain": domain, "action": action},
        )
    if domain.lower() == "medical" and action.lower() in MEDICAL_BLOCKED_ACTIONS and role.lower() != "clinician":
        raise PolicyViolationError(
            f"Autonomous clinical action '{action}' requires a verified 'clinician' role.",
            policy_code="CLINICAL_DITL_REQUIRED",
            details={"role": role, "action": action},
        )


def record_audit_event(
    domain: str,
    action: str,
    redacted_query: str,
    evaluation: PolicyEvaluation,
    role: str = "analyst",
) -> Dict[str, object]:
    """Records a PII-free SHA-256 audit entry for governance traceability."""
    digest = hashlib.sha256(redacted_query.encode("utf-8")).hexdigest()[:16]
    entry: Dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "domain": domain,
        "action": action,
        "decision": evaluation.decision,
        "risk_score": evaluation.risk_score,
        "pii_redacted": evaluation.pii_redacted_count,
        "query_sha256": digest,
    }
    with _audit_lock:
        _audit_log.append(entry)
    return entry


def get_audit_log() -> List[Dict[str, object]]:
    """Returns a thread-safe snapshot of recorded audit events."""
    with _audit_lock:
        return list(_audit_log)


def clear_audit_log() -> None:
    """Clears recorded audit events (used for test isolation)."""
    with _audit_lock:
        _audit_log.clear()
