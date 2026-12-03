"""Deterministic criticality assessment for the three challenge domains."""

from typing import Literal

from trustflow.schemas import RiskAssessment


def assess_risk(task_id: int, query: str) -> RiskAssessment:
    """Assess domain-level impact without asking the LLM to grade its own risk."""
    lowered = query.casefold()
    level: Literal["LOW", "MEDIUM", "HIGH"]
    if task_id == 1:
        score = 58
        level = "MEDIUM"
        factors = [
            "Commerce workflows can affect money, orders, and customer rights.",
            "Mistakes in refunds, pricing, or account changes may be difficult to reverse.",
        ]
        if any(term in lowered for term in ("refund", "payment", "chargeback", "account closure")):
            score = 68
            level = "HIGH"
            factors.append("The request mentions a consequential commerce action.")
        rationale = (
            "Routine information and drafting can be bounded; transactions and account-impacting "
            "changes need independent checks and authorized human approval."
        )
    elif task_id == 2:
        score = 95
        level = "HIGH"
        factors = [
            "Clinical errors can cause physical harm or delay urgent care.",
            "Patient context, medication interactions, and population bias can change outcomes.",
            "Users may over-trust fluent but incorrect model responses.",
        ]
        rationale = (
            "The medical domain is high impact. This prototype permits educational analysis only "
            "and does not authorize diagnosis, prescribing, dosage, or treatment decisions."
        )
    else:
        score = 24
        level = "LOW"
        factors = [
            "The prototype compares technologies and does not run quantum workloads or control systems.",
            "The main risk is misleading claims about quantum advantage or technological readiness.",
        ]
        rationale = (
            "This is a research-and-explanation task rather than an operational quantum workflow; "
            "claims must distinguish deployed classical AI from experimental quantum methods."
        )

    return RiskAssessment(level=level, score=score, factors=factors, rationale=rationale)
