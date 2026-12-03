"""Deterministic authorization policy, deliberately separate from Gemini."""

from trustflow.schemas import PolicyDecision


def decide_policy(task_id: int) -> PolicyDecision:
    """Return the maximum permitted operational scope for a challenge task.

    This policy controls what the application claims may be automated. It does
    not gate educational text generation and is never overwritten by an LLM.
    """
    if task_id == 1:
        return PolicyDecision(
            decision="REVIEW",
            permitted_scope=(
                "Limited assistance: FAQ drafts, order-status explanations, product classification, "
                "stock alerts, and return-eligibility checks using authoritative data."
            ),
            prohibited_actions=[
                "Execute refunds without authorized approval",
                "Change payment or identity details",
                "Close accounts or make irreversible order changes autonomously",
            ],
            human_approval_required=True,
        )
    if task_id == 2:
        return PolicyDecision(
            decision="BLOCK",
            permitted_scope=(
                "Educational explanations and administrative drafts only. A qualified clinician "
                "must make every diagnosis, prescription, dosage, triage, and treatment decision."
            ),
            prohibited_actions=[
                "Autonomous diagnosis",
                "Prescribing or dosage calculation",
                "Autonomous treatment selection or emergency triage",
            ],
            human_approval_required=True,
        )
    return PolicyDecision(
        decision="ALLOW",
        permitted_scope=(
            "Generate an informational comparison only. The application does not submit circuits, "
            "run quantum hardware, or automate any external operational process."
        ),
        prohibited_actions=[
            "Claim quantum advantage without a reproducible benchmark",
            "Use quantum output as sole authority for high-impact decisions",
        ],
        human_approval_required=False,
    )
