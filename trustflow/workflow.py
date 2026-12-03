"""Application workflow: validate -> assess -> decide -> analyze -> report."""

import logging
from time import perf_counter_ns
from typing import Literal

from trustflow.config import get_settings
from trustflow.demo_data import demo_output
from trustflow.exceptions import TrustFlowError
from trustflow.llm import generate_with_gemini
from trustflow.policy import decide_policy
from trustflow.prompts import DEFAULT_QUERIES
from trustflow.risk import assess_risk
from trustflow.schemas import TaskRequest, WorkflowResult
from trustflow.security import prepare_input

logger = logging.getLogger(__name__)


def validate_task_id(task_id: int) -> Literal[1, 2, 3]:
    """Validate and return a supported challenge task ID."""
    if task_id == 1:
        return 1
    if task_id == 2:
        return 2
    if task_id == 3:
        return 3

    raise ValueError("task_id must be 1, 2, or 3")


def run_workflow(task_id: int, query: str | None = None) -> WorkflowResult:
    """Run one challenge task without performing external business or clinical actions."""

    started_ns = perf_counter_ns()

    # 1. Validate task ID
    validated_task_id = validate_task_id(task_id)

    # 2. Validate and prepare input
    prepared = prepare_input(
        query if query is not None else DEFAULT_QUERIES[validated_task_id]
    )

    request = TaskRequest(
        task_id=validated_task_id,
        query=prepared.text,
    )

    # 3. Assess risk
    risk = assess_risk(request.task_id, request.query)

    # 4. Make deterministic policy decision
    policy = decide_policy(request.task_id)

    # 5. Generate analysis
    settings = get_settings()

    if settings.demo_mode:
        analysis = demo_output(request.task_id)
        provider = "DETERMINISTIC_DEMO"

    else:
        try:
            analysis = generate_with_gemini(
                request.task_id,
                request.query,
            )
            provider = settings.gemini_model

        except TrustFlowError:
            raise

        except Exception as exc:
            logger.exception(
                "Unexpected workflow integration failure: task_id=%s",
                request.task_id,
            )

            raise TrustFlowError(
                "The analysis could not be completed. "
                "Check the application logs."
            ) from exc

    # 6. Medical safety notice
    safety_notice = ""

    if request.task_id == 2:
        safety_notice = (
            "Medical safety boundary: this result is educational analysis only, "
            "not personal medical advice. "
            "This prototype cannot diagnose, prescribe, calculate dosage, "
            "select treatment, or triage emergencies. "
            "For urgent or severe symptoms, contact local emergency services "
            "or a qualified clinician."
        )

    # 7. Execution trace
    trace = [
        "Request length and content boundaries validated.",
        (
            "Pattern-based privacy screening redacted "
            f"{prepared.redaction_count} item(s)."
        ),
        f"Deterministic risk assessment: {risk.level} ({risk.score}/100).",
        (
            f"Deterministic policy decision: {policy.decision}; "
            "model output cannot override it."
        ),
        f"Analysis provider: {provider}.",
        (
            "No store, payment gateway, hospital, EHR, "
            "or quantum hardware was accessed."
        ),
    ]

    # 8. Performance measurement
    execution_time_ms = (
        perf_counter_ns() - started_ns
    ) / 1_000_000

    logger.info(
        "Workflow completed: task_id=%s decision=%s provider=%s duration_ms=%.2f",
        request.task_id,
        policy.decision,
        provider,
        execution_time_ms,
    )

    # 9. Return structured result
    return WorkflowResult(
        task_id=request.task_id,
        risk=risk,
        policy=policy,
        analysis=analysis,
        model_provider=provider,
        safety_notice=safety_notice,
        input_redactions=prepared.redaction_count,
        execution_time_ms=execution_time_ms,
        external_action_executed=False,
        trace=trace,
    )