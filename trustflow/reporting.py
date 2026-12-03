"""Safe Markdown/JSON serialization for workflow results."""

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from trustflow.exceptions import ReportExportError
from trustflow.schemas import Task1Output, Task2Output, Task3Output, WorkflowResult


def render_markdown(result: WorkflowResult) -> str:
    """Render a self-contained Markdown report from a validated result."""
    analysis = result.analysis
    lines = [
        f"# TrustFlow Analysis — Task {result.task_id}",
        "",
        f"- Generated: {result.created_at.isoformat()}",
        f"- Provider: {result.model_provider}",
        f"- Risk: **{result.risk.level}** ({result.risk.score}/100)",
        f"- Operational policy: **{result.policy.decision}**",
        f"- Execution time: **{result.execution_time_ms:.2f} ms**",
        f"- External action executed: **{result.external_action_executed}**",
        "",
        "## Policy decision",
        result.policy.permitted_scope,
        "",
        "### Prohibited autonomous actions",
    ]
    lines.extend(f"- {item}" for item in result.policy.prohibited_actions)
    lines.extend(["", "## Analysis"])

    if isinstance(analysis, Task1Output):
        lines.extend(
            [
                f"**Feasibility:** {analysis.feasibility}",
                "",
                f"**Safe scope:** {analysis.safe_automation_scope}",
                "",
                "### Pros",
            ]
        )
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.pros, 1))
        lines.extend(["", "### Cons and risks"])
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.cons, 1))
        lines.extend(["", "### Mitigations"])
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.mitigations, 1))
        summary = analysis.executive_summary
    elif isinstance(analysis, Task2Output):
        lines.extend(
            [
                f"- Technically possible: **{analysis.technically_possible}**",
                f"- Safe for autonomous clinical use: **{analysis.safe_for_autonomous_clinical_use}**",
                "",
                analysis.safe_support_scope,
                "",
                "### Pros",
            ]
        )
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.pros, 1))
        lines.extend(["", "### Cons and risks"])
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.cons, 1))
        lines.extend(["", "### Mitigations"])
        lines.extend(f"{index}. {item}" for index, item in enumerate(analysis.mitigations, 1))
        summary = analysis.executive_summary
    elif isinstance(analysis, Task3Output):
        for heading, tier in (
            ("Low criticality", analysis.low_criticality),
            ("Medium criticality", analysis.medium_criticality),
            ("High criticality", analysis.high_criticality),
        ):
            lines.extend(
                [
                    f"### {heading}",
                    f"- Classical AI: {tier.classical_ai}",
                    f"- Quantum computing: {tier.quantum_computing}",
                    f"- Recommendation: {tier.recommendation}",
                    "",
                ]
            )
        lines.extend(["### Five AI-versus-quantum comparisons"])
        for index, point in enumerate(analysis.comparisons, 1):
            lines.extend(
                [
                    f"{index}. **{point.dimension}**",
                    f"   - Classical AI: {point.classical_ai}",
                    f"   - Quantum computing: {point.quantum_computing}",
                    f"   - Key difference: {point.key_difference}",
                ]
            )
        summary = analysis.executive_summary
    else:  # pragma: no cover - guarded by the discriminated Pydantic union.
        raise TypeError("Unsupported analysis schema")

    lines.extend(["", "## Executive summary", summary, ""])
    if result.safety_notice:
        lines.extend(["## Safety notice", result.safety_notice, ""])
    lines.extend(["## Decision trace"])
    lines.extend(f"{index}. {event}" for index, event in enumerate(result.trace, 1))
    return "\n".join(lines)


def save_report(result: WorkflowResult, output_dir: str | Path = "reports") -> Path:
    """Write JSON using an atomic replace and a generated, non-user-controlled filename."""
    directory = Path(output_dir)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        filename = f"task-{result.task_id}-{timestamp}.json"
        destination = directory / filename
        payload = json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False)
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".trustflow-", suffix=".tmp", dir=directory
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
                temporary_file.write(payload)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_name, destination)
        except Exception:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise
        return destination
    except (OSError, TypeError, ValueError) as exc:
        raise ReportExportError("Could not save the analysis report. Check the output folder permissions.") from exc
