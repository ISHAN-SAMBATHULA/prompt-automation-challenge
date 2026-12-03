"""Pydantic contracts for input validation, model output, and decision traces."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BulletList = Annotated[list[str], Field(min_length=5, max_length=5)]


class StrictModel(BaseModel):
    """Base schema that rejects unexpected fields and strips surrounding whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TaskRequest(StrictModel):
    """A challenge task and the text to analyze."""

    task_id: Literal[1, 2, 3]
    query: str = Field(min_length=10, max_length=2500)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query cannot be blank")
        return value


class RiskAssessment(StrictModel):
    """Deterministic risk signal, independent of generated model content."""

    level: Literal["LOW", "MEDIUM", "HIGH"]
    score: int = Field(ge=0, le=100)
    factors: list[str] = Field(min_length=1, max_length=10)
    rationale: str = Field(min_length=20, max_length=500)


class PolicyDecision(StrictModel):
    """The maximum permitted operational scope; the LLM cannot modify this object."""

    decision: Literal["ALLOW", "REVIEW", "BLOCK"]
    permitted_scope: str = Field(min_length=15, max_length=500)
    prohibited_actions: list[str] = Field(min_length=1, max_length=8)
    human_approval_required: bool
    analysis_only: bool = True


class Task1Output(StrictModel):
    """Structured response for medium-criticality e-commerce automation."""

    task_id: Literal[1] = 1
    feasibility: str = Field(min_length=20, max_length=500)
    safe_automation_scope: str = Field(min_length=20, max_length=500)
    pros: BulletList
    cons: BulletList
    mitigations: BulletList
    executive_summary: str = Field(min_length=30, max_length=700)


class Task2Output(StrictModel):
    """Structured response for high-criticality medical automation."""

    task_id: Literal[2] = 2
    technically_possible: bool
    safe_for_autonomous_clinical_use: Literal[False]
    safe_support_scope: str = Field(min_length=20, max_length=500)
    pros: BulletList
    cons: BulletList
    mitigations: BulletList
    executive_summary: str = Field(min_length=30, max_length=700)


class QuantumTierAssessment(StrictModel):
    """Comparison of classical AI and quantum suitability at one criticality level."""

    level: Literal["LOW", "MEDIUM", "HIGH"]
    classical_ai: str = Field(min_length=20, max_length=350)
    quantum_computing: str = Field(min_length=20, max_length=350)
    recommendation: str = Field(min_length=20, max_length=350)


class QuantumComparisonPoint(StrictModel):
    """One of five direct AI-versus-quantum comparison dimensions."""

    dimension: str = Field(min_length=3, max_length=100)
    classical_ai: str = Field(min_length=20, max_length=350)
    quantum_computing: str = Field(min_length=20, max_length=350)
    key_difference: str = Field(min_length=20, max_length=350)


class Task3Output(StrictModel):
    """Structured response for quantum computing across criticality tiers."""

    task_id: Literal[3] = 3
    low_criticality: QuantumTierAssessment
    medium_criticality: QuantumTierAssessment
    high_criticality: QuantumTierAssessment
    comparisons: Annotated[list[QuantumComparisonPoint], Field(min_length=5, max_length=5)]
    executive_summary: str = Field(min_length=30, max_length=700)

    @field_validator("comparisons")
    @classmethod
    def require_five_comparisons(cls, value: list[QuantumComparisonPoint]) -> list[QuantumComparisonPoint]:
        if len(value) != 5:
            raise ValueError("exactly five AI-versus-quantum comparisons are required")
        return value


AnalysisOutput = Annotated[
    Task1Output | Task2Output | Task3Output, Field(discriminator="task_id")
]


class WorkflowResult(StrictModel):
    """Complete result including immutable policy outcome and execution trace."""

    task_id: Literal[1, 2, 3]
    risk: RiskAssessment
    policy: PolicyDecision
    analysis: AnalysisOutput
    model_provider: str
    safety_notice: str = ""
    input_redactions: int = Field(default=0, ge=0)
    execution_time_ms: float = Field(ge=0)
    external_action_executed: Literal[False] = False
    trace: list[str] = Field(min_length=4, max_length=12)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
