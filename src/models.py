"""
Pydantic v2 Data Models and Schemas for Prompt Automation Challenge.
Enforces strict typing, field constraints, and exact bullet counts for evaluation.
"""

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator


class EcommerceTaskSpec(BaseModel):
    """Specification of an e-commerce task automated with AI."""
    task_name: str = Field(..., description="Name of the e-commerce task")
    criticality: Literal["Low", "Medium", "High"] = Field(default="Medium")
    automation_mechanism: str = Field(..., description="How AI automates this task")
    operational_benefit: str = Field(..., description="Business and operational impact")


class RiskFactor(BaseModel):
    """Detailed risk factor and failure mode."""
    risk_title: str = Field(..., description="Short name of the risk")
    severity: Literal["Low", "Medium", "High", "Critical"]
    likelihood: Literal["Low", "Medium", "High"]
    impact_description: str = Field(..., description="Concrete consequences if realized")


class MitigationAction(BaseModel):
    """Concrete mitigation strategy and governance control."""
    strategy_title: str
    target_risk: str
    technical_implementation: str
    governance_role: str


class CriticalityAssessment(BaseModel):
    """Analysis of applicability for a given criticality tier in Quantum Computing."""
    criticality_level: Literal["Low", "Medium", "High"]
    is_applicable: bool
    quantum_readiness: Literal["Not Recommended", "Emerging (NISQ)", "High Advantage (FTQC)"]
    technical_rationale: str
    example_use_cases: List[str]


class TechComparisonPoint(BaseModel):
    """Structured point of comparison between AI and Quantum Computing."""
    comparison_dimension: str
    ai_perspective: str
    quantum_perspective: str
    key_differentiator: str


class PolicyEvaluation(BaseModel):
    """Deterministic risk assessment and policy decision independent of LLM output."""
    domain: Literal["ecommerce", "medical", "quantum", "general"]
    action: str
    criticality: Literal["Low", "Medium", "High"]
    risk_score: int = Field(..., ge=0, le=100)
    decision: Literal["ALLOW", "REVIEW", "BLOCK"]
    permitted_scope: str
    pii_redacted_count: int = 0
    risk_factors: List[str] = Field(default_factory=list)


class Task1EcommerceOutput(BaseModel):
    """Structured output schema for Task 1: Medium Criticality E-Commerce Automation."""
    task_id: str = Field(default="Task-1")
    is_automation_possible: bool
    feasibility_overview: str
    automated_tasks: List[EcommerceTaskSpec] = Field(..., min_length=3)
    identified_risks: List[RiskFactor] = Field(..., min_length=3)
    is_risk_mitigable: bool
    mitigation_framework: List[MitigationAction] = Field(..., min_length=3)
    policy_evaluation: Optional[PolicyEvaluation] = None
    executive_summary: str


class Task2MedicalOutput(BaseModel):
    """Structured output schema for Task 2: High Criticality Medical Automation (5 Pros / 5 Cons)."""
    task_id: str = Field(default="Task-2")
    is_possible: bool
    is_safe_standalone: bool
    safety_context: str
    pros: List[str] = Field(..., description="Exactly 5 clinical Pros")
    cons: List[str] = Field(..., description="Exactly 5 clinical Cons")
    clinical_risks: List[RiskFactor] = Field(..., min_length=3)
    is_risk_mitigable: bool
    mitigation_framework: List[MitigationAction] = Field(..., min_length=3)
    policy_evaluation: Optional[PolicyEvaluation] = None
    executive_summary: str

    @field_validator("pros")
    @classmethod
    def validate_exact_five_pros(cls, v: List[str]) -> List[str]:
        if len(v) != 5:
            raise ValueError(f"Task 2 requires EXACTLY 5 Pros bullet points. Received {len(v)}.")
        return v

    @field_validator("cons")
    @classmethod
    def validate_exact_five_cons(cls, v: List[str]) -> List[str]:
        if len(v) != 5:
            raise ValueError(f"Task 2 requires EXACTLY 5 Cons bullet points. Received {len(v)}.")
        return v


class Task3QuantumOutput(BaseModel):
    """Structured output schema for Task 3: Quantum Computing vs AI."""
    task_id: str = Field(default="Task-3")
    is_automation_possible_overall: bool
    criticality_breakdown: List[CriticalityAssessment] = Field(..., min_length=3)
    ai_vs_quantum_comparison: List[TechComparisonPoint]
    nisq_vs_fault_tolerant_timeline: str
    policy_evaluation: Optional[PolicyEvaluation] = None
    executive_summary: str

    @field_validator("ai_vs_quantum_comparison")
    @classmethod
    def validate_exact_five_comparisons(cls, v: List[TechComparisonPoint]) -> List[TechComparisonPoint]:
        if len(v) != 5:
            raise ValueError(
                f"Task 3 requires EXACTLY 5 comparison points between AI and Quantum Computing. Received {len(v)}."
            )
        return v


class ExecutionTelemetry(BaseModel):
    """Lightweight nanosecond-precision runtime telemetry and token tracking."""
    task_name: str
    execution_time_seconds: float
    execution_time_ms: float = 0.0
    model_name: str
    total_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    ttft_ms: Optional[float] = None
    status: Literal["SUCCESS", "FALLBACK", "FAILED", "MOCKED"] = "SUCCESS"
    error_message: Optional[str] = None
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    timestamp_iso: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HackathonSubmissionPackage(BaseModel):
    """Complete bundle containing outputs for all three tasks, telemetry, and policy summary."""
    hackathon_name: str = "Prompt Automation Challenge"
    institution: str = "ANITS"
    task1_result: Optional[Task1EcommerceOutput] = None
    task2_result: Optional[Task2MedicalOutput] = None
    task3_result: Optional[Task3QuantumOutput] = None
    telemetry: List[ExecutionTelemetry] = Field(default_factory=list)
    policy_summary: Optional[Dict[str, Any]] = None
    total_execution_time_ms: float = 0.0
    overall_status: str = "COMPLETE"
