"""
Pydantic v2 Data Models and Schemas for Prompt Automation Challenge.
Enforces strict typing, field constraints, and exact bullet counts for evaluation.
"""

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator


# ==============================================================================
# SUB-COMPONENTS
# ==============================================================================

class EcommerceTaskSpec(BaseModel):
    """Specification of an e-commerce task automated with AI."""
    task_name: str = Field(..., description="Name of the e-commerce task (e.g., Dynamic Pricing, Fraud Detection)")
    criticality: Literal["Low", "Medium", "High"] = Field(default="Medium", description="Criticality rating")
    automation_mechanism: str = Field(..., description="How AI automates this task")
    operational_benefit: str = Field(..., description="Business and operational impact")


class RiskFactor(BaseModel):
    """Detailed risk factor and failure mode."""
    risk_title: str = Field(..., description="Short name of the risk")
    severity: Literal["Low", "Medium", "High", "Critical"] = Field(..., description="Severity rating")
    likelihood: Literal["Low", "Medium", "High"] = Field(..., description="Likelihood of occurrence")
    impact_description: str = Field(..., description="Concrete consequences if this risk materializes")


class MitigationAction(BaseModel):
    """Concrete mitigation strategy and governance control."""
    strategy_title: str = Field(..., description="Mitigation technique (e.g., Human-in-the-Loop bounding)")
    target_risk: str = Field(..., description="Which risk factor this mitigates")
    technical_implementation: str = Field(..., description="How to enforce this programmatically")
    governance_role: str = Field(..., description="Audit or compliance oversight responsible")


class CriticalityAssessment(BaseModel):
    """Analysis of applicability for a given criticality tier in Quantum Computing."""
    criticality_level: Literal["Low", "Medium", "High"] = Field(..., description="Tier being evaluated")
    is_applicable: bool = Field(..., description="Whether Quantum Computing is suitable/advantageous")
    quantum_readiness: Literal["Not Recommended", "Emerging (NISQ)", "High Advantage (FTQC)"] = Field(...)
    technical_rationale: str = Field(..., description="Theoretical or algorithmic rationale")
    example_use_cases: List[str] = Field(..., description="Concrete domains or algorithmic examples")


class TechComparisonPoint(BaseModel):
    """Structured point of comparison between AI and Quantum Computing."""
    comparison_dimension: str = Field(
        ...,
        description="Dimension being compared (e.g., Mechanism, Hardware, Problem Class, Energy, Determinism)"
    )
    ai_perspective: str = Field(..., description="How classical AI behaves along this dimension")
    quantum_perspective: str = Field(..., description="How Quantum Computing behaves along this dimension")
    key_differentiator: str = Field(..., description="Core contrast or takeaway")


# ==============================================================================
# TASK 1: E-COMMERCE MEDIUM CRITICALITY AUTOMATION
# ==============================================================================

class Task1EcommerceOutput(BaseModel):
    """
    Structured output schema for Task 1:
    Medium Criticality E-Commerce Automation with Risk Analysis and Mitigation.
    """
    task_id: str = Field(default="Task-1", description="Identifier for Task 1")
    is_automation_possible: bool = Field(
        ...,
        description="Verdict on whether medium-criticality e-commerce automation is possible with AI"
    )
    feasibility_overview: str = Field(
        ...,
        description="Detailed justification of feasibility, current commercial adoption, and maturity"
    )
    automated_tasks: List[EcommerceTaskSpec] = Field(
        ...,
        min_length=3,
        description="Concrete examples of automated e-commerce tasks (e.g., pricing, fraud, returns)"
    )
    identified_risks: List[RiskFactor] = Field(
        ...,
        min_length=3,
        description="Key risks including pricing flash crashes, algorithmic bias, customer churn, hallucinations"
    )
    is_risk_mitigable: bool = Field(
        ...,
        description="Verdict on whether these risks can be systematically mitigated"
    )
    mitigation_framework: List[MitigationAction] = Field(
        ...,
        min_length=3,
        description="Concrete technical guardrails, bounding algorithms, and human-in-the-loop triggers"
    )
    multimodal_governance: Optional[Dict[str, Any]] = Field(
        default=None,
        description="External service governance (Google Cloud Vision & DALL-E) execution records"
    )
    executive_summary: str = Field(
        ...,
        description="Concise synthesis addressing the core question directly"
    )


# ==============================================================================
# TASK 2: MEDICAL DOMAIN HIGH CRITICALITY AUTOMATION
# ==============================================================================

class Task2MedicalOutput(BaseModel):
    """
    Structured output schema for Task 2:
    High Criticality Medical Domain Automation with 5 Pros, 5 Cons, Risk and Mitigation.
    """
    task_id: str = Field(default="Task-2", description="Identifier for Task 2")
    is_possible: bool = Field(
        ...,
        description="Verdict on whether high-criticality medical automation is technically possible"
    )
    is_safe_standalone: bool = Field(
        ...,
        description="Verdict on whether autonomous high-criticality medical automation is currently safe standalone"
    )
    safety_context: str = Field(
        ...,
        description="Assessment of medical safety, explaining the necessity of Doctor-in-the-Loop (DITL)"
    )
    pros: List[str] = Field(
        ...,
        description="Exactly 5 bullet points detailing the Pros of AI automation in healthcare"
    )
    cons: List[str] = Field(
        ...,
        description="Exactly 5 bullet points detailing the Cons and hazards of AI automation in healthcare"
    )
    clinical_risks: List[RiskFactor] = Field(
        ...,
        min_length=3,
        description="Detailed clinical risks (e.g. fatal misdiagnosis, drug contraindication hallucination)"
    )
    is_risk_mitigable: bool = Field(
        ...,
        description="Verdict on whether medical risks can be mitigated"
    )
    mitigation_framework: List[MitigationAction] = Field(
        ...,
        min_length=3,
        description="Clinical mitigations: Doctor-In-The-Loop, FDA/MDR SaMD validation, clinical ontology grounding"
    )
    executive_summary: str = Field(
        ...,
        description="Definitive conclusion balancing clinical potential with patient safety imperative"
    )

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


# ==============================================================================
# TASK 3: QUANTUM COMPUTING VS AI COMPARATIVE AUTOMATION
# ==============================================================================

class Task3QuantumOutput(BaseModel):
    """
    Structured output schema for Task 3:
    Low, Medium, High Criticality Automation using Quantum Computing vs AI.
    """
    task_id: str = Field(default="Task-3", description="Identifier for Task 3")
    is_automation_possible_overall: bool = Field(
        ...,
        description="General feasibility verdict on Quantum Computing for task automation"
    )
    criticality_breakdown: List[CriticalityAssessment] = Field(
        ...,
        min_length=3,
        description="Analysis of Low, Medium, and High criticality tasks under Quantum Computing"
    )
    ai_vs_quantum_comparison: List[TechComparisonPoint] = Field(
        ...,
        description="Exactly 5 bullet points comparing AI technology with Quantum Computing"
    )
    nisq_vs_fault_tolerant_timeline: str = Field(
        ...,
        description="Perspective on current Noisy Intermediate-Scale Quantum (NISQ) vs future Fault-Tolerant systems"
    )
    executive_summary: str = Field(
        ...,
        description="Concise synthesis explaining where QC excels vs where AI excels"
    )

    @field_validator("ai_vs_quantum_comparison")
    @classmethod
    def validate_exact_five_comparisons(cls, v: List[TechComparisonPoint]) -> List[TechComparisonPoint]:
        if len(v) != 5:
            raise ValueError(
                f"Task 3 requires EXACTLY 5 comparison points between AI and Quantum Computing. Received {len(v)}."
            )
        return v


# ==============================================================================
# TELEMETRY & COMPLIANCE DATA MODELS
# ==============================================================================

class ComplianceAuditRecord(BaseModel):
    """Audit record for external service governance and terms-of-service compliance."""
    service_name: Literal["Google Cloud Vision API", "OpenAI DALL-E", "Google Gemini"]
    action: str
    status: Literal["COMPLIANT", "VIOLATION_BLOCKED", "RATE_LIMITED", "SCRUBBED"]
    pii_redacted_count: int = 0
    aup_check_passed: bool = True
    terms_version: str = "2024-v1"
    request_hash: str
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp_iso: str


class ExternalServiceCallRecord(BaseModel):
    """Record of an external API call with compliance metrics."""
    service: str
    endpoint: str
    latency_ms: float
    status_code: int = 200
    is_mock: bool = False
    compliance_passed: bool = True
    attribution_verified: bool = True


class ExecutionTelemetry(BaseModel):
    """
    High-performance runtime telemetry, token usage, nanosecond-precision latency,
    memory profiling, and granular stage breakdowns.
    """
    task_name: str
    execution_time_seconds: float
    model_name: str
    total_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    status: Literal["SUCCESS", "FAILED", "MOCKED"] = "SUCCESS"
    error_message: Optional[str] = None

    # Enhanced performance & profiling metrics
    execution_time_ms: float = 0.0
    cpu_time_ms: Optional[float] = None
    thread_cpu_time_ms: Optional[float] = None
    thread_id: Optional[int] = None
    memory_peak_mb: Optional[float] = None
    tokens_per_second: Optional[float] = None
    ttft_ms: Optional[float] = None
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    stage_cpu_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    timestamp_iso: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    external_service_calls: List[ExternalServiceCallRecord] = Field(default_factory=list)


class HackathonSubmissionPackage(BaseModel):
    """Full bundle containing outputs for all three tasks, telemetry, and compliance."""
    hackathon_name: str = "Prompt Automation Challenge"
    institution: str = "ANITS"
    task1_result: Optional[Task1EcommerceOutput] = None
    task2_result: Optional[Task2MedicalOutput] = None
    task3_result: Optional[Task3QuantumOutput] = None
    telemetry: List[ExecutionTelemetry] = Field(default_factory=list)
    compliance_summary: Optional[Dict[str, Any]] = None
    total_execution_time_ms: float = 0.0
    overall_status: str = "COMPLETE"
