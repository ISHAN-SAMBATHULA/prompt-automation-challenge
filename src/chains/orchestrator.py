"""
Master Orchestrator for Prompt Automation Challenge.
Coordinates asynchronous and synchronous execution of all 3 tasks,
tracks execution telemetry, and generates structured reports.
"""

import time
import os
import json
import logging
from typing import Optional, Dict, Any

from src.models import (
    HackathonSubmissionPackage,
    ExecutionTelemetry,
    Task1EcommerceOutput,
    Task2MedicalOutput,
    Task3QuantumOutput,
)
from src.chains.task1_ecommerce import run_task1_automation
from src.chains.task2_medical import run_task2_automation
from src.chains.task3_quantum import run_task3_automation
from src.config import settings
from src.exceptions import PromptAutomationError

logger = logging.getLogger(__name__)


class HackathonOrchestrator:
    """Enterprise orchestrator coordinating execution of all hackathon prompt tasks."""

    def __init__(self, mock: bool = False) -> None:
        self.mock = mock

    def execute_task1(self, query: Optional[str] = None) -> Task1EcommerceOutput:
        """Runs Task 1 with performance telemetry tracking."""
        start_time = time.perf_counter()
        try:
            result = run_task1_automation(custom_query=query, mock=self.mock)
            elapsed = time.perf_counter() - start_time
            logger.info("Task 1 completed successfully in %.2f seconds.", elapsed)
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            logger.error("Task 1 failed after %.2f seconds: %s", elapsed, str(exc))
            raise

    def execute_task2(self, query: Optional[str] = None) -> Task2MedicalOutput:
        """Runs Task 2 with performance telemetry tracking."""
        start_time = time.perf_counter()
        try:
            result = run_task2_automation(custom_query=query, mock=self.mock)
            elapsed = time.perf_counter() - start_time
            logger.info("Task 2 completed successfully in %.2f seconds.", elapsed)
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            logger.error("Task 2 failed after %.2f seconds: %s", elapsed, str(exc))
            raise

    def execute_task3(self, query: Optional[str] = None) -> Task3QuantumOutput:
        """Runs Task 3 with performance telemetry tracking."""
        start_time = time.perf_counter()
        try:
            result = run_task3_automation(custom_query=query, mock=self.mock)
            elapsed = time.perf_counter() - start_time
            logger.info("Task 3 completed successfully in %.2f seconds.", elapsed)
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            logger.error("Task 3 failed after %.2f seconds: %s", elapsed, str(exc))
            raise

    def execute_all_tasks(self) -> HackathonSubmissionPackage:
        """
        Executes all 3 tasks systematically and compiles the complete submission package.
        """
        package = HackathonSubmissionPackage()
        logger.info("Starting complete execution of Prompt Automation Challenge tasks...")

        # Task 1
        t1_start = time.perf_counter()
        try:
            package.task1_result = self.execute_task1()
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 1: E-Commerce Automation",
                    execution_time_seconds=round(time.perf_counter() - t1_start, 3),
                    model_name=settings.gemini_model if not self.mock else "mocked-gemini",
                    status="SUCCESS" if not self.mock else "MOCKED",
                )
            )
        except Exception as exc:
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 1: E-Commerce Automation",
                    execution_time_seconds=round(time.perf_counter() - t1_start, 3),
                    model_name=settings.gemini_model,
                    status="FAILED",
                    error_message=str(exc),
                )
            )

        # Task 2
        t2_start = time.perf_counter()
        try:
            package.task2_result = self.execute_task2()
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 2: Medical Domain Automation",
                    execution_time_seconds=round(time.perf_counter() - t2_start, 3),
                    model_name=settings.gemini_model if not self.mock else "mocked-gemini",
                    status="SUCCESS" if not self.mock else "MOCKED",
                )
            )
        except Exception as exc:
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 2: Medical Domain Automation",
                    execution_time_seconds=round(time.perf_counter() - t2_start, 3),
                    model_name=settings.gemini_model,
                    status="FAILED",
                    error_message=str(exc),
                )
            )

        # Task 3
        t3_start = time.perf_counter()
        try:
            package.task3_result = self.execute_task3()
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 3: Quantum Computing vs AI",
                    execution_time_seconds=round(time.perf_counter() - t3_start, 3),
                    model_name=settings.gemini_model if not self.mock else "mocked-gemini",
                    status="SUCCESS" if not self.mock else "MOCKED",
                )
            )
        except Exception as exc:
            package.telemetry.append(
                ExecutionTelemetry(
                    task_name="Task 3: Quantum Computing vs AI",
                    execution_time_seconds=round(time.perf_counter() - t3_start, 3),
                    model_name=settings.gemini_model,
                    status="FAILED",
                    error_message=str(exc),
                )
            )

        # Determine overall package status
        failed_count = sum(1 for t in package.telemetry if t.status == "FAILED")
        if failed_count == 0:
            package.overall_status = "ALL_TASKS_COMPLETED_SUCCESSFULLY"
        else:
            package.overall_status = f"PARTIAL_FAILURE_{failed_count}_TASKS_FAILED"

        return package

    def export_reports(self, package: HackathonSubmissionPackage, output_dir: str = "reports") -> None:
        """
        Exports clean markdown and JSON reports for automated reviewers to inspect.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Export JSON representation
        json_path = os.path.join(output_dir, "submission_package.json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(package.model_dump_json(indent=2))
        logger.info("Exported JSON report to %s", json_path)

        # Export Task 1 Markdown
        if package.task1_result:
            t1_md = os.path.join(output_dir, "task1_ecommerce.md")
            with open(t1_md, "w", encoding="utf-8") as f:
                f.write(self._render_task1_markdown(package.task1_result))
            logger.info("Exported Task 1 Markdown report to %s", t1_md)

        # Export Task 2 Markdown
        if package.task2_result:
            t2_md = os.path.join(output_dir, "task2_medical.md")
            with open(t2_md, "w", encoding="utf-8") as f:
                f.write(self._render_task2_markdown(package.task2_result))
            logger.info("Exported Task 2 Markdown report to %s", t2_md)

        # Export Task 3 Markdown
        if package.task3_result:
            t3_md = os.path.join(output_dir, "task3_quantum.md")
            with open(t3_md, "w", encoding="utf-8") as f:
                f.write(self._render_task3_markdown(package.task3_result))
            logger.info("Exported Task 3 Markdown report to %s", t3_md)

    def _render_task1_markdown(self, data: Task1EcommerceOutput) -> str:
        tasks_md = "\n".join(
            f"### {i+1}. {t.task_name} (Criticality: `{t.criticality}`)\n"
            f"- **Automation Mechanism**: {t.automation_mechanism}\n"
            f"- **Operational Benefit**: {t.operational_benefit}\n"
            for i, t in enumerate(data.automated_tasks)
        )
        risks_md = "\n".join(
            f"### {i+1}. {r.risk_title} (Severity: `{r.severity}`, Likelihood: `{r.likelihood}`)\n"
            f"- **Impact**: {r.impact_description}\n"
            for i, r in enumerate(data.identified_risks)
        )
        mitigations_md = "\n".join(
            f"### {i+1}. {m.strategy_title}\n"
            f"- **Target Risk**: {m.target_risk}\n"
            f"- **Technical Implementation**: {m.technical_implementation}\n"
            f"- **Governance Owner**: {m.governance_role}\n"
            for i, m in enumerate(data.mitigation_framework)
        )

        return f"""# Task 1: Medium Criticality E-Commerce Automation with AI

## 1. Feasibility Assessment
- **Is Automation Possible?**: `{"YES" if data.is_automation_possible else "NO"}`
- **Analysis**:
{data.feasibility_overview}

---

## 2. Exemplary Automated Tasks in E-Commerce
{tasks_md}

---

## 3. Identified Systemic Risks & Failure Modes
{risks_md}

---

## 4. Risk Mitigation Framework & Guardrails
- **Are Risks Mitigable?**: `{"YES" if data.is_risk_mitigable else "NO"}`
{mitigations_md}

---

## 5. Executive Summary
{data.executive_summary}
"""

    def _render_task2_markdown(self, data: Task2MedicalOutput) -> str:
        pros_md = "\n".join(f"{i+1}. **{p.split(':')[0]}**:{':'.join(p.split(':')[1:])}" if ":" in p else f"{i+1}. {p}" for i, p in enumerate(data.pros))
        cons_md = "\n".join(f"{i+1}. **{c.split(':')[0]}**:{':'.join(c.split(':')[1:])}" if ":" in c else f"{i+1}. {c}" for i, c in enumerate(data.cons))
        risks_md = "\n".join(
            f"### {i+1}. {r.risk_title} (Severity: `{r.severity}`)\n- {r.impact_description}\n"
            for i, r in enumerate(data.clinical_risks)
        )
        mitigations_md = "\n".join(
            f"### {i+1}. {m.strategy_title}\n"
            f"- **Target Risk**: {m.target_risk}\n"
            f"- **Implementation**: {m.technical_implementation}\n"
            f"- **Governance**: {m.governance_role}\n"
            for i, m in enumerate(data.mitigation_framework)
        )

        return f"""# Task 2: High Criticality Medical Domain Automation with AI

## 1. Feasibility & Safety Verdict
- **Is Technically Possible?**: `{"YES" if data.is_possible else "NO"}`
- **Is Safe for Autonomous Standalone Use?**: `{"YES" if data.is_safe_standalone else "NO (Requires Doctor-in-the-Loop)"}`
- **Clinical Safety Context**:
{data.safety_context}

---

## 2. Five Comprehensive Pros (Clinical Benefits)
{pros_md}

---

## 3. Five Comprehensive Cons (Clinical Hazards & Limitations)
{cons_md}

---

## 4. Clinical Risk Analysis
{risks_md}

---

## 5. Risk Mitigation Framework (Patient Safety & Compliance)
- **Are Clinical Risks Mitigable?**: `{"YES" if data.is_risk_mitigable else "NO"}`
{mitigations_md}

---

## 6. Executive Summary
{data.executive_summary}
"""

    def _render_task3_markdown(self, data: Task3QuantumOutput) -> str:
        crit_md = "\n".join(
            f"### {c.criticality_level} Criticality Tasks\n"
            f"- **Applicable/Recommended?**: `{'YES' if c.is_applicable else 'NO'}`\n"
            f"- **Quantum Readiness Stage**: `{c.quantum_readiness}`\n"
            f"- **Technical Rationale**: {c.technical_rationale}\n"
            f"- **Representative Examples**: {', '.join(c.example_use_cases)}\n"
            for c in data.criticality_breakdown
        )

        comp_md = "\n".join(
            f"### {i+1}. {p.comparison_dimension}\n"
            f"- **AI Perspective**: {p.ai_perspective}\n"
            f"- **Quantum Computing Perspective**: {p.quantum_perspective}\n"
            f"- **Key Takeaway**: *{p.key_differentiator}*\n"
            for i, p in enumerate(data.ai_vs_quantum_comparison)
        )

        return f"""# Task 3: Quantum Computing Automation vs Artificial Intelligence

## 1. Feasibility Across Criticality Tiers (Low, Medium, High)
{crit_md}

---

## 2. Five Technical Comparison Points: AI vs Quantum Computing
{comp_md}

---

## 3. Technology Evolution: NISQ vs Fault-Tolerant Quantum Computing (FTQC)
{data.nisq_vs_fault_tolerant_timeline}

---

## 4. Executive Summary
{data.executive_summary}
"""
