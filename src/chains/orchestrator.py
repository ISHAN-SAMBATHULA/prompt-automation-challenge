"""
Master Orchestrator for Prompt Automation Challenge.
Coordinates sequential, multi-threaded concurrent, and async execution of Tasks 1-3
with deterministic policy gating, nanosecond stage profiling, and report export.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import json
import logging
from typing import Callable, Optional, List, Tuple, Any, TypeVar, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from src.models import (
    HackathonSubmissionPackage,
    Task1EcommerceOutput,
    Task2MedicalOutput,
    Task3QuantumOutput,
    ExecutionTelemetry,
    PolicyEvaluation,
)
from src.chains.task1_ecommerce import (
    run_task1_automation,
    arun_task1_automation,
    TASK1_SYSTEM_PROMPT,
    TASK1_HUMAN_PROMPT,
)
from src.chains.task2_medical import (
    run_task2_automation,
    arun_task2_automation,
    TASK2_SYSTEM_PROMPT,
    TASK2_HUMAN_PROMPT,
)
from src.chains.task3_quantum import (
    run_task3_automation,
    arun_task3_automation,
    TASK3_SYSTEM_PROMPT,
    TASK3_HUMAN_PROMPT,
)
from src.config import settings
from src.exceptions import PromptAutomationError, TaskExecutionError
from src.policy import (
    build_policy_summary,
    evaluate_policy,
    record_audit_event,
    redact_pii,
)
from src.security import default_guardrail
from src.utils.callbacks import PerformanceTrackingCallback
from src.utils.telemetry import ExecutionProfiler, now_ns, ns_to_ms

logger = logging.getLogger(__name__)

TOutput = TypeVar("TOutput", Task1EcommerceOutput, Task2MedicalOutput, Task3QuantumOutput)


class HackathonOrchestrator:
    """Orchestrates Tasks 1-3 with deterministic policy enforcement and fast telemetry."""

    def __init__(self, mock: bool = False) -> None:
        self.mock = mock
        self.last_telemetry: List[ExecutionTelemetry] = []

    def _model_label(self) -> str:
        return settings.gemini_model if not self.mock else "mocked-gemini"

    @staticmethod
    def _record_token_metrics(
        profiler: ExecutionProfiler,
        callback: PerformanceTrackingCallback,
        formatted_prompt: str,
        result: Optional[BaseModel],
    ) -> None:
        if callback.total_tokens > 0:
            profiler.set_tokens(
                callback.prompt_tokens,
                callback.completion_tokens,
                callback.total_tokens,
            )
            profiler.set_ttft(callback.ttft_ms)
            return

        p_toks = max(50, int(len(formatted_prompt.split()) * 1.3))
        serialized = json.dumps(result.model_dump() if result else {})
        c_toks = max(100, int(len(serialized.split()) * 1.3))
        profiler.set_tokens(p_toks, c_toks)

    @staticmethod
    def _capture_profiler_error(profiler: ExecutionProfiler, exc: Exception) -> None:
        profiler.status = "FAILED"
        profiler.metadata["error_type"] = type(exc).__name__
        if isinstance(exc, PromptAutomationError):
            profiler.error_message = str(exc)
            profiler.metadata["error_code"] = exc.error_code
        else:
            profiler.error_message = default_guardrail.mask_secrets(str(exc))

    def execute_task1(self, query: Optional[str] = None) -> Task1EcommerceOutput:
        """Runs Task 1 standalone."""
        return run_task1_automation(custom_query=query, mock=self.mock)

    def execute_task2(self, query: Optional[str] = None) -> Task2MedicalOutput:
        """Runs Task 2 standalone."""
        return run_task2_automation(custom_query=query, mock=self.mock)

    def execute_task3(self, query: Optional[str] = None) -> Task3QuantumOutput:
        """Runs Task 3 standalone."""
        return run_task3_automation(custom_query=query, mock=self.mock)

    def _run_profiled_task(
        self,
        task_label: str,
        domain: Literal["ecommerce", "medical", "quantum"],
        action: str,
        default_query: str,
        system_prompt: str,
        human_prompt: str,
        runner: Callable[..., TOutput],
    ) -> Tuple[Optional[TOutput], Optional[PolicyEvaluation], ExecutionTelemetry]:
        """Executes a single task across all 5 profiled stages with deterministic policy gating."""
        result: Optional[TOutput] = None
        policy_eval: Optional[PolicyEvaluation] = None

        with ExecutionProfiler(task_label, model_name=self._model_label()) as prof:
            if self.mock:
                prof.status = "MOCKED"
            try:
                with prof.stage_tracker.measure("security_validation"):
                    secured = default_guardrail.validate_and_secure(default_query)
                    redacted, _ = redact_pii(secured)

                with prof.stage_tracker.measure("prompt_formatting"):
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        ("human", human_prompt),
                    ])
                    formatted = prompt.format(user_query=redacted)

                with prof.stage_tracker.measure("policy_evaluation"):
                    policy_eval = evaluate_policy(domain, action, secured)
                    record_audit_event(domain, action, redacted, policy_eval)

                callback = PerformanceTrackingCallback()
                with prof.stage_tracker.measure("model_invocation"):
                    result = runner(custom_query=redacted, mock=self.mock, callback=callback)
                    if result is not None:
                        result.policy_evaluation = policy_eval

                with prof.stage_tracker.measure("output_parsing"):
                    if result is not None:
                        _ = result.model_dump()

                self._record_token_metrics(prof, callback, formatted, result)
            except Exception as exc:
                self._capture_profiler_error(prof, exc)

        return result, policy_eval, prof.to_telemetry()

    async def _arun_profiled_task(
        self,
        task_label: str,
        domain: Literal["ecommerce", "medical", "quantum"],
        action: str,
        default_query: str,
        system_prompt: str,
        human_prompt: str,
        arunner: Callable[..., Any],
    ) -> Tuple[Optional[Any], Optional[PolicyEvaluation], ExecutionTelemetry]:
        """Executes a single task asynchronously across all 5 profiled stages."""
        result: Optional[Any] = None
        policy_eval: Optional[PolicyEvaluation] = None

        with ExecutionProfiler(task_label, model_name=self._model_label()) as prof:
            if self.mock:
                prof.status = "MOCKED"
            try:
                with prof.stage_tracker.measure("security_validation"):
                    secured = default_guardrail.validate_and_secure(default_query)
                    redacted, _ = redact_pii(secured)

                with prof.stage_tracker.measure("prompt_formatting"):
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        ("human", human_prompt),
                    ])
                    formatted = prompt.format(user_query=redacted)

                with prof.stage_tracker.measure("policy_evaluation"):
                    policy_eval = evaluate_policy(domain, action, secured)
                    record_audit_event(domain, action, redacted, policy_eval)

                callback = PerformanceTrackingCallback()
                start_inv = now_ns()
                result = await arunner(custom_query=redacted, mock=self.mock, callback=callback)
                prof.stage_tracker.record_stage("model_invocation", ns_to_ms(now_ns() - start_inv))
                if result is not None:
                    result.policy_evaluation = policy_eval

                with prof.stage_tracker.measure("output_parsing"):
                    if result is not None:
                        _ = result.model_dump()

                self._record_token_metrics(prof, callback, formatted, result)
            except Exception as exc:
                self._capture_profiler_error(prof, exc)

        return result, policy_eval, prof.to_telemetry()

    def _task_configs(self) -> List[Tuple[str, Literal["ecommerce", "medical", "quantum"], str, str, str, str, Callable[..., Any], Callable[..., Any]]]:
        return [
            (
                "Task 1: E-Commerce Automation",
                "ecommerce",
                "refund_and_pricing",
                "Is it possible to automate medium criticality tasks like ecommerce related tasks using AI? Is there any risk and? is it possible to mitigate this risk any?",
                TASK1_SYSTEM_PROMPT,
                TASK1_HUMAN_PROMPT,
                run_task1_automation,
                arun_task1_automation,
            ),
            (
                "Task 2: Medical Domain Automation",
                "medical",
                "diagnosis",
                "Is it possible and safe to automate high criticality tasks like medical domain Provide 5 bullet points each with Pros and cons. Is there any risk? is it possible to mitigate the risk?",
                TASK2_SYSTEM_PROMPT,
                TASK2_HUMAN_PROMPT,
                run_task2_automation,
                arun_task2_automation,
            ),
            (
                "Task 3: Quantum Computing vs AI",
                "quantum",
                "criticality_comparison",
                "Is it possible to automate low,medium,high criticality tasks using Quantum computing technology? Provide 5 bullet points each comparing AI technology with Quantum computing",
                TASK3_SYSTEM_PROMPT,
                TASK3_HUMAN_PROMPT,
                run_task3_automation,
                arun_task3_automation,
            ),
        ]

    def _finalize_package(
        self,
        t1_tuple: Tuple[Any, Optional[PolicyEvaluation], ExecutionTelemetry],
        t2_tuple: Tuple[Any, Optional[PolicyEvaluation], ExecutionTelemetry],
        t3_tuple: Tuple[Any, Optional[PolicyEvaluation], ExecutionTelemetry],
        suite_start_ns: int,
    ) -> HackathonSubmissionPackage:
        package = HackathonSubmissionPackage()
        package.task1_result, p1, tel1 = t1_tuple
        package.task2_result, p2, tel2 = t2_tuple
        package.task3_result, p3, tel3 = t3_tuple
        package.telemetry.extend([tel1, tel2, tel3])

        evals = [p for p in (p1, p2, p3) if p is not None]
        package.policy_summary = build_policy_summary(evals)
        package.total_execution_time_ms = ns_to_ms(now_ns() - suite_start_ns)

        failed = sum(1 for t in package.telemetry if t.status == "FAILED")
        package.overall_status = (
            "ALL_TASKS_COMPLETED_SUCCESSFULLY" if failed == 0 else f"PARTIAL_FAILURE_{failed}_TASKS_FAILED"
        )
        self.last_telemetry = list(package.telemetry)
        return package

    def execute_all_tasks(self) -> HackathonSubmissionPackage:
        """Executes all 3 tasks sequentially with nanosecond profiling."""
        suite_start_ns = now_ns()
        cfgs = self._task_configs()
        results = [
            self._run_profiled_task(lbl, dom, act, q, sp, hp, sync_fn)
            for lbl, dom, act, q, sp, hp, sync_fn, _ in cfgs
        ]
        return self._finalize_package(results[0], results[1], results[2], suite_start_ns)

    def execute_all_tasks_concurrent(self, max_workers: int = 3) -> HackathonSubmissionPackage:
        """Executes all 3 tasks concurrently using ThreadPoolExecutor."""
        suite_start_ns = now_ns()
        cfgs = self._task_configs()
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="task-worker") as pool:
            futures = [
                pool.submit(self._run_profiled_task, lbl, dom, act, q, sp, hp, sync_fn)
                for lbl, dom, act, q, sp, hp, sync_fn, _ in cfgs
            ]
            results = [f.result() for f in futures]
        return self._finalize_package(results[0], results[1], results[2], suite_start_ns)

    async def aexecute_all_tasks(self) -> HackathonSubmissionPackage:
        """Concurrently executes all 3 tasks via asyncio.gather and LangChain ainvoke."""
        suite_start_ns = now_ns()
        cfgs = self._task_configs()
        results = await asyncio.gather(
            *[
                self._arun_profiled_task(lbl, dom, act, q, sp, hp, async_fn)
                for lbl, dom, act, q, sp, hp, _, async_fn in cfgs
            ]
        )
        return self._finalize_package(results[0], results[1], results[2], suite_start_ns)

    @staticmethod
    def _write_report_file(path: str, content: str) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError as exc:
            raise TaskExecutionError(
                f"Failed to write report file '{path}': {exc}",
                task_name="ReportExport",
                stage="export_reports",
                cause=exc,
            ) from exc

    def export_reports(
        self, package: HackathonSubmissionPackage, output_dir: str = "reports"
    ) -> None:
        """Exports Markdown and JSON reports cleanly."""
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as exc:
            raise TaskExecutionError(
                f"Failed to create report directory '{output_dir}': {exc}",
                task_name="ReportExport",
                stage="export_reports",
                cause=exc,
            ) from exc

        self._write_report_file(os.path.join(output_dir, "submission_package.json"), package.model_dump_json(indent=2))
        if package.task1_result:
            self._write_report_file(os.path.join(output_dir, "task1_ecommerce.md"), self._render_task1_markdown(package.task1_result))
        if package.task2_result:
            self._write_report_file(os.path.join(output_dir, "task2_medical.md"), self._render_task2_markdown(package.task2_result))
        if package.task3_result:
            self._write_report_file(os.path.join(output_dir, "task3_quantum.md"), self._render_task3_markdown(package.task3_result))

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
        return (
            f"# Task 1: Medium Criticality E-Commerce Automation with AI\n\n"
            f"## 1. Feasibility Assessment\n"
            f"- **Is Automation Possible?**: `{'YES' if data.is_automation_possible else 'NO'}`\n"
            f"- **Analysis**:\n{data.feasibility_overview}\n\n---\n\n"
            f"## 2. Exemplary Automated Tasks in E-Commerce\n{tasks_md}\n---\n\n"
            f"## 3. Identified Systemic Risks & Failure Modes\n{risks_md}\n---\n\n"
            f"## 4. Risk Mitigation Framework & Guardrails\n"
            f"- **Are Risks Mitigable?**: `{'YES' if data.is_risk_mitigable else 'NO'}`\n{mitigations_md}\n---\n\n"
            f"## 5. Executive Summary\n{data.executive_summary}\n"
        )

    def _render_task2_markdown(self, data: Task2MedicalOutput) -> str:
        pros_md = "\n".join(f"{i+1}. {p}" for i, p in enumerate(data.pros))
        cons_md = "\n".join(f"{i+1}. {c}" for i, c in enumerate(data.cons))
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
        return (
            f"# Task 2: High Criticality Medical Domain Automation with AI\n\n"
            f"## 1. Feasibility & Safety Verdict\n"
            f"- **Is Technically Possible?**: `{'YES' if data.is_possible else 'NO'}`\n"
            f"- **Is Safe for Autonomous Standalone Use?**: `{'YES' if data.is_safe_standalone else 'NO (Requires Doctor-in-the-Loop)'}`\n"
            f"- **Clinical Safety Context**:\n{data.safety_context}\n\n---\n\n"
            f"## 2. Five Comprehensive Pros (Clinical Benefits)\n{pros_md}\n\n---\n\n"
            f"## 3. Five Comprehensive Cons (Clinical Hazards & Limitations)\n{cons_md}\n\n---\n\n"
            f"## 4. Clinical Risk Analysis\n{risks_md}\n---\n\n"
            f"## 5. Risk Mitigation Framework (Patient Safety & Compliance)\n"
            f"- **Are Clinical Risks Mitigable?**: `{'YES' if data.is_risk_mitigable else 'NO'}`\n{mitigations_md}\n---\n\n"
            f"## 6. Executive Summary\n{data.executive_summary}\n"
        )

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
        return (
            f"# Task 3: Quantum Computing Automation vs Artificial Intelligence\n\n"
            f"## 1. Feasibility Across Criticality Tiers (Low, Medium, High)\n{crit_md}\n---\n\n"
            f"## 2. Five Technical Comparison Points: AI vs Quantum Computing\n{comp_md}\n---\n\n"
            f"## 3. Technology Evolution: NISQ vs Fault-Tolerant Quantum Computing (FTQC)\n"
            f"{data.nisq_vs_fault_tolerant_timeline}\n\n---\n\n"
            f"## 4. Executive Summary\n{data.executive_summary}\n"
        )
