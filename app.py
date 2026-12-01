"""
Interactive Streamlit Dashboard for the Prompt Automation Challenge (ANITS Hackathon).
Provides an interactive UI to execute Tasks 1, 2, and 3 via LangChain LCEL + Gemini,
inspect structured risk/mitigation matrices, review 5-stage nanosecond telemetry,
and audit external service TOS compliance.

Run with:
    streamlit run app.py
"""

import logging
from typing import Any, Dict, List, Optional

from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.exceptions import PromptAutomationError
from src.models import HackathonSubmissionPackage
from src.security import default_guardrail
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def build_telemetry_rows(package: HackathonSubmissionPackage) -> List[Dict[str, Any]]:
    """Transforms ExecutionTelemetry records into tabular rows for UI rendering."""
    rows: List[Dict[str, Any]] = []
    for item in package.telemetry:
        rows.append(
            {
                "Task": item.task_name,
                "Status": item.status,
                "Wall Latency (ms)": item.execution_time_ms,
                "Thread CPU (ms)": item.thread_cpu_time_ms or 0.0,
                "Peak Memory (MB)": item.memory_peak_mb or 0.0,
                "Throughput (tok/s)": item.tokens_per_second or 0.0,
                "Stages": item.stage_latencies_ms,
            }
        )
    return rows


def execute_dashboard_suite(
    mock_mode: bool = True,
    concurrent: bool = True,
) -> HackathonSubmissionPackage:
    """Executes all 3 challenge tasks safely for the interactive dashboard."""
    orchestrator = HackathonOrchestrator(mock=mock_mode)
    if concurrent:
        return orchestrator.execute_all_tasks_concurrent()
    return orchestrator.execute_all_tasks()


def execute_single_dashboard_task(
    task_number: int,
    custom_query: Optional[str] = None,
    mock_mode: bool = True,
) -> Any:
    """Executes an individual task (1, 2, or 3) with security validation and error handling."""
    orchestrator = HackathonOrchestrator(mock=mock_mode)
    if task_number == 1:
        return orchestrator.execute_task1(query=custom_query)
    if task_number == 2:
        return orchestrator.execute_task2(query=custom_query)
    if task_number == 3:
        return orchestrator.execute_task3(query=custom_query)
    raise ValueError(f"Unsupported task number: {task_number}. Expected 1, 2, or 3.")


def render_streamlit_app() -> None:
    """Renders the interactive Streamlit interface."""
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed. Install dependencies with 'pip install -r requirements.txt' "
            "or run the CLI via 'python main.py --all'."
        ) from exc

    setup_logging()
    st.set_page_config(
        page_title="Prompt Automation Challenge | ANITS Hackathon",
        page_icon="⚡",
        layout="wide",
    )

    st.title("Prompt Automation Challenge — LangChain & Gemini Studio")
    st.caption(
        "ANITS Hackathon Solution | Modern LangChain LCEL, Pydantic v2, "
        "Thread-Safe Nanosecond Telemetry & Security Guardrails"
    )

    with st.sidebar:
        st.header("Execution Controls")
        api_ready = settings.is_api_key_configured()
        mock_mode = st.toggle(
            "Offline Mock Mode",
            value=not api_ready,
            help="Uses deterministic mock fixtures when GOOGLE_API_KEY is not configured.",
        )
        concurrent = st.toggle(
            "Concurrent Multi-Threaded Execution",
            value=True,
            help="Executes all 3 LangChain pipelines concurrently with per-thread CPU timing.",
        )
        st.info(
            f"Active Model: `{settings.gemini_model}`\n\n"
            f"API Key Configured: `{'Yes' if api_ready else 'No (Mock Fallback)'}`"
        )

    tab_all, tab_t1, tab_t2, tab_t3 = st.tabs(
        [
            "Full Benchmark & Telemetry",
            "Task 1: E-Commerce",
            "Task 2: Medical (5 Pros / 5 Cons)",
            "Task 3: Quantum vs AI",
        ]
    )

    with tab_all:
        if st.button("Run All 3 Tasks & Profile Performance", type="primary"):
            try:
                package = execute_dashboard_suite(mock_mode=mock_mode, concurrent=concurrent)
                st.success(
                    f"Completed `{package.overall_status}` in {package.total_execution_time_ms:.2f} ms"
                )
                st.subheader("Execution Telemetry")
                st.dataframe(build_telemetry_rows(package), use_container_width=True)
                if package.compliance_summary:
                    st.subheader("External Service TOS & AUP Governance")
                    st.json(package.compliance_summary)
            except PromptAutomationError as exc:
                st.error(f"Execution blocked: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {default_guardrail.mask_secrets(str(exc))}")

    with tab_t1:
        q1 = st.text_area(
            "Task 1 Prompt",
            value=(
                "Is it possible to automate medium criticality tasks like ecommerce related tasks using AI? "
                "Is there any risk and? is it possible to mitigate this risk any?"
            ),
        )
        if st.button("Execute Task 1"):
            try:
                res1 = execute_single_dashboard_task(1, custom_query=q1, mock_mode=mock_mode)
                st.write("**Executive Summary:**", res1.executive_summary)
                st.json(res1.model_dump())
            except PromptAutomationError as exc:
                st.error(str(exc))

    with tab_t2:
        q2 = st.text_area(
            "Task 2 Prompt",
            value=(
                "Is it possible and safe to automate high criticality tasks like medical domain "
                "Provide 5 bullet points each with Pros and cons. Is there any risk? is it possible to mitigate the risk?"
            ),
        )
        if st.button("Execute Task 2"):
            try:
                res2 = execute_single_dashboard_task(2, custom_query=q2, mock_mode=mock_mode)
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("5 Clinical Pros")
                    for idx, item in enumerate(res2.pros, 1):
                        st.markdown(f"{idx}. {item}")
                with col2:
                    st.subheader("5 Clinical Cons")
                    for idx, item in enumerate(res2.cons, 1):
                        st.markdown(f"{idx}. {item}")
                st.write("**Executive Summary:**", res2.executive_summary)
            except PromptAutomationError as exc:
                st.error(str(exc))

    with tab_t3:
        q3 = st.text_area(
            "Task 3 Prompt",
            value=(
                "Is it possible to automate low,medium,high criticality tasks using Quantum computing technology? "
                "Provide 5 bullet points each comparing AI technology with Quantum computing"
            ),
        )
        if st.button("Execute Task 3"):
            try:
                res3 = execute_single_dashboard_task(3, custom_query=q3, mock_mode=mock_mode)
                st.subheader("5 AI vs Quantum Computing Comparisons")
                for idx, pt in enumerate(res3.ai_vs_quantum_comparison, 1):
                    st.markdown(f"**{idx}. {pt.comparison_dimension}** — *{pt.key_differentiator}*")
                st.write("**Executive Summary:**", res3.executive_summary)
            except PromptAutomationError as exc:
                st.error(str(exc))


if __name__ == "__main__":
    render_streamlit_app()
