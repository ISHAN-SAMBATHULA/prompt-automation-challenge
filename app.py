"""Streamlit dashboard for the TrustFlow challenge demonstration."""

from __future__ import annotations


def main() -> None:
    """Render the interactive dashboard; import Streamlit only when the UI is run."""
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - exercised only without optional UI deps.
        raise SystemExit("Streamlit is not installed. Run: pip install -r requirements.txt") from exc

    from trustflow.config import get_settings
    from trustflow.exceptions import TrustFlowError
    from trustflow.prompts import DEFAULT_QUERIES
    from trustflow.reporting import render_markdown
    from trustflow.workflow import run_workflow

    settings = get_settings()
    st.set_page_config(page_title="TrustFlow AI", page_icon="🛡️", layout="wide")
    st.title("🛡️ TrustFlow AI")
    st.caption("Risk-gated prompt automation using Google Gemini, LangChain LCEL, and Pydantic")

    with st.sidebar:
        st.subheader("Run configuration")
        task_id = st.selectbox(
            "Challenge task",
            options=(1, 2, 3),
            format_func=lambda value: {
                1: "Task 1 — E-commerce (medium criticality)",
                2: "Task 2 — Medical (high criticality)",
                3: "Task 3 — Quantum computing vs AI",
            }[value],
        )
        mode = st.radio("Execution mode", ("Offline demo", "Gemini API"), index=0 if settings.demo_mode else 1)
        st.info(f"Configured model: `{settings.gemini_model}`")
        st.warning("Do not enter real patient records, payment details, passwords, or API keys.")

    query = st.text_area("Request", value=DEFAULT_QUERIES[task_id], height=120, max_chars=2500)
    run_clicked = st.button("Run analysis", type="primary", use_container_width=True)
    if not run_clicked:
        st.markdown(
            "Choose a task, review the request, and run the analysis. The deterministic policy layer "
            "controls the permitted operational scope independently of Gemini."
        )
        return

    settings.demo_mode = mode == "Offline demo"
    try:
        with st.spinner("Analyzing request…"):
            result = run_workflow(task_id, query)
    except TrustFlowError as exc:
        st.error(str(exc))
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    left, middle, right = st.columns(3)
    left.metric("Risk level", result.risk.level, f"{result.risk.score}/100")
    middle.metric("Policy decision", result.policy.decision)
    right.metric("Provider", result.model_provider)

    st.subheader("Permitted scope")
    st.write(result.policy.permitted_scope)
    st.subheader("Prohibited autonomous actions")
    for item in result.policy.prohibited_actions:
        st.write(f"• {item}")

    if result.safety_notice:
        st.warning(result.safety_notice)

    st.subheader("Structured analysis")
    analysis_data = result.analysis.model_dump()
    for key, value in analysis_data.items():
        if key == "task_id":
            continue
        with st.expander(key.replace("_", " ").title(), expanded=True):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        st.markdown("**" + str(item.get("dimension", item.get("level", "Item"))) + "**")
                        for field, field_value in item.items():
                            if field not in {"dimension", "level"}:
                                st.write(f"**{field.replace('_', ' ').title()}:** {field_value}")
                    else:
                        st.write(f"• {item}")
            elif isinstance(value, dict):
                for field, field_value in value.items():
                    st.write(f"**{field.replace('_', ' ').title()}:** {field_value}")
            else:
                st.write(value)

    with st.expander("Risk assessment and decision trace"):
        st.write(result.risk.rationale)
        for factor in result.risk.factors:
            st.write(f"• {factor}")
        for event in result.trace:
            st.write(f"• {event}")

    report = render_markdown(result)
    st.download_button(
        "Download Markdown report",
        data=report,
        file_name=f"trustflow-task-{task_id}.md",
        mime="text/markdown",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
