# Architecture & Engineering Design

## 1. High-Level Pipeline

```mermaid
flowchart TD
    Entry["CLI (main.py / task1-3.py) or Streamlit UI (app.py)"] --> Guard["SecurityGuardrail (Sanitize & Injection Defense)"]
    Guard --> Redact["Pre-LLM PII Redaction & Deterministic Policy Gate (src/policy.py)"]
    Redact --> Orch["HackathonOrchestrator (Sequential / ThreadPool / Async)"]
    Orch --> LCEL["LangChain LCEL: ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output()"]
    LCEL --> Fallback["LangChain .with_fallbacks() + Selective Retry + Safe Fallback"]
    Fallback --> Telemetry["ExecutionProfiler (Zero-Overhead time.perf_counter_ns() Stage Timing)"]
    Telemetry --> Export["Markdown & JSON Report Exporter (reports/)"]
```

## 2. Core Engineering Pillars

### Deterministic Risk & Policy Enforcement (`src/policy.py`)
- Assesses domain and action criticality (`Low`, `Medium`, `High`) with a transparent `0–100` risk score and hard `ALLOW` / `REVIEW` / `BLOCK` policy gate **independently of LLM outputs** — the model can never override a policy block.
- Redacts emails, credit cards, SSNs, phones, IPs, and Aadhaar numbers before any prompt leaves the application.

### LangChain Expression Language (LCEL) & Safe Fallback (`src/chains/`)
- `src/chains/llm_factory.py` configures `ChatGoogleGenerativeAI` with `SecretStr` credentials, `retries=0`, `.with_fallbacks(...)`, and selective `tenacity` exponential backoff.
- Every task chain supports graceful fallback so transient provider outages never crash the CLI or Streamlit UI.

### Error Handling & Diagnostic Clarity (`src/exceptions.py`)
- Typed `PromptAutomationError` hierarchy with explicit `error_code`, `remediation` guidance, `details`, and `cause` chaining.
- `_is_retryable_exception` retries only transient rate-limit/timeout/network failures while failing fast on permanent security, policy, configuration, or schema errors.

### Zero-Overhead Telemetry (`src/utils/telemetry.py`, `src/utils/callbacks.py`)
- Uses monotonic nanosecond timers (`time.perf_counter_ns()`) across 5 canonical stages (`security_validation`, `prompt_formatting`, `policy_evaluation`, `model_invocation`, `output_parsing`) without heap-tracing or background-thread overhead.
- `PerformanceTrackingCallback` isolates concurrent LangChain invocations by `run_id`.
