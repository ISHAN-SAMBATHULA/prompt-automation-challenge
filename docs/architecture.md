# Architecture & Engineering Design

## 1. High-Level Pipeline

```mermaid
flowchart TD
    Entry["CLI (main.py / task1-3.py) or Web UI (app.py)"] --> Guard["SecurityGuardrail (Sanitize & Injection Defense)"]
    Guard --> Orch["HackathonOrchestrator (Sync / ThreadPool / Async)"]
    Orch --> LCEL["LangChain LCEL: ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output()"]
    LCEL --> Fallback["LangChain .with_fallbacks() + Tenacity Selective Retry"]
    Fallback --> Telemetry["ExecutionProfiler (perf_counter_ns + thread_time_ns + TelemetryBuffer)"]
    Telemetry --> Export["Markdown & JSON Report Exporter (reports/)"]
```

## 2. Core Engineering Pillars

### LangChain Expression Language (LCEL)
- `src/chains/llm_factory.py` encapsulates `ChatGoogleGenerativeAI` creation using `SecretStr` credentials, `retries=0` (delegating to selective `tenacity` backoff), and `build_structured_lcel_chain(...)` combining `ChatPromptTemplate | llm.with_structured_output(Schema)` with `.with_fallbacks(...)`.
- Supports synchronous (`invoke_chain_safely`) and asynchronous (`ainvoke_chain_safely`) invocation.

### Error Handling & Diagnostic Clarity
- `src/exceptions.py` defines a typed hierarchy inheriting from `PromptAutomationError`, each carrying an explicit `error_code`, `remediation` hint, `details` dictionary, and optional `cause` chaining.
- `_is_retryable_exception` ensures only transient errors (`RateLimitExceededError`, `ModelTimeoutError`, transient `ModelInferenceError`) trigger exponential backoff, while permanent configuration, security, compliance, and schema errors fail fast.

### Multi-Threaded Telemetry Precision
- `src/utils/telemetry.py` tracks wall-clock nanoseconds (`time.perf_counter_ns()`) alongside per-thread CPU nanoseconds (`time.thread_time_ns()`) so concurrent threads do not contaminate CPU timings.
- `StageTracker` uses `threading.Lock()` to safely record all 5 execution stages (`security_validation`, `prompt_formatting`, `compliance_verification`, `model_invocation`, `output_parsing`).
- `_TracemallocManager` reference-counts active profilers so concurrent threads never prematurely disable memory tracing.
- `PerformanceTrackingCallback` isolates concurrent LangChain invocations by `run_id` under a lock, preserving accurate TTFT and throughput metrics.

### Security & Governance
- `src/security.py` enforces input control-character stripping, length bounding, prompt injection detection, and API token masking (`AIza...`, `sk-...`, `ya29....`, Bearer tokens).
- `src/utils/logger.py` attaches `SecretMaskingFilter` to every logging handler so secrets cannot leak into console or file logs.
- `src/compliance.py` and `src/external_services.py` implement pre-flight AUP checks, PII/PHI redaction, bounds-checked JPEG EXIF stripping, DALL-E content policy validation, and monotonic sliding-window rate limiting.
