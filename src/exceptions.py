"""
Custom Exception Hierarchy for Prompt Automation Challenge.
Provides granular error classification, machine-readable error codes,
remediation guidance, and structured serialization for evaluation and logging.
"""

from typing import Optional, Any, Dict, List


class PromptAutomationError(Exception):
    """Base exception for all errors in the prompt automation system."""

    default_error_code: str = "ERR_PROMPT_AUTOMATION"
    default_remediation: str = "Inspect logs and exception details for root-cause diagnostics."

    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        error_code: Optional[str] = None,
        remediation: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        self.message = message
        self.details = details or {}
        self.error_code = error_code or self.default_error_code
        self.remediation = remediation or self.default_remediation
        self.cause = cause
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Formats an explicit, actionable diagnostic string."""
        parts = [f"[{self.error_code}] {self.message}"]
        if self.details:
            formatted_details = ", ".join(f"{k}={v!r}" for k, v in self.details.items())
            parts.append(f"Details: ({formatted_details})")
        if self.remediation:
            parts.append(f"Remediation: {self.remediation}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert error to structured dictionary for logging and API reporting."""
        return {
            "error_code": self.error_code,
            "error_type": self.__class__.__name__,
            "message": self.message,
            "remediation": self.remediation,
            "details": self.details,
            "cause": repr(self.cause) if self.cause else None,
        }


class ConfigurationError(PromptAutomationError):
    """Raised when environment variables, credentials, or application configuration are invalid."""

    default_error_code = "ERR_CONFIGURATION"
    default_remediation = (
        "Verify environment variables in '.env' (e.g. GOOGLE_API_KEY) and restart the application."
    )

    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if config_key:
            merged_details.setdefault("config_key", config_key)
        self.config_key = config_key
        super().__init__(
            message=message,
            details=merged_details,
            remediation=remediation,
            cause=cause,
        )


class SecurityViolationError(PromptAutomationError):
    """
    Raised when input fails safety inspection, prompt injection detection,
    or potential secret exfiltration guardrails.
    """

    default_error_code = "ERR_SECURITY_VIOLATION"
    default_remediation = (
        "Remove adversarial instructions or restricted patterns from the input prompt and retry."
    )

    def __init__(
        self,
        message: str,
        matched_pattern: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ) -> None:
        merged_details = dict(details or {})
        if matched_pattern:
            merged_details.setdefault("matched_pattern", matched_pattern)
        self.matched_pattern = matched_pattern or merged_details.get("matched_pattern")
        super().__init__(
            message=message,
            details=merged_details,
            remediation=remediation,
        )


class ModelInferenceError(PromptAutomationError):
    """Raised when Google Gemini API fails to generate a response."""

    default_error_code = "ERR_MODEL_INFERENCE"
    default_remediation = (
        "Check network connectivity, Gemini model availability, and quota limits."
    )

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        is_transient: bool = True,
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if model_name:
            merged_details.setdefault("model_name", model_name)
        merged_details.setdefault("is_transient", is_transient)
        self.model_name = model_name
        self.is_transient = is_transient
        super().__init__(
            message=message,
            details=merged_details,
            remediation=remediation,
            cause=cause,
        )


class ModelTimeoutError(ModelInferenceError):
    """Raised when an LLM inference request exceeds its configured timeout threshold."""

    default_error_code = "ERR_MODEL_TIMEOUT"
    default_remediation = (
        "Increase REQUEST_TIMEOUT_SECONDS in '.env' or reduce prompt/output token size."
    )

    def __init__(
        self,
        message: str,
        timeout_seconds: Optional[float] = None,
        model_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if timeout_seconds is not None:
            merged_details.setdefault("timeout_seconds", timeout_seconds)
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message=message,
            model_name=model_name,
            is_transient=True,
            details=merged_details,
            remediation=self.default_remediation,
            cause=cause,
        )


class RateLimitExceededError(ModelInferenceError):
    """Raised when API quotas or sliding-window rate limits (HTTP 429 / RESOURCE_EXHAUSTED) are hit."""

    default_error_code = "ERR_RATE_LIMIT"
    default_remediation = (
        "Wait for the 'retry_after_seconds' cooldown period or enable exponential backoff."
    )

    def __init__(
        self,
        message: str,
        service: Optional[str] = None,
        retry_after_seconds: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if service:
            merged_details.setdefault("service", service)
        if retry_after_seconds is not None:
            merged_details.setdefault("retry_after_seconds", retry_after_seconds)
        self.service = service or merged_details.get("service")
        self.retry_after_seconds = (
            retry_after_seconds
            if retry_after_seconds is not None
            else merged_details.get("retry_after_seconds")
        )
        super().__init__(
            message=message,
            is_transient=True,
            details=merged_details,
            remediation=self.default_remediation,
            cause=cause,
        )


class ComplianceViolationError(PromptAutomationError):
    """Raised when an external service invocation or workflow violates Terms of Service or policies."""

    default_error_code = "ERR_COMPLIANCE_VIOLATION"
    default_remediation = (
        "Ensure payload complies with external vendor Terms of Service and safety guardrails."
    )

    def __init__(
        self,
        message: str,
        service: Optional[str] = None,
        policy_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ) -> None:
        merged_details = dict(details or {})
        if service:
            merged_details.setdefault("service", service)
        if policy_code:
            merged_details.setdefault("policy_code", policy_code)
        self.service = service or merged_details.get("service")
        self.policy_code = policy_code or merged_details.get("policy")
        super().__init__(
            message=message,
            details=merged_details,
            remediation=remediation,
        )


class AupViolationError(ComplianceViolationError):
    """Raised when Google Cloud AUP or OpenAI Content Policy is violated."""

    default_error_code = "ERR_AUP_VIOLATION"
    default_remediation = (
        "Remove prohibited content (biometric surveillance, violence, hate speech, malware) before retrying."
    )


class StructuredParsingError(PromptAutomationError):
    """Raised when the LLM response cannot be parsed or validated against the Pydantic schema."""

    default_error_code = "ERR_STRUCTURED_PARSING"
    default_remediation = (
        "Verify prompt schema instructions and ensure the model supports structured output."
    )

    def __init__(
        self,
        message: str,
        schema_name: Optional[str] = None,
        validation_errors: Optional[List[Any]] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if schema_name:
            merged_details.setdefault("schema_name", schema_name)
        if validation_errors:
            merged_details.setdefault("validation_error_count", len(validation_errors))
        self.schema_name = schema_name
        self.validation_errors = validation_errors or []
        super().__init__(
            message=message,
            details=merged_details,
            remediation=self.default_remediation,
            cause=cause,
        )


class TaskExecutionError(PromptAutomationError):
    """Raised when an individual task execution pipeline fails unrecoverably."""

    default_error_code = "ERR_TASK_EXECUTION"
    default_remediation = "Review the failing task stage and associated exception details."

    def __init__(
        self,
        message: str,
        task_name: Optional[str] = None,
        stage: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if task_name:
            merged_details.setdefault("task_name", task_name)
        if stage:
            merged_details.setdefault("stage", stage)
        self.task_name = task_name
        self.stage = stage
        super().__init__(
            message=message,
            details=merged_details,
            remediation=self.default_remediation,
            cause=cause,
        )


class TelemetryError(PromptAutomationError):
    """Raised when telemetry profiling or buffer operations encounter an invalid state."""

    default_error_code = "ERR_TELEMETRY"
    default_remediation = "Verify telemetry event payload types and profiler context lifecycle."

    def __init__(
        self,
        message: str,
        component: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged_details = dict(details or {})
        if component:
            merged_details.setdefault("component", component)
        self.component = component
        super().__init__(
            message=message,
            details=merged_details,
            remediation=self.default_remediation,
            cause=cause,
        )
