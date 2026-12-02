"""
Custom Exception Hierarchy for Prompt Automation Challenge.
Provides clear error classification, error codes, and actionable remediation hints.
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
        parts = [f"[{self.error_code}] {self.message}"]
        if self.details:
            formatted = ", ".join(f"{k}={v!r}" for k, v in self.details.items())
            parts.append(f"Details: ({formatted})")
        if self.remediation:
            parts.append(f"Remediation: {self.remediation}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert error to structured dictionary for logging and reporting."""
        return {
            "error_code": self.error_code,
            "error_type": self.__class__.__name__,
            "message": self.message,
            "remediation": self.remediation,
            "details": self.details,
            "cause": repr(self.cause) if self.cause else None,
        }


class ConfigurationError(PromptAutomationError):
    """Raised when environment variables or API credentials are missing or invalid."""

    default_error_code = "ERR_CONFIGURATION"
    default_remediation = "Verify GOOGLE_API_KEY in '.env' and restart."

    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged = dict(details or {})
        if config_key:
            merged.setdefault("config_key", config_key)
        self.config_key = config_key
        super().__init__(message=message, details=merged, cause=cause)


class SecurityViolationError(PromptAutomationError):
    """Raised when input triggers prompt injection or safety guardrails."""

    default_error_code = "ERR_SECURITY_VIOLATION"
    default_remediation = "Remove adversarial instructions or restricted patterns from the prompt."

    def __init__(
        self,
        message: str,
        matched_pattern: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        merged = dict(details or {})
        if matched_pattern:
            merged.setdefault("matched_pattern", matched_pattern)
        self.matched_pattern = matched_pattern or merged.get("matched_pattern")
        super().__init__(message=message, details=merged)


class PolicyViolationError(PromptAutomationError):
    """Raised when a deterministic safety policy blocks an unsafe automated action."""

    default_error_code = "ERR_POLICY_VIOLATION"
    default_remediation = "Route the request through Human-in-the-Loop review or narrow scope."

    def __init__(
        self,
        message: str,
        policy_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        merged = dict(details or {})
        if policy_code:
            merged.setdefault("policy_code", policy_code)
        self.policy_code = policy_code
        super().__init__(message=message, details=merged)


class ModelInferenceError(PromptAutomationError):
    """Raised when Google Gemini API inference fails."""

    default_error_code = "ERR_MODEL_INFERENCE"
    default_remediation = "Verify network connectivity, Gemini model name, and API quota."

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        is_transient: bool = True,
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        merged = dict(details or {})
        if model_name:
            merged.setdefault("model_name", model_name)
        merged.setdefault("is_transient", is_transient)
        self.model_name = model_name
        self.is_transient = is_transient
        super().__init__(message=message, details=merged, remediation=remediation, cause=cause)


class ModelTimeoutError(ModelInferenceError):
    """Raised when an LLM request exceeds the configured timeout."""

    default_error_code = "ERR_MODEL_TIMEOUT"
    default_remediation = "Increase REQUEST_TIMEOUT_SECONDS in '.env' or shorten prompt length."

    def __init__(
        self,
        message: str,
        timeout_seconds: Optional[float] = None,
        model_name: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        details = {"timeout_seconds": timeout_seconds} if timeout_seconds is not None else {}
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message=message,
            model_name=model_name,
            is_transient=True,
            details=details,
            remediation=self.default_remediation,
            cause=cause,
        )


class RateLimitExceededError(ModelInferenceError):
    """Raised when Gemini API rate limits (HTTP 429 / RESOURCE_EXHAUSTED) are exceeded."""

    default_error_code = "ERR_RATE_LIMIT"
    default_remediation = "Wait for cooldown or let exponential backoff retry automatically."

    def __init__(
        self,
        message: str,
        retry_after_seconds: Optional[float] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if retry_after_seconds is not None:
            details["retry_after_seconds"] = retry_after_seconds
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            message=message,
            is_transient=True,
            details=details,
            remediation=self.default_remediation,
            cause=cause,
        )


class StructuredParsingError(PromptAutomationError):
    """Raised when LLM output fails Pydantic schema validation."""

    default_error_code = "ERR_STRUCTURED_PARSING"
    default_remediation = "Check structured output schema alignment and prompt constraints."

    def __init__(
        self,
        message: str,
        schema_name: Optional[str] = None,
        validation_errors: Optional[List[Any]] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if schema_name:
            details["schema_name"] = schema_name
        if validation_errors:
            details["validation_error_count"] = len(validation_errors)
        self.schema_name = schema_name
        self.validation_errors = validation_errors or []
        super().__init__(message=message, details=details, cause=cause)


class TaskExecutionError(PromptAutomationError):
    """Raised when a task execution or report export step fails."""

    default_error_code = "ERR_TASK_EXECUTION"
    default_remediation = "Review the failing task stage and exception details."

    def __init__(
        self,
        message: str,
        task_name: Optional[str] = None,
        stage: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        details: Dict[str, Any] = {}
        if task_name:
            details["task_name"] = task_name
        if stage:
            details["stage"] = stage
        self.task_name = task_name
        self.stage = stage
        super().__init__(message=message, details=details, cause=cause)
