"""
Unit tests for Exception Hierarchy clarity, structured error diagnostics,
and selective retry classification in LLM inference.
"""

import pytest
from unittest.mock import MagicMock
from pydantic import BaseModel, Field, ValidationError

from src.exceptions import (
    PromptAutomationError,
    ConfigurationError,
    SecurityViolationError,
    ModelInferenceError,
    ModelTimeoutError,
    RateLimitExceededError,
    ComplianceViolationError,
    AupViolationError,
    StructuredParsingError,
    TaskExecutionError,
    TelemetryError,
)
from src.chains.llm_factory import execute_with_retry, _classify_inference_exception


def test_exception_formatting_and_to_dict() -> None:
    """Verifies clear diagnostic string formatting, error codes, and remediation."""
    err = RateLimitExceededError(
        "Quota exhausted",
        service="Google Cloud Vision API",
        retry_after_seconds=12.5,
    )
    formatted = str(err)
    assert "[ERR_RATE_LIMIT]" in formatted
    assert "Quota exhausted" in formatted
    assert "retry_after_seconds=12.5" in formatted
    assert "Remediation:" in formatted

    serialized = err.to_dict()
    assert serialized["error_code"] == "ERR_RATE_LIMIT"
    assert serialized["error_type"] == "RateLimitExceededError"
    assert serialized["details"]["service"] == "Google Cloud Vision API"
    assert serialized["details"]["retry_after_seconds"] == 12.5


def test_subclass_error_codes_distinct() -> None:
    """Verifies every exception class carries an explicit, distinct error code."""
    cases = [
        (ConfigurationError("bad key", config_key="GOOGLE_API_KEY"), "ERR_CONFIGURATION"),
        (SecurityViolationError("injection", matched_pattern="dan mode"), "ERR_SECURITY_VIOLATION"),
        (ModelInferenceError("bad resp", model_name="gemini-1.5-flash"), "ERR_MODEL_INFERENCE"),
        (ModelTimeoutError("timed out", timeout_seconds=30.0), "ERR_MODEL_TIMEOUT"),
        (RateLimitExceededError("429", retry_after_seconds=5.0), "ERR_RATE_LIMIT"),
        (ComplianceViolationError("tos", service="DALL-E", policy_code="P1"), "ERR_COMPLIANCE_VIOLATION"),
        (AupViolationError("biometric", service="Vision"), "ERR_AUP_VIOLATION"),
        (StructuredParsingError("invalid json", schema_name="Task1EcommerceOutput"), "ERR_STRUCTURED_PARSING"),
        (TaskExecutionError("failed", task_name="Task-1", stage="model_invocation"), "ERR_TASK_EXECUTION"),
        (TelemetryError("bad event", component="TelemetryBuffer"), "ERR_TELEMETRY"),
    ]
    codes = set()
    for exc, expected_code in cases:
        assert isinstance(exc, PromptAutomationError)
        assert exc.error_code == expected_code
        assert exc.remediation
        codes.add(exc.error_code)
    assert len(codes) == len(cases)


def test_classify_inference_exception_masks_secrets() -> None:
    """Verifies raw provider exceptions mask leaked API keys before surfacing."""
    leaked = RuntimeError("401 Unauthorized using AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234567")
    classified = _classify_inference_exception(leaked)
    assert isinstance(classified, ConfigurationError)
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234567" not in str(classified)
    assert "[MASKED_GOOGLE_API_KEY]" in str(classified)


def test_classify_validation_and_timeout_errors() -> None:
    """Verifies ValidationError maps to StructuredParsingError and TimeoutError to ModelTimeoutError."""
    class _Dummy(BaseModel):
        count: int = Field(...)

    with pytest.raises(ValidationError) as exc_info:
        _Dummy(count="not_an_int")  # type: ignore[arg-type]

    parsed_err = _classify_inference_exception(exc_info.value)
    assert isinstance(parsed_err, StructuredParsingError)
    assert parsed_err.error_code == "ERR_STRUCTURED_PARSING"
    assert len(parsed_err.validation_errors) == 1

    timeout_err = _classify_inference_exception(TimeoutError("socket timed out"))
    assert isinstance(timeout_err, ModelTimeoutError)
    assert timeout_err.error_code == "ERR_MODEL_TIMEOUT"


def test_execute_with_retry_does_not_retry_permanent_errors() -> None:
    """Verifies non-transient errors fail immediately without wasting retry attempts."""
    mock_fn = MagicMock(side_effect=SecurityViolationError("Prompt injection blocked"))
    with pytest.raises(SecurityViolationError):
        execute_with_retry(mock_fn)
    assert mock_fn.call_count == 1
