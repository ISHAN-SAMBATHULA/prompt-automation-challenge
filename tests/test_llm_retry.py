"""Unit tests for the retry classifier used by the Gemini adapter."""

from trustflow.llm import _is_retryable


class RateLimitError(Exception):
    status_code = 429


class AuthError(Exception):
    status_code = 401


def test_transient_errors_are_retryable():
    assert _is_retryable(TimeoutError("request timeout")) is True
    assert _is_retryable(ConnectionError("connection reset")) is True
    assert _is_retryable(RateLimitError("quota")) is True


def test_auth_and_validation_errors_are_not_retryable():
    assert _is_retryable(AuthError("bad key")) is False
    assert _is_retryable(ValueError("schema mismatch")) is False
