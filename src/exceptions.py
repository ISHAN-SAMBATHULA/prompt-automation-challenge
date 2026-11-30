"""
Custom Exception Hierarchy for Prompt Automation Challenge.
Provides granular error classification to satisfy rigorous evaluation criteria.
"""

from typing import Optional, Any, Dict


class PromptAutomationError(Exception):
    """Base exception for all errors in the prompt automation system."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert error to structured dictionary for logging and API reporting."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(PromptAutomationError):
    """Raised when environment variables or application configuration are invalid."""
    pass


class SecurityViolationError(PromptAutomationError):
    """
    Raised when input fails safety inspection, prompt injection detection,
    or potential secret exfiltration guardrails.
    """
    pass


class ModelInferenceError(PromptAutomationError):
    """Raised when Google Gemini API fails to generate a response."""
    pass


class RateLimitExceededError(ModelInferenceError):
    """Raised when API quotas or rate limits (HTTP 429 / RESOURCE_EXHAUSTED) are hit."""
    pass


class ComplianceViolationError(PromptAutomationError):
    """Raised when an external service invocation violates Terms of Service or policies."""
    pass


class AupViolationError(ComplianceViolationError):
    """Raised when Google Cloud AUP or OpenAI Content Policy is violated."""
    pass


class StructuredParsingError(PromptAutomationError):
    """Raised when the LLM response cannot be parsed or validated against the Pydantic schema."""
    pass


class TaskExecutionError(PromptAutomationError):
    """Raised when an individual task execution pipeline fails unrecoverably."""
    pass
