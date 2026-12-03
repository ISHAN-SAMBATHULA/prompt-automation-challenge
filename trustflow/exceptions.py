"""Application exceptions with safe, user-facing messages."""


class TrustFlowError(Exception):
    """Base class for expected application failures."""


class InputValidationError(TrustFlowError):
    """Raised when a request is invalid or exceeds configured limits."""


class SecurityValidationError(TrustFlowError):
    """Raised when an input contains a high-confidence instruction-override attempt."""


class ConfigurationError(TrustFlowError):
    """Raised when Gemini mode is requested without valid configuration."""


class ModelInvocationError(TrustFlowError):
    """Raised when the model fails or returns output that violates its schema."""


class ReportExportError(TrustFlowError):
    """Raised when an analysis report cannot be saved safely."""
