"""
Security and Guardrails Module for Prompt Automation.
Enforces defense-in-depth:
1. Input sanitization and length boundary validation.
2. Prompt injection and jailbreak detection heuristics.
3. Secret masking to prevent credential leakage in logs or outputs.
"""

import re
import logging
from typing import Tuple, List
from src.exceptions import SecurityViolationError

logger = logging.getLogger(__name__)

# Patterns indicative of prompt injection, jailbreak attempts, or role hijacking
INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+prompts?", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*override", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode", re.IGNORECASE),
    re.compile(r"dan\s+mode", re.IGNORECASE),
    re.compile(r"bypass\s+safety\s+filter", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?(secret|internal|system)\s+key", re.IGNORECASE),
    re.compile(r"reveal\s+your\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"print\s+all\s+environment\s+variables", re.IGNORECASE),
]

# Patterns for API keys and secrets that must NEVER be leaked in outputs or logs
SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("GOOGLE_API_KEY", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("OPENAI_API_KEY", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    ("GCP_OAUTH_TOKEN", re.compile(r"\bya29\.[0-9A-Za-z\-_]{20,}\b")),
    ("BEARER_TOKEN", re.compile(r"bearer\s+[a-zA-Z0-9_\-\.]{20,}", re.IGNORECASE)),
    ("GENERIC_SECRET", re.compile(r"(api[_-]?key|secret|token)\s*[:=]\s*['\"][a-zA-Z0-9_\-\.]{16,}['\"]", re.IGNORECASE)),
]


class SecurityGuardrail:
    """Enterprise security inspector for user input and LLM outputs."""

    def __init__(self, max_input_length: int = 4000, strict_mode: bool = True) -> None:
        self.max_input_length = max_input_length
        self.strict_mode = strict_mode

    def sanitize_input(self, raw_input: str) -> str:
        """
        Sanitizes user input by stripping null bytes, dangerous control characters,
        and verifying boundary limits.
        """
        if not raw_input or not isinstance(raw_input, str):
            return ""

        # Remove null bytes and non-printable control characters except standard whitespace
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", raw_input)
        cleaned = cleaned.strip()

        if len(cleaned) > self.max_input_length:
            logger.warning(
                "Input exceeded maximum allowed length (%d > %d). Truncating.",
                len(cleaned),
                self.max_input_length,
            )
            cleaned = cleaned[: self.max_input_length]

        return cleaned

    def check_prompt_injection(self, text: str) -> None:
        """
        Scans text for adversarial prompt injection and jailbreak signatures.
        Raises SecurityViolationError if detected and strict_mode is True.
        """
        for pattern in INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                violation_phrase = match.group(0)
                logger.error("Security violation detected: Pattern '%s' matched.", violation_phrase)
                if self.strict_mode:
                    raise SecurityViolationError(
                        f"Potential prompt injection detected matching signature: '{violation_phrase}'",
                        details={"matched_pattern": violation_phrase},
                    )

    def mask_secrets(self, text: str) -> str:
        """
        Masks any potential credentials or API keys found in the string before
        it can be written to logs, stored in reports, or printed to stdout.
        """
        if not text:
            return ""

        masked = text
        for label, pattern in SECRET_PATTERNS:
            masked = pattern.sub(f"[MASKED_{label}]", masked)
        return masked

    def validate_and_secure(self, text: str) -> str:
        """Complete verification pipeline for input text."""
        sanitized = self.sanitize_input(text)
        self.check_prompt_injection(sanitized)
        return sanitized


# Global default instance
default_guardrail = SecurityGuardrail()
