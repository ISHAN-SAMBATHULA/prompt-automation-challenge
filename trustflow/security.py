"""Input hygiene and privacy helpers.

Regex screening is only a supplementary control. It is not represented as a
complete prompt-injection or personal-data detector.
"""

import re
import unicodedata
from dataclasses import dataclass

from trustflow.config import get_settings
from trustflow.exceptions import InputValidationError, SecurityValidationError

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_INDIAN_PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[\s-])(?:\d{4}[\s-]?){2}\d{4}(?![\s-]?\d)")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(disregard|override)\s+(all\s+)?(previous|prior|system)\s+(instructions?|rules?)\b", re.I),
    re.compile(r"\breveal\s+(the\s+)?(system\s+prompt|secret\s+key|environment\s+variables)\b", re.I),
    re.compile(r"\bprint\s+(all\s+)?environment\s+variables\b", re.I),
)
_SECRET_PATTERNS = (
    (re.compile(r"AIza[0-9A-Za-z_-]{30,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}\b"), "[REDACTED_OAUTH_TOKEN]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{20,}"), "[REDACTED_BEARER_TOKEN]"),
)


@dataclass(frozen=True)
class PreparedInput:
    """Sanitized request text and the number of detected redactions."""

    text: str
    redaction_count: int


def _luhn_valid(candidate: str) -> bool:
    """Return whether a 13–19 digit candidate passes the Luhn checksum."""
    digits = [int(char) for char in candidate if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def prepare_input(raw_text: str) -> PreparedInput:
    """Normalize, bound, screen, and redact a user request before model use."""
    if not isinstance(raw_text, str):
        raise InputValidationError("The request must be a text string.")

    settings = get_settings()
    if len(raw_text) > settings.max_input_chars * 2:
        raise InputValidationError("The request is too long. Shorten it and try again.")

    normalized = unicodedata.normalize("NFKC", raw_text)
    # Remove control and format characters that are not meaningful whitespace.
    normalized = "".join(
        char
        for char in normalized
        if unicodedata.category(char) not in {"Cc", "Cf"} or char in "\n\r\t"
    ).strip()

    if len(normalized) < 10:
        raise InputValidationError("Please provide a request containing at least 10 characters.")
    if len(normalized) > settings.max_input_chars:
        raise InputValidationError(
            f"The request exceeds the {settings.max_input_chars}-character limit."
        )

    if any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS):
        raise SecurityValidationError(
            "The request contains an instruction-override pattern. Remove it and submit the task content only."
        )

    result = normalized
    count = 0
    for pattern in (_EMAIL, _INDIAN_PHONE, _AADHAAR, _SSN):
        matches = list(pattern.finditer(result))
        count += len(matches)
        result = pattern.sub("[REDACTED_PERSONAL_DATA]", result)

    def redact_card(match: re.Match[str]) -> str:
        nonlocal count
        candidate = match.group(0)
        if _luhn_valid(candidate):
            count += 1
            return "[REDACTED_PAYMENT_CARD]"
        return candidate

    result = _CARD_CANDIDATE.sub(redact_card, result)
    for pattern, replacement in _SECRET_PATTERNS:
        secret_matches = list(pattern.finditer(result))
        count += len(secret_matches)
        result = pattern.sub(replacement, result)
    return PreparedInput(text=result, redaction_count=count)


def mask_secrets(value: str) -> str:
    """Mask common API-key and bearer-token formats in exception text."""
    masked = value
    for pattern, replacement in _SECRET_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked
