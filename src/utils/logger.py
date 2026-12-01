"""
Structured Logging Configuration.
Integrates rich console output with automatic credential/secret masking on all log records.
"""

import sys
import logging
from typing import Optional, List
from src.config import settings
from src.security import default_guardrail

try:
    from rich.logging import RichHandler
    from rich.console import Console
    console: Optional[Console] = Console()
    HAS_RICH = True
except ImportError:
    console = None
    HAS_RICH = False


class SecretMaskingFilter(logging.Filter):
    """Logging filter that redacts API keys, bearer tokens, and secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = default_guardrail.mask_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    default_guardrail.mask_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: default_guardrail.mask_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def setup_logging() -> None:
    """Configures root logger with clean formatting, level from settings, and secret masking."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    secret_filter = SecretMaskingFilter()

    handlers: List[logging.Handler] = []
    if HAS_RICH and settings.enable_rich_console and console is not None:
        rich_handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            show_time=True,
            show_path=False,
        )
        rich_handler.addFilter(secret_filter)
        handlers.append(rich_handler)
    else:
        standard_handler = logging.StreamHandler(sys.stdout)
        standard_handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s")
        )
        standard_handler.addFilter(secret_filter)
        handlers.append(standard_handler)

    logging.basicConfig(
        level=log_level,
        handlers=handlers,
        force=True,
    )

    # Silence noisy third-party loggers
    logging.getLogger("google").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.INFO)
