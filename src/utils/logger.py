"""
Structured Logging Configuration.
Integrates rich console output with secure formatting.
"""

import sys
import logging
from typing import Optional, List
from src.config import settings

try:
    from rich.logging import RichHandler
    from rich.console import Console
    console: Optional[Console] = Console()
    HAS_RICH = True
except ImportError:
    console = None
    HAS_RICH = False


def setup_logging() -> None:
    """Configures root logger with clean formatting and level from settings."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    handlers: List[logging.Handler] = []
    if HAS_RICH and settings.enable_rich_console and console is not None:
        handlers.append(
            RichHandler(
                console=console,
                rich_tracebacks=True,
                show_time=True,
                show_path=False,
            )
        )
    else:
        standard_handler = logging.StreamHandler(sys.stdout)
        standard_handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s")
        )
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
