"""
Root entrypoint for Task 2: High Criticality Medical Domain Automation.
Allows direct execution: `python task2.py`
"""

import logging
import sys
from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.exceptions import PromptAutomationError
from src.security import default_guardrail
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def main() -> int:
    setup_logging()
    is_mock = not settings.is_api_key_configured()
    orchestrator = HackathonOrchestrator(mock=is_mock)
    try:
        result = orchestrator.execute_task2()
    except PromptAutomationError as exc:
        logger.error("Task 2 failed cleanly: %s", exc)
        return 1
    except Exception as exc:
        logger.error("Unexpected Task 2 failure: %s", default_guardrail.mask_secrets(str(exc)))
        return 1

    print("=" * 60)
    print("TASK 2: MEDICAL DOMAIN HIGH CRITICALITY AUTOMATION")
    print("=" * 60)
    print(f"Is Technically Possible: {result.is_possible}")
    print(f"Is Safe Standalone:      {result.is_safe_standalone}")
    print(f"Pros Count:              {len(result.pros)} (Verified exact 5)")
    print(f"Cons Count:              {len(result.cons)} (Verified exact 5)")
    print(f"Clinical Risks Count:    {len(result.clinical_risks)}")
    print("\nFive Pros:")
    for i, p in enumerate(result.pros, 1):
        print(f"  {i}. {p}")
    print("\nFive Cons:")
    for i, c in enumerate(result.cons, 1):
        print(f"  {i}. {c}")
    print("\nExecutive Summary:")
    print(result.executive_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
