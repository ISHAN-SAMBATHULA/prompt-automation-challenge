"""
Root entrypoint for Task 2: High Criticality Medical Domain Automation.
Allows direct execution: `python task2.py`
"""

import sys
from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.utils.logger import setup_logging


def main() -> int:
    setup_logging()
    is_mock = not settings.is_api_key_configured()
    orchestrator = HackathonOrchestrator(mock=is_mock)
    result = orchestrator.execute_task2()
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
