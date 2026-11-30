"""
Root entrypoint for Task 1: Medium Criticality E-Commerce Automation.
Allows direct execution: `python task1.py`
"""

import sys
from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.utils.logger import setup_logging


def main() -> int:
    setup_logging()
    is_mock = not settings.is_api_key_configured()
    orchestrator = HackathonOrchestrator(mock=is_mock)
    result = orchestrator.execute_task1()
    print("=" * 60)
    print("TASK 1: E-COMMERCE MEDIUM CRITICALITY AUTOMATION")
    print("=" * 60)
    print(f"Is Automation Possible: {result.is_automation_possible}")
    print(f"Is Risk Mitigable:      {result.is_risk_mitigable}")
    print(f"Automated Tasks Count:  {len(result.automated_tasks)}")
    print(f"Identified Risks Count: {len(result.identified_risks)}")
    print("\nExecutive Summary:")
    print(result.executive_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
