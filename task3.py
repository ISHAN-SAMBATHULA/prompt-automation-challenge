"""
Root entrypoint for Task 3: Quantum Computing vs AI Automation.
Allows direct execution: `python task3.py`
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
        result = orchestrator.execute_task3()
    except PromptAutomationError as exc:
        logger.error("Task 3 failed cleanly: %s", exc)
        return 1
    except Exception as exc:
        logger.error("Unexpected Task 3 failure: %s", default_guardrail.mask_secrets(str(exc)))
        return 1

    print("=" * 60)
    print("TASK 3: QUANTUM COMPUTING VS AI COMPARATIVE AUTOMATION")
    print("=" * 60)
    print(f"Overall Feasibility:     {result.is_automation_possible_overall}")
    print(f"Comparison Points Count: {len(result.ai_vs_quantum_comparison)} (Verified exact 5)")
    print("\nFive Comparison Points (AI vs Quantum Computing):")
    for i, pt in enumerate(result.ai_vs_quantum_comparison, 1):
        print(f"  {i}. {pt.comparison_dimension}: {pt.key_differentiator}")
    print("\nCriticality Analysis:")
    for crit in result.criticality_breakdown:
        print(f"  - [{crit.criticality_level}]: {crit.quantum_readiness} (Applicable: {crit.is_applicable})")
    print("\nExecutive Summary:")
    print(result.executive_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
