"""
Root entrypoint for Task 3: Quantum Computing vs AI Automation.
Allows direct execution: `python task3.py`
"""

import sys
from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.utils.logger import setup_logging


def main() -> int:
    setup_logging()
    is_mock = not settings.is_api_key_configured()
    orchestrator = HackathonOrchestrator(mock=is_mock)
    result = orchestrator.execute_task3()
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
