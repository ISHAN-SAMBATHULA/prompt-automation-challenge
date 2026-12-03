"""Command-line entry point for TrustFlow prompt automation."""

import argparse
import logging
import sys
from pathlib import Path

from trustflow.config import get_settings
from trustflow.exceptions import TrustFlowError
from trustflow.prompts import DEFAULT_QUERIES
from trustflow.reporting import render_markdown, save_report
from trustflow.workflow import run_workflow


def parse_args() -> argparse.Namespace:
    """Parse supported command-line options."""
    parser = argparse.ArgumentParser(
        description="Risk-gated prompt automation using Gemini, LangChain LCEL, and Pydantic."
    )
    parser.add_argument("--task", type=int, choices=(1, 2, 3), help="Run one challenge task; default runs all.")
    parser.add_argument("--query", type=str, help="Optional replacement request for the selected task.")
    parser.add_argument(
        "--mode",
        choices=("demo", "gemini"),
        default=None,
        help="Use deterministic offline output or Gemini. Default follows USE_DEMO_MODE.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Report output directory.")
    return parser.parse_args()


def main() -> int:
    """Execute requested task(s), print reports, and return a process exit code."""
    args = parse_args()
    settings = get_settings()
    if args.mode is not None:
        settings.demo_mode = args.mode == "demo"

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    task_ids = [args.task] if args.task else [1, 2, 3]
    if args.query and len(task_ids) != 1:
        print("ERROR: --query can only be used together with --task.", file=sys.stderr)
        return 2

    try:
        for task_id in task_ids:
            query = args.query if args.query is not None else DEFAULT_QUERIES[task_id]
            result = run_workflow(task_id, query)
            print(render_markdown(result))
            report_path = save_report(result, args.output_dir)
            print(f"\nJSON report saved: {report_path}\n")
    except TrustFlowError as exc:
        logging.getLogger(__name__).error("Task failed safely: %s", exc)
        return 1
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).error("Invalid input or output operation: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
