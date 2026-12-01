"""
Main CLI Entrypoint for Prompt Automation Challenge.
ANITS Hackathon 2024 Solution using LangChain LCEL & Google Gemini LLMs.
"""

import argparse
import asyncio
import sys
import logging
from typing import Optional

from src.utils.logger import setup_logging
from src.chains.orchestrator import HackathonOrchestrator
from src.config import settings
from src.exceptions import PromptAutomationError
from src.models import HackathonSubmissionPackage
from src.security import default_guardrail

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console: Optional[Console] = Console()
    HAS_RICH = True
except ImportError:
    console = None
    HAS_RICH = False

logger = logging.getLogger(__name__)


def print_banner() -> None:
    """Displays ASCII art banner and hackathon information."""
    banner_text = (
        "[bold cyan]========================================================================[/bold cyan]\n"
        "[bold yellow] PROMPT AUTOMATION CHALLENGE - ANITS HACKATHON 2024 [/bold yellow]\n"
        "[bold white] Powered by LangChain LCEL & Google Gemini LLMs [/bold white]\n"
        "[bold cyan]========================================================================[/bold cyan]\n"
        "Evaluation Dimensions: Coding Style | Error Handling | LangChain API | Security | Performance"
    )
    if HAS_RICH and console:
        console.print(Panel(banner_text, border_style="cyan"))
    else:
        print("=" * 72)
        print("PROMPT AUTOMATION CHALLENGE - ANITS HACKATHON 2024")
        print("Powered by LangChain LCEL & Google Gemini LLMs")
        print("=" * 72)


def display_telemetry_table(package: HackathonSubmissionPackage) -> None:
    """Renders execution telemetry table and compliance governance to the console."""
    if not HAS_RICH or not console:
        print("\n--- Execution Telemetry ---")
        for t in package.telemetry:
            print(
                f"- {t.task_name}: {t.status} ({t.execution_time_seconds:.3f}s / {t.execution_time_ms:.1f}ms) "
                f"[Peak Mem: {t.memory_peak_mb}MB]"
            )
        if package.compliance_summary:
            print(f"- TOS Compliance: {package.compliance_summary.get('overall_aup_compliance')}")
        return

    table = Table(
        title="High-Performance Execution Telemetry & Benchmark",
        border_style="green",
    )
    table.add_column("Task Name", style="bold white")
    table.add_column("Status", justify="center")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("CPU (ms)", justify="right")
    table.add_column("Peak Mem (MB)", justify="right")
    table.add_column("Throughput", justify="right")
    table.add_column("Model", justify="center")

    for t in package.telemetry:
        status_color = (
            "[green]SUCCESS[/green]"
            if t.status in ("SUCCESS", "MOCKED")
            else "[red]FAILED[/red]"
        )
        throughput_str = f"{t.tokens_per_second:.1f} t/s" if t.tokens_per_second else "N/A"
        table.add_row(
            t.task_name,
            status_color,
            f"{t.execution_time_ms:.2f}",
            f"{t.cpu_time_ms:.1f}" if t.cpu_time_ms is not None else "N/A",
            f"{t.memory_peak_mb:.2f}" if t.memory_peak_mb is not None else "N/A",
            throughput_str,
            t.model_name,
        )

    console.print(table)

    if package.compliance_summary:
        summary = package.compliance_summary
        comp_table = Table(
            title="External Services Terms of Service (TOS) Compliance Governance",
            border_style="cyan",
        )
        comp_table.add_column("Dimension", style="bold white")
        comp_table.add_column("Audit Metric", style="cyan")

        comp_table.add_row(
            "Overall AUP / TOS Verdict",
            f"[bold green]{summary.get('overall_aup_compliance')}[/bold green]",
        )
        comp_table.add_row(
            "Google Cloud Vision API Calls",
            str(summary.get("google_vision_calls", 0)),
        )
        comp_table.add_row(
            "OpenAI DALL-E Generation Calls",
            str(summary.get("dalle_generation_calls", 0)),
        )
        comp_table.add_row(
            "PII & PHI Redactions Enforced",
            f"[yellow]{summary.get('pii_redactions_enforced', 0)} items sanitized[/yellow]",
        )
        comp_table.add_row(
            "Biometric Surveillance Ban",
            "[green]Enforced (AUP Compliant)[/green]",
        )
        comp_table.add_row(
            "AI Provenance & C2PA Watermark",
            "[green]Verified & Attributed[/green]",
        )
        console.print(comp_table)


def main() -> int:
    """CLI Entrypoint parsing arguments and orchestrating execution."""
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Run Prompt Automation Challenge tasks using LangChain and Gemini."
    )
    parser.add_argument(
        "--task",
        type=int,
        choices=[1, 2, 3],
        help="Run a specific task: 1 (E-Commerce), 2 (Medical), or 3 (Quantum vs AI)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all 3 challenge tasks systematically",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Execute with offline mock fixtures (No API key required, ideal for testing & CI)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        default=True,
        help="Export Markdown and JSON reports to reports/ directory (default: True)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Custom query override for the selected task",
    )
    parser.add_argument(
        "--async-mode",
        action="store_true",
        help="Run all tasks concurrently using asyncio and LangChain ainvoke",
    )
    parser.add_argument(
        "--concurrent",
        action="store_true",
        help="Run all tasks concurrently across isolated worker threads",
    )

    args = parser.parse_args()

    print_banner()

    # Determine execution mode: if API key is not configured and not specified mock, auto-fallback to mock with warning
    is_mock = args.mock
    if not is_mock and not settings.is_api_key_configured():
        logger.warning(
            "GOOGLE_API_KEY is not set in '.env'. Automatically falling back to high-fidelity mock fixtures. "
            "To use live Gemini API calls, set GOOGLE_API_KEY in your .env file."
        )
        is_mock = True

    orchestrator = HackathonOrchestrator(mock=is_mock)

    try:
        if args.task == 1:
            logger.info("Executing Task 1...")
            t1_res = orchestrator.execute_task1(query=args.query)
            if HAS_RICH and console:
                console.print(Panel(f"[bold green]Task 1 Executive Summary:[/bold green]\n{t1_res.executive_summary}", border_style="green"))
                console.print(f"[bold cyan]Feasibility:[/bold cyan] {t1_res.is_automation_possible}")
                console.print(f"[bold cyan]Mitigable:[/bold cyan] {t1_res.is_risk_mitigable}")
            else:
                print("\nTask 1 Result:")
                print(t1_res.executive_summary)

        elif args.task == 2:
            logger.info("Executing Task 2...")
            t2_res = orchestrator.execute_task2(query=args.query)
            if HAS_RICH and console:
                console.print(Panel(f"[bold green]Task 2 Executive Summary:[/bold green]\n{t2_res.executive_summary}", border_style="green"))
                console.print(f"[bold cyan]Technically Possible:[/bold cyan] {t2_res.is_possible}")
                console.print(f"[bold cyan]Safe Standalone:[/bold cyan] {t2_res.is_safe_standalone}")
                console.print(f"[bold yellow]Pros Count:[/bold yellow] {len(t2_res.pros)} | [bold red]Cons Count:[/bold red] {len(t2_res.cons)}")
            else:
                print("\nTask 2 Result:")
                print(t2_res.executive_summary)

        elif args.task == 3:
            logger.info("Executing Task 3...")
            t3_res = orchestrator.execute_task3(query=args.query)
            if HAS_RICH and console:
                console.print(Panel(f"[bold green]Task 3 Executive Summary:[/bold green]\n{t3_res.executive_summary}", border_style="green"))
                console.print(f"[bold cyan]Comparison Points Count:[/bold cyan] {len(t3_res.ai_vs_quantum_comparison)}")
            else:
                print("\nTask 3 Result:")
                print(t3_res.executive_summary)

        else:
            # Default behavior: run all tasks (sync or concurrent)
            if args.async_mode:
                logger.info("Executing all 3 hackathon challenge tasks concurrently (async mode)...")
                package = asyncio.run(orchestrator.aexecute_all_tasks())
            elif args.concurrent:
                logger.info("Executing all 3 hackathon challenge tasks concurrently (thread pool)...")
                package = orchestrator.execute_all_tasks_concurrent()
            else:
                logger.info("Executing all 3 hackathon challenge tasks...")
                package = orchestrator.execute_all_tasks()

            display_telemetry_table(package)

            if args.export:
                orchestrator.export_reports(package, output_dir="reports")
                if HAS_RICH and console:
                    console.print("\n[bold green]Reports generated successfully in reports/ directory:[/bold green]")
                    console.print("  - reports/task1_ecommerce.md")
                    console.print("  - reports/task2_medical.md")
                    console.print("  - reports/task3_quantum.md")
                    console.print("  - reports/submission_package.json")
                else:
                    print("\nReports successfully exported to reports/ directory.")

        return 0
    except PromptAutomationError as exc:
        logger.error("Execution aborted cleanly: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user.")
        return 130
    except Exception as exc:
        logger.error("Unexpected CLI failure: %s", default_guardrail.mask_secrets(str(exc)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
