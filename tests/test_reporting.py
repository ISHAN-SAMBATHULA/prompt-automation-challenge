"""Tests for Markdown rendering and atomic JSON report export."""

import json

from trustflow.reporting import render_markdown, save_report
from trustflow.workflow import run_workflow


def test_markdown_report_includes_policy_and_safety_boundary():
    result = run_workflow(2)
    report = render_markdown(result)
    assert "Policy decision" in report
    assert "Execution time:" in report
    assert "Five" not in report
    assert "not personal medical advice" in report
    assert "External action executed: **False**" in report


def test_json_report_is_saved_and_parseable(tmp_path):
    result = run_workflow(1)
    path = save_report(result, tmp_path)
    assert path.exists()
    assert path.suffix == ".json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["task_id"] == 1
    assert payload["external_action_executed"] is False
