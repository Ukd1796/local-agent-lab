"""Summarise repeated runs: pass rates, time and tool calls per task and setup."""

from __future__ import annotations

from statistics import median
from typing import Any

from .parts import PARTS

PART_LABELS = {
    "fixed": "fixed", "test_added": "test added", "tests_kept": "tests kept", "tests_pass": "tests pass",
}
STATUSES = ("passed", "failed", "inconclusive", "error")


def _median(values: list[float | int | None]) -> float | None:
    known = [value for value in values if value is not None]
    return round(median(known), 1) if known else None


def _counts(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {status: sum(item["status"] == status for item in results) for status in STATUSES}
    scored = counts["passed"] + counts["failed"]
    return {
        "runs": len(results),
        **counts,
        # Errors and inconclusive runs say nothing about the setup, so they are counted but not scored.
        "pass_rate": round(counts["passed"] / scored, 3) if scored else None,
    }


def _parts(results: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per part of an edit task, in how many of the scored runs it was achieved."""
    scored = [item["parts"] for item in results if item.get("parts") and item["status"] in ("passed", "failed")]
    parts = {}
    for name in PARTS:
        values = [item[name] for item in scored if item[name] is not None]
        if values:
            parts[name] = {"yes": sum(values), "of": len(values)}
    return parts


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary of one setup's runs (one model with one profile)."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    by_repeat: dict[int, list[dict[str, Any]]] = {}
    for item in results:
        by_task.setdefault(item["task_id"], []).append(item)
        by_repeat.setdefault(item["repeat"], []).append(item)
    return {
        **_counts(results),
        "tasks": {
            task_id: {
                **_counts(items),
                "median_seconds": _median([item["agent_seconds"] for item in items]),
                "median_tool_calls": _median([item["evaluator"]["runtime_metrics"]["tool_calls"] for item in items]),
                "parts": _parts(items),
            }
            for task_id, items in by_task.items()
        },
        # The spread between repeats shows how much of a difference between setups could be noise.
        "pass_rate_by_repeat": {
            str(repeat): _counts(items)["pass_rate"] for repeat, items in sorted(by_repeat.items())
        },
    }


def _cell(row: dict[str, Any]) -> str:
    text = f"{row['passed']}/{row['passed'] + row['failed']}"
    extra = [f"{row[status]} {status}" for status in ("inconclusive", "error") if row[status]]
    return text + (f" (+{', '.join(extra)})" if extra else "")


def _parts_table(reports: list[dict[str, Any]], task_ids: list[str]) -> list[str]:
    """Edit tasks by part, because one pass or fail hides whether the fix itself was right."""
    rows = []
    for task_id in task_ids:
        found = [report["summary"]["tasks"].get(task_id, {}).get("parts") or {} for report in reports]
        for name, label in PART_LABELS.items():
            if any(name in parts for parts in found):
                cells = [f"{parts[name]['yes']}/{parts[name]['of']}" if name in parts else "-" for parts in found]
                rows.append(f"| {task_id} | {label} | " + " | ".join(cells) + " |")
    if not rows:
        return []
    return [
        "",
        "## Edit tasks by part",
        "",
        "| Task | Part | " + " | ".join(f"{item['model']} · {item['profile']['name']}" for item in reports) + " |",
        "|---" * (len(reports) + 2) + "|",
        *rows,
        "",
        "**fixed**: the hidden checks pass. **test added**: a new test exists. **tests kept**: no existing test "
        "was removed, renamed or made unreadable. **tests pass**: the whole test suite passes after the run.",
    ]


def markdown(reports: list[dict[str, Any]], task_ids: list[str]) -> str:
    """One table: a row per task, a column per setup, each cell passed/scored, time and tool calls."""
    lines = [
        "| Task | " + " | ".join(f"{item['model']} · {item['profile']['name']}" for item in reports) + " |",
        "|---" * (len(reports) + 1) + "|",
    ]
    for task_id in task_ids:
        cells = []
        for report in reports:
            row = report["summary"]["tasks"].get(task_id)
            cells.append(
                f"{_cell(row)}, {row['median_seconds']:.0f}s, {row['median_tool_calls']:g} calls" if row else "not run"
            )
        lines.append(f"| {task_id} | " + " | ".join(cells) + " |")
    lines.append("| **All tasks** | " + " | ".join(f"**{_cell(item['summary'])}**" for item in reports) + " |")
    spreads = []
    for report in reports:
        rates = [rate for rate in report["summary"]["pass_rate_by_repeat"].values() if rate is not None]
        spreads.append(f"{min(rates):.0%} to {max(rates):.0%}" if rates else "n/a")
    lines.append("| Range between repeats | " + " | ".join(spreads) + " |")
    lines += ["", "Cells show passed/scored runs, median agent time and median tool calls."]
    lines += _parts_table(reports, task_ids)
    return "\n".join(lines) + "\n"
