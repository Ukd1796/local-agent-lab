"""Load TaskSpecs, stored run/session traces, and environment snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from local_agent_lab.task_spec import TaskSpec

from .models import ExecutionTrace, FinalEnvironment, TestExecution


def _read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def load_task_spec(path: str | Path) -> TaskSpec:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("TaskSpec JSON must be an object")
    try:
        return TaskSpec(**payload)
    except TypeError as exc:
        raise ValueError(f"Invalid TaskSpec JSON: {exc}") from exc


def load_execution_trace(path: str | Path, *, turn: int = 1) -> ExecutionTrace:
    """Load one run trace or select a 1-based turn from a saved session trace."""
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("Execution trace JSON must be an object")
    turns = payload.get("turns")
    if turns is None:
        return payload
    if not isinstance(turns, list):
        raise ValueError("Session trace 'turns' must be a list")
    if turn < 1 or turn > len(turns):
        raise ValueError(f"Trace turn must be between 1 and {len(turns)}")
    selected = turns[turn - 1]
    if not isinstance(selected, dict):
        raise ValueError(f"Trace turn {turn} must be an object")
    return selected


def load_environment(path: str | Path) -> FinalEnvironment:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("Final environment JSON must be an object")
    tests = payload.get("test_results", [])
    initial_tests = payload.get("initial_test_results", [])
    if not isinstance(tests, list) or not isinstance(initial_tests, list):
        raise ValueError("Final environment test_results and initial_test_results must be lists")
    try:
        return FinalEnvironment(
            modified_files=payload.get("modified_files", []),
            files=payload.get("files", {}),
            initial_files=payload.get("initial_files", {}),
            test_results=[TestExecution(**item) for item in tests],
            initial_test_results=[TestExecution(**item) for item in initial_tests],
            behavior_results=payload.get("behavior_results", {}),
            metadata=payload.get("metadata", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid final environment JSON: {exc}") from exc
