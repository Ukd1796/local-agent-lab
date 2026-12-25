"""The suite interface: where tasks come from, how their workspace is made and how they are scored.

The experiment runner only talks to this interface. A suite of tasks written as folders
(``FolderSuite``) is one implementation; an adapter for an existing benchmark would be another,
using that benchmark's own data and scorer. Our evaluator (tool use, trajectory, recovery) runs
on every suite's traces, via ``task_spec``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..task_spec import TaskSpec


class SuiteError(ValueError):
    """A suite or task that cannot be loaded, or a request for an unknown task or set."""


@dataclass(frozen=True)
class SuiteTask:
    """One task, in the form the runner needs. ``data`` keeps the suite-specific details."""

    id: str
    type: str
    instruction: str
    context: str = ""
    difficulty: str = ""
    edits: bool = False  # Whether success requires changing files.
    data: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def prompt(self) -> str:
        """The message the agent receives."""
        return self.instruction + (f"\n\nRepository context: {self.context}" if self.context else "")


@dataclass
class CheckOutcome:
    name: str
    passed: bool
    details: str = ""


@dataclass
class SuiteScore:
    """The suite's own verdict on a finished task. ``passed`` is None when the suite has no checks for it."""

    passed: bool | None
    checks: list[CheckOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": [check.__dict__ for check in self.checks]}


@dataclass
class ValidationIssue:
    task: str | None
    message: str


class Suite(ABC):
    """A set of tasks. Subclasses set ``kind`` and implement the abstract methods."""

    kind: str
    name: str
    description: str = ""

    @abstractmethod
    def tasks(self) -> list[SuiteTask]:
        """Every task, in the suite's order."""

    def sets(self) -> dict[str, list[str]]:
        """Named groups of task IDs, such as a quick ``smoke`` set."""
        return {}

    def default_set(self) -> str | None:
        return None

    def task(self, task_id: str) -> SuiteTask:
        for task in self.tasks():
            if task.id == task_id:
                return task
        raise SuiteError(f"Unknown task {task_id!r} in suite {self.name}. Known: {', '.join(t.id for t in self.tasks())}")

    def select(self, selection: str | None) -> list[SuiteTask]:
        """Tasks for a command-line selection: a set name, comma-separated task IDs, a number N (the first N
        tasks), "all", or the default set."""
        selection = (selection or self.default_set() or "all").strip()
        if selection == "all":
            return self.tasks()
        if selection.isdigit():
            count = int(selection)
            if not 1 <= count <= len(self.tasks()):
                raise SuiteError(f"Choose between 1 and {len(self.tasks())} tasks")
            return self.tasks()[:count]
        if selection in self.sets():
            return [self.task(task_id) for task_id in self.sets()[selection]]
        return [self.task(part.strip()) for part in selection.split(",") if part.strip()]

    @abstractmethod
    def prepare(self, task: SuiteTask, directory: Path) -> Path:
        """Create the task's starting workspace inside ``directory`` and return its root."""

    def test_commands(self, task: SuiteTask) -> list[str]:
        """Commands the runner executes before and after the agent (the suite's regular tests)."""
        return []

    @abstractmethod
    def score(self, task: SuiteTask, workspace: Path) -> SuiteScore:
        """The suite's own verdict on the workspace after the agent finished."""

    @abstractmethod
    def task_spec(self, task: SuiteTask) -> TaskSpec:
        """The task in the evaluator's terms (expected files, evidence, tools)."""

    def describe(self) -> dict[str, Any]:
        """Provenance: what exactly was run."""
        return {"name": self.name, "kind": self.kind}

    def validate(self, task_ids: list[str] | None = None) -> list[ValidationIssue]:
        """Check that tasks are well formed and solvable. Not every kind of suite can."""
        raise SuiteError(f"Suites of kind {self.kind!r} cannot be validated")
