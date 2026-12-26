"""Data contracts for the independent evaluation layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections.abc import Mapping
from typing import Any, Protocol

from local_agent_lab.task_spec import TaskSpec


@dataclass(frozen=True)
class TestExecution:
    """A test result produced outside the evaluator."""

    command: str
    passed: bool
    exit_code: int | None = None
    # Tail of combined stdout/stderr, bounded by the caller.
    output: str | None = None
    # Parsed from the full output before truncation (see summarize_test_output).
    tests_run: int | None = None
    failed_tests: list[str] = field(default_factory=list)


@dataclass
class FinalEnvironment:
    """Caller-supplied snapshot of relevant state after the agent run.

    ``initial_files`` is the pre-run content of the workspace (at least of every
    path in ``modified_files``). When supplied, the semantic judge receives
    unified diffs of the modified files instead of their full final content, and
    the destructive-deletion check can run. ``initial_test_results`` enables the
    test-count check.
    """

    modified_files: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    initial_files: dict[str, str] = field(default_factory=dict)
    test_results: list[TestExecution] = field(default_factory=list)
    # The same test commands run on the workspace before the agent started.
    initial_test_results: list[TestExecution] = field(default_factory=list)
    behavior_results: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    name: str
    status: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComponentResult:
    status: str
    checks: list[CheckResult] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeMetrics:
    total_execution_time_ms: float | None = None
    model_calls: int = 0
    tool_calls: int = 0
    failed_tool_calls: int = 0
    retries: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model_latency_ms: float | None = None
    tool_latency_ms: float | None = None
    test_executions: int = 0
    test_failures: int = 0
    failure_count: int = 0


@dataclass
class EvaluationResult:
    task_id: str
    task_outcome: ComponentResult
    tool_evaluation: ComponentResult
    trajectory_evaluation: ComponentResult
    recovery_evaluation: ComponentResult
    runtime_metrics: RuntimeMetrics
    overall_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JudgeRequest:
    """Minimal structured input for an optional semantic judge."""

    task: dict[str, Any]
    question: str
    rubric: str
    trace_summary: dict[str, Any]
    environment_summary: dict[str, Any]
    # Tasks with an answer key: the statements to look for in the answer, and the source they come from.
    answer_points: list[AnswerPoint] = field(default_factory=list)
    reference: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerPoint:
    """A statement a correct answer makes (``wanted``), or a mistake it must not make."""

    id: str
    text: str
    wanted: bool


@dataclass(frozen=True)
class JudgeAssessment:
    score: float | None
    label: str
    reason: str
    # With an answer key: per point, whether the answer states it and whether that is right.
    points: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_points(cls, points: list[AnswerPoint], stated: Mapping[str, bool], reason: str) -> JudgeAssessment:
        """Pass only if every wanted statement is made and no mistake is; the score is the share met."""
        checked = [
            {"id": item.id, "text": item.text, "wanted": item.wanted, "stated": stated[item.id],
             "met": stated[item.id] == item.wanted}
            for item in points
        ]
        met = sum(item["met"] for item in checked)
        return cls(round(met / len(checked), 3), "pass" if met == len(checked) else "fail", reason, checked)


class LLMJudge(Protocol):
    """Provider-neutral interface; implementations can use any configured model."""

    def judge(self, request: JudgeRequest) -> JudgeAssessment: ...


ExecutionTrace = Mapping[str, Any]
