"""Data contracts for the independent evaluation layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Protocol

from qwen_agent.task_spec import TaskSpec


@dataclass(frozen=True)
class TestExecution:
    """A test result produced outside the evaluator."""

    command: str
    passed: bool
    exit_code: int | None = None


@dataclass
class FinalEnvironment:
    """Caller-supplied snapshot of relevant state after the agent run."""

    modified_files: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    test_results: list[TestExecution] = field(default_factory=list)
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


@dataclass(frozen=True)
class JudgeAssessment:
    score: float | None
    label: str
    reason: str


class LLMJudge(Protocol):
    """Provider-neutral interface; implementations can use any configured model."""

    def judge(self, request: JudgeRequest) -> JudgeAssessment: ...


ExecutionTrace = Mapping[str, Any]
