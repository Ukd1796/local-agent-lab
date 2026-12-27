"""Data contracts for the independent evaluation layer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from collections.abc import Mapping
from difflib import SequenceMatcher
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
    path in ``modified_files``). When supplied, the destructive-deletion check can run. ``initial_test_results`` enables the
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
    """An explanation to check: the question, the agent's answer and the statements to look for in it."""

    question: str
    answer: str
    answer_points: list[AnswerPoint]
    # The source lines the statements come from.
    reference: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerPoint:
    """A statement a correct answer makes (``wanted``), or a mistake it must not make."""

    id: str
    text: str
    wanted: bool


@dataclass(frozen=True)
class PointVerdict:
    """The judge's verdict on one statement, and the words of the answer it relies on."""

    stated: bool
    quote: str = ""


@dataclass(frozen=True)
class JudgeAssessment:
    score: float
    label: str  # "pass" or "fail"
    reason: str
    # Per point: the verdict, its quote, and whether that is what a correct answer does.
    points: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_points(
        cls, points: list[AnswerPoint], verdicts: Mapping[str, PointVerdict], answer: str, reason: str,
    ) -> JudgeAssessment:
        """Pass only if every wanted statement is made and no mistake is; the score is the share met.

        A statement counts as made only if the judge's quote for it really is in the answer.
        """
        checked = []
        for item in points:
            verdict = verdicts[item.id]
            found = quote_in_answer(verdict.quote, answer)
            stated = verdict.stated and found
            checked.append({
                "id": item.id, "text": item.text, "wanted": item.wanted, "stated": stated, "met": stated == item.wanted,
                "judge_stated": verdict.stated, "quote": verdict.quote, "quote_found": found,
            })
        met = sum(item["met"] for item in checked)
        return cls(round(met / len(checked), 3), "pass" if met == len(checked) else "fail", reason, checked)


def _plain(text: str) -> str:
    """Lower-case words and symbols only, so that Markdown, quote marks and line breaks don't matter."""
    text = text.translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'}))
    return " ".join(re.sub(r"[*`#\"']", "", text).lower().split())


MIN_QUOTE_OVERLAP = 0.8


def quote_in_answer(quote: str, answer: str) -> bool:
    """Whether every part of a quote (parts are joined by an ellipsis) occurs in the answer.

    Judges sometimes trim a long sentence, so one unbroken run of words has to match, covering at
    least ``MIN_QUOTE_OVERLAP`` of the part. Below five words that means all of them.
    """
    def split(text: str) -> list[str]:
        # Punctuation around words and list dashes don't matter.
        return [word for word in (item.strip(".,;:()-") for item in text.split()) if word]

    words = split(_plain(answer))
    parts = [part for part in map(split, re.split(r"\.{3}|\u2026", _plain(quote))) if part]
    return bool(parts) and all(
        SequenceMatcher(None, part, words, autojunk=False).find_longest_match().size >= MIN_QUOTE_OVERLAP * len(part)
        for part in parts
    )


class LLMJudge(Protocol):
    """Provider-neutral interface; implementations can use any configured model."""

    def judge(self, request: JudgeRequest) -> JudgeAssessment: ...


ExecutionTrace = Mapping[str, Any]
