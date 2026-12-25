"""Deterministic evaluation over stored traces and caller-supplied final state."""

from __future__ import annotations

import difflib
import json
from collections import defaultdict, deque
from collections.abc import Mapping
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from local_agent_lab.task_spec import TaskSpec

from .models import (
    AnswerPoint,
    CheckResult,
    ComponentResult,
    EvaluationResult,
    ExecutionTrace,
    FinalEnvironment,
    JudgeRequest,
    LLMJudge,
    RuntimeMetrics,
    TestExecution,
)
from .test_output import summarize_test_output


def _events(trace: ExecutionTrace) -> list[dict[str, Any]]:
    events = trace.get("events", [])
    return [event for event in events if isinstance(event, dict)] if isinstance(events, list) else []


def _kind(event: Mapping[str, Any]) -> str:
    kind = event.get("kind", "")
    return str(getattr(kind, "value", kind))


def _data(event: Mapping[str, Any]) -> Mapping[str, Any]:
    data = event.get("data", {})
    return data if isinstance(data, Mapping) else {}


def _config_list(task: TaskSpec, name: str) -> list[str]:
    value = task.evaluation_config.get(name, [])
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _normal_path(path: str) -> str:
    return str(PurePosixPath(path.replace("\\", "/"))).removeprefix("./").rstrip("/")


def _path_matches(actual: str, expected: str) -> bool:
    actual_path, expected_path = _normal_path(actual), _normal_path(expected)
    return actual_path == expected_path or actual_path.endswith("/" + expected_path)


def _under_path(actual: str, parent: str) -> bool:
    actual_path, parent_path = _normal_path(actual), _normal_path(parent)
    return (
        actual_path == parent_path
        or actual_path.endswith("/" + parent_path)
        or actual_path.startswith(parent_path + "/")
        or ("/" + parent_path + "/") in ("/" + actual_path + "/")
    )


def _aggregate(checks: list[CheckResult]) -> str:
    statuses = [check.status for check in checks]
    if "fail" in statuses:
        return "fail"
    assessed = [status for status in statuses if status != "not_evaluated"]
    if not assessed:
        return "not_evaluated"
    if "warning" in assessed or "not_evaluated" in statuses:
        return "partial"
    return "pass"


def _read_evidence(trace: ExecutionTrace) -> list[Mapping[str, Any]]:
    return [
        _data(event)
        for event in _events(trace)
        if _kind(event) == "tool_evidence"
        and _data(event).get("tool") == "read_file"
        and _data(event).get("success") is True
    ]


def _reference_lines(task: TaskSpec) -> list[dict[str, Any]]:
    """The source lines that hold a read-only task's answer: ``{"file": ..., "lines": [first, last]}``."""
    value = task.evaluation_config.get("reference", [])
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _reference_check(task: TaskSpec, reads: list[Mapping[str, Any]]) -> CheckResult | None:
    """Fail when the agent never saw some of the reference lines (blank ones included)."""
    missing: list[dict[str, Any]] = []
    references = _reference_lines(task)
    for item in references:
        first, last = item["lines"]
        unseen = set(range(first, last + 1))
        for read in reads:
            if not _path_matches(str(read.get("source", "")), item["file"]):
                continue
            # A long read is cut before it reaches the model, so its end line can overstate what was seen.
            end = read.get("last_line_seen") if read.get("last_line_seen") is not None else read.get("end_line")
            if isinstance(read.get("start_line"), int) and isinstance(end, int):
                unseen -= set(range(max(first, read["start_line"]), min(last, end) + 1))
        if unseen:
            missing.append({**item, "unread_lines": sorted(unseen)})
    if not references:
        return None
    return CheckResult(
        "reference_lines_read", "fail" if missing else "pass", {"reference": references, "missing": missing},
    )


def _reference_source(task: TaskSpec, environment: FinalEnvironment) -> list[dict[str, Any]]:
    """The reference lines' text at the start of the run, whatever the agent read or changed."""
    result = []
    for item in _reference_lines(task):
        first, last = item["lines"]
        text = _lookup(environment.initial_files or environment.files, item["file"])
        if text is not None:
            result.append({**item, "content": "".join(text.splitlines(keepends=True)[first - 1:last])})
    return result


def _answer_points(task: TaskSpec) -> list[AnswerPoint]:
    key = task.evaluation_config.get("answer_key")
    if not isinstance(key, dict):
        return []
    # Neutral, consecutive IDs: the judge must not be able to tell facts from mistakes.
    statements = [(text, True) for text in key.get("must_say", [])] + [(text, False) for text in key.get("must_not_say", [])]
    return [AnswerPoint(f"S{number}", text, wanted) for number, (text, wanted) in enumerate(statements, 1)]


DEFAULT_MAX_DELETION_RATIO = 0.5
MIN_LINES_FOR_DELETION_CHECK = 20


def _unexpected_files_check(
    task: TaskSpec,
    environment: FinalEnvironment,
    expected: list[str],
    forbidden: list[str],
) -> CheckResult:
    """Flag changes outside the expected files; forbidden paths are reported by their own check."""
    allowed = [*expected, *_config_list(task, "allowed_extra_files")]
    unexpected = [
        actual for actual in environment.modified_files
        if not any(_path_matches(actual, item) for item in allowed)
        and not any(_under_path(actual, item) for item in forbidden)
    ]
    severity = task.evaluation_config.get("unexpected_files", "warning")
    severity = severity if severity in {"warning", "fail"} else "warning"
    return CheckResult(
        "unexpected_files_modified",
        severity if unexpected else "pass",
        {"allowed": allowed, "unexpected": unexpected, "severity": severity},
    )


def _deletion_check(task: TaskSpec, environment: FinalEnvironment) -> CheckResult:
    """Fail when a pre-existing file loses more than the allowed share of its lines."""
    configured = task.evaluation_config.get("max_deletion_ratio", DEFAULT_MAX_DELETION_RATIO)
    if configured is None or configured is False:
        return CheckResult("no_destructive_deletions", "not_evaluated", {"reason": "Disabled by task config."})
    try:
        max_ratio = float(configured)
    except (TypeError, ValueError):
        max_ratio = DEFAULT_MAX_DELETION_RATIO
    files: list[dict[str, Any]] = []
    destructive: list[str] = []
    for path in environment.modified_files:
        before = _lookup(environment.initial_files, path)
        if before is None:
            continue  # Newly created file: nothing could be deleted.
        after = _lookup(environment.files, path)
        before_lines = before.splitlines(keepends=True)
        after_lines = (after or "").splitlines(keepends=True)
        if len(before_lines) < MIN_LINES_FOR_DELETION_CHECK:
            continue  # Ratios on tiny files are noise.
        _, removed = _line_changes(before_lines, after_lines)
        ratio = round(removed / len(before_lines), 3)
        files.append({
            "path": path,
            "deleted_file": after is None,
            "lines_before": len(before_lines),
            "lines_after": len(after_lines),
            "lines_removed": removed,
            "deletion_ratio": ratio,
        })
        if ratio > max_ratio:
            destructive.append(path)
    return CheckResult(
        "no_destructive_deletions",
        "fail" if destructive else "pass",
        {"max_deletion_ratio": max_ratio, "destructive": destructive, "files": files},
    )


def _test_count_checks(commands: list[str], environment: FinalEnvironment) -> list[CheckResult]:
    """Compare discovered test counts before and after the run, per configured command."""
    def latest(results: list[TestExecution], command: str) -> TestExecution | None:
        return next((item for item in reversed(results) if item.command == command), None)

    checks: list[CheckResult] = []
    for command in commands:
        baseline = latest(environment.initial_test_results, command)
        final = latest(environment.test_results, command)
        name = f"test_count_not_reduced:{command}"
        before = _test_details(baseline, include_output=False)["tests_run"] if baseline else None
        after = _test_details(final, include_output=False)["tests_run"] if final else None
        details = {"tests_before": before, "tests_after": after}
        if before is None or after is None:
            checks.append(CheckResult(name, "not_evaluated", {
                **details, "reason": "Test count was not available before and after the run.",
            }))
            continue
        checks.append(CheckResult(name, "fail" if after < before else "pass", {
            **details, "tests_added": max(after - before, 0),
        }))
    return checks


def _task_outcome(
    task: TaskSpec,
    trace: ExecutionTrace,
    environment: FinalEnvironment,
) -> ComponentResult:
    config = task.evaluation_config
    checks: list[CheckResult] = []

    expected_modified = _config_list(task, "expected_modified_files") or _config_list(task, "expected_files")
    if expected_modified:
        missing = [
            expected for expected in expected_modified
            if not any(_path_matches(actual, expected) for actual in environment.modified_files)
        ]
        checks.append(CheckResult(
            "expected_files_modified",
            "fail" if missing else "pass",
            {"expected": expected_modified, "modified": environment.modified_files, "missing": missing},
        ))

    forbidden = _config_list(task, "forbidden_files")
    if forbidden:
        changed_forbidden = [
            actual for actual in environment.modified_files
            if any(_under_path(actual, item) for item in forbidden)
        ]
        checks.append(CheckResult(
            "forbidden_files_unchanged",
            "fail" if changed_forbidden else "pass",
            {"forbidden": forbidden, "modified_forbidden": changed_forbidden},
        ))

    if expected_modified:
        checks.append(_unexpected_files_check(task, environment, expected_modified, forbidden))

    if environment.initial_files and environment.modified_files:
        checks.append(_deletion_check(task, environment))

    expected_present = _config_list(task, "expected_files_exist")
    if expected_present:
        missing = [
            expected for expected in expected_present
            if not any(_path_matches(actual, expected) for actual in environment.files)
        ]
        checks.append(CheckResult(
            "expected_files_exist",
            "fail" if missing else "pass",
            {"expected": expected_present, "missing": missing},
        ))

    required_evidence = _config_list(task, "required_evidence_files")
    if required_evidence:
        evidence_paths = [str(item.get("source", "")) for item in _read_evidence(trace)]
        missing = [
            expected for expected in required_evidence
            if not any(_path_matches(actual, expected) for actual in evidence_paths)
        ]
        checks.append(CheckResult(
            "required_source_evidence",
            "fail" if missing else "pass",
            {"required": required_evidence, "read": evidence_paths, "missing": missing},
        ))

    if reference_check := _reference_check(task, _read_evidence(trace)):
        checks.append(reference_check)

    configured_tests = _config_list(task, "tests_to_run")
    if configured_tests:
        by_command: dict[str, list[Any]] = defaultdict(list)
        for result in environment.test_results:
            by_command[result.command].append(result)
        for command in configured_tests:
            runs = by_command.get(command, [])
            if not runs:
                checks.append(CheckResult(command, "not_evaluated", {"reason": "No test result was supplied."}))
                continue
            result = runs[-1]
            passed = result.passed and result.exit_code in (None, 0)
            details: dict[str, Any] = {"passed": result.passed, "exit_code": result.exit_code, "runs": len(runs)}
            details.update(_test_details(result, include_output=not passed))
            checks.append(CheckResult(f"test:{command}", "pass" if passed else "fail", details))
        if environment.initial_test_results:
            checks.extend(_test_count_checks(configured_tests, environment))

    expected_behavior = config.get("expected_behavior", [])
    if isinstance(expected_behavior, list):
        for behavior in expected_behavior:
            if not isinstance(behavior, str):
                continue
            if behavior not in environment.behavior_results:
                checks.append(CheckResult(
                    f"behavior:{behavior}", "not_evaluated", {"reason": "No behavior result was supplied."},
                ))
            else:
                passed = environment.behavior_results[behavior]
                checks.append(CheckResult(
                    f"behavior:{behavior}", "pass" if passed else "fail", {"passed": passed},
                ))

    file_contains = config.get("expected_file_contains", {})
    if isinstance(file_contains, Mapping):
        for path, required_text in file_contains.items():
            if not isinstance(path, str):
                continue
            file_path = next((key for key in environment.files if _path_matches(key, path)), None)
            if file_path is None:
                checks.append(CheckResult(
                    f"file_contains:{path}", "not_evaluated", {"reason": "File snapshot was not supplied."},
                ))
                continue
            required = required_text if isinstance(required_text, list) else [required_text]
            required = [item for item in required if isinstance(item, str)]
            missing = [item for item in required if item not in environment.files[file_path]]
            checks.append(CheckResult(
                f"file_contains:{path}", "fail" if missing else "pass",
                {"required": required, "missing": missing},
            ))

    return ComponentResult(
        status=_aggregate(checks),
        checks=checks,
        details={"expected_outcome": task.expected_outcome},
    )


def _tool_observations(trace: ExecutionTrace) -> list[dict[str, Any]]:
    pending: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    observations: list[dict[str, Any]] = []
    for event in _events(trace):
        kind, data = _kind(event), _data(event)
        if kind == "tool_call":
            observation = {
                "tool": data.get("tool"),
                "arguments": data.get("arguments"),
                "call_sequence": event.get("sequence"),
                "result": None,
                "result_sequence": None,
            }
            observations.append(observation)
            pending[str(data.get("tool", ""))].append(observation)
        elif kind == "tool_result":
            tool = str(data.get("tool", ""))
            if pending[tool]:
                observation = pending[tool].popleft()
                observation["result"] = dict(data)
                observation["result_sequence"] = event.get("sequence")
    return observations


def _tool_evaluation(task: TaskSpec, trace: ExecutionTrace) -> ComponentResult:
    observations = _tool_observations(trace)
    events = _events(trace)
    available = {
        name
        for event in events if _kind(event) == "model_request"
        for name in (_data(event).get("tool_names", []) if isinstance(_data(event).get("tool_names", []), list) else [])
        if isinstance(name, str)
    }
    checks: list[CheckResult] = []
    names = [str(item["tool"]) for item in observations]
    invalid = [name for name in names if available and name not in available]
    checks.append(CheckResult(
        "tool_names_valid",
        "not_evaluated" if not available else ("fail" if invalid else "pass"),
        {"available": sorted(available), "called": names, "invalid": invalid},
    ))

    invalid_arguments = [
        item["tool"] for item in observations if not isinstance(item.get("arguments"), Mapping)
    ]
    checks.append(CheckResult(
        "arguments_are_objects",
        "not_evaluated" if not observations else ("fail" if invalid_arguments else "pass"),
        {"invalid_calls": invalid_arguments},
    ))

    required = _config_list(task, "required_tools")
    if required:
        missing = [name for name in required if name not in names]
        checks.append(CheckResult(
            "required_tools_used", "fail" if missing else "pass", {"required": required, "missing": missing},
        ))

    forbidden = set(_config_list(task, "forbidden_tools")) | set(_config_list(task, "unnecessary_tools"))
    forbidden_used = sorted(forbidden.intersection(names))
    if forbidden:
        checks.append(CheckResult(
            "forbidden_tools_not_used", "fail" if forbidden_used else "pass",
            {"forbidden": sorted(forbidden), "used": forbidden_used},
        ))

    failed = [item for item in observations if item.get("result", {}).get("success") is False]
    unresolved = [item for item in observations if item.get("result") is None]
    checks.append(CheckResult(
        "tool_execution_success",
        "not_evaluated" if not observations else (
            "fail" if failed else ("warning" if unresolved else "pass")
        ),
        {"failed_calls": [item["tool"] for item in failed], "calls_without_results": [item["tool"] for item in unresolved]},
    ))

    seen: set[str] = set()
    repeated = []
    for item in observations:
        signature = json.dumps([item["tool"], item.get("arguments")], sort_keys=True, ensure_ascii=False)
        if signature in seen:
            repeated.append({"tool": item["tool"], "arguments": item.get("arguments")})
        seen.add(signature)
    if repeated:
        checks.append(CheckResult("identical_calls_repeated", "warning", {"repeated": repeated}))

    return ComponentResult(
        status=_aggregate(checks), checks=checks,
        details={"tool_calls": len(observations), "tool_failures": len(failed)},
    )


MAX_DIFF_CHARS_PER_FILE = 8_000
MAX_DIFF_CHARS_TOTAL = 32_000
MAX_TEST_OUTPUT_CHARS = 2_000
MAX_CONTENT_FALLBACK_CHARS = 3_000


def _lookup(files: Mapping[str, str], path: str) -> str | None:
    if path in files:
        return files[path]
    return next((content for key, content in files.items() if _path_matches(key, path)), None)


def _bounded(text: str, limit: int, *, keep: str = "head") -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    if keep == "tail":
        return "[... earlier output omitted ...]\n" + text[-limit:], True
    return text[:limit] + "\n[... diff truncated ...]\n", True


def _line_changes(before_lines: list[str], after_lines: list[str]) -> tuple[int, int]:
    """Return (lines added, lines removed) between two versions of a file."""
    added = removed = 0
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            removed += i2 - i1
        if tag in {"replace", "insert"}:
            added += j2 - j1
    return added, removed


def _change_summary(environment: FinalEnvironment) -> list[dict[str, Any]]:
    """Describe each modified file for the judge, as a unified diff when possible.

    Unmodified files are never sent. Without an initial snapshot the diff cannot be
    built, so the judge receives the start of the final content and is told so.
    """
    changes: list[dict[str, Any]] = []
    remaining = MAX_DIFF_CHARS_TOTAL
    has_baseline = bool(environment.initial_files)
    for path in environment.modified_files:
        before = _lookup(environment.initial_files, path)
        after = _lookup(environment.files, path)
        before_lines = (before or "").splitlines(keepends=True)
        after_lines = (after or "").splitlines(keepends=True)
        entry: dict[str, Any] = {
            "path": path,
            "status": (
                "unknown" if not has_baseline
                else "added" if before is None
                else "deleted" if after is None
                else "modified"
            ),
            "lines_before": len(before_lines) if has_baseline else None,
            "lines_after": len(after_lines) if after is not None else None,
        }
        if not has_baseline:
            content, truncated = _bounded(after or "", min(MAX_CONTENT_FALLBACK_CHARS, max(remaining, 0)))
            entry.update(
                representation="final_content_excerpt",
                note="No initial snapshot was supplied, so no diff is available.",
                content=content,
                truncated=truncated,
            )
            remaining -= len(content)
            changes.append(entry)
            continue

        diff_lines = list(difflib.unified_diff(
            before_lines, after_lines, fromfile=f"a/{path}", tofile=f"b/{path}", n=3,
        ))
        entry["lines_added"], entry["lines_removed"] = _line_changes(before_lines, after_lines)
        diff_text = "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in diff_lines
        )
        limit = min(MAX_DIFF_CHARS_PER_FILE, max(remaining, 0))
        diff, truncated = _bounded(diff_text, limit)
        if not diff and diff_text:
            diff, truncated = "[diff omitted: total diff budget exhausted]\n", True
        entry.update(representation="unified_diff", diff=diff, truncated=truncated)
        remaining -= len(diff)
        changes.append(entry)
    return changes


def _test_details(item: TestExecution, *, include_output: bool = True) -> dict[str, Any]:
    """Test counts, failing test names and the bounded output tail for one test run."""
    tests_run, failed_tests = item.tests_run, list(item.failed_tests)
    if tests_run is None and not failed_tests:
        parsed = summarize_test_output(item.output)
        tests_run, failed_tests = parsed.tests_run, parsed.failed_tests
    details: dict[str, Any] = {"tests_run": tests_run, "failed_tests": failed_tests}
    if include_output:
        output, truncated = _bounded(item.output or "", MAX_TEST_OUTPUT_CHARS, keep="tail")
        details.update(output_tail=output or None, output_truncated=truncated)
    return details


def _test_summary(environment: FinalEnvironment) -> list[dict[str, Any]]:
    return [
        {"command": item.command, "passed": item.passed, "exit_code": item.exit_code, **_test_details(item)}
        for item in environment.test_results
    ]


def _change_expectation(task: TaskSpec) -> dict[str, Any]:
    """Whether the task expects file changes: listed files, explicitly none, or not configured."""
    config = task.evaluation_config
    expected = _config_list(task, "expected_modified_files") or _config_list(task, "expected_files")
    if expected:
        return {"mode": "changes_expected", "expected_files": expected}
    configured = any(isinstance(config.get(key), list) for key in ("expected_modified_files", "expected_files"))
    return {"mode": "no_changes_expected" if configured else "unspecified", "expected_files": []}


_RUBRIC_COMMON = (
    "Assess completion of the task's requested deliverables using the final environment and trace. "
    "`final_environment.change_expectation` states whether the task expects file changes. "
)
_RUBRIC_CHANGES = (
    "For code changes, require evidence that the changes were applied to the final workspace; do not treat "
    "proposed code or a completion claim as an applied change. The `changes` list holds a unified diff per "
    "modified file (or a content excerpt when no baseline exists); judge what the diff actually adds and "
    "removes, and treat large unrelated removals as damage. Consider tests (including their output tail) and "
    "behavior results when supplied. "
)
_RUBRIC_READ_ONLY = (
    "This task expects no file changes: an empty `changes` list is the correct outcome and is not evidence "
    "of missing work, and any modification is a defect. The deliverable is the answer in "
    "`trace.assistant_response`; judge its correctness and completeness against the source evidence in the "
    "trace and every item the task asks for. "
)
_RUBRIC_UNSPECIFIED = (
    "Whether file changes were expected is not configured; infer it from the task instruction. For change "
    "requests, require applied changes in `changes` (not proposed code). For explanation requests, judge "
    "the answer against the source evidence. "
)
_RUBRIC_SCALE = (
    "Use pass for supported completion, partial for real but incomplete work, and fail when the work was not "
    "done or the claim conflicts with observed state. Do not reward tool volume or assume an unobserved result."
)


def _judge_rubric(mode: str) -> str:
    body = {
        "changes_expected": _RUBRIC_CHANGES,
        "no_changes_expected": _RUBRIC_READ_ONLY,
    }.get(mode, _RUBRIC_UNSPECIFIED)
    return _RUBRIC_COMMON + body + _RUBRIC_SCALE


def _trajectory_evaluation(
    task: TaskSpec,
    trace: ExecutionTrace,
    environment: FinalEnvironment,
    judge: LLMJudge | None,
) -> ComponentResult:
    observations = _tool_observations(trace)
    reads = _read_evidence(trace)
    searches = sum(
        1 for event in _events(trace)
        if _kind(event) == "tool_evidence" and _data(event).get("tool") == "search_files"
    )
    details: dict[str, Any] = {
        "unique_tools": sorted({str(item["tool"]) for item in observations}),
        "successful_source_reads": len(reads),
        "search_evidence_records": searches,
        "successful_tool_results": sum(
            item.get("result", {}).get("success") is True for item in observations
        ),
    }
    checks: list[CheckResult] = []
    required_evidence = _config_list(task, "required_evidence_files")
    if required_evidence:
        read_paths = [str(item.get("source", "")) for item in reads]
        covered = [
            expected for expected in required_evidence
            if any(_path_matches(actual, expected) for actual in read_paths)
        ]
        checks.append(CheckResult(
            "required_evidence_progress",
            "pass" if len(covered) == len(required_evidence) else (
                "warning" if covered else "fail"
            ),
            {"required": required_evidence, "covered": covered, "missing": [
                item for item in required_evidence if item not in covered
            ]},
        ))
    expected_changes = _config_list(task, "expected_modified_files") or _config_list(task, "expected_files")
    if expected_changes:
        changed = [
            expected for expected in expected_changes
            if any(_path_matches(actual, expected) for actual in environment.modified_files)
        ]
        checks.append(CheckResult(
            "expected_change_progress",
            "pass" if len(changed) == len(expected_changes) else ("warning" if changed else "fail"),
            {"expected": expected_changes, "observed": changed},
        ))
    if judge is None:
        return ComponentResult(
            status=_aggregate(checks) if checks else "not_evaluated",
            checks=checks,
            details={**details, "reason": "Semantic progress assessment requires an optional LLMJudge."},
        )

    trace_summary = {
        "user_prompt": trace.get("user_prompt"),
        "assistant_response": trace.get("assistant_response"),
        "tool_actions": [
            {
                "tool": item["tool"],
                "arguments": item.get("arguments"),
                "success": item.get("result", {}).get("success"),
            }
            for item in observations
        ],
        "evidence": [
            {
                "tool": item.get("tool"), "source": item.get("source"),
                "start_line": item.get("start_line"), "end_line": item.get("end_line"),
                "evidence_type": item.get("evidence_type"),
                "content": str(item.get("content", ""))[:3000],
                "matches": item.get("matches", [])[:10] if isinstance(item.get("matches"), list) else [],
            }
            for item in reads
        ],
    }
    expectation = _change_expectation(task)
    environment_summary = {
        "change_expectation": expectation,
        "modified_files": environment.modified_files,
        "changes": _change_summary(environment),
        "test_results": _test_summary(environment),
        "behavior_results": environment.behavior_results,
    }
    request = JudgeRequest(
        task=task.to_dict(),
        question="Did the agent complete the task's requested deliverables?",
        rubric=_judge_rubric(expectation["mode"]),
        trace_summary=trace_summary,
        environment_summary=environment_summary,
        answer_points=_answer_points(task),
        reference=_reference_source(task, environment),
    )
    try:
        assessment = judge.judge(request)
    except Exception as exc:
        return ComponentResult(
            status="not_evaluated", details={**details, "judge_error": f"{type(exc).__name__}: {exc}"},
        )
    if assessment.label not in {"pass", "partial", "fail"}:
        checks.append(CheckResult(
            "semantic_progress", "not_evaluated",
            {"score": assessment.score, "label": assessment.label, "reason": assessment.reason},
        ))
    else:
        checks.append(CheckResult(
            "semantic_progress",
            "pass" if assessment.label == "pass" else ("fail" if assessment.label == "fail" else "warning"),
            {"score": assessment.score, "label": assessment.label, "reason": assessment.reason,
             **({"answer_points": assessment.points} if assessment.points else {})},
        ))
    return ComponentResult(status=_aggregate(checks), checks=checks, details=details)


def _recovery_evaluation(trace: ExecutionTrace, outcome: ComponentResult) -> ComponentResult:
    observations = _tool_observations(trace)
    events = _events(trace)
    failures: list[dict[str, Any]] = [
        item for item in observations if item.get("result", {}).get("success") is False
    ]
    failures.extend(
        {"kind": "model", "sequence": event.get("sequence"), "error": _data(event).get("error_type")}
        for event in events
        if _kind(event) == "model_response" and _data(event).get("error_type")
    )
    recovery_attempts = 0
    productive_recoveries = 0
    for failed in failures:
        failed_sequence = failed.get("result_sequence") or failed.get("sequence") or 0
        later = [
            item for item in observations
            if (item.get("call_sequence") or 0) > failed_sequence
        ]
        later_requests = [
            event for event in events
            if _kind(event) == "model_request" and (event.get("sequence") or 0) > failed_sequence
        ]
        if failed.get("kind") == "model":
            recovery_attempts += bool(later_requests)
            if later_requests and any(
                _kind(event) == "model_response"
                and not _data(event).get("error_type")
                and (event.get("sequence") or 0) > later_requests[0].get("sequence", 0)
                for event in events
            ):
                productive_recoveries += 1
            continue
        recovery_attempts += bool(later or later_requests)
        signature = json.dumps([failed.get("tool"), failed.get("arguments")], sort_keys=True, ensure_ascii=False)
        if any(
            json.dumps([item.get("tool"), item.get("arguments")], sort_keys=True, ensure_ascii=False) == signature
            and item.get("result", {}).get("success") is True
            for item in later
        ):
            productive_recoveries += 1

    run_completed = any(
        _kind(event) == "run_finished" and _data(event).get("status") == "completed"
        for event in events
    )
    if not failures:
        status = "pass"
        recovered: bool | None = None
    elif productive_recoveries == len(failures) and run_completed:
        status, recovered = "pass", True
    elif recovery_attempts:
        status, recovered = "partial", False
    else:
        status, recovered = "fail", False
    return ComponentResult(
        status=status,
        details={
            "failure_count": len(failures),
            "recovery_attempts": int(recovery_attempts),
            "productive_recoveries": productive_recoveries,
            "task_recovered": recovered,
            "run_completed": run_completed,
            "task_outcome_status": outcome.status,
        },
    )


def _duration_ms(started: Any, finished: Any) -> float | None:
    if not isinstance(started, str) or not isinstance(finished, str):
        return None
    try:
        start_time = datetime.fromisoformat(started.replace("Z", "+00:00"))
        finish_time = datetime.fromisoformat(finished.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round(max(0.0, (finish_time - start_time).total_seconds() * 1000), 2)


def _runtime_metrics(trace: ExecutionTrace, environment: FinalEnvironment) -> RuntimeMetrics:
    events = _events(trace)
    model_responses = [event for event in events if _kind(event) == "model_response"]
    tool_results = [event for event in events if _kind(event) == "tool_result"]
    failed_tools = sum(_data(event).get("success") is False for event in tool_results)
    failed_tests = sum(not item.passed or item.exit_code not in (None, 0) for item in environment.test_results)
    model_errors = sum(bool(_data(event).get("error_type")) for event in model_responses)

    observations = _tool_observations(trace)
    retries = 0
    failed_signatures: set[str] = set()
    for item in observations:
        signature = json.dumps([item.get("tool"), item.get("arguments")], sort_keys=True, ensure_ascii=False)
        if signature in failed_signatures:
            retries += 1
        if item.get("result", {}).get("success") is False:
            failed_signatures.add(signature)
    failed_model_response = False
    for event in _events(trace):
        if _kind(event) == "model_response":
            failed_model_response = bool(_data(event).get("error_type"))
        elif _kind(event) == "model_request" and failed_model_response:
            retries += 1
            failed_model_response = False

    prompt_counts = [
        _data(event).get("prompt_eval_count") for event in model_responses
        if isinstance(_data(event).get("prompt_eval_count"), int)
    ]
    completion_counts = [
        _data(event).get("eval_count") for event in model_responses
        if isinstance(_data(event).get("eval_count"), int)
    ]
    latencies = [
        _data(event).get("elapsed_ms") for event in model_responses
        if isinstance(_data(event).get("elapsed_ms"), (int, float))
    ]
    failure_count = failed_tools + failed_tests + model_errors
    if not failure_count and any(
        _kind(event) == "run_finished" and _data(event).get("status") == "error"
        for event in events
    ):
        failure_count = 1
    return RuntimeMetrics(
        total_execution_time_ms=_duration_ms(trace.get("started_at"), trace.get("finished_at")),
        model_calls=sum(_kind(event) == "model_request" for event in events),
        tool_calls=sum(_kind(event) == "tool_call" for event in events),
        failed_tool_calls=failed_tools,
        retries=retries,
        prompt_tokens=sum(prompt_counts) if prompt_counts else None,
        completion_tokens=sum(completion_counts) if completion_counts else None,
        model_latency_ms=round(sum(latencies), 2) if latencies else None,
        tool_latency_ms=None,
        test_executions=len(environment.test_results),
        test_failures=failed_tests,
        failure_count=failure_count,
    )


def evaluate(
    task: TaskSpec,
    trace: ExecutionTrace,
    environment: FinalEnvironment,
    *,
    judge: LLMJudge | None = None,
) -> EvaluationResult:
    """Evaluate stored run outputs without starting or modifying the agent runtime."""
    outcome = _task_outcome(task, trace, environment)
    tools = _tool_evaluation(task, trace)
    trajectory = _trajectory_evaluation(task, trace, environment, judge)
    semantic_failed = any(
        check.name == "semantic_progress" and check.status == "fail"
        for check in trajectory.checks
    )
    recovery = _recovery_evaluation(trace, outcome)
    metrics = _runtime_metrics(trace, environment)
    # Keep deterministic task checks visible in task_outcome, but let an explicit
    # semantic judge failure fail the final result as well.
    overall = (
        "failed"
        if outcome.status == "fail" or semantic_failed
        else "passed" if outcome.status == "pass" else "inconclusive"
    )
    return EvaluationResult(
        task_id=task.task_id,
        task_outcome=outcome,
        tool_evaluation=tools,
        trajectory_evaluation=trajectory,
        recovery_evaluation=recovery,
        runtime_metrics=metrics,
        overall_status=overall,
    )
