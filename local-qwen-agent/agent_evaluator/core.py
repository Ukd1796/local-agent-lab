"""Deterministic evaluation over stored traces and caller-supplied final state."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from qwen_agent.task_spec import TaskSpec

from .models import (
    CheckResult,
    ComponentResult,
    EvaluationResult,
    ExecutionTrace,
    FinalEnvironment,
    JudgeRequest,
    LLMJudge,
    RuntimeMetrics,
)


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
            checks.append(CheckResult(
                f"test:{command}",
                "pass" if result.passed and result.exit_code in (None, 0) else "fail",
                {"passed": result.passed, "exit_code": result.exit_code, "runs": len(runs)},
            ))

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
    environment_summary = {
        "modified_files": environment.modified_files,
        "files": {path: content[:3000] for path, content in environment.files.items()},
        "test_results": [asdict(item) for item in environment.test_results],
        "behavior_results": environment.behavior_results,
    }
    request = JudgeRequest(
        task=task.to_dict(),
        question="Did the agent complete the task's requested deliverables?",
        rubric=(
            "Assess completion of the task's requested deliverables using the final environment and trace. "
            "For code changes, require evidence that the changes were applied to the final workspace; "
            "do not treat proposed code or a completion claim as an applied change. Consider tests and "
            "behavior results when supplied. For explanation tasks, judge correctness against the source evidence. "
            "Use pass for supported completion, partial for real but incomplete work, and fail when the work "
            "was not done or the claim conflicts with observed state. Do not reward tool volume or assume "
            "an unobserved result."
        ),
        trace_summary=trace_summary,
        environment_summary=environment_summary,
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
            {"score": assessment.score, "label": assessment.label, "reason": assessment.reason},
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
