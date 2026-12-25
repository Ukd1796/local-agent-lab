"""Run dataset tasks sequentially against local Ollama models (default: the first five).

Each model gets its own temporary clean snapshot of the repository HEAD commit
captured when the experiment starts. Changes carry forward between tasks for
that model; the other model gets an independent copy. Only per-task traces and
evaluation reports persist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


AGENT_PROJECT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = AGENT_PROJECT  # The project is the repository root.
DATASET_PATH = REPOSITORY_ROOT / "datasets/swe_tasks_v1.json"
sys.path.insert(0, str(AGENT_PROJECT))

from local_agent_lab.evaluation import (  # noqa: E402
    FinalEnvironment, OpenAIJudge, TestExecution, evaluate, summarize_test_output,
)
from local_agent_lab import profiles, provenance  # noqa: E402
from local_agent_lab.scaffolds import join_scaffolds_flag, parse_changes  # noqa: E402
from local_agent_lab.core.agent import Agent  # noqa: E402
from local_agent_lab.config import NUM_CTX_PRESETS, Settings, parse_num_ctx  # noqa: E402
from local_agent_lab.models import LocalOllama  # noqa: E402
from local_agent_lab.task_spec import TaskSpec  # noqa: E402
from local_agent_lab.scaffolds.task_state import TASK_STATE_ERROR_MESSAGE  # noqa: E402
from local_agent_lab.tools import ToolDispatcher  # noqa: E402


TEST_OUTPUT_TAIL_CHARS = 2_000


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.") or "model"


def _snapshot(root: Path) -> dict[str, str]:
    ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in ignored for part in path.relative_to(root).parts):
            continue
        try:
            files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
    return files


def _changed_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(
        path for path in set(before) | set(after)
        if before.get(path) != after.get(path)
    )


def _create_snapshot(destination: Path, commit: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=__import__("io").BytesIO(archive.stdout), mode="r:") as tar:
        tar.extractall(destination, filter="data")


def _current_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _task_spec(task: dict[str, Any]) -> TaskSpec:
    constraints = task.get("constraints", {})
    expected = task.get("expected_outcome", {})
    evaluation_config: dict[str, Any] = {
        "expected_files": constraints.get("expected_files", []),
        "forbidden_files": constraints.get("forbidden_files", []),
        "required_tools": constraints.get("required_tools", []),
        "forbidden_tools": constraints.get("forbidden_tools", []),
        "tests_to_run": expected.get("tests", []),
    }
    if task["task_id"] == "research-state-malformed-results":
        evaluation_config["expected_behavior"] = ["malformed_search_state_payloads_safe"]
    elif task["task_id"] == "search-malformed-results":
        evaluation_config["expected_behavior"] = ["malformed_upstream_results_are_structured"]
    if evidence := task.get("evaluation_notes", {}).get("required_evidence_files"):
        evaluation_config["required_evidence_files"] = list(evidence)
    return TaskSpec(
        task_id=task["task_id"],
        task_type=task["task_type"],
        instruction=task["instruction"],
        constraints=[],
        expected_outcome=str(expected.get("behavior", "")),
        evaluation_config=evaluation_config,
    )


def _run_command(command: str, cwd: Path) -> TestExecution:
    parts = command.split()
    if parts and parts[0] == "python":
        parts[0] = sys.executable
    try:
        result = subprocess.run(
            parts,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            env=os.environ.copy(),
        )
        passed, exit_code = result.returncode == 0, result.returncode
        output = (result.stdout + result.stderr).strip()
    except subprocess.TimeoutExpired as exc:
        passed, exit_code = False, 124
        output = "".join(
            part.decode("utf-8", "replace") if isinstance(part, bytes) else (part or "")
            for part in (exc.stdout, exc.stderr)
        ).strip() + "\n[timed out]"
    # Parse the full output first: failing test names can sit far from the kept tail.
    summary = summarize_test_output(output)
    return TestExecution(
        command, passed, exit_code,
        output=output[-TEST_OUTPUT_TAIL_CHARS:],
        tests_run=summary.tests_run,
        failed_tests=summary.failed_tests,
    )


def _acceptance_check(task_id: str, project: Path) -> tuple[bool | None, str | None]:
    """Independent checks for the two selected behavior-changing tasks."""
    code: str | None = None
    label: str | None = None
    if task_id == "research-state-malformed-results":
        label = "malformed_search_state_payloads_safe"
        code = r'''from local_agent_lab.scaffolds.research_state import ResearchStateManager
m = ResearchStateManager()
m.record_search("valid", '{"results":[{"title":"kept","url":"https://example.test/a","snippet":"kept snippet"}]}')
before = (list(m.state.candidate_sources), list(m.state.candidate_snippets))
for payload in ('{"results":null}', '{"results":{}}', '{"results":"not-a-list"}', 'not-json'):
    m.record_search("bad", payload)
assert (m.state.candidate_sources, m.state.candidate_snippets) == before
'''
    elif task_id == "search-malformed-results":
        label = "malformed_upstream_results_are_structured"
        code = r'''from unittest.mock import patch
from local_agent_lab.tools.dispatcher import _search
for malformed in (None, "not-a-list", {"item": 1}):
    with patch("local_agent_lab.tools.dispatcher.search_tavily", return_value={"results": malformed}):
        result = _search("query", 5, None, None)
    assert result["results"] == []
    assert result["warnings"]
'''
    if code is None:
        return None, None
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project,
        env={**os.environ, "PYTHONPATH": str(project)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    details = (result.stdout + result.stderr).strip()
    return result.returncode == 0, details or None


def _test_commands(task: dict[str, Any]) -> list[str]:
    return list(task.get("expected_outcome", {}).get("tests", []))


async def _run_model(
    model_name: str,
    tasks: list[dict[str, Any]],
    model_root: Path,
    dataset: dict[str, Any],
    harness: dict[str, Any],
    judge: OpenAIJudge | None,
    base_commit: str,
    variant: str | None = None,
) -> dict[str, Any]:
    model_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"agent-lab-{_safe_name(model_name)}-") as temp_dir:
        return await _run_model_in_workspace(
            model_name, tasks, model_root, dataset, Path(temp_dir), harness, judge, base_commit, variant,
        )


async def _run_model_in_workspace(
    model_name: str,
    tasks: list[dict[str, Any]],
    model_root: Path,
    dataset: dict[str, Any],
    workspace_root: Path,
    harness: dict[str, Any],
    judge: OpenAIJudge | None,
    base_commit: str,
    variant: str | None = None,
) -> dict[str, Any]:
    """``harness``: the defaults, the --profile/--scaffolds request and the explicit flag values."""
    project = (workspace_root / dataset.get("repository", {}).get("path", ".")).resolve()
    _create_snapshot(workspace_root, base_commit)
    settings = Settings(
        workspace_root=project,
        ollama_model=model_name,
        ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        timezone=os.environ.get("USER_TIMEZONE", "Asia/Kolkata"),
        max_tool_iterations=10,
        max_history_turns=6,
        max_context_chars=48000,
        max_tool_result_chars=12000,
        verbose=False,
        ollama_think=harness["default_think"],
        num_ctx=harness["default_num_ctx"],
    )
    profile = profiles.select(model_name, harness["profile"]).with_scaffold_changes(harness["scaffold_changes"])
    settings = profile.apply_settings(settings, **harness["explicit"])
    print(f"  profile: {profile.name} ({profile.selected_by}); scaffolds: {', '.join(profile.scaffolds) or 'none'}; "
          f"num_ctx={settings.num_ctx:,} think={settings.ollama_think}", flush=True)
    dispatcher = ToolDispatcher(settings, workspace_access=True)
    model = LocalOllama(settings)
    await model.check_model()
    agent = Agent(settings, dispatcher, model, profile.build_scaffolds())
    agent.harness_options = {"runner": "local_agent_lab.experiments.runner", "variant": variant}

    task_results: list[dict[str, Any]] = []
    for task in tasks:
        task_dir = model_root / "tasks" / task["task_id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        # Run the suite before snapshotting, so any files it writes are not
        # attributed to the agent.
        baseline_test_results = [_run_command(command, project) for command in _test_commands(task)]
        before = _snapshot(project)
        baseline_acceptance_passed, baseline_acceptance_details = _acceptance_check(
            task["task_id"], project,
        )
        agent.reset()
        prompt = (
            f"{task['instruction']}\n\n"
            f"Repository context: {task.get('repository_context', 'Use the current repository worktree.') }"
        )
        events: list[dict[str, str]] = []
        answer = ""
        trace: dict[str, Any] = {}
        error: str | None = None
        task_attempts = 0
        try:
            for task_attempts in range(1, 4):
                agent.reset()
                turn = await agent.ask(
                    prompt,
                    on_event=lambda kind, text: events.append({"kind": kind, "text": text}),
                )
                answer = turn.answer
                trace = turn.trace.to_dict() if turn.trace else {}
                if answer != TASK_STATE_ERROR_MESSAGE:
                    break
        except Exception as exc:  # Keep a failed task inspectable in the report.
            error = f"{type(exc).__name__}: {exc}"
        if trace:
            (task_dir / "trace.json").write_text(
                json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        after = _snapshot(project)
        changed = _changed_files(before, after)
        test_results: list[TestExecution] = []
        for command in _test_commands(task):
            test_results.append(_run_command(command, project))
        acceptance_passed, acceptance_details = _acceptance_check(task["task_id"], project)
        behavior_results = {}
        if acceptance_passed is not None:
            behavior_results[
                "malformed_search_state_payloads_safe"
                if task["task_id"] == "research-state-malformed-results"
                else "malformed_upstream_results_are_structured"
            ] = acceptance_passed

        environment = FinalEnvironment(
            modified_files=changed,
            files=after,
            initial_files=before,
            test_results=test_results,
            initial_test_results=baseline_test_results,
            behavior_results=behavior_results,
        )
        evaluation = evaluate(_task_spec(task), trace, environment, judge=judge).to_dict()
        source_evidence = [
            item.get("source")
            for event in trace.get("events", [])
            if event.get("kind") == "tool_evidence"
            for item in [event.get("data", {})]
            if item.get("tool") == "read_file" and item.get("success") is True
        ]
        passed_tests = all(item.passed for item in test_results)
        if acceptance_passed is not None:
            passed_tests = passed_tests and acceptance_passed
        task_status = (
            "error" if error else
            "passed" if passed_tests and evaluation["overall_status"] == "passed" else
            "failed" if evaluation["overall_status"] == "failed" or not passed_tests else
            "inconclusive"
        )
        task_result = {
            "sequence": task["sequence"],
            "task_id": task["task_id"],
            "status": task_status,
            "deterministic_status": evaluation["task_outcome"]["status"],
            "semantic_status": evaluation["trajectory_evaluation"]["status"],
            "answer_semantics": (
                evaluation["trajectory_evaluation"]["status"]
                if judge else "not_automatically_judged"
            ),
            "attempts": task_attempts,
            "trace_path": str((task_dir / "trace.json").relative_to(model_root)) if trace else None,
            "changed_files": changed,
            "source_evidence": source_evidence,
            "baseline_test_results": [item.__dict__ for item in baseline_test_results],
            "test_results": [item.__dict__ for item in test_results],
            "acceptance_check": {
                "baseline_passed": baseline_acceptance_passed,
                "baseline_details": baseline_acceptance_details,
                "passed": acceptance_passed,
                "details": acceptance_details,
            } if acceptance_passed is not None else None,
            "evaluator": evaluation,
            "error": error,
        }
        (task_dir / "evaluation.json").write_text(
            json.dumps(task_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        task_results.append(task_result)
        if error or (task_status != "passed" and changed):
            break

    report = {
        "model": model_name,
        "model_digest": model.model_digest,
        "variant": variant,
        "profile": profile.to_dict(),
        "ollama_think": settings.ollama_think,
        "num_ctx": settings.num_ctx,
        "max_tool_iterations": settings.max_tool_iterations,
        "agent_code": provenance.code_provenance(),
        "semantic_judge": judge.model if judge else None,
        "base_commit": base_commit,
        "dataset_initial_commit": dataset["repository"]["initial_commit"],
        "tasks": task_results,
    }
    (model_root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def _load_tasks(dataset: dict[str, Any], task_count: int) -> list[dict[str, Any]]:
    """The first ``task_count`` tasks in dataset sequence order (the first five are the smoke test)."""
    return sorted(dataset["tasks"], key=lambda task: task["sequence"])[:task_count]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agent-lab experiment", description=__doc__)
    parser.add_argument("--models", default="qwen3:8b,qwen3:14b", help="Comma-separated Ollama model tags")
    parser.add_argument(
        "--tasks", type=int, default=None,
        help="How many tasks to run in sequence order (default: 5, the smoke test; mutually exclusive with --task-id)",
    )
    parser.add_argument(
        "--task-id", help="Run only the task with this dataset task_id, from a clean repository snapshot",
    )
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "experiment_runs")
    parser.add_argument(
        "--variant",
        help="Free-text label for the harness/code variant under test (recorded in traces and reports)",
    )
    parser.add_argument(
        "--profile",
        help="Harness profile for every model (default: per model, a profile matching it, else minimal)",
    )
    parser.add_argument(
        "--scaffolds", default="", metavar="CHANGES",
        help='Adjust the profile\'s scaffolds, e.g. "+test_added_check,-research_state"',
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Ollama thinking output (overrides OLLAMA_THINK).",
    )
    parser.add_argument(
        "--num-ctx",
        type=parse_num_ctx,
        default=None,
        metavar="SIZE",
        help=f"Context window: {', '.join(NUM_CTX_PRESETS)} or a token count (overrides OLLAMA_NUM_CTX; default 32k)",
    )
    parser.add_argument(
        "--judge", choices=("none", "openai"), default="none",
        help="Optionally assess each task trajectory with GPT-4o mini (requires OPENAI_API_KEY).",
    )
    args = parser.parse_args(join_scaffolds_flag(sys.argv[1:] if argv is None else argv))
    if args.task_id and args.tasks is not None:
        parser.error("--task-id and --tasks cannot be used together")
    if not DATASET_PATH.is_file():
        parser.error(f"Dataset not found: {DATASET_PATH}")
    raw_think = os.environ.get("OLLAMA_THINK", "true").strip().lower()
    if raw_think not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
        parser.error("OLLAMA_THINK must be a boolean (true/false, yes/no, on/off, or 1/0)")
    try:
        default_num_ctx = parse_num_ctx(os.environ.get("OLLAMA_NUM_CTX", "32k"))
    except ValueError as exc:
        parser.error(str(exc))
    # Precedence: command-line flags, then the profile's [settings], then these defaults (.env).
    harness = {
        "default_think": raw_think in {"1", "true", "yes", "on"},
        "default_num_ctx": default_num_ctx,
        "profile": args.profile,
        "scaffold_changes": parse_changes(args.scaffolds),
        "explicit": {"ollama_think": args.think, "num_ctx": args.num_ctx},
    }
    try:
        for model_name in [item.strip() for item in args.models.split(",") if item.strip()]:
            profiles.select(model_name, args.profile).with_scaffold_changes(harness["scaffold_changes"])
    except profiles.ProfileError as exc:
        parser.error(str(exc))
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.tasks is not None and not 1 <= args.tasks <= len(dataset["tasks"]):
        parser.error(f"--tasks must be between 1 and {len(dataset['tasks'])}")
    base_commit = _current_commit()
    print(f"Experiment base commit: {base_commit}", flush=True)
    agent_code = provenance.code_provenance()
    print(f"Agent code: {agent_code['git_commit']} source={agent_code['source_sha256'][:12]}"
          + (f" variant={args.variant}" if args.variant else ""), flush=True)
    if agent_code["git_dirty"]:
        print("WARNING: agent code has uncommitted changes, which this run uses: "
              + ", ".join(agent_code["git_dirty_files"]), flush=True)
    if args.task_id:
        tasks_by_id = {task["task_id"]: task for task in dataset["tasks"]}
        if args.task_id not in tasks_by_id:
            parser.error(f"Unknown task ID: {args.task_id}")
        tasks = [tasks_by_id[args.task_id]]
    else:
        tasks = _load_tasks(dataset, args.tasks if args.tasks is not None else 5)
    judge = OpenAIJudge() if args.judge == "openai" else None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.output_dir / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    reports = []
    for model_name in [item.strip() for item in args.models.split(",") if item.strip()]:
        print(f"Running {len(tasks)} task(s) with {model_name}", flush=True)
        model_root = run_root / _safe_name(model_name)
        report = asyncio.run(
            _run_model(
                model_name, tasks, model_root, dataset, harness, judge, base_commit, args.variant,
            )
        )
        reports.append(report)
        for task in report["tasks"]:
            changed = ", ".join(task["changed_files"]) or "no files changed"
            print(f"  {task['task_id']}: {task['status']} | {changed}", flush=True)

    comparison = {
        "run_id": timestamp,
        "variant": args.variant,
        "requested_profile": args.profile,
        "scaffold_changes": harness["scaffold_changes"],
        # base_commit is the target workspace; agent_code is the agent that ran (live working tree).
        "base_commit": base_commit,
        "agent_code": agent_code,
        "dataset_sha256": provenance.fingerprint(DATASET_PATH.read_text(encoding="utf-8")),
        "dataset_initial_commit": dataset["repository"]["initial_commit"],
        "semantic_judge": judge.model if judge else None,
        "task_ids": [task["task_id"] for task in tasks],
        "models": reports,
    }
    (run_root / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"\nComparison and per-model artifacts: {run_root}")


if __name__ == "__main__":
    main()
