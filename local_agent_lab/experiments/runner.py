"""Run a task suite against local Ollama models (default: the suite's default set, e.g. lab-v1 smoke).

Every task starts from a fresh workspace prepared by its suite (for a folder suite, a copy of
the suite's repository at its pinned commit), so tasks are independent of each other and of
this lab's own working tree. The agent code that runs is the live tree. Only per-task traces
and evaluation reports persist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


AGENT_PROJECT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = AGENT_PROJECT  # The project is the repository root.
sys.path.insert(0, str(AGENT_PROJECT))

from local_agent_lab.evaluation import (  # noqa: E402
    FinalEnvironment, OpenAIJudge, TestExecution, evaluate, summarize_test_output,
)
from local_agent_lab import profiles, provenance  # noqa: E402
from local_agent_lab.scaffolds import join_scaffolds_flag, parse_changes  # noqa: E402
from local_agent_lab.core.agent import Agent  # noqa: E402
from local_agent_lab.config import NUM_CTX_PRESETS, Settings, parse_num_ctx  # noqa: E402
from local_agent_lab.models import LocalOllama  # noqa: E402
from local_agent_lab.suites import DEFAULT_SUITE, Suite, SuiteError, SuiteTask, load_suite  # noqa: E402
from local_agent_lab.suites.folder import python_command  # noqa: E402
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


def _run_command(command: str, cwd: Path) -> TestExecution:
    parts = python_command(command)
    try:
        result = subprocess.run(
            parts,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            env={**os.environ, "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"},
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


def _settings(model_name: str, workspace: Path, harness: dict[str, Any]) -> Settings:
    return Settings(
        workspace_root=workspace,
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


async def _run_model(
    model_name: str,
    suite: Suite,
    tasks: list[SuiteTask],
    model_root: Path,
    harness: dict[str, Any],
    judge: OpenAIJudge | None,
    variant: str | None = None,
) -> dict[str, Any]:
    """``harness``: the defaults, the --profile/--scaffolds request and the explicit flag values."""
    model_root.mkdir(parents=True, exist_ok=True)
    profile = profiles.select(model_name, harness["profile"]).with_scaffold_changes(harness["scaffold_changes"])
    settings = profile.apply_settings(_settings(model_name, Path("."), harness), **harness["explicit"])
    print(f"  profile: {profile.name} ({profile.selected_by}); scaffolds: {', '.join(profile.scaffolds) or 'none'}; "
          f"num_ctx={settings.num_ctx:,} think={settings.ollama_think}", flush=True)
    model = LocalOllama(settings)
    await model.check_model()

    task_results: list[dict[str, Any]] = []
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"agent-lab-{_safe_name(model_name)}-") as temp_dir:
            workspace = suite.prepare(task, Path(temp_dir))
            task_settings = profile.apply_settings(_settings(model_name, workspace, harness), **harness["explicit"])
            agent = Agent(task_settings, ToolDispatcher(task_settings, workspace_access=True), model, profile.build_scaffolds())
            agent.harness_options = {
                "runner": "local_agent_lab.experiments.runner", "variant": variant, "suite": suite.name,
            }
            task_results.append(await _run_task(suite, task, workspace, agent, model_root, judge))
        result = task_results[-1]
        print(f"    {task.id}: {result['status']} | {', '.join(result['changed_files']) or 'no files changed'}", flush=True)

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
        "suite": suite.describe(),
        "base_commit": suite.describe().get("commit"),
        "tasks": task_results,
    }
    (model_root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


async def _run_task(
    suite: Suite, task: SuiteTask, workspace: Path, agent: Agent, model_root: Path, judge: OpenAIJudge | None,
) -> dict[str, Any]:
    task_dir = model_root / "tasks" / task.id
    task_dir.mkdir(parents=True, exist_ok=True)
    commands = suite.test_commands(task)
    # Run the tests before snapshotting, so files they write are not attributed to the agent.
    baseline_test_results = [_run_command(command, workspace) for command in commands]
    before = _snapshot(workspace)
    events: list[dict[str, str]] = []
    answer = ""
    trace: dict[str, Any] = {}
    error: str | None = None
    task_attempts = 0
    try:
        for task_attempts in range(1, 4):
            agent.reset()
            turn = await agent.ask(
                task.prompt(), on_event=lambda kind, text: events.append({"kind": kind, "text": text}),
            )
            answer = turn.answer
            trace = turn.trace.to_dict() if turn.trace else {}
            if answer != TASK_STATE_ERROR_MESSAGE:
                break
    except Exception as exc:  # Keep a failed task inspectable in the report.
        error = f"{type(exc).__name__}: {exc}"
    if trace:
        (task_dir / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    after = _snapshot(workspace)
    changed = _changed_files(before, after)
    test_results = [_run_command(command, workspace) for command in commands]
    score = suite.score(task, workspace)
    environment = FinalEnvironment(
        modified_files=changed,
        files=after,
        initial_files=before,
        test_results=test_results,
        initial_test_results=baseline_test_results,
        behavior_results={"suite_checks": score.passed} if score.passed is not None else {},
    )
    evaluation = evaluate(suite.task_spec(task), trace, environment, judge=judge).to_dict()
    source_evidence = [
        item.get("source")
        for event in trace.get("events", [])
        if event.get("kind") == "tool_evidence"
        for item in [event.get("data", {})]
        if item.get("tool") == "read_file" and item.get("success") is True
    ]
    passed_tests = all(item.passed for item in test_results) and score.passed is not False
    status = (
        "error" if error else
        "passed" if passed_tests and evaluation["overall_status"] == "passed" else
        "failed" if evaluation["overall_status"] == "failed" or not passed_tests else
        "inconclusive"
    )
    result = {
        "task_id": task.id,
        "task_type": task.type,
        "status": status,
        "deterministic_status": evaluation["task_outcome"]["status"],
        "semantic_status": evaluation["trajectory_evaluation"]["status"],
        "answer_semantics": evaluation["trajectory_evaluation"]["status"] if judge else "not_automatically_judged",
        "attempts": task_attempts,
        "trace_path": str((task_dir / "trace.json").relative_to(model_root)) if trace else None,
        "changed_files": changed,
        "source_evidence": source_evidence,
        "baseline_test_results": [item.__dict__ for item in baseline_test_results],
        "test_results": [item.__dict__ for item in test_results],
        "suite_checks": score.to_dict() if score.passed is not None else None,
        "evaluator": evaluation,
        "error": error,
    }
    (task_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agent-lab experiment", description=__doc__)
    parser.add_argument("--models", default="qwen3:8b,qwen3:14b", help="Comma-separated Ollama model tags")
    parser.add_argument(
        "--suite", default=DEFAULT_SUITE,
        help=f"Task suite: a name from suites/ (or AGENT_LAB_SUITES) or a suite folder (default: {DEFAULT_SUITE})",
    )
    parser.add_argument(
        "--tasks", default=None, metavar="SELECTION",
        help='A set name (e.g. "smoke", "edits"), comma-separated task IDs, or "all" (default: the suite\'s default set)',
    )
    parser.add_argument("--task-id", help="Run only this task (same as --tasks TASK_ID)")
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
    try:
        suite = load_suite(args.suite)
        tasks = suite.select(args.task_id or args.tasks)
    except SuiteError as exc:
        parser.error(str(exc))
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
    print(f"Suite {suite.name}: {len(tasks)} task(s) at {str(suite.describe().get('commit', ''))[:12]}", flush=True)
    agent_code = provenance.code_provenance()
    print(f"Agent code: {agent_code['git_commit']} source={agent_code['source_sha256'][:12]}"
          + (f" variant={args.variant}" if args.variant else ""), flush=True)
    if agent_code["git_dirty"]:
        print("WARNING: agent code has uncommitted changes, which this run uses: "
              + ", ".join(agent_code["git_dirty_files"]), flush=True)
    judge = OpenAIJudge() if args.judge == "openai" else None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.output_dir / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    reports = []
    for model_name in [item.strip() for item in args.models.split(",") if item.strip()]:
        print(f"Running {len(tasks)} task(s) with {model_name}", flush=True)
        model_root = run_root / _safe_name(model_name)
        reports.append(asyncio.run(_run_model(model_name, suite, tasks, model_root, harness, judge, args.variant)))

    comparison = {
        "run_id": timestamp,
        "variant": args.variant,
        "requested_profile": args.profile,
        "scaffold_changes": harness["scaffold_changes"],
        # The suite says what the agent worked on; agent_code is the agent that ran (live working tree).
        "suite": suite.describe(),
        "base_commit": suite.describe().get("commit"),
        "agent_code": agent_code,
        "semantic_judge": judge.model if judge else None,
        "task_ids": [task.id for task in tasks],
        "models": reports,
    }
    (run_root / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"\nComparison and per-model artifacts: {run_root}")


if __name__ == "__main__":
    main()
