"""Run a task suite against local Ollama models (default: the suite's default set, e.g. lab-v1 smoke).

Every task starts from a fresh workspace prepared by its suite (for a folder suite, a copy of
the suite's repository at its pinned commit), so tasks are independent of each other and of
this lab's own working tree. The agent code that runs is the live tree. Only per-task traces
and evaluation reports persist.

Every combination of model and profile is a setup. With --repeats, each setup runs each task several
times: repeat 1 uses the base seed, repeat 2 the next one, and so on, with the same seeds for every
setup. An interrupted experiment continues with --resume.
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
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from ollama import ResponseError

AGENT_PROJECT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = AGENT_PROJECT  # The project is the repository root.
sys.path.insert(0, str(AGENT_PROJECT))

from local_agent_lab.evaluation import (  # noqa: E402
    FinalEnvironment, OpenAIJudge, TestExecution, evaluate, summarize_test_output,
)
from local_agent_lab import profiles, provenance  # noqa: E402
from local_agent_lab.scaffolds import join_scaffolds_flag, parse_changes  # noqa: E402
from local_agent_lab.core.agent import Agent  # noqa: E402
from local_agent_lab.config import NUM_CTX_PRESETS, SAMPLING, Settings, add_sampling_arguments, parse_num_ctx  # noqa: E402
from local_agent_lab.experiments.parts import edit_parts, is_test_file, parts_met  # noqa: E402
from local_agent_lab.experiments.summary import markdown, summarize  # noqa: E402
from local_agent_lab.models import LocalOllama, OpenAIChat  # noqa: E402
from local_agent_lab.models.openai_chat import context_tokens, PREFIX as OPENAI_PREFIX  # noqa: E402
from local_agent_lab.suites import DEFAULT_SUITE, Suite, SuiteError, SuiteTask, load_suite  # noqa: E402
from local_agent_lab.suites.folder import python_command, test_environment  # noqa: E402
from local_agent_lab.scaffolds.task_state import TASK_STATE_ERROR_MESSAGE  # noqa: E402
from local_agent_lab.tools import ToolDispatcher  # noqa: E402


TEST_OUTPUT_TAIL_CHARS = 2_000
TASK_ATTEMPTS = 3
# Refused and mismatched edits use up rounds too; with 10, most `full` edit runs hit the limit first.
MAX_TOOL_CALL_ROUNDS = 20
DEFAULT_SEED = 1
ATTEMPT_SEED_STEP = 100_000_000  # Far more than any number of repeats, so derived seeds never collide.
MAX_CONSECUTIVE_ERRORS = 3
PLAN_FILE = "plan.json"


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
            env=test_environment(cwd),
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
        max_tool_iterations=MAX_TOOL_CALL_ROUNDS,
        max_history_turns=6,
        max_context_chars=48000,
        max_tool_result_chars=12000,
        verbose=False,
        ollama_think=harness["default_think"],
        num_ctx=harness["default_num_ctx"],
    )


@dataclass
class Setup:
    """One model with one profile: a column of the comparison."""

    model_name: str
    profile: profiles.ResolvedProfile
    settings: Settings
    client: LocalOllama | OpenAIChat
    root: Path
    placement: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.model_name} / {self.profile.name}"

    def run_dir(self, task_id: str, repeat: int) -> Path:
        return self.root / "tasks" / task_id / f"repeat-{repeat:02d}"

    def seed(self, repeat: int) -> int:
        base = DEFAULT_SEED if self.settings.seed is None else self.settings.seed
        return base + repeat - 1

    def identity(self) -> dict[str, Any]:
        """What must not change between the first run and a resumed one."""
        settings = provenance.settings_summary(self.settings)
        for key in ("workspace_root", "ollama_host"):
            settings.pop(key)
        return {
            "model": self.model_name, "model_digest": self.client.model_digest,
            "profile": self.profile.name, "profile_fingerprint": self.profile.to_dict()["fingerprint"],
            "settings": settings,
        }


def _write_json(path: Path, value: Any) -> None:
    """Write atomically: a file that exists is complete, which --resume relies on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _saved_result(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _client(settings: Settings, explicit: dict[str, Any]) -> tuple[Settings, LocalOllama | OpenAIChat]:
    """The model's client, and the settings that really apply to it."""
    if not settings.ollama_model.startswith(OPENAI_PREFIX):
        return settings, LocalOllama(settings)
    unsupported = [name for name in ("num_ctx", "top_k") if explicit.get(name) is not None]
    if explicit.get("ollama_think"):
        unsupported.append("think")
    if unsupported:
        raise profiles.ProfileError(f"{settings.ollama_model} does not support: {', '.join(unsupported)}")
    settings = replace(settings, ollama_think=False, num_ctx=context_tokens(settings.ollama_model), top_k=None)
    return settings, OpenAIChat(settings)


def _build_setups(models: list[str], profile_names: list[str | None], harness: dict[str, Any], run_root: Path) -> list[Setup]:
    setups: list[Setup] = []
    for model_name in models:
        for requested in profile_names:
            profile = profiles.select(model_name, requested).with_scaffold_changes(harness["scaffold_changes"])
            settings = profile.apply_settings(_settings(model_name, Path("."), harness), **harness["explicit"])
            root = run_root / _safe_name(model_name) / _safe_name(profile.name)
            if any(item.root == root for item in setups):
                raise profiles.ProfileError(f"{model_name} with profile {profile.name} is listed twice")
            settings, client = _client(settings, harness["explicit"])
            setups.append(Setup(model_name, profile, settings, client, root))
    return setups


async def _run_once(
    suite: Suite, task: SuiteTask, setup: Setup, repeat: int, judge: OpenAIJudge | None, variant: str | None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"agent-lab-{_safe_name(setup.model_name)}-") as temp_dir:
        workspace = suite.prepare(task, Path(temp_dir))
        settings = replace(setup.settings, workspace_root=workspace)
        dispatcher = ToolDispatcher(settings, workspace_access=True)
        agent = Agent(settings, dispatcher, setup.client, setup.profile.build_scaffolds())
        agent.record_edits = True  # The workspace is a copy of a pinned commit, not the user's own files.
        agent.harness_options = {
            "runner": "local_agent_lab.experiments.runner", "variant": variant, "suite": suite.name, "repeat": repeat,
        }
        return await _run_task(
            suite, task, workspace, agent, setup.run_dir(task.id, repeat), judge,
            seed=setup.seed(repeat), labels={"repeat": repeat, "placement": setup.placement},
        )


async def _run_all(
    suite: Suite, tasks: list[SuiteTask], setups: list[Setup], repeats: int,
    judge: OpenAIJudge | None, variant: str | None,
) -> None:
    """Run what has no saved result yet.

    Models run one after the other, because loading a model takes long and two may not fit in GPU
    memory. Within a model, the profiles alternate on every task, so drift over time (heat, load)
    affects them alike, and an interrupted experiment has complete early repeats.
    """
    total = len(tasks) * len(setups) * repeats
    number = errors_in_a_row = 0
    for model_name in dict.fromkeys(item.model_name for item in setups):
        group = [item for item in setups if item.model_name == model_name]
        loaded: set[str] = set()
        for repeat in range(1, repeats + 1):
            for task in tasks:
                for setup in group:
                    number += 1
                    saved = _saved_result(setup.run_dir(task.id, repeat))
                    if saved and saved["status"] != "error":
                        continue
                    if setup.label not in loaded:
                        setup.placement = await setup.client.load()
                        loaded.add(setup.label)
                        _describe_setup(setup)
                    result = await _run_once(suite, task, setup, repeat, judge, variant)
                    print(f"  [{number}/{total}] {setup.label} | {task.id} | repeat {repeat} (seed {result['seed']}): "
                          f"{result['status']} in {result['agent_seconds']:.0f}s"
                          + (f" | {result['error']}" if result["error"] else ""), flush=True)
                    errors_in_a_row = errors_in_a_row + 1 if result["status"] == "error" else 0
                    if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError(f"{errors_in_a_row} runs in a row ended with an error; is Ollama still running?")


def _describe_setup(setup: Setup) -> None:
    settings, profile = setup.settings, setup.profile
    sampling = {key: value for key, value in settings.sampling().items() if key != "seed"}
    print(f"{setup.label} ({profile.selected_by}); scaffolds: {', '.join(profile.scaffolds) or 'none'}; "
          f"num_ctx={settings.num_ctx:,} think={settings.ollama_think} sampling={sampling or 'model defaults'}", flush=True)
    fraction = setup.placement.get("gpu_fraction")
    if fraction is not None and fraction < 1:
        print(f"WARNING: only {fraction:.0%} of {setup.model_name} is in GPU memory, so runs will be slow. "
              "Use a smaller --num-ctx or a larger GPU.", flush=True)


def _write_reports(
    run_root: Path, setups: list[Setup], tasks: list[SuiteTask], repeats: int, common: dict[str, Any],
) -> list[dict[str, Any]]:
    """Write report.json per setup, then comparison.json and summary.md, from the saved results."""
    reports = []
    for setup in setups:
        results = []
        for repeat in range(1, repeats + 1):
            for task in tasks:
                run_dir = setup.run_dir(task.id, repeat)
                if saved := _saved_result(run_dir):
                    results.append({**saved, "run_dir": str(run_dir.relative_to(run_root))})
        report = {
            "model": setup.model_name,
            "model_digest": setup.client.model_digest,
            "model_details": setup.client.model_details,
            "profile": setup.profile.to_dict(),
            "ollama_think": setup.settings.ollama_think,
            "num_ctx": setup.settings.num_ctx,
            "sampling": {**setup.settings.sampling(), "seed": setup.seed(1)},
            "max_tool_iterations": setup.settings.max_tool_iterations,
            **common,
            "summary": summarize(results),
            "tasks": results,
        }
        _write_json(setup.root / "report.json", report)
        reports.append(report)
    _write_json(run_root / "comparison.json", {
        "run_id": run_root.name, **common, "task_ids": [task.id for task in tasks], "models": reports,
    })
    (run_root / "summary.md").write_text(markdown(reports, [task.id for task in tasks]), encoding="utf-8")
    return reports


def _model_call_failed(trace: dict[str, Any]) -> bool:
    """Whether Ollama itself failed, as opposed to the model replying with an unusable task state.

    Task state turns both into the same answer, but only the second says anything about the setup.
    """
    return any(
        event.get("kind") == "model_response" and event.get("data", {}).get("error_type") == "ModelError"
        for event in trace.get("events", [])
    )


def _changed_forbidden(evaluation: dict[str, Any]) -> bool:
    return any(
        check["name"] == "forbidden_files_unchanged" and check["status"] == "fail"
        for check in evaluation["task_outcome"]["checks"]
    )


async def _run_task(
    suite: Suite, task: SuiteTask, workspace: Path, agent: Agent, run_dir: Path, judge: OpenAIJudge | None,
    *, seed: int | None = None, labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trace.json").unlink(missing_ok=True)  # Left by a run that ended with an error.
    commands = suite.test_commands(task)
    # Run the tests before snapshotting, so files they write are not attributed to the agent.
    baseline_test_results = [_run_command(command, workspace) for command in commands]
    before = _snapshot(workspace)
    agent.test_command = commands[0] if commands else None
    events: list[dict[str, str]] = []
    answer = ""
    trace: dict[str, Any] = {}
    error: str | None = None
    task_attempts = 0
    attempt_seed = seed
    started = time.monotonic()
    try:
        for task_attempts in range(1, TASK_ATTEMPTS + 1):
            if seed is not None:
                # With the same seed, a retry would only repeat the attempt that failed.
                attempt_seed = seed + (task_attempts - 1) * ATTEMPT_SEED_STEP
                agent.set_seed(attempt_seed)
            agent.reset()
            turn = await agent.ask(
                task.prompt(), on_event=lambda kind, text: events.append({"kind": kind, "text": text}),
            )
            answer = turn.answer
            trace = turn.trace.to_dict() if turn.trace else {}
            if answer != TASK_STATE_ERROR_MESSAGE:
                break
        if answer == TASK_STATE_ERROR_MESSAGE and _model_call_failed(trace):
            error = "ModelError: the task-state model call failed (see trace.json)"
    except Exception as exc:  # Keep a failed task inspectable in the report.
        error = f"{type(exc).__name__}: {exc}"
    agent_seconds = round(time.monotonic() - started, 2)
    if trace:
        _write_json(run_dir / "trace.json", trace)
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
    spec = suite.task_spec(task)
    evaluation = evaluate(spec, trace, environment, judge=judge).to_dict()
    source_evidence = [
        item.get("source")
        for event in trace.get("events", [])
        if event.get("kind") == "tool_evidence"
        for item in [event.get("data", {})]
        if item.get("tool") == "read_file" and item.get("success") is True
    ]
    parts = edit_parts(
        before, after, fixed=score.passed,
        tests_pass=all(item.passed for item in test_results) if test_results else None,
        expects_test=any(is_test_file(path) for path in spec.evaluation_config.get("expected_files", [])),
        in_classes_only=bool(commands) and all("unittest" in command for command in commands),
    ) if task.edits else None
    passed_tests = (
        all(item.passed for item in test_results) and score.passed is not False and (parts is None or parts_met(parts))
    )
    judged = any(check["name"] == "semantic_progress" for check in evaluation["trajectory_evaluation"]["checks"])
    # Only the judge checks a read-only answer, so without its verdict such a run cannot pass.
    unchecked_answer = judge is not None and not task.edits and not judged
    status = (
        "error" if error else
        ("passed" if parts_met(parts) and not _changed_forbidden(evaluation) else "failed")
        if parts and parts["fixed"] is not None else
        "inconclusive" if unchecked_answer and evaluation["overall_status"] == "passed" else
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
        "answer_semantics": (
            evaluation["trajectory_evaluation"]["status"] if judge and not task.edits else "not_automatically_judged"
        ),
        **(labels or {}),
        "seed": seed,
        "attempt_seed": attempt_seed,
        "attempts": task_attempts,
        "agent_seconds": agent_seconds,
        "trace_path": "trace.json" if trace else None,
        "changed_files": changed,
        "source_evidence": source_evidence,
        "baseline_test_results": [item.__dict__ for item in baseline_test_results],
        "test_results": [item.__dict__ for item in test_results],
        "suite_checks": score.to_dict() if score.passed is not None else None,
        "parts": parts,
        "evaluator": evaluation,
        "error": error,
    }
    _write_json(run_dir / "evaluation.json", result)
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
        help='Harness profile, or several to compare, e.g. "full,minimal" '
             "(default: per model, a profile matching it, else minimal)",
    )
    parser.add_argument(
        "--repeats", type=_positive_int, default=1, metavar="N", help="Run every task N times per setup (default: 1)",
    )
    parser.add_argument(
        "--resume", metavar="RUN_ID",
        help="Continue an interrupted experiment with its original options (a run ID in experiment_runs, or a folder)",
    )
    add_sampling_arguments(parser, seed=(
        "Seed of the first repeat; each later repeat adds 1 (default: the profile's, else 1). "
        "Use another base, e.g. 101, for new samples of the same setup"
    ))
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
        help="Check the answers to read-only tasks against their answer keys with an OpenAI model "
             "(requires OPENAI_API_KEY). Edit tasks never use it.",
    )
    argv = join_scaffolds_flag(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.task_id and args.tasks is not None:
        parser.error("--task-id and --tasks cannot be used together")
    saved_plan = None
    if args.resume:
        if len(argv) != (1 if argv[0].startswith("--resume=") else 2):
            parser.error("--resume uses the experiment's original options; pass it alone")
        run_root = _find_run(args.resume)
        if run_root is None:
            parser.error(f"--resume: no {PLAN_FILE} in {args.resume!r}, so there is nothing to continue")
        saved_plan = json.loads((run_root / PLAN_FILE).read_text(encoding="utf-8"))
        options, defaults = saved_plan["options"], saved_plan["defaults"]
    else:
        options = {key: value for key, value in vars(args).items() if key not in {"resume", "output_dir"}}
        raw_think = os.environ.get("OLLAMA_THINK", "true").strip().lower()
        if raw_think not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            parser.error("OLLAMA_THINK must be a boolean (true/false, yes/no, on/off, or 1/0)")
        try:
            default_num_ctx = parse_num_ctx(os.environ.get("OLLAMA_NUM_CTX", "32k"))
        except ValueError as exc:
            parser.error(str(exc))
        defaults = {"default_think": raw_think in {"1", "true", "yes", "on"}, "default_num_ctx": default_num_ctx}
        run_root = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Precedence: command-line flags, then the profile's [settings], then these defaults (.env).
    harness = {
        **defaults,
        "scaffold_changes": parse_changes(options["scaffolds"]),
        "explicit": {
            "ollama_think": options["think"], "num_ctx": options["num_ctx"],
            **{name: options[name] for name in SAMPLING},
        },
    }
    try:
        suite = load_suite(options["suite"])
        tasks = suite.select(options["task_id"] or options["tasks"])
        setups = _build_setups(_split(options["models"]), _split(options["profile"]) or [None], harness, run_root)
    except (SuiteError, profiles.ProfileError) as exc:
        parser.error(str(exc))
    if not setups:
        parser.error("--models needs at least one model")
    judge = OpenAIJudge() if options["judge"] == "openai" else None
    try:
        asyncio.run(_experiment(suite, tasks, setups, run_root, options, defaults, saved_plan, judge))
    except KeyboardInterrupt:
        raise SystemExit(f"\nInterrupted. Continue with: agent-lab experiment --resume {run_root}") from None
    except (RuntimeError, OSError, httpx.HTTPError, ResponseError) as exc:
        hint = f"\nContinue with: agent-lab experiment --resume {run_root}" if (run_root / PLAN_FILE).is_file() else ""
        raise SystemExit(f"Experiment stopped: {exc}{hint}") from None


def _split(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _positive_int(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(text)


def _find_run(value: str) -> Path | None:
    candidates = (Path(value).expanduser(), REPOSITORY_ROOT / "experiment_runs" / value)
    return next((path.resolve() for path in candidates if (path / PLAN_FILE).is_file()), None)


async def _experiment(
    suite: Suite, tasks: list[SuiteTask], setups: list[Setup], run_root: Path, options: dict[str, Any],
    defaults: dict[str, Any], saved_plan: dict[str, Any] | None, judge: OpenAIJudge | None,
) -> None:
    for setup in setups:  # Check every model first: a missing one should not surface hours later.
        await setup.client.check_model()
    agent_code = provenance.code_provenance()
    described = suite.describe()
    environment = {"ollama_server": await setups[0].client.server_version(), "hardware": provenance.hardware()}
    # Runs are only comparable, and a resume only valid, while all of this stays the same.
    identity = {
        "agent source": agent_code["source_sha256"],
        "suite": {key: described.get(key) for key in ("name", "commit", "files_sha256")},
        "setups": [setup.identity() for setup in setups],
        "judge": judge.model if judge else None,
        "ollama server": environment["ollama_server"],
        # Not the driver or OS version: a restarted cloud machine may differ in those.
        "gpu": [item.rsplit(",", 1)[0] for item in environment["hardware"]["gpus"]] or environment["hardware"]["chip"],
    }
    if saved_plan is None:
        run_root.mkdir(parents=True, exist_ok=False)
        _write_json(run_root / PLAN_FILE, {"options": options, "defaults": defaults, "identity": identity})
    else:
        changed = [key for key, value in identity.items() if saved_plan["identity"].get(key) != value]
        if changed:
            raise RuntimeError(
                f"cannot resume, because this changed since the experiment started: {', '.join(changed)}. "
                f"The results would not be comparable (see {PLAN_FILE}); restore it or start a new experiment."
            )
    repeats = options["repeats"]
    print(f"{'Resuming' if saved_plan else 'Suite'} {suite.name}: {len(tasks)} task(s) x {len(setups)} setup(s) x "
          f"{repeats} repeat(s) at {str(described.get('commit', ''))[:12]}", flush=True)
    print(f"Agent code: {agent_code['git_commit']} source={agent_code['source_sha256'][:12]}"
          + (f" variant={options['variant']}" if options["variant"] else ""), flush=True)
    if agent_code["git_dirty"]:
        print("WARNING: agent code has uncommitted changes, which this run uses: "
              + ", ".join(agent_code["git_dirty_files"]), flush=True)
    common = {
        "variant": options["variant"],
        "requested_profile": options["profile"],
        "scaffold_changes": parse_changes(options["scaffolds"]),
        "repeats": repeats,
        # The suite says what the agent worked on; agent_code is the agent that ran (live working tree).
        "suite": described,
        "base_commit": described.get("commit"),
        "agent_code": agent_code,
        "environment": environment,
        "semantic_judge": judge.model if judge else None,
    }
    try:
        await _run_all(suite, tasks, setups, repeats, judge, options["variant"])
    finally:  # An interrupted experiment still gets reports on the runs it finished.
        _write_reports(run_root, setups, tasks, repeats, common)
    print("\n" + (run_root / "summary.md").read_text(encoding="utf-8"))
    print(f"Comparison and per-run artifacts: {run_root}")


if __name__ == "__main__":
    main()
