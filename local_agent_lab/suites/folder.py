"""Suites written as folders: one ``suite.toml`` and a folder per task.

    suites/<suite>/suite.toml
    suites/<suite>/tasks/<task-id>/task.toml
    suites/<suite>/tasks/<task-id>/checks/test_*.py   hidden checks, run after the agent finishes
    suites/<suite>/tasks/<task-id>/solution.patch     reference fix, used only by `agent-lab suite validate`

Every task starts from a fresh copy of the suite's repository at its pinned commit, so changes
to this lab (or to that repository) after the commit never move the tasks.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from ..provenance import fingerprint
from ..task_spec import TaskSpec
from .base import CheckOutcome, Suite, SuiteError, SuiteScore, SuiteTask, ValidationIssue

SUITE_KEYS = {"name", "description", "kind", "repository", "tests", "sets", "default_set"}
TASK_KEYS = {"type", "difficulty", "order", "instruction", "context", "constraints", "expect", "notes"}
EXPECT_KEYS = {"behavior", "files", "forbidden_files", "evidence_files", "required_tools", "run_tests", "reference", "answer_key"}
CHECK_TIMEOUT_SECONDS = 300
_RESULT_LINE = re.compile(r"^(?P<test>\w+) \((?P<where>[\w.]+)\)(?:\n.*?)? \.\.\. (?P<status>ok|FAIL|ERROR|skipped.*|expected failure|unexpected success)$", re.M)


# Failures inside a subTest have no result line of their own, only this heading.
_FAILURE_HEADING = re.compile(r"^(?:FAIL|ERROR): (?P<test>\w+) \((?P<where>[\w.]+)\)", re.M)


def _check_name(test: str, where: str) -> str:
    """``Class.test`` from unittest's verbose ``test (module.Class.test)`` (or ``(module.Class)``) line."""
    qualified = where if where.endswith("." + test) else f"{where}.{test}"
    return qualified.split(".", 1)[-1]


def _string_list(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise SuiteError(f"{where} must be a list of non-empty strings")
    return list(value)


def _reference(value: Any, where: str) -> list[dict[str, Any]]:
    """``[[expect.reference]]``: the source lines that hold a read-only task's answer."""
    if value is None:
        return []
    if not isinstance(value, list) or not value:
        raise SuiteError(f"{where} must be a list of tables")
    for item in value:
        lines = item.get("lines") if isinstance(item, dict) else None
        if (
            not isinstance(item, dict) or set(item) != {"file", "lines"} or not isinstance(item["file"], str)
            or not isinstance(lines, list) or len(lines) != 2 or not all(type(line) is int for line in lines)
            or not 1 <= lines[0] <= lines[1]
        ):
            raise SuiteError(f'{where} entries need file = "path" and lines = [first, last]')
    return value


def _answer_key(value: Any, where: str) -> dict[str, list[str]]:
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {"must_say", "must_not_say"}:
        raise SuiteError(f"{where} takes must_say and must_not_say")
    key = {name: _string_list(value.get(name), f"{where}.{name}") for name in ("must_say", "must_not_say")}
    if not key["must_say"]:
        raise SuiteError(f"{where} needs at least one must_say statement")
    return key


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SuiteError(f"{path}: {exc}") from None


_CREDENTIAL_NAME = re.compile(r"(^|_)(KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)


def python_command(command: str) -> list[str]:
    """Split a test command, running ``python`` with this interpreter."""
    parts = command.split()
    if parts and parts[0] in {"python", "python3"}:
        parts[0] = sys.executable
    return parts


def test_environment(cwd: Path) -> dict[str, str]:
    """Environment for running tests on code a model wrote: this process's, without credentials."""
    inherited = {name: value for name, value in os.environ.items() if not _CREDENTIAL_NAME.search(name)}
    return {**inherited, "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"}


def run(command: list[str], cwd: Path, timeout: int = CHECK_TIMEOUT_SECONDS) -> tuple[int, str]:
    env = test_environment(cwd)
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return 124, f"[timed out after {timeout}s]"
    return result.returncode, (result.stdout + result.stderr).strip()


class FolderSuite(Suite):
    kind = "folder"

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        data = _load_toml(self.root / "suite.toml")
        where = self.root / "suite.toml"
        unknown = set(data) - SUITE_KEYS
        if unknown:
            raise SuiteError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
        self.name = str(data.get("name", self.root.name))
        self.description = str(data.get("description", ""))
        repository = data.get("repository", {})
        if not isinstance(repository, dict) or not repository.get("commit"):
            raise SuiteError(f"{where}: [repository] needs a pinned commit")
        self.source = (self.root / str(repository.get("source", "."))).resolve()
        self.commit = str(repository["commit"])
        self.exclude = _string_list(repository.get("exclude"), f"{where}: repository.exclude")
        self.test_command = str(data.get("tests", {}).get("command", "")).strip()
        sets = data.get("sets", {})
        if not isinstance(sets, dict):
            raise SuiteError(f"{where}: [sets] maps set names to lists of task IDs")
        self._sets = {name: _string_list(ids, f"{where}: sets.{name}") for name, ids in sets.items()}
        self._default_set = data.get("default_set")
        self._tasks = self._load_tasks()
        known = {task.id for task in self._tasks}
        for set_name, ids in self._sets.items():
            missing = [task_id for task_id in ids if task_id not in known]
            if missing:
                raise SuiteError(f"{where}: set {set_name} names unknown task(s) {', '.join(missing)}")
        if self._default_set is not None and self._default_set not in self._sets:
            raise SuiteError(f"{where}: default_set {self._default_set!r} is not a set")

    # --- loading -------------------------------------------------------------------------

    def task_dir(self, task_id: str) -> Path:
        return self.root / "tasks" / task_id

    def _load_tasks(self) -> list[SuiteTask]:
        tasks: list[tuple[int, SuiteTask]] = []
        for path in sorted((self.root / "tasks").glob("*/task.toml")):
            tasks.append(self._load_task(path))
        return [task for _, task in sorted(tasks, key=lambda item: (item[0], item[1].id))]

    def _load_task(self, path: Path) -> tuple[int, SuiteTask]:
        data = _load_toml(path)
        task_id = path.parent.name
        unknown = set(data) - TASK_KEYS
        if unknown:
            raise SuiteError(f"{path}: unknown key(s) {', '.join(sorted(unknown))}")
        expect = data.get("expect", {})
        if not isinstance(expect, dict) or set(expect) - EXPECT_KEYS:
            raise SuiteError(f"{path}: [expect] takes {', '.join(sorted(EXPECT_KEYS))}")
        for key in ("type", "instruction"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise SuiteError(f"{path}: {key} is required")
        files = _string_list(expect.get("files"), f"{path}: expect.files")
        detail = {
            "constraints": _string_list(data.get("constraints"), f"{path}: constraints"),
            "behavior": str(expect.get("behavior", "")),
            "files": files,
            "forbidden_files": _string_list(expect.get("forbidden_files"), f"{path}: expect.forbidden_files"),
            "evidence_files": _string_list(expect.get("evidence_files"), f"{path}: expect.evidence_files"),
            "required_tools": _string_list(expect.get("required_tools"), f"{path}: expect.required_tools"),
            "run_tests": bool(expect.get("run_tests", bool(files))),
            "reference": _reference(expect.get("reference"), f"{path}: expect.reference"),
            "answer_key": _answer_key(expect.get("answer_key"), f"{path}: expect.answer_key"),
            "notes": data.get("notes", {}),
        }
        order = data.get("order", 10_000)
        if isinstance(order, bool) or not isinstance(order, int):
            raise SuiteError(f"{path}: order must be an integer")
        return order, SuiteTask(
            id=task_id, type=data["type"].strip(), instruction=data["instruction"].strip(),
            context=str(data.get("context", "")).strip(), difficulty=str(data.get("difficulty", "")),
            edits=bool(files), data=detail,
        )

    def tasks(self) -> list[SuiteTask]:
        return list(self._tasks)

    def sets(self) -> dict[str, list[str]]:
        return dict(self._sets)

    def default_set(self) -> str | None:
        return self._default_set

    # --- running ------------------------------------------------------------------------

    def prepare(self, task: SuiteTask, directory: Path) -> Path:
        workspace = directory / "workspace"
        workspace.mkdir(parents=True, exist_ok=False)
        try:
            archive = subprocess.run(
                ["git", "-C", str(self.source), "archive", "--format=tar", self.commit],
                check=True, capture_output=True,
            )
        except subprocess.CalledProcessError as exc:
            raise SuiteError(
                f"Cannot export commit {self.commit} from {self.source}: {exc.stderr.decode(errors='replace').strip()}"
            ) from None
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
            tar.extractall(workspace, filter="data")
        for relative in self.exclude:
            target = (workspace / relative).resolve()
            if target.is_relative_to(workspace.resolve()) and target != workspace.resolve():
                shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
        return workspace

    def test_commands(self, task: SuiteTask) -> list[str]:
        return [self.test_command] if task.data["run_tests"] and self.test_command else []

    def checks_dir(self, task: SuiteTask) -> Path | None:
        directory = self.task_dir(task.id) / "checks"
        return directory if any(directory.glob("test_*.py")) else None

    def score(self, task: SuiteTask, workspace: Path) -> SuiteScore:
        directory = self.checks_dir(task)
        if directory is None:
            return SuiteScore(passed=None)
        # The checks run from a copy outside the workspace: the agent never saw them, and the
        # workspace is not changed by running them.
        with tempfile.TemporaryDirectory(prefix="agent-lab-checks-") as temp:
            copy = Path(temp) / "checks"
            shutil.copytree(directory, copy, ignore=shutil.ignore_patterns("__pycache__"))
            code, output = run(
                [sys.executable, "-m", "unittest", "discover", "-s", str(copy), "-t", str(copy), "-v"], workspace,
            )
        failed = {_check_name(match["test"], match["where"]) for match in _FAILURE_HEADING.finditer(output)}
        passed = {
            _check_name(match["test"], match["where"]): match["status"] == "ok"
            for match in _RESULT_LINE.finditer(output) if not match["status"].startswith("skipped")
        }
        checks = [CheckOutcome(name, passed.get(name, False) and name not in failed) for name in {**passed, **dict.fromkeys(failed)}]
        if not checks or code != 0 and all(check.passed for check in checks):
            # The checks could not be collected or crashed outside a test: report the output.
            checks.append(CheckOutcome("checks_ran", False, output[-2_000:]))
        elif code != 0:
            for check in checks:
                if not check.passed:
                    check.details = output[-2_000:]
        return SuiteScore(passed=code == 0 and all(check.passed for check in checks), checks=checks)

    def task_spec(self, task: SuiteTask) -> TaskSpec:
        detail = task.data
        config: dict[str, Any] = {
            "expected_files": detail["files"],
            "forbidden_files": detail["forbidden_files"],
            "required_tools": detail["required_tools"],
            "forbidden_tools": [],
            "tests_to_run": self.test_commands(task),
        }
        if detail["evidence_files"]:
            config["required_evidence_files"] = detail["evidence_files"]
        for key in ("reference", "answer_key"):
            if detail[key]:
                config[key] = detail[key]
        if self.checks_dir(task) is not None:
            config["expected_behavior"] = ["suite_checks"]
        return TaskSpec(
            task_id=task.id, task_type=task.type, instruction=task.instruction,
            constraints=detail["constraints"], expected_outcome=detail["behavior"], evaluation_config=config,
        )

    def files_fingerprint(self) -> str:
        files = {
            path.relative_to(self.root).as_posix(): path.read_bytes().decode("utf-8", "replace")
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }
        return fingerprint(files)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "root": str(self.root), "source": str(self.source),
            "commit": self.commit, "exclude": self.exclude, "test_command": self.test_command,
            "files_sha256": self.files_fingerprint(),
        }

    # --- validation ----------------------------------------------------------------------

    def validate(self, task_ids: list[str] | None = None, *, log=None) -> list[ValidationIssue]:
        """Check each task on a fresh workspace (see ``agent-lab suite validate``)."""
        issues: list[ValidationIssue] = []
        tasks = [self.task(task_id) for task_id in task_ids] if task_ids else self.tasks()
        baseline_checked = False
        for task in tasks:
            before = len(issues)
            with tempfile.TemporaryDirectory(prefix="agent-lab-validate-") as temp:
                workspace = self.prepare(task, Path(temp))
                if not baseline_checked and self.test_command:
                    code, output = run(python_command(self.test_command), workspace)
                    if code != 0:
                        issues.append(ValidationIssue(None, f"suite tests fail at {self.commit[:12]}:\n{output[-1_500:]}"))
                    baseline_checked = True
                issues += self._validate_task(task, workspace)
            if log:
                log(task.id, issues[before:])
        return issues

    def _validate_task(self, task: SuiteTask, workspace: Path) -> list[ValidationIssue]:
        issue = lambda message: ValidationIssue(task.id, message)  # noqa: E731
        issues = []
        detail = task.data
        for path in detail["evidence_files"]:
            if not (workspace / path).is_file():
                issues.append(issue(f"evidence file {path} does not exist at the pinned commit"))
        solution = self.task_dir(task.id) / "solution.patch"
        checks = self.checks_dir(task)
        if not task.edits:
            if solution.exists() or checks is not None:
                issues.append(issue("a read-only task (no expect.files) should not have checks or a solution"))
            if not detail["evidence_files"]:
                issues.append(issue("a read-only task should list expect.evidence_files"))
            if not detail["reference"]:
                issues.append(issue("a read-only task needs [[expect.reference]]: the lines that hold the answer"))
            if not detail["answer_key"]:
                issues.append(issue("a read-only task needs [expect.answer_key]: what a correct answer says"))
            for item in detail["reference"]:
                source = workspace / item["file"]
                if item["file"] not in detail["evidence_files"]:
                    issues.append(issue(f"reference file {item['file']} is not in expect.evidence_files"))
                if source.is_file() and item["lines"][1] > (count := len(source.read_text(encoding="utf-8").splitlines())):
                    issues.append(issue(f"reference lines {item['lines']} go past the end of {item['file']} ({count} lines)"))
            return issues
        if checks is None:
            issues.append(issue("an edit task needs hidden checks in checks/test_*.py"))
        if not solution.is_file():
            return issues + [issue("an edit task needs a reference solution.patch")]
        if checks is not None and self.score(task, workspace).passed:
            issues.append(issue("the checks already pass before the fix, so they don't test the task"))
        code, output = run(["git", "apply", "--whitespace=nowarn", str(solution)], workspace)
        if code != 0:
            return issues + [issue(f"solution.patch does not apply at the pinned commit: {output}")]
        touched = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", solution.read_text(encoding="utf-8"), re.M)))
        if sorted(detail["files"]) != touched:
            issues.append(issue(f"expect.files {sorted(detail['files'])} differ from the files the solution changes {touched}"))
        if checks is not None:
            score = self.score(task, workspace)
            if not score.passed:
                failed = [check for check in score.checks if not check.passed]
                issues.append(issue("checks fail with the reference solution: "
                                    + "; ".join(f"{c.name}: {c.details[-600:]}" for c in failed)))
        for command in self.test_commands(task):
            code, output = run(python_command(command), workspace)
            if code != 0:
                issues.append(issue(f"`{command}` fails with the reference solution:\n{output[-1_500:]}"))
        return issues
