"""`agent-lab suite`: list, inspect, validate and create task suites."""

from __future__ import annotations

import argparse
import os
import subprocess
import textwrap
from pathlib import Path

from . import suites
from .suites import FolderSuite, SuiteError, load_suite

TASK_TEMPLATE = '''type = "{type}"                # code_understanding, bug_fix, feature, debugging, ...
difficulty = "easy"
order = {order}                       # position in the suite

instruction = "Describe exactly what the agent should do."
context = "Relevant source: path/to/file.py; tests: tests/test_file.py."
constraints = []                # extra requirements the judge reads

[expect]
behavior = "What should be true when the task is done."
files = {files}                     # files the task should change; [] for a read-only task
forbidden_files = [".env", ".env.example"]
{evidence}required_tools = []
{answer}
# Not used for scoring: what to look for when reading a run.
[notes]
primary_signal = ""
failure_modes = []
'''

ANSWER_TEMPLATE = '''
# For the evaluator only; the agent never sees these. The lines that hold the answer, at the pinned commit:
[[expect.reference]]
file = "path/to/file.py"
lines = [1, 20]

# What the LLM judge looks for in the answer. A pass needs every must_say and no must_not_say.
[expect.answer_key]
must_say = ["One thing a correct answer states."]
must_not_say = ["A mistake a wrong answer makes."]
'''

CHECK_TEMPLATE = '''"""Hidden acceptance checks: run after the agent finishes, never shown to it.

They run with the task workspace as the working directory and on PYTHONPATH. Test the
behaviour the instruction asks for, not one particular implementation, so any correct fix passes.
"""

import unittest


class Acceptance(unittest.TestCase):
    def test_the_requested_behaviour(self):
        self.fail("Write the check for this task")
'''

SUITE_TEMPLATE = '''name = "{name}"
description = "{description}"
kind = "folder"

[repository]
source = "{source}"   # the repository the tasks run against (relative to this folder)
commit = "{commit}"   # every task starts from this commit
exclude = []          # paths removed from each task's workspace

[tests]
command = "{test_command}"

[sets]
# smoke = ["first-task"]
'''


def suite_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="agent-lab suite", description="Inspect, validate or create task suites.")
    sub = parser.add_subparsers(dest="action")
    sub.add_parser("list", help="list the suites found (the default)")
    show = sub.add_parser("show", help="list a suite's tasks and sets")
    show.add_argument("suite", nargs="?", default=suites.DEFAULT_SUITE)
    validate = sub.add_parser("validate", help="check that every task is well formed and solvable")
    validate.add_argument("suite", nargs="?", default=suites.DEFAULT_SUITE)
    validate.add_argument("--tasks", help="a set name or comma-separated task IDs (default: all)")
    new = sub.add_parser("new", help="add a task folder from a template")
    new.add_argument("suite")
    new.add_argument("task_id")
    new.add_argument("--read-only", action="store_true", help="a question task: no file changes, no checks")
    new.add_argument("--type", default=None)
    init = sub.add_parser("init", help="create a suite pinned to a repository's current commit")
    init.add_argument("name")
    init.add_argument("--source", required=True, help="the repository the tasks run against")
    init.add_argument("--dir", type=Path, default=suites.PROJECT_DIR, help="where to create it (default: suites/)")
    init.add_argument("--test-command", default="python -m unittest discover -s tests -v")
    init.add_argument("--description", default="")
    args = parser.parse_args(argv or ["list"])

    if args.action == "show":
        suite = load_suite(args.suite)
        info = suite.describe()
        print(f"{suite.name}  [{suite.kind}]  commit {str(info.get('commit', ''))[:12]}")
        if suite.description:
            print(textwrap.indent(textwrap.fill(suite.description, 96), "  "))
        for name, ids in suite.sets().items():
            default = " (default)" if name == suite.default_set() else ""
            print(f"  set {name}{default}: {len(ids)} tasks")
        print()
        for task in suite.tasks():
            kind = "edit" if task.edits else "read"
            extras = []
            if isinstance(suite, FolderSuite):
                extras = [label for label, present in (
                    ("checks", suite.checks_dir(task) is not None),
                    ("solution", (suite.task_dir(task.id) / "solution.patch").is_file()),
                ) if present]
            print(f"  {task.id:44} {task.type:26} {task.difficulty:7} {kind}  {' '.join(extras)}")
        return
    if args.action == "validate":
        suite = load_suite(args.suite)
        task_ids = [task.id for task in suite.select(args.tasks or "all")]
        print(f"Validating {len(task_ids)} task(s) of {suite.name}...", flush=True)

        def log(task_id: str, issues: list) -> None:
            print(f"  {'ok  ' if not issues else 'FAIL'} {task_id}", flush=True)
            for issue in issues:
                print(textwrap.indent(issue.message, "         "), flush=True)

        issues = suite.validate(task_ids, log=log)
        for issue in (item for item in issues if item.task is None):
            print(f"  FAIL suite: {issue.message}")
        if issues:
            raise SystemExit(f"{len({issue.task for issue in issues})} task(s) have problems.")
        print("All tasks are valid.")
        return
    if args.action == "new":
        suite = load_suite(args.suite)
        if not isinstance(suite, FolderSuite):
            raise SuiteError("Only folder suites can have tasks added")
        if not args.task_id.replace("-", "").replace("_", "").isalnum():
            raise SuiteError("Task IDs use letters, digits, - and _")
        task_dir = suite.task_dir(args.task_id)
        if task_dir.exists():
            raise SuiteError(f"{task_dir} already exists")
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(TASK_TEMPLATE.format(
            type=args.type or ("code_understanding" if args.read_only else "bug_fix"),
            order=len(suite.tasks()) + 1,
            files="[]" if args.read_only else '["path/to/file.py", "tests/test_file.py"]',
            evidence='evidence_files = ["path/to/file.py"]   # files the answer must be based on\n' if args.read_only else "",
            answer=ANSWER_TEMPLATE if args.read_only else "",
        ), encoding="utf-8")
        steps = [f"Created {task_dir}/task.toml. Fill it in, then:"]
        if not args.read_only:
            (task_dir / "checks").mkdir()
            (task_dir / "checks" / "test_accept.py").write_text(CHECK_TEMPLATE, encoding="utf-8")
            steps += [
                "  1. write the hidden checks in checks/test_accept.py;",
                f"  2. make the fix in a checkout of commit {suite.commit[:12]} and save it: git diff > {task_dir}/solution.patch;",
                f"  3. agent-lab suite validate {suite.name} --tasks {args.task_id}",
            ]
        else:
            steps.append(f"  agent-lab suite validate {suite.name} --tasks {args.task_id}")
        print("\n".join(steps))
        return
    if args.action == "init":
        source = Path(args.source).expanduser().resolve()
        try:
            commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                    check=True, capture_output=True, text=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise SuiteError(f"{source} is not a git repository with a commit") from None
        root = args.dir / args.name
        if root.exists():
            raise SuiteError(f"{root} already exists")
        (root / "tasks").mkdir(parents=True)
        relative = Path(os.path.relpath(source, root.resolve())).as_posix()
        (root / "suite.toml").write_text(SUITE_TEMPLATE.format(
            name=args.name, description=args.description, source=relative, commit=commit,
            test_command=args.test_command,
        ), encoding="utf-8")
        print(f"Created {root}/suite.toml, pinned to {commit[:12]}. Add tasks with: agent-lab suite new {args.name} TASK_ID")
        if args.dir != suites.PROJECT_DIR:
            print(f"Make it findable with AGENT_LAB_SUITES={args.dir} or pass the folder path to --suite.")
        return
    found = suites.find_suites()
    if not found:
        print("No suites found. Create one with: agent-lab suite init NAME --source PATH")
    for name, root in sorted(found.items()):
        suite = load_suite(root)
        print(f"{name}  [{suite.kind}]  {len(suite.tasks())} tasks  {root}")
        if suite.description:
            print(textwrap.indent(textwrap.fill(suite.description, 96), "    "))

