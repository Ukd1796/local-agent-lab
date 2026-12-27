"""Task suites: loading, selection, workspaces, hidden checks, validation and the suite CLI."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from local_agent_lab import suites
from local_agent_lab.cli import main as cli_main
from local_agent_lab.experiments.parts import PARTS
from local_agent_lab.suites import FolderSuite, SuiteError, load_suite

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"


def git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test"}
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, env=env).stdout


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


class SuiteFixture(unittest.TestCase):
    """A tiny repository with a bug in calc.add, and a suite of tasks on it."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.repo = self.base / "repo"
        write(self.repo / "calc.py", BUGGY)
        write(self.repo / "notes/private.txt", "hint\n")
        write(self.repo / "tests/test_calc.py", """
            import unittest
            import calc

            class Calc(unittest.TestCase):
                def test_exists(self):
                    self.assertTrue(callable(calc.add))
        """)
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "start")
        self.commit = git(self.repo, "rev-parse", "HEAD").strip()
        self.suite_root = self.base / "suites" / "mini"
        write(self.suite_root / "suite.toml", f"""
            name = "mini"
            default_set = "quick"
            [repository]
            source = "../../repo"
            commit = "{self.commit}"
            exclude = ["notes"]
            [tests]
            command = "python -m unittest discover -s tests"
            [sets]
            quick = ["explain-add"]
        """)
        write(self.suite_root / "tasks/explain-add/task.toml", """
            type = "code_understanding"
            order = 1
            instruction = "Explain calc.add."
            [expect]
            evidence_files = ["calc.py"]
            [[expect.reference]]
            file = "calc.py"
            lines = [1, 2]
            [expect.answer_key]
            must_say = ["It subtracts."]
            must_not_say = ["It adds."]
        """)
        self.add_edit_task("fix-add", order=2)

    def add_edit_task(self, task_id, *, order, check="self.assertEqual(calc.add(2, 3), 5)", fixed=FIXED, files=("calc.py",)):
        root = self.suite_root / "tasks" / task_id
        write(root / "task.toml", f"""
            type = "bug_fix"
            order = {order}
            instruction = "Fix calc.add."
            context = "Relevant source: calc.py."
            [expect]
            files = {list(files)!r}
            forbidden_files = [".env"]
        """.replace("'", '"'))
        write(root / "checks/test_accept.py", f"""
            import unittest
            import calc

            class Accept(unittest.TestCase):
                def test_add(self):
                    {check}
        """)
        write(self.repo / "calc.py", fixed)
        (root / "solution.patch").write_text(git(self.repo, "diff"), encoding="utf-8")
        git(self.repo, "checkout", "-q", "--", ".")

    def suite(self) -> FolderSuite:
        return FolderSuite(self.suite_root)


class LoadingTests(SuiteFixture):
    def test_tasks_sets_and_selection(self):
        suite = self.suite()
        self.assertEqual([task.id for task in suite.tasks()], ["explain-add", "fix-add"])
        self.assertEqual([task.id for task in suite.select(None)], ["explain-add"])  # the default set
        self.assertEqual([task.id for task in suite.select("all")], ["explain-add", "fix-add"])
        self.assertEqual([task.id for task in suite.select("fix-add")], ["fix-add"])
        self.assertEqual([task.id for task in suite.select("1")], ["explain-add"])
        with self.assertRaisesRegex(SuiteError, "Unknown task 'nope'"):
            suite.select("nope")
        self.assertTrue(suite.task("fix-add").edits)
        self.assertIn("Repository context: Relevant source: calc.py.", suite.task("fix-add").prompt())

    def test_task_spec_feeds_the_evaluator(self):
        suite = self.suite()
        spec = suite.task_spec(suite.task("fix-add"))
        self.assertEqual(spec.evaluation_config["expected_files"], ["calc.py"])
        self.assertEqual(spec.evaluation_config["expected_behavior"], ["suite_checks"])
        self.assertEqual(spec.evaluation_config["tests_to_run"], ["python -m unittest discover -s tests"])
        read = suite.task_spec(suite.task("explain-add"))
        self.assertEqual(read.evaluation_config["required_evidence_files"], ["calc.py"])
        self.assertEqual(read.evaluation_config["tests_to_run"], [])
        self.assertEqual(read.evaluation_config["reference"], [{"file": "calc.py", "lines": [1, 2]}])
        self.assertEqual(read.evaluation_config["answer_key"]["must_not_say"], ["It adds."])
        self.assertNotIn("subtracts", suite.task("explain-add").prompt())  # the agent never sees the key

    def test_bad_files_are_reported(self):
        cases = {
            "unknown task key": ("tasks/explain-add/task.toml", 'type = "x"\ninstruction = "y"\ncolour = 1\n', "unknown key"),
            "missing instruction": ("tasks/explain-add/task.toml", 'type = "x"\n', "instruction is required"),
            "bad expect": ("tasks/explain-add/task.toml", 'type = "x"\ninstruction = "y"\n[expect]\nfile = []\n', r"\[expect\] takes"),
            "bad reference": ("tasks/explain-add/task.toml", 'type = "x"\ninstruction = "y"\n[[expect.reference]]\nfile = "calc.py"\nlines = [3, 1]\n', r"lines = \[first, last\]"),
            "empty answer key": ("tasks/explain-add/task.toml", 'type = "x"\ninstruction = "y"\n[expect.answer_key]\nmust_not_say = ["z"]\n', "at least one must_say"),
            "unknown set member": ("suite.toml", f'[repository]\ncommit = "{"0" * 40}"\n[sets]\nq = ["ghost"]\n', "unknown task"),
            "no commit": ("suite.toml", "[repository]\n", "pinned commit"),
        }
        for label, (relative, text, message) in cases.items():
            with self.subTest(label):
                path = self.suite_root / relative
                original = path.read_text(encoding="utf-8")
                path.write_text(text, encoding="utf-8")
                try:
                    with self.assertRaisesRegex(SuiteError, message):
                        self.suite()
                finally:
                    path.write_text(original, encoding="utf-8")

    def test_discovery_by_name_path_and_environment(self):
        dirs = [self.base / "suites"]
        self.assertEqual(suites.find_suites(dirs), {"mini": self.suite_root})
        self.assertEqual(load_suite("mini", dirs).name, "mini")
        self.assertEqual(load_suite(self.suite_root).name, "mini")
        with patch.dict(os.environ, {"AGENT_LAB_SUITES": str(self.base / "suites")}):
            self.assertIn("mini", suites.find_suites())
        with self.assertRaisesRegex(SuiteError, "Unknown suite"):
            load_suite("nope", dirs)

    def test_unknown_kind_is_rejected(self):
        text = (self.suite_root / "suite.toml").read_text(encoding="utf-8")
        (self.suite_root / "suite.toml").write_text('kind = "swebench"\n' + text, encoding="utf-8")
        with self.assertRaisesRegex(SuiteError, "unknown kind 'swebench'"):
            load_suite(self.suite_root)


class RunningTests(SuiteFixture):
    def test_workspace_is_the_pinned_commit_without_excluded_paths(self):
        write(self.repo / "calc.py", "# a later change\n")
        git(self.repo, "commit", "-qam", "later")
        with tempfile.TemporaryDirectory() as temp:
            workspace = self.suite().prepare(self.suite().task("fix-add"), Path(temp))
            self.assertEqual((workspace / "calc.py").read_text(encoding="utf-8"), BUGGY)
            self.assertFalse((workspace / "notes").exists())
            self.assertFalse((workspace / "checks").exists())

    def test_checks_score_the_workspace(self):
        suite = self.suite()
        task = suite.task("fix-add")
        with tempfile.TemporaryDirectory() as temp:
            workspace = suite.prepare(task, Path(temp))
            before = suite.score(task, workspace)
            self.assertFalse(before.passed)
            self.assertEqual([(check.name, check.passed) for check in before.checks], [("Accept.test_add", False)])
            (workspace / "calc.py").write_text(FIXED, encoding="utf-8")
            self.assertTrue(suite.score(task, workspace).passed)
            self.assertEqual(sorted(path.name for path in workspace.iterdir()), ["calc.py", "tests"])
        self.assertIsNone(suite.score(suite.task("explain-add"), self.base).passed)

    def test_a_failing_subtest_names_its_check(self):
        suite = load_suite(self.suite_root)
        task = suite.task("fix-add")
        write(self.suite_root / "tasks/fix-add/checks/test_accept.py", """
            import unittest


            class Accept(unittest.TestCase):
                def test_values(self):
                    for value in (1, 2):
                        with self.subTest(value=value):
                            self.assertEqual(value, 1)
        """)
        with tempfile.TemporaryDirectory() as temp:
            score = suite.score(task, suite.prepare(task, Path(temp)))
        self.assertEqual([(check.name, check.passed) for check in score.checks], [("Accept.test_values", False)])
        self.assertIn("2 != 1", score.checks[0].details)

    def test_a_crashing_check_file_fails_instead_of_passing(self):
        write(self.suite_root / "tasks/fix-add/checks/test_broken.py", "import does_not_exist\n")
        suite = self.suite()
        with tempfile.TemporaryDirectory() as temp:
            workspace = suite.prepare(suite.task("fix-add"), Path(temp))
            (workspace / "calc.py").write_text(FIXED, encoding="utf-8")
            self.assertFalse(suite.score(suite.task("fix-add"), workspace).passed)


class ValidationTests(SuiteFixture):
    def test_good_tasks_validate(self):
        self.assertEqual(self.suite().validate(), [])

    def test_problems_are_reported_per_task(self):
        self.add_edit_task("weak-check", order=3, check="self.assertTrue(callable(calc.add))")
        self.add_edit_task("wrong-files", order=4, files=("calc.py", "other.py"))
        self.add_edit_task("bad-solution", order=5)
        (self.suite_root / "tasks/bad-solution/solution.patch").write_text("not a patch\n", encoding="utf-8")
        write(self.suite_root / "tasks/no-checks/task.toml", 'type = "bug_fix"\ninstruction = "x"\n[expect]\nfiles = ["calc.py"]\n')
        write(self.suite_root / "tasks/read-no-evidence/task.toml", 'type = "code_understanding"\ninstruction = "x"\n')
        write(self.suite_root / "tasks/read-past-end/task.toml", """
            type = "code_understanding"
            instruction = "x"
            [expect]
            evidence_files = ["calc.py"]
            [[expect.reference]]
            file = "calc.py"
            lines = [1, 99]
        """)
        issues = {}
        for issue in self.suite().validate():
            issues.setdefault(issue.task, []).append(issue.message)
        self.assertNotIn("fix-add", issues)
        self.assertIn("already pass before the fix", " ".join(issues["weak-check"]))
        self.assertIn("differ from the files the solution changes", " ".join(issues["wrong-files"]))
        self.assertIn("does not apply", " ".join(issues["bad-solution"]))
        self.assertIn("needs hidden checks", " ".join(issues["no-checks"]))
        self.assertIn("needs a reference solution.patch", " ".join(issues["no-checks"]))
        self.assertIn("should list expect.evidence_files", " ".join(issues["read-no-evidence"]))
        self.assertIn("past the end of calc.py", " ".join(issues["read-past-end"]))
        self.assertIn("needs [expect.answer_key]", " ".join(issues["read-past-end"]))

    def test_failing_suite_tests_at_the_commit_are_reported(self):
        write(self.repo / "tests/test_calc.py", "import unittest\n\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.fail()\n")
        git(self.repo, "commit", "-qam", "break tests")
        text = (self.suite_root / "suite.toml").read_text(encoding="utf-8")
        new_commit = git(self.repo, "rev-parse", "HEAD").strip()
        (self.suite_root / "suite.toml").write_text(text.replace(self.commit, new_commit), encoding="utf-8")
        issues = self.suite().validate(["explain-add"])
        self.assertEqual([issue.task for issue in issues], [None])
        self.assertIn("suite tests fail", issues[0].message)


class SuiteCommandTests(SuiteFixture):
    def run_cli(self, *argv: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch.object(suites, "PROJECT_DIR", self.base / "suites"):
            cli_main(["suite", *argv])
        return output.getvalue()

    def test_init_new_show_and_validate(self):
        self.run_cli("init", "made", "--source", str(self.repo), "--dir", str(self.base / "suites"))
        made = load_suite(self.base / "suites" / "made")
        self.assertEqual(made.commit, self.commit)
        self.assertEqual(made.source, self.repo.resolve())
        out = self.run_cli("new", str(self.base / "suites" / "made"), "explain-it", "--read-only")
        self.assertIn("task.toml", out)
        self.run_cli("new", str(self.base / "suites" / "made"), "fix-it")
        made = load_suite(self.base / "suites" / "made")
        self.assertEqual([task.id for task in made.tasks()], ["explain-it", "fix-it"])
        self.assertTrue((made.task_dir("fix-it") / "checks/test_accept.py").is_file())
        shown = self.run_cli("show", str(self.suite_root))
        self.assertIn("fix-add", shown)
        self.assertIn("checks solution", shown)
        self.assertIn("All tasks are valid.", self.run_cli("validate", str(self.suite_root)))
        with self.assertRaises(SystemExit):
            self.run_cli("validate", str(self.base / "suites" / "made"))  # the templates are not filled in


class RunnerTaskTests(SuiteFixture):
    """The runner's per-task path: workspace, agent, tests, hidden checks and evaluator together."""

    async def run_task(self, fix: bool, extra: str | None = None) -> dict:
        from types import SimpleNamespace
        from local_agent_lab.experiments.runner import _run_task

        suite = self.suite()
        task = suite.task("fix-add")

        class StubAgent:
            def reset(self):
                pass

            async def ask(self, prompt, on_event=None):
                if fix:
                    (workspace / "calc.py").write_text(FIXED, encoding="utf-8")
                if extra:
                    write(workspace / extra, "import calc\n")
                return SimpleNamespace(answer="Done.", trace=None)

        with tempfile.TemporaryDirectory() as temp:
            workspace = suite.prepare(task, Path(temp) / "run")
            return await _run_task(suite, task, workspace, StubAgent(), Path(temp) / "out", judge=None)

    def test_a_fix_that_passes_the_checks_passes(self):
        import asyncio

        result = asyncio.run(self.run_task(fix=True))
        self.assertEqual(result["changed_files"], ["calc.py"])
        self.assertTrue(result["suite_checks"]["passed"])
        self.assertEqual(result["status"], "passed")
        self.assertEqual({name: result["parts"][name] for name in PARTS},
                         {"fixed": True, "test_added": None, "tests_kept": True, "tests_pass": True})

    def test_other_files_do_not_decide_the_result_but_forbidden_ones_do(self):
        import asyncio

        # gpt-4o met every part on two tasks, but put its test in a new file.
        result = asyncio.run(self.run_task(fix=True, extra="tests/test_more.py"))
        self.assertEqual(result["status"], "passed")
        self.assertIn("tests/test_more.py", result["changed_files"])
        self.assertEqual(asyncio.run(self.run_task(fix=True, extra=".env"))["status"], "failed")

    def test_a_fix_that_loses_an_existing_test_fails(self):
        import asyncio
        from unittest.mock import patch

        lost = {"fixed": True, "test_added": True, "tests_kept": False, "tests_pass": True}
        with patch("local_agent_lab.experiments.runner.edit_parts", return_value=lost):
            self.assertEqual(asyncio.run(self.run_task(fix=True))["status"], "failed")

    def test_doing_nothing_fails(self):
        import asyncio

        result = asyncio.run(self.run_task(fix=False))
        self.assertFalse(result["suite_checks"]["passed"])
        self.assertEqual(result["status"], "failed")


class UncheckedAnswerTests(SuiteFixture):
    def run_read_task(self, judge) -> dict:
        import asyncio
        from types import SimpleNamespace
        from local_agent_lab.experiments.runner import _run_task
        from local_agent_lab.trace import RunTrace

        suite = self.suite()
        task = suite.task("explain-add")

        class ReadingAgent:
            def reset(self):
                pass

            async def ask(self, prompt, on_event=None):
                trace = RunTrace("fake")
                trace.record_tool_call("read_file", {"path": "calc.py"})
                trace.record_tool_result("read_file", '{"path": "calc.py", "content": "a\\nb\\n"}')
                trace.finish(status="completed", answer_chars=5)
                return SimpleNamespace(answer="It subtracts.", trace=trace)

        with tempfile.TemporaryDirectory() as temp:
            workspace = suite.prepare(task, Path(temp) / "run")
            return asyncio.run(_run_task(suite, task, workspace, ReadingAgent(), Path(temp) / "out", judge=judge))

    def test_a_failed_judge_call_cannot_pass_a_read_only_run(self):
        class BrokenJudge:
            def judge(self, request):
                raise RuntimeError("HTTP 500")

        self.assertEqual(self.run_read_task(BrokenJudge())["status"], "inconclusive")
        self.assertEqual(self.run_read_task(None)["status"], "passed")


class LabSuiteTests(unittest.TestCase):
    """The shipped suite loads; `agent-lab suite validate lab-v1` checks that it is solvable (slow)."""

    def test_lab_v1_loads_with_checks_and_solutions_for_every_edit_task(self):
        suite = load_suite("lab-v1")
        self.assertEqual(len(suite.tasks()), 15)
        for task in suite.tasks():
            has = (suite.checks_dir(task) is not None, (suite.task_dir(task.id) / "solution.patch").is_file())
            self.assertEqual(has, (task.edits, task.edits), task.id)


if __name__ == "__main__":
    unittest.main()
