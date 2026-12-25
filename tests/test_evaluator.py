from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent_lab.evaluation import (
    FinalEnvironment,
    JudgeAssessment,
    TestExecution,
    evaluate,
    load_execution_trace,
    summarize_test_output,
)
from local_agent_lab.evaluation.models import JudgeRequest
from local_agent_lab.task_spec import TaskSpec


def event(sequence: int, kind: str, **data):
    return {"sequence": sequence, "kind": kind, "timestamp": "2026-12-15T12:00:00+00:00", "data": data}


class FakeJudge:
    def __init__(self, assessment: JudgeAssessment):
        self.assessment = assessment
        self.request: JudgeRequest | None = None

    def judge(self, request: JudgeRequest) -> JudgeAssessment:
        self.request = request
        return self.assessment


class EvaluatorTests(unittest.TestCase):
    def test_deterministic_task_outcome_checks(self):
        task = TaskSpec(
            task_id="edit-config",
            task_type="code_modification",
            instruction="Update config and verify it.",
            expected_outcome="The config is updated and tests pass.",
            evaluation_config={
                "expected_files": ["src/config.py"],
                "forbidden_files": [".env"],
                "tests_to_run": ["unit tests"],
                "expected_behavior": ["default is preserved"],
                "required_evidence_files": ["src/config.py"],
            },
        )
        trace = {
            "events": [
                event(1, "tool_evidence", tool="read_file", success=True, source="project/src/config.py"),
            ],
        }
        environment = FinalEnvironment(
            modified_files=["project/src/config.py"],
            test_results=[TestExecution("unit tests", True, 0)],
            behavior_results={"default is preserved": True},
        )

        result = evaluate(task, trace, environment)

        self.assertEqual(result.task_outcome.status, "pass")
        self.assertEqual(result.overall_status, "passed")
        self.assertTrue(all(check.status == "pass" for check in result.task_outcome.checks))

    def test_missing_required_evidence_fails_outcome(self):
        task = TaskSpec(
            task_id="explain-two-files", task_type="code_understanding", instruction="Explain integration.",
            evaluation_config={"required_evidence_files": ["pkg/a.py", "pkg/b.py"]},
        )
        trace = {
            "events": [event(1, "tool_evidence", tool="read_file", success=True, source="pkg/a.py")],
        }

        result = evaluate(task, trace, FinalEnvironment())

        check = next(item for item in result.task_outcome.checks if item.name == "required_source_evidence")
        self.assertEqual(check.status, "fail")
        self.assertEqual(check.details["missing"], ["pkg/b.py"])
        self.assertEqual(result.trajectory_evaluation.status, "partial")
        self.assertEqual(result.overall_status, "failed")

    def test_tool_checks_and_failure_recovery_metrics(self):
        task = TaskSpec(
            task_id="read-source", task_type="debugging", instruction="Read a source file.",
            evaluation_config={"required_tools": ["read_file"]},
        )
        args = {"path": "src/a.py"}
        trace = {
            "started_at": "2026-12-15T12:00:00+00:00",
            "finished_at": "2026-12-15T12:00:02+00:00",
            "events": [
                event(1, "model_request", stage="answer_generation", tool_names=["read_file"]),
                event(2, "model_response", stage="answer_generation", elapsed_ms=500, prompt_eval_count=20),
                event(3, "tool_call", tool="read_file", arguments=args),
                event(4, "tool_result", tool="read_file", success=False, result_chars=30),
                event(5, "tool_call", tool="read_file", arguments=args),
                event(6, "tool_result", tool="read_file", success=True, result_chars=100),
                event(7, "run_finished", status="completed"),
            ],
        }

        result = evaluate(task, trace, FinalEnvironment())

        self.assertEqual(result.tool_evaluation.status, "fail")
        self.assertEqual(result.recovery_evaluation.details["recovery_attempts"], 1)
        self.assertEqual(result.recovery_evaluation.details["productive_recoveries"], 1)
        self.assertTrue(result.recovery_evaluation.details["task_recovered"])
        self.assertEqual(result.runtime_metrics.tool_calls, 2)
        self.assertEqual(result.runtime_metrics.failed_tool_calls, 1)
        self.assertEqual(result.runtime_metrics.retries, 1)
        self.assertEqual(result.runtime_metrics.prompt_tokens, 20)
        self.assertEqual(result.runtime_metrics.model_latency_ms, 500)
        self.assertEqual(result.runtime_metrics.total_execution_time_ms, 2000)

    def test_optional_judge_is_provider_neutral_and_structured(self):
        task = TaskSpec(task_id="review", task_type="debugging", instruction="Fix a bug.")
        judge = FakeJudge(JudgeAssessment(0.8, "pass", "The read action targeted the relevant file."))
        trace = {"user_prompt": "Fix a bug", "events": []}

        result = evaluate(task, trace, FinalEnvironment(), judge=judge)

        self.assertEqual(result.trajectory_evaluation.status, "pass")
        self.assertIsNotNone(judge.request)
        self.assertEqual(judge.request.task["task_id"], "review")

    def _judged_environment(self, environment: FinalEnvironment) -> dict:
        task = TaskSpec(task_id="fix", task_type="bug_fix", instruction="Fix a bug and add a test.")
        judge = FakeJudge(JudgeAssessment(1.0, "pass", "ok"))
        evaluate(task, {"events": []}, environment, judge=judge)
        assert judge.request is not None
        return judge.request.environment_summary

    def test_judge_receives_diffs_of_modified_files_only(self):
        long_test = "".join(f"line {number}\n" for number in range(700))
        environment = FinalEnvironment(
            modified_files=["tests/test_a.py"],
            initial_files={"tests/test_a.py": long_test, "src/untouched.py": "x = 1\n"},
            files={
                "tests/test_a.py": long_test + "def test_regression():\n    assert True\n",
                "src/untouched.py": "x = 1\n",
            },
        )

        summary = self._judged_environment(environment)

        self.assertNotIn("files", summary)
        self.assertEqual([item["path"] for item in summary["changes"]], ["tests/test_a.py"])
        change = summary["changes"][0]
        self.assertEqual(change["representation"], "unified_diff")
        self.assertEqual(change["status"], "modified")
        self.assertIn("+def test_regression():", change["diff"])
        self.assertEqual((change["lines_added"], change["lines_removed"]), (2, 0))
        self.assertEqual((change["lines_before"], change["lines_after"]), (700, 702))

    def test_judge_diff_exposes_destructive_overwrite(self):
        original = "".join(f"def test_{number}():\n    pass\n" for number in range(300))
        environment = FinalEnvironment(
            modified_files=["tests/test_a.py"],
            initial_files={"tests/test_a.py": original},
            files={"tests/test_a.py": "def test_new():\n    pass\n"},
        )

        change = self._judged_environment(environment)["changes"][0]

        self.assertGreaterEqual(change["lines_removed"], 598)
        self.assertTrue(change["truncated"])
        self.assertLessEqual(len(change["diff"]), 8_100)

    def test_judge_falls_back_to_excerpt_without_baseline_and_tails_test_output(self):
        environment = FinalEnvironment(
            modified_files=["src/a.py"],
            files={"src/a.py": "print('hi')\n"},
            test_results=[TestExecution("unit", False, 1, "noise\n" * 1000 + "FAILED (errors=1)")],
        )

        summary = self._judged_environment(environment)

        change = summary["changes"][0]
        self.assertEqual(change["representation"], "final_content_excerpt")
        self.assertEqual(change["status"], "unknown")
        test = summary["test_results"][0]
        self.assertTrue(test["output_tail"].endswith("FAILED (errors=1)"))
        self.assertTrue(test["output_truncated"])
        self.assertLessEqual(len(test["output_tail"]), 2_100)

    def test_summarize_unittest_output_names_failures_and_loader_errors(self):
        output = (
            "test_ok (tests.test_a.A.test_ok) ... ok\n"
            "test_bad (tests.test_a.A.test_bad) ... FAIL\n"
            "test_tool_dispatch (unittest.loader._FailedTest.test_tool_dispatch) ... ERROR\n\n"
            "======================================================================\n"
            "ERROR: test_tool_dispatch (unittest.loader._FailedTest.test_tool_dispatch)\n"
            "ImportError: Failed to import test module: test_tool_dispatch\n"
            "======================================================================\n"
            "FAIL: test_bad (tests.test_a.A.test_bad)\n"
            "AssertionError: 1 != 2\n"
            "----------------------------------------------------------------------\n"
            "Ran 3 tests in 0.010s\n\nFAILED (failures=1, errors=1)"
        )

        summary = summarize_test_output(output)

        self.assertEqual(summary.tests_run, 3)
        self.assertEqual(summary.failed_tests, [
            "ERROR: unittest.loader._FailedTest.test_tool_dispatch",
            "FAIL: tests.test_a.A.test_bad",
        ])

    def test_summarize_pytest_output(self):
        output = (
            "FAILED tests/test_a.py::test_bad - AssertionError\n"
            "ERROR tests/test_b.py::test_setup\n"
            "========== 1 failed, 4 passed, 1 error in 0.12s ==========\n"
        )

        summary = summarize_test_output(output)

        self.assertEqual(summary.tests_run, 6)
        self.assertEqual(summary.failed_tests, ["FAILED: tests/test_a.py::test_bad", "ERROR: tests/test_b.py::test_setup"])

    def test_failed_test_check_reports_names_and_output_tail(self):
        task = TaskSpec(
            task_id="fix", task_type="bug_fix", instruction="Fix it.",
            evaluation_config={"tests_to_run": ["unit"]},
        )
        output = "FAIL: test_bad (tests.test_a.A.test_bad)\n" + "trace\n" * 800 + "Ran 9 tests in 0.1s\nFAILED (failures=1)"
        failing = FinalEnvironment(test_results=[TestExecution("unit", False, 1, output)])
        passing = FinalEnvironment(test_results=[TestExecution("unit", True, 0, "Ran 9 tests in 0.1s\nOK")])

        failed_check = evaluate(task, {"events": []}, failing).task_outcome.checks[0]
        passed_check = evaluate(task, {"events": []}, passing).task_outcome.checks[0]

        self.assertEqual(failed_check.status, "fail")
        self.assertEqual(failed_check.details["tests_run"], 9)
        self.assertEqual(failed_check.details["failed_tests"], ["FAIL: tests.test_a.A.test_bad"])
        self.assertTrue(failed_check.details["output_tail"].endswith("FAILED (failures=1)"))
        self.assertEqual(passed_check.details["tests_run"], 9)
        self.assertNotIn("output_tail", passed_check.details)

    @staticmethod
    def _check(result, name):
        return next(item for item in result.task_outcome.checks if item.name == name)

    def test_run_2_style_overwrite_fails_despite_expected_files_modified(self):
        # Reconstructs run 2: correct source fix, but write_file replaced a
        # 651-line test file with a short one.
        task = TaskSpec(
            task_id="fix", task_type="bug_fix", instruction="Fix and add a regression test.",
            evaluation_config={
                "expected_files": ["src/state.py", "tests/test_state.py"],
                "tests_to_run": ["unit"],
            },
        )
        source = "".join(f"line {number}\n" for number in range(60))
        tests_before = "".join(f"def test_{number}():\n    pass\n" for number in range(325)) + "\n"
        tests_after = "def test_regression():\n    assert True\n"
        environment = FinalEnvironment(
            modified_files=["src/state.py", "tests/test_state.py"],
            initial_files={"src/state.py": source, "tests/test_state.py": tests_before},
            files={"src/state.py": source + "guard = True\n", "tests/test_state.py": tests_after},
            initial_test_results=[TestExecution("unit", True, 0, "Ran 33 tests in 0.1s\nOK")],
            test_results=[TestExecution("unit", True, 0, "Ran 1 test in 0.1s\nOK")],
        )

        result = evaluate(task, {"events": []}, environment)

        self.assertEqual(self._check(result, "expected_files_modified").status, "pass")
        deletions = self._check(result, "no_destructive_deletions")
        self.assertEqual(deletions.status, "fail")
        self.assertEqual(deletions.details["destructive"], ["tests/test_state.py"])
        count = self._check(result, "test_count_not_reduced:unit")
        self.assertEqual(count.status, "fail")
        self.assertEqual((count.details["tests_before"], count.details["tests_after"]), (33, 1))
        self.assertEqual(result.task_outcome.status, "fail")
        self.assertEqual(result.overall_status, "failed")

    def test_focused_change_passes_new_checks(self):
        task = TaskSpec(
            task_id="fix", task_type="bug_fix", instruction="Fix and add a regression test.",
            evaluation_config={"expected_files": ["src/state.py"], "tests_to_run": ["unit"]},
        )
        source = "".join(f"line {number}\n" for number in range(60))
        environment = FinalEnvironment(
            modified_files=["src/state.py"],
            initial_files={"src/state.py": source},
            files={"src/state.py": source.replace("line 3\n", "line 3 fixed\n")},
            initial_test_results=[TestExecution("unit", True, 0, "Ran 9 tests in 0.1s\nOK")],
            test_results=[TestExecution("unit", True, 0, "Ran 10 tests in 0.1s\nOK")],
        )

        result = evaluate(task, {"events": []}, environment)

        self.assertEqual(self._check(result, "unexpected_files_modified").status, "pass")
        self.assertEqual(self._check(result, "no_destructive_deletions").status, "pass")
        count = self._check(result, "test_count_not_reduced:unit")
        self.assertEqual((count.status, count.details["tests_added"]), ("pass", 1))
        self.assertEqual(result.overall_status, "passed")

    def test_unexpected_files_warn_by_default_and_can_fail_or_be_allowed(self):
        environment = FinalEnvironment(modified_files=["src/a.py", "notes.txt", ".env"])

        def outcome(**config):
            task = TaskSpec(
                task_id="t", task_type="bug_fix", instruction="x",
                evaluation_config={"expected_files": ["src/a.py"], "forbidden_files": [".env"], **config},
            )
            return evaluate(task, {"events": []}, environment)

        default = self._check(outcome(), "unexpected_files_modified")
        self.assertEqual(default.status, "warning")
        self.assertEqual(default.details["unexpected"], ["notes.txt"])  # .env is reported as forbidden
        self.assertEqual(self._check(outcome(unexpected_files="fail"), "unexpected_files_modified").status, "fail")
        allowed = outcome(allowed_extra_files=["notes.txt"])
        self.assertEqual(self._check(allowed, "unexpected_files_modified").status, "pass")

    def test_deletion_check_can_be_disabled_and_skips_new_files(self):
        long_file = "".join(f"line {number}\n" for number in range(40))
        environment = FinalEnvironment(
            modified_files=["src/a.py", "src/new.py"],
            initial_files={"src/a.py": long_file},
            files={"src/a.py": "x\n", "src/new.py": "y\n"},
        )

        def deletion(**config):
            task = TaskSpec(task_id="t", task_type="refactor", instruction="x", evaluation_config=config)
            return self._check(evaluate(task, {"events": []}, environment), "no_destructive_deletions")

        enabled = deletion()
        self.assertEqual(enabled.status, "fail")
        self.assertEqual([item["path"] for item in enabled.details["files"]], ["src/a.py"])
        self.assertEqual(deletion(max_deletion_ratio=None).status, "not_evaluated")
        self.assertEqual(deletion(max_deletion_ratio=1.0).status, "pass")

    def _judge_request(self, evaluation_config: dict) -> JudgeRequest:
        task = TaskSpec(task_id="t", task_type="code_understanding", instruction="Explain X. Do not change files.",
                        evaluation_config=evaluation_config)
        judge = FakeJudge(JudgeAssessment(1.0, "pass", "ok"))
        evaluate(task, {"events": []}, FinalEnvironment(), judge=judge)
        assert judge.request is not None
        return judge.request

    def test_judge_is_told_read_only_tasks_expect_no_changes(self):
        request = self._judge_request({"expected_files": []})

        self.assertEqual(request.environment_summary["change_expectation"]["mode"], "no_changes_expected")
        self.assertIn("empty `changes` list is the correct outcome", request.rubric)
        self.assertNotIn("For code changes", request.rubric)

    def test_judge_rubric_for_change_tasks_and_unconfigured_tasks(self):
        changes = self._judge_request({"expected_files": ["src/a.py"]})
        unspecified = self._judge_request({})

        self.assertEqual(changes.environment_summary["change_expectation"],
                         {"mode": "changes_expected", "expected_files": ["src/a.py"]})
        self.assertIn("For code changes", changes.rubric)
        self.assertNotIn("correct outcome", changes.rubric)
        self.assertEqual(unspecified.environment_summary["change_expectation"]["mode"], "unspecified")
        self.assertIn("infer it from the task instruction", unspecified.rubric)
        for rubric in (changes.rubric, unspecified.rubric):
            self.assertNotRegex(rubric, r"\.[A-Z]")  # sentences are separated by spaces

    def test_load_execution_trace_selects_session_turn(self):
        run = {"run_id": "run-1", "events": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps({"session_id": "s1", "turns": [run]}), encoding="utf-8")

            loaded = load_execution_trace(path, turn=1)

        self.assertEqual(loaded["run_id"], "run-1")


if __name__ == "__main__":
    unittest.main()
