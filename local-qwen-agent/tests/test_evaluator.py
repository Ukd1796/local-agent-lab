from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_evaluator import (
    FinalEnvironment,
    JudgeAssessment,
    TestExecution,
    evaluate,
    load_execution_trace,
)
from agent_evaluator.models import JudgeRequest
from qwen_agent.task_spec import TaskSpec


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

    def test_load_execution_trace_selects_session_turn(self):
        run = {"run_id": "run-1", "events": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps({"session_id": "s1", "turns": [run]}), encoding="utf-8")

            loaded = load_execution_trace(path, turn=1)

        self.assertEqual(loaded["run_id"], "run-1")


if __name__ == "__main__":
    unittest.main()
