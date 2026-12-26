"""Read-only tasks: the lines the agent must have seen, and answers checked against the answer key."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from local_agent_lab.evaluation import FinalEnvironment, JudgeAssessment, OpenAIJudge, evaluate
from local_agent_lab.task_spec import TaskSpec

SOURCE = "".join(f"line {number}\n" for number in range(1, 41))
KEY = {"must_say": ["Zero raises an error.", "The end is inclusive."], "must_not_say": ["Zero becomes one."]}


def task() -> TaskSpec:
    return TaskSpec("read", "code_understanding", "Explain it.", evaluation_config={
        "expected_files": [], "required_evidence_files": ["a.py"],
        "reference": [{"file": "a.py", "lines": [10, 20]}], "answer_key": KEY,
    })


def trace(*reads: dict) -> dict:
    events = [
        {"sequence": number, "kind": "tool_evidence",
         "data": {"tool": "read_file", "success": True, "source": "a.py", "content": "x", **read}}
        for number, read in enumerate(reads, 1)
    ]
    return {"assistant_response": "Zero raises an error.", "events": events}


def reply(statements: list[dict], reason: str = "ok") -> SimpleNamespace:
    content = json.dumps({"statements": statements, "reason": reason})
    return SimpleNamespace(is_error=False, json=lambda: {"choices": [{"message": {"content": content}}]})


def stated(*values: bool) -> list[dict]:
    return [{"id": f"S{number}", "quote": "", "stated": value} for number, value in enumerate(values, 1)]


class ReferenceLinesTests(unittest.TestCase):
    def status(self, *reads: dict) -> str:
        result = evaluate(task(), trace(*reads), FinalEnvironment(initial_files={"a.py": SOURCE}))
        return next(check.status for check in result.task_outcome.checks if check.name == "reference_lines_read")

    def test_every_reference_line_must_have_been_seen(self):
        self.assertEqual(self.status({"start_line": 1, "end_line": 40}), "pass")
        self.assertEqual(self.status({"start_line": 1, "end_line": 9}), "fail")
        self.assertEqual(self.status({"start_line": 10, "end_line": 19}), "fail")
        self.assertEqual(self.status({"start_line": 1, "end_line": 14}, {"start_line": 15, "end_line": 20}), "pass")
        self.assertEqual(self.status({"start_line": 1, "end_line": 40, "source": "b.py"}), "fail")

    def test_lines_cut_before_they_reached_the_model_do_not_count(self):
        self.assertEqual(self.status({"start_line": 1, "end_line": 40, "last_line_seen": 15}), "fail")
        self.assertEqual(self.status({"start_line": 1, "end_line": 40, "last_line_seen": 20}), "pass")


class AnswerKeyTests(unittest.TestCase):
    def judged(self, response) -> tuple[dict, dict]:
        with patch("local_agent_lab.evaluation.openai_judge.httpx.post", return_value=response) as post:
            result = evaluate(
                task(), trace({"start_line": 1, "end_line": 9}), FinalEnvironment(initial_files={"a.py": SOURCE}),
                judge=OpenAIJudge(api_key="test"),
            )
        return result.trajectory_evaluation, post.call_args.kwargs["json"]

    def test_the_judge_gets_the_right_lines_and_is_not_told_which_statements_are_wrong(self):
        _, payload = self.judged(reply(stated(True, True, False)))
        sent = json.loads(payload["messages"][1]["content"])
        self.assertTrue(sent["source_code"][0]["content"].startswith("line 10\n"))
        self.assertTrue(sent["source_code"][0]["content"].endswith("line 20\n"))
        self.assertEqual([item["id"] for item in sent["statements"]], ["S1", "S2", "S3"])
        self.assertNotIn("must_not_say", json.dumps(payload))

    def test_a_pass_needs_every_fact_and_no_mistake(self):
        for values, expected, score in (
            ((True, True, False), "pass", 1.0), ((True, False, False), "fail", 0.667), ((True, True, True), "fail", 0.667),
        ):
            with self.subTest(values):
                evaluation, _ = self.judged(reply(stated(*values)))
                check = next(item for item in evaluation.checks if item.name == "semantic_progress")
                self.assertEqual((check.status, check.details["score"]), (expected, score))
                self.assertEqual(len(check.details["answer_points"]), 3)

    def test_a_missing_or_repeated_verdict_is_a_judge_error(self):
        for statements in (stated(True, True), stated(True, True, False) + stated(True)):
            evaluation, _ = self.judged(reply(statements))
            self.assertEqual(evaluation.status, "not_evaluated")
            self.assertIn("one verdict per statement", evaluation.details["judge_error"])

    def test_assessment_records_which_points_were_met(self):
        from local_agent_lab.evaluation.models import AnswerPoint

        assessment = JudgeAssessment.from_points(
            [AnswerPoint("S1", "fact", True), AnswerPoint("S2", "mistake", False)], {"S1": True, "S2": True}, "why",
        )
        self.assertEqual([item["met"] for item in assessment.points], [True, False])


if __name__ == "__main__":
    unittest.main()
