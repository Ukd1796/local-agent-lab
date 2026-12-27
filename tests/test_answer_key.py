"""Read-only tasks: the lines the agent must have seen, and answers checked against the answer key."""

from __future__ import annotations

import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from local_agent_lab.evaluation import FinalEnvironment, OpenAIJudge, evaluate
from local_agent_lab.evaluation.models import quote_in_answer
from local_agent_lab.evaluation.openai_judge import EXAMPLES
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


def reply(verdicts: dict, reason: str = "ok") -> SimpleNamespace:
    content = json.dumps({**verdicts, "reason": reason})
    return SimpleNamespace(is_error=False, json=lambda: {"choices": [{"message": {"content": content}}]})


def stated(*values: bool, quote: str = "Zero raises an error") -> dict:
    return {
        f"S{number}": {"quote": quote if value else "", "stated": value} for number, value in enumerate(values, 1)
    }


def sections(message: dict) -> dict[str, str]:
    return dict(re.findall(r"<(\w+)>\n(.*?)\n</\1>", message["content"], flags=re.DOTALL))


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
        sent = sections(payload["messages"][-1])
        self.assertEqual(list(sent), ["question", "source_code", "statements", "agent_answer"])
        self.assertTrue(sent["source_code"].startswith("# a.py, lines 10-20\nline 10\n"))
        self.assertTrue(sent["source_code"].endswith("\nline 20"))
        self.assertEqual(sent["statements"].splitlines()[0], "S1: Zero raises an error.")
        self.assertEqual(len(sent["statements"].splitlines()), 3)
        self.assertEqual(sent["agent_answer"], "Zero raises an error.")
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

    def test_the_reply_needs_a_valid_verdict_for_every_statement(self):
        _, payload = self.judged(reply(stated(True, True, False)))
        schema = payload["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["S1", "S2", "S3", "reason"])
        self.assertEqual(schema["properties"]["S1"]["required"], ["quote", "stated"])
        for verdicts in (stated(True, True), {**stated(True, True, False), "S3": {"quote": "", "stated": "no"}}):
            evaluation, _ = self.judged(reply(verdicts))
            self.assertEqual(evaluation.status, "not_evaluated")
            self.assertIn("invalid assessment payload", evaluation.details["judge_error"])

    def test_the_worked_examples_follow_the_judges_own_rules(self):
        _, payload = self.judged(reply(stated(True, True, False)))
        self.assertEqual(payload["messages"][1:-1], EXAMPLES)
        for asked, answered in zip(EXAMPLES[::2], EXAMPLES[1::2]):
            sent, verdicts = sections(asked), json.loads(answered["content"])
            ids = [line.split(":")[0] for line in sent["statements"].splitlines()]
            self.assertEqual(list(verdicts), [*ids, "reason"])
            for verdict in (verdicts[name] for name in ids):
                self.assertEqual(list(verdict), ["quote", "stated"])
                if verdict["quote"] or verdict["stated"]:
                    self.assertTrue(quote_in_answer(verdict["quote"], sent["agent_answer"]), verdict)

    def test_a_statement_without_a_real_quote_does_not_count(self):
        for quote in ("", "...", "the end is joined from the lines"):
            with self.subTest(quote):
                evaluation, _ = self.judged(reply(stated(True, True, False, quote=quote)))
                point = evaluation.checks[-1].details["answer_points"][0]
                self.assertEqual(evaluation.checks[-1].status, "fail")
                self.assertEqual(
                    (point["judge_stated"], point["quote_found"], point["stated"], point["quote"]), (True, False, False, quote),
                )

    def test_a_quote_may_trim_a_long_sentence_but_not_change_it(self):
        answer = "The `parse` method in `tools/calls.py` is designed to extract the name and arguments from a tool call."
        for quote, found in (
            ("the method is designed to extract the name and arguments from a tool call", True),
            ("is designed to run the name and arguments from a tool call", False),
            ("the parse function", False),
            ("raise ValueError(f'{label} must be a positive 1-based line number')", False),
        ):
            with self.subTest(quote):
                self.assertEqual(quote_in_answer(quote, answer), found)

    def test_quotes_match_despite_markdown_line_breaks_and_ellipses(self):
        answer = "1. **Range**:\n   - `end_line` is\n     inclusive, so it\u2019s returned.\n2. Zero raises an error."
        for quote, found in (
            ("end_line is inclusive", True), ("`end_line` is inclusive, so it's returned.", True),
            ("Range: - `end_line` is inclusive, so it's returned.", True),
            ("Range: `end_line` is inclusive, so it's returned.", True),
            ("Range: ... Zero raises an error", True), ("end_line is exclusive", False),
            ("end_line is inclusive ... it is clamped", False),
        ):
            with self.subTest(quote):
                self.assertEqual(quote_in_answer(quote, answer), found)


if __name__ == "__main__":
    unittest.main()
