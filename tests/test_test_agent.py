"""The edit_test_agent profile: the code agent hands over to a test agent with its own prompt, context and files."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab import profiles
from local_agent_lab.core.agent import Agent
from local_agent_lab.scaffolds.test_agent import _is_test_path
from local_agent_lab.tools import ToolDispatcher
from tests.test_edit_profile import CODE, COMMAND, TESTS
from tests.test_tool_dispatch import FakeOllama, response, settings, tool_call

FIX = tool_call("edit_file", {"path": "code_file.py", "old_text": "value * 2", "new_text": "(value or 0) * 2"})
READ = tool_call("read_file", {"path": "code_file.py"})


def add_test(body, name="test_none"):
    return response(tool_calls=[tool_call("insert_code", {
        "path": "tests/test_code.py", "after": "DoubleTests", "code": f"def {name}(self):\n    {body}\n",
    })])


GOOD_TEST = add_test("self.assertEqual(double(None), 0)")


class TestAgentCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "tests").mkdir()
        (self.root / "code_file.py").write_text(CODE, encoding="utf-8")
        (self.root / "tests/test_code.py").write_text(TESTS, encoding="utf-8")

    async def ask(self, *answers, files=("code_file.py", "tests/test_code.py"), limit=20):
        resolved = profiles.resolve("edit_test_agent")
        config = replace(resolved.apply_settings(settings()), workspace_root=self.root, max_tool_iterations=limit)
        self.model = FakeOllama(list(answers), [{
            "decision": "start", "objective_update": "Treat None as 0.", "current_subtask": "", "constraints": [],
            "files_to_inspect": [], "files_to_modify": list(files), "files_to_avoid": [], "confidence": 1.0,
        }])
        agent = Agent(config, ToolDispatcher(config, workspace_access=True), self.model, resolved.build_scaffolds())
        agent.test_command, agent.record_edits = COMMAND, True
        with contextlib.redirect_stdout(io.StringIO()):
            turn = await agent.ask("Make double(None) return 0 and add a test.")
        self.events = [(event.kind.value, event.data) for event in turn.trace.events]
        return turn

    def of(self, kind):
        return [data for name, data in self.events if name == kind]

    def text(self, path):
        return (self.root / path).read_text(encoding="utf-8")


class HandoverTests(TestAgentCase):
    async def test_code_agent_then_test_agent(self):
        turn = await self.ask(
            response(tool_calls=[READ]), response(tool_calls=[FIX]), response("Code done."), GOOD_TEST, response("Tests done."),
        )
        self.assertTrue(turn.answer.startswith("Code done.\n\nTests done."))
        self.assertIn("test_none", self.text("tests/test_code.py"))
        first, second = self.model.calls[0]["messages"], self.model.calls[3]["messages"][:2]
        self.assertTrue(any("You are the code agent" in item["content"] for item in first))
        # The test agent starts with its own prompt and the handover only.
        self.assertEqual([item["role"] for item in second], ["system", "user"])
        self.assertTrue(second[0]["content"].strip().startswith("You are the test agent"))
        for part in ("Make double(None) return 0", "+    return (value or 0) * 2", "tests/test_code.py", "def test_double(self):"):
            self.assertIn(part, second[1]["content"])
        handover = self.of("handover")[0]
        self.assertEqual((handover["status"], handover["calls_used"], handover["changed_names"]), ("started", 2, ["double"]))
        self.assertEqual([call["agent"] for call in self.of("tool_call")], ["code", "code", "test"])
        final = self.of("completion_check")[-1]
        self.assertEqual((final["status"], final["fails_on_original"], final["tests_pass"]), ("complete", True, True))
        self.assertEqual(final["files_to_modify"], ["code_file.py", "tests/test_code.py"])
        self.assertEqual(self.text("code_file.py").count("(value or 0)"), 1)  # The check used a copy.

    async def test_each_agent_can_change_only_its_own_files(self):
        await self.ask(
            GOOD_TEST, response(tool_calls=[READ]), response(tool_calls=[FIX]), response("Code done."),
            response(tool_calls=[tool_call("write_file", {"path": "helper.py", "content": "x = 1\n"})]),
            response(tool_calls=[tool_call("edit_file", {"path": "code_file.py", "old_text": "json", "new_text": "yaml"})]),
            GOOD_TEST, response("Tests done."),
        )
        errors = [item["error"] for item in self.of("tool_result") if not item["success"]]
        self.assertEqual(len(errors), 3)
        self.assertIn("a separate test agent writes the tests", errors[0])
        self.assertTrue(all("you can change only tests" in error for error in errors[1:]))
        self.assertFalse((self.root / "helper.py").exists())
        self.assertEqual(self.of("completion_check")[-1]["status"], "complete")

    async def test_a_test_that_passes_without_the_change_is_sent_back(self):
        await self.ask(
            response(tool_calls=[READ]), response(tool_calls=[FIX]), response("Code done."),
            add_test("self.assertEqual(double(3), 6)", "test_three"), response("Tests done."), GOOD_TEST, response("Now done."),
        )
        nudge = self.of("completion_check")[0]
        self.assertEqual((nudge["reason"], nudge["agent"]), ("test_passes_without_change", "test"))
        self.assertTrue(any("also pass on the original code" in item["content"] for item in self.model.calls[-2]["messages"]))
        self.assertTrue(self.of("completion_check")[-1]["fails_on_original"])

    async def test_a_wrong_fix_exposed_by_the_test_is_reported(self):
        wrong = tool_call("edit_file", {"path": "code_file.py", "old_text": "value * 2", "new_text": "(value or 1) * 2"})
        await self.ask(
            response(tool_calls=[READ]), response(tool_calls=[wrong]), response("Code done."), GOOD_TEST,
            response("The code returns 2."), response("Still wrong."), response("The code is wrong."),
        )
        final = self.of("completion_check")[-1]
        self.assertEqual((final["status"], final["reason"], final["fails_on_original"]), ("unresolved", "tests_failing", None))


class LimitTests(TestAgentCase):
    async def test_the_two_agents_share_the_tool_call_limit(self):
        turn = await self.ask(
            response(tool_calls=[READ]), response(tool_calls=[FIX]), *[response(tool_calls=[READ])] * 10,  # 12 calls
            *[response(tool_calls=[READ])] * 8, response("Out of calls."),
        )
        self.assertEqual([call["agent"] for call in self.of("tool_call")], ["code"] * 12 + ["test"] * 8)
        # The code agent is not asked for an answer at its limit; the test agent is.
        self.assertTrue(turn.answer.startswith("Out of calls."))
        self.assertIsNone(self.model.calls[-1]["tools"])

    async def test_no_handover_without_a_code_change(self):
        turn = await self.ask(*[response(tool_calls=[READ])] * 12, response("I could not do it."))
        self.assertEqual((self.of("handover")[0]["status"], self.of("handover")[0]["reason"]), ("skipped", "no_code_change"))
        self.assertTrue(turn.answer.startswith("I could not do it."))
        self.assertEqual(self.of("completion_check")[-1]["missing_files"], ["code_file.py", "tests/test_code.py"])

    async def test_one_agent_when_no_test_is_wanted(self):
        await self.ask(response(tool_calls=[READ]), response(tool_calls=[FIX]), response("Done."), files=["code_file.py"])
        self.assertEqual(self.of("handover")[0]["status"], "not_needed")
        self.assertNotIn("agent", self.of("tool_call")[0])
        self.assertFalse(any("code agent" in item["content"] for item in self.model.calls[0]["messages"]))

    def test_which_files_are_tests(self):
        for path, expected in {"tests/test_a.py": True, "tests/data.json": True, "a_test.py": True, "code.py": False, "tests.py": False}.items():
            self.assertEqual(_is_test_path(path), expected, path)


if __name__ == "__main__":
    unittest.main()
