from __future__ import annotations

import json

MAX_COMPLETION_NUDGES = 2  # completion_check's default max_nudges
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab.scaffolds.completion import collectable_tests as _collectable_tests, is_test_file as _is_test_file
from tests.test_tool_dispatch import Agent, FakeOllama, WorkspaceFakeDispatcher, response, settings, tool_call


def task_update(files_to_modify: list[str]) -> dict:
    return {
        "decision": "start", "objective_update": "Fix record_search", "current_subtask": "Fix record_search",
        "constraints": [], "files_to_inspect": [], "files_to_modify": files_to_modify, "files_to_avoid": [],
        "confidence": 0.95,
    }


class EditingDispatcher(WorkspaceFakeDispatcher):
    """Workspace fake whose edit_file can be made to fail."""

    def __init__(self, failing_paths: set[str] | None = None) -> None:
        super().__init__()
        self.failing_paths = failing_paths or set()

    async def dispatch(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "edit_file" and arguments.get("path") in self.failing_paths:
            return json.dumps({"error": "Expected exactly one matching block, found 0; no changes made"})
        return json.dumps({"path": arguments.get("path"), "result": "ok"})


class FileWritingDispatcher(EditingDispatcher):
    """Workspace fake whose edit_file writes ``arguments["content"]`` to disk, so test counts change."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root

    async def dispatch(self, name, arguments):
        if name == "edit_file" and "content" in arguments:
            (self.root / arguments["path"]).write_text(arguments["content"], encoding="utf-8")
        return await super().dispatch(name, arguments)


TEST_FILE = "tests/test_tool_dispatch.py"
TESTS_BEFORE = """import unittest


class FakeHelper:
    def test_like_helper(self):
        pass


class ToolDispatchTests(unittest.TestCase):
    def test_existing(self):
        pass
"""
# The model's edit landed in the helper class, so the runner collects nothing new.
TEST_IN_HELPER = TESTS_BEFORE.replace("    def test_like_helper(self):\n        pass\n",
                                      "    def test_like_helper(self):\n        pass\n\n    def test_malformed(self):\n        pass\n")
TESTS_AFTER = TESTS_BEFORE + "\n    def test_malformed(self):\n        pass\n"


PATCH_IN_TEXT = "Here is the fix:\n```python\nif not isinstance(results, list):\n    results = []\n```\nNext, I'll add a test."


def completion_events(result):
    return [event.data for event in result.trace.events if event.kind.value == "completion_check"]


class CollectableTestsTests(unittest.TestCase):
    def test_only_test_methods_of_testcase_classes_count(self):
        names, classes = _collectable_tests(TESTS_BEFORE)
        self.assertEqual(names, {"ToolDispatchTests.test_existing"})
        self.assertEqual(classes, [("ToolDispatchTests", 11)])
        self.assertEqual(_collectable_tests(TEST_IN_HELPER)[0], names)

    def test_duplicate_and_nested_names_add_nothing(self):
        duplicate = TESTS_BEFORE + "\n    def test_existing(self):\n        pass\n"
        nested = TESTS_BEFORE + "\n        def test_inner():\n            pass\n"
        self.assertEqual(len(_collectable_tests(duplicate)[0]), 1)
        self.assertEqual(len(_collectable_tests(nested)[0]), 1)

    def test_attribute_base_and_pytest_style(self):
        self.assertEqual(
            _collectable_tests("import unittest\nclass T(unittest.TestCase):\n    def test_a(self): pass\n")[0],
            {"T.test_a"},
        )
        self.assertEqual(_collectable_tests("def test_a():\n    pass\ndef helper():\n    pass\n")[0], {"test_a"})

    def test_unparseable_source_has_no_tests(self):
        self.assertEqual(_collectable_tests("class T(unittest.TestCase):\n    def test_a(self)\n"), (set(), []))

    def test_test_file_detection(self):
        self.assertTrue(_is_test_file("tests/test_tool_dispatch.py"))
        self.assertTrue(_is_test_file("pkg/foo_test.py"))
        self.assertTrue(_is_test_file("tests/helpers.py"))
        self.assertFalse(_is_test_file("local_agent_lab/research_state.py"))
        self.assertFalse(_is_test_file("tests/README.md"))


class CompletionCheckTests(unittest.IsolatedAsyncioTestCase):
    def workspace(self) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "tests").mkdir()
        (root / TEST_FILE).write_text(TESTS_BEFORE, encoding="utf-8")
        return root

    async def test_test_edit_that_adds_no_collected_test_is_sent_back(self):
        # Task 5 run 194514Z: the test file was edited but the suite still ran the same tests.
        model = FakeOllama([
            response(tool_calls=[tool_call("edit_file", {"path": TEST_FILE, "content": TEST_IN_HELPER})]),
            response("Added a regression test."),
            response(tool_calls=[tool_call("edit_file", {"path": TEST_FILE, "content": TESTS_AFTER})]),
            response("Moved the test into ToolDispatchTests."),
        ], task_updates=[task_update([TEST_FILE])])
        root = self.workspace()

        result = await Agent(replace(settings(), workspace_root=root), FileWritingDispatcher(root), model).ask(
            "Add a regression test."
        )

        self.assertEqual(result.answer, "Moved the test into ToolDispatchTests.")
        events = completion_events(result)
        self.assertEqual([(item["status"], item["reason"]) for item in events],
                         [("nudged", "no_new_tests"), ("complete", None)])
        self.assertEqual(events[0]["tests"][0]["tests_before"], 1)
        self.assertEqual(events[0]["tests"][0]["tests_after"], 1)
        self.assertEqual(events[1]["tests"][0]["new_tests"], ["ToolDispatchTests.test_malformed"])
        nudge = next(m["content"] for m in model.calls[-1]["messages"]
                     if m.get("role") == "user" and "no new test will be collected" in str(m.get("content")))
        self.assertIn("ToolDispatchTests (ends at line 14)", nudge)  # line numbers after the edit
        self.assertIn("unittest.TestCase", nudge)

    async def test_no_new_tests_nudges_are_bounded(self):
        model = FakeOllama(
            [response(tool_calls=[tool_call("edit_file", {"path": TEST_FILE, "content": TEST_IN_HELPER})])]
            + [response("Added a regression test.")] * (MAX_COMPLETION_NUDGES + 1),
            task_updates=[task_update([TEST_FILE])],
        )
        root = self.workspace()

        result = await Agent(replace(settings(), workspace_root=root), FileWritingDispatcher(root), model).ask(
            "Add a regression test."
        )

        events = completion_events(result)
        self.assertEqual([item["status"] for item in events], ["nudged"] * MAX_COMPLETION_NUDGES + ["unresolved"])
        self.assertEqual(events[-1]["reason"], "no_new_tests")

    async def test_patch_in_text_is_sent_back_until_targets_are_edited(self):
        # Task 5's failure mode: the model answers with a patch instead of calling edit_file.
        targets = ["local_agent_lab/research_state.py", TEST_FILE]
        model = FakeOllama([
            response(PATCH_IN_TEXT),
            response(tool_calls=[tool_call("edit_file", {"path": "local_agent_lab/research_state.py"})]),
            response(tool_calls=[tool_call("edit_file", {"path": "./" + TEST_FILE, "content": TESTS_AFTER})]),
            response("Applied the fix and added a regression test."),
        ], task_updates=[task_update(targets)])
        root = self.workspace()
        dispatcher = FileWritingDispatcher(root)
        agent = Agent(replace(settings(), workspace_root=root), dispatcher, model)

        result = await agent.ask("Fix record_search and add a test.")

        self.assertEqual(result.answer, "Applied the fix and added a regression test.")
        self.assertEqual([call[0] for call in dispatcher.calls], ["edit_file", "edit_file"])
        events = completion_events(result)
        self.assertEqual([item["status"] for item in events], ["nudged", "complete"])
        self.assertEqual(events[0]["missing_files"], targets)
        # The nudge comes right after the draft. As a system message, Ollama would move it to the top of the prompt.
        # (FakeOllama keeps a reference to the growing message list, so inspect its final state.)
        sent = model.calls[-1]["messages"]
        draft_index = sent.index({"role": "assistant", "content": PATCH_IN_TEXT})
        self.assertEqual(sent[draft_index + 1]["role"], "user")
        self.assertTrue(sent[draft_index + 1]["content"].startswith("[Automatic message"))
        self.assertIn("local_agent_lab/research_state.py", sent[draft_index + 1]["content"])
        self.assertEqual(sent[draft_index + 2]["tool_calls"][0]["function"]["name"], "edit_file")
        # The draft and nudge are not kept in conversation history.
        history = [message for turn in agent.history for message in turn]
        self.assertTrue(history)
        self.assertFalse(any(message.get("content") == PATCH_IN_TEXT for message in history))
        self.assertFalse(any("Task State lists files" in str(message.get("content")) for message in history))

    async def test_nudges_are_bounded_and_unresolved_is_traced(self):
        model = FakeOllama(
            [response(PATCH_IN_TEXT)] * (MAX_COMPLETION_NUDGES + 1),
            task_updates=[task_update(["local_agent_lab/research_state.py"])],
        )

        result = await Agent(settings(), EditingDispatcher(), model).ask("Fix record_search.")

        self.assertEqual(result.answer, PATCH_IN_TEXT)
        self.assertEqual(len(model.calls), MAX_COMPLETION_NUDGES + 1)
        statuses = [item["status"] for item in completion_events(result)]
        self.assertEqual(statuses, ["nudged"] * MAX_COMPLETION_NUDGES + ["unresolved"])

    async def test_failed_edit_does_not_count_as_applied(self):
        path = "local_agent_lab/research_state.py"
        model = FakeOllama([
            response(tool_calls=[tool_call("edit_file", {"path": path})]),
            response("Done."),
            response(tool_calls=[tool_call("edit_file", {"path": path})]),
            response("Done now."),
            response("Still done."),
        ], task_updates=[task_update([path])])
        dispatcher = EditingDispatcher(failing_paths={path})

        result = await Agent(settings(), dispatcher, model).ask("Fix record_search.")

        self.assertEqual(result.answer, "Still done.")
        statuses = [item["status"] for item in completion_events(result)]
        self.assertEqual(statuses, ["nudged", "nudged", "unresolved"])

    async def test_read_only_tasks_are_never_nudged(self):
        model = FakeOllama(
            [response("The default comes from settings.timezone.\n```python\nx = 1\n```")],
            task_updates=[task_update([])],
        )

        result = await Agent(settings(), EditingDispatcher(), model).ask("Explain the timezone. Do not change files.")

        self.assertEqual(len(model.calls), 1)
        self.assertEqual(completion_events(result), [])


if __name__ == "__main__":
    unittest.main()
