from __future__ import annotations

import json
import unittest

from qwen_agent.agent import MAX_COMPLETION_NUDGES, Agent
from tests.test_tool_dispatch import FakeOllama, WorkspaceFakeDispatcher, response, settings, tool_call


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


PATCH_IN_TEXT = "Here is the fix:\n```python\nif not isinstance(results, list):\n    results = []\n```\nNext, I'll add a test."


def completion_events(result):
    return [event.data for event in result.trace.events if event.kind.value == "completion_check"]


class CompletionCheckTests(unittest.IsolatedAsyncioTestCase):
    async def test_patch_in_text_is_sent_back_until_targets_are_edited(self):
        # Task 5's failure mode: the model answers with a patch instead of calling edit_file.
        targets = ["qwen_agent/research_state.py", "tests/test_tool_dispatch.py"]
        model = FakeOllama([
            response(PATCH_IN_TEXT),
            response(tool_calls=[tool_call("edit_file", {"path": "qwen_agent/research_state.py"})]),
            response(tool_calls=[tool_call("edit_file", {"path": "./tests/test_tool_dispatch.py"})]),
            response("Applied the fix and added a regression test."),
        ], task_updates=[task_update(targets)])
        dispatcher = EditingDispatcher()
        agent = Agent(settings(), dispatcher, model)

        result = await agent.ask("Fix record_search and add a test.")

        self.assertEqual(result.answer, "Applied the fix and added a regression test.")
        self.assertEqual([call[0] for call in dispatcher.calls], ["edit_file", "edit_file"])
        events = completion_events(result)
        self.assertEqual([item["status"] for item in events], ["nudged", "complete"])
        self.assertEqual(events[0]["missing_files"], targets)
        # The nudge reached the model as a system message right after the draft.
        # (FakeOllama keeps a reference to the growing message list, so inspect its final state.)
        sent = model.calls[-1]["messages"]
        draft_index = sent.index({"role": "assistant", "content": PATCH_IN_TEXT})
        self.assertEqual(sent[draft_index + 1]["role"], "system")
        self.assertIn("qwen_agent/research_state.py", sent[draft_index + 1]["content"])
        self.assertEqual(sent[draft_index + 2]["tool_calls"][0]["function"]["name"], "edit_file")
        # The draft and nudge are not kept in conversation history.
        history = [message for turn in agent.history for message in turn]
        self.assertTrue(history)
        self.assertFalse(any(message.get("content") == PATCH_IN_TEXT for message in history))
        self.assertFalse(any("Task State lists files" in str(message.get("content")) for message in history))

    async def test_nudges_are_bounded_and_unresolved_is_traced(self):
        model = FakeOllama(
            [response(PATCH_IN_TEXT)] * (MAX_COMPLETION_NUDGES + 1),
            task_updates=[task_update(["qwen_agent/research_state.py"])],
        )

        result = await Agent(settings(), EditingDispatcher(), model).ask("Fix record_search.")

        self.assertEqual(result.answer, PATCH_IN_TEXT)
        self.assertEqual(len(model.calls), MAX_COMPLETION_NUDGES + 1)
        statuses = [item["status"] for item in completion_events(result)]
        self.assertEqual(statuses, ["nudged"] * MAX_COMPLETION_NUDGES + ["unresolved"])

    async def test_failed_edit_does_not_count_as_applied(self):
        path = "qwen_agent/research_state.py"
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
