"""Golden snapshots of the harness's behaviour on scripted turns.

Recorded before the scaffold refactor so that the ``full`` profile can be shown to reproduce
today's behaviour exactly: every message sent to the model, every tool result, every reminder,
the final answers and the trace events. Uses the real ToolDispatcher on a temporary workspace,
so the edit guards, truncation guidance and workspace inventory are covered.

To re-record after an intended behaviour change:  UPDATE_GOLDEN=1 python -m unittest tests.test_golden_behaviour
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from dataclasses import asdict

from local_agent_lab import profiles
from local_agent_lab.core.agent import Agent as BaseAgent
from local_agent_lab.tools import ToolDispatcher
from tests.test_tool_dispatch import Agent, FakeOllama, response, settings, tool_call

GOLDEN_DIR = Path(__file__).with_name("golden")
VOLATILE_KEYS = {"timestamp", "elapsed_ms", "run_context"}

STATE_SOURCE = '"""State helpers."""\n\n\n' + "\n\n".join(
    f"def helper_{index}(value):\n    \"\"\"Helper number {index}.\"\"\"\n    return value + {index}\n"
    for index in range(12)
) + "\n\ndef record(results):\n    return list(results)\n"
TESTS_SOURCE = """import unittest


class StateTests(unittest.TestCase):
    def test_existing(self):
        self.assertTrue(True)
"""


def task_update(files_to_modify: list[str]) -> dict:
    return {
        "decision": "start", "objective_update": "Make record() safe", "current_subtask": "Make record() safe",
        "constraints": [], "files_to_inspect": [], "files_to_modify": files_to_modify, "files_to_avoid": [],
        "confidence": 0.95,
    }


class RecordingOllama(FakeOllama):
    """FakeOllama that snapshots each request at call time (the runtime mutates the list afterwards)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[dict[str, Any]] = []

    async def chat(self, messages, tools=None, *, think=True, format=None):
        self.requests.append({"kind": "chat", "think": think, "messages": copy.deepcopy(messages)})
        return await super().chat(messages, tools, think=think, format=format)

    async def stream_chat(self, messages, tools=None, *, think=True):
        self.requests.append({
            "kind": "stream_chat", "think": think,
            "tools": [getattr(tool, "name", tool) for tool in tools or []],
            "messages": copy.deepcopy(messages),
        })
        async for chunk in super().stream_chat(messages, tools, think=think):
            yield chunk


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items() if key not in VOLATILE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "function"):  # an Ollama-style tool call
        return {"tool_call": value.function.name, "arguments": _plain(value.function.arguments)}
    if hasattr(value, "value") and hasattr(value, "name"):  # an enum
        return value.value
    if hasattr(value, "__dict__"):
        return _plain(vars(value))
    return value


def _normalise(value: Any, root: Path) -> Any:
    text = json.dumps(_plain(value), ensure_ascii=False, default=str, sort_keys=True)
    for form in sorted({str(root), str(root.resolve())}, key=len, reverse=True):
        text = text.replace(form, "<WORKSPACE>")
    return json.loads(text)


class GoldenBehaviourTests(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    def workspace(self) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "pkg").mkdir()
        (root / "tests").mkdir()
        (root / "pkg/state.py").write_text(STATE_SOURCE, encoding="utf-8")
        (root / "tests/test_state.py").write_text(TESTS_SOURCE, encoding="utf-8")
        return root

    async def run_scenario(self, name, prompt, answers, task_updates=None, *, access=True, **overrides):
        root = self.workspace()
        config = replace(settings(), workspace_root=root, max_tool_iterations=10, max_tool_result_chars=600)
        config = replace(config, **overrides)
        model = RecordingOllama(answers, task_updates=task_updates)
        agent = Agent(config, ToolDispatcher(config, workspace_access=access), model)
        result = await agent.ask(prompt)
        snapshot = _normalise({
            "answer": result.answer,
            "called_tools": result.called_tools,
            "tool_results": result.tool_results,
            "requests": model.requests,
            "trace_events": [{"kind": event.kind, "data": event.data} for event in result.trace.events],
            "files": {
                str(path.relative_to(root)): path.read_text(encoding="utf-8")
                for path in sorted(root.rglob("*.py"))
            },
        }, root)
        self.check_golden(name, snapshot)

    def check_golden(self, name: str, snapshot: dict[str, Any]) -> None:
        path = GOLDEN_DIR / f"{name}.json"
        if os.environ.get("UPDATE_GOLDEN") == "1":
            GOLDEN_DIR.mkdir(exist_ok=True)
            path.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            return
        self.assertTrue(path.exists(), f"missing golden file {path}; record it with UPDATE_GOLDEN=1")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), snapshot)

    async def test_edit_task_with_guards_and_reminders(self):
        good_old = "def record(results):\n    return list(results)\n"
        good_new = "def record(results):\n    if not isinstance(results, list):\n        return []\n    return list(results)\n"
        await self.run_scenario("edit_task", "Make record() in pkg/state.py safe and add a regression test.", [
            response(tool_calls=[tool_call("read_file", {"path": "pkg/state.py"})]),                       # truncated
            response(tool_calls=[tool_call("edit_file", {"path": "pkg/state.py", "old_text": "def record(result):\n", "new_text": "x"})]),  # mismatch hint
            response(tool_calls=[tool_call("edit_file", {"path": "pkg/state.py", "old_text": good_old, "new_text": "def record(:\n"})]),  # compile guard
            response(tool_calls=[tool_call("write_file", {"path": "pkg/state.py", "content": "x = 1\n"})]),  # overwrite guard
            response(tool_calls=[tool_call("edit_file", {"path": "pkg/state.py", "old_text": good_old, "new_text": good_new})]),
            response("Fixed record()."),                                                                    # missing test file
            response(tool_calls=[tool_call("edit_file", {"path": "tests/test_state.py", "old_text": "        self.assertTrue(True)\n", "new_text": "        self.assertTrue(True)\n        self.assertTrue(1)\n"})]),
            response("Added the test."),                                                                    # no new test
            response(tool_calls=[tool_call("edit_file", {"path": "tests/test_state.py", "old_text": "        self.assertTrue(1)\n", "new_text": "        self.assertTrue(1)\n\n    def test_record_rejects_non_list(self):\n        self.assertTrue(True)\n"})]),
            response("Fixed record() and added a regression test."),
        ], [task_update(["pkg/state.py", "tests/test_state.py"])])

    async def test_workspace_question_reports_inspected_source(self):
        await self.run_scenario("workspace_question", "Explain what record() in pkg/state.py does.", [
            response(tool_calls=[tool_call("read_file", {"path": "pkg/state.py", "start_line": 40, "end_line": 50})]),
            response("record() returns its input as a list."),
        ])

    async def test_workspace_question_without_access_is_refused(self):
        await self.run_scenario("workspace_no_access", "Explain what record() in pkg/state.py does.", [], access=False)

    async def test_research_turn_tracks_search_evidence(self):
        payload = {"results": [{"title": "Candidate", "url": "https://example.test/a", "content": "A snippet."}]}
        with patch("local_agent_lab.tools.dispatcher.search_tavily", return_value=payload):
            await self.run_scenario("research_turn", "What is the latest release of example-lib?", [
                response(tool_calls=[tool_call("web_search", {"query": "example-lib latest release"})]),
                response("The search found a candidate source: Candidate (https://example.test/a)."),
            ], access=False)

    async def test_task_state_failure_stops_the_turn(self):
        await self.run_scenario("task_state_error", "Do something.", [], ["not json"])

    async def test_tool_limit_forces_a_final_answer(self):
        await self.run_scenario("tool_limit", "Explain pkg/state.py helpers.", [
            response(tool_calls=[tool_call("search_files", {"query": "helper_1"})]),
            response(tool_calls=[tool_call("search_files", {"query": "helper_2"})]),
            response("Helpers add a constant to their input."),
        ], max_tool_iterations=2)


    def test_full_profile_tool_definitions_match_snapshot(self):
        # Recorded from the pre-scaffold code: guard sentences and the overwrite flag must be unchanged.
        dispatcher = ToolDispatcher(settings(), workspace_access=True)
        Agent(settings(), dispatcher, RecordingOllama([]))
        expected = json.loads((GOLDEN_DIR / "tool_definitions.json").read_text(encoding="utf-8"))
        self.assertEqual([asdict(tool) for tool in dispatcher.list_tools()], expected)

    async def test_minimal_profile_is_the_bare_harness(self):
        root = self.workspace()
        config = replace(settings(), workspace_root=root, max_tool_iterations=10)
        model = RecordingOllama([
            response(tool_calls=[tool_call("write_file", {"path": "pkg/state.py", "content": "def f(:\n"})]),
            response("Rewrote pkg/state.py."),
        ])
        minimal = profiles.resolve("minimal").build_scaffolds()
        agent = BaseAgent(config, ToolDispatcher(config, workspace_access=True), model, minimal)

        result = await agent.ask("Rewrite pkg/state.py and add a test.")

        self.assertEqual(result.answer, "Rewrote pkg/state.py.")
        self.assertFalse([request for request in model.requests if request["kind"] == "chat"])  # no task-state call
        system = [m["content"] for request in model.requests for m in request["messages"] if m["role"] == "system"]
        self.assertEqual(set(system), {agent.system_prompt()})  # only the base prompt, every request
        for text in ("Task State", "find_function_or_method", "truncated"):
            self.assertNotIn(text, agent.system_prompt())
        self.assertEqual((root / "pkg/state.py").read_text(encoding="utf-8"), "def f(:\n")  # no guards
        kinds = {event.kind.value for event in result.trace.events}
        self.assertNotIn("completion_check", kinds)
        self.assertNotIn("state_updated", kinds)
        self.assertEqual(result.trace.run_context["harness"]["scaffolds"], [])


if __name__ == "__main__":
    unittest.main()
