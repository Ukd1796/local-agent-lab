"""prompt_expansion: the request is expanded with the code in view, and never replaces the user's own words."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from local_agent_lab import profiles
from local_agent_lab.core.agent import Agent
from local_agent_lab.models import ModelError
from local_agent_lab.scaffolds.prompt_expansion import EXPANSION_SCHEMA, MAX_FILE_CHARS, PromptExpansionScaffold, fold
from local_agent_lab.tools import ToolDispatcher
from tests.test_tool_dispatch import FakeOllama, response, settings

REQUEST = "Make double(None) return 0."
BRIEF = {
    "requirements": ["double returns 0 for None.", "double returns 0 for None."],
    "examples": [{"input": "double(None)", "expected": "0"}, {"input": "", "expected": "x"}],
    "keep": ["double(3) stays 6."],
    "open_points": [],
}


class Model(FakeOllama):
    """Answers the expansion call with ``brief``; everything else as FakeOllama does."""

    def __init__(self, brief, targets, turns=1, decisions=("start",)):
        updates = [{
            "decision": decision, "objective_update": "Treat None as 0." if decision != "continue" else "",
            "current_subtask": "x", "constraints": [], "files_to_inspect": [], "files_to_modify": targets,
            "files_to_avoid": [], "confidence": 1.0,
        } for decision in decisions]
        super().__init__([response("Done.")] * 6 * turns, updates)
        self.brief, self.expansions = brief, []

    async def chat(self, messages, tools=None, *, think=True, format=None):
        if format is not EXPANSION_SCHEMA:
            return await super().chat(messages, tools, think=think, format=format)
        self.expansions.append(messages)
        if isinstance(self.brief, Exception):
            raise self.brief
        content = self.brief if isinstance(self.brief, str) else json.dumps(self.brief)
        return SimpleNamespace(message=SimpleNamespace(content=content))


class PromptExpansionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "tests").mkdir()
        (self.root / "code_file.py").write_text("def double(value):\n    return value * 2\n", encoding="utf-8")
        (self.root / "tests/test_code.py").write_text("SECRET_TEST = 1\n", encoding="utf-8")
        (self.root / ".env").write_text("KEY=hidden-value\n", encoding="utf-8")

    async def ask(self, brief, *prompts, targets=("code_file.py",), decisions=("start",), record=True, access=True):
        profile = profiles.resolve("full").with_scaffold_changes(["+prompt_expansion"])
        config = replace(profile.apply_settings(settings()), workspace_root=self.root)
        self.model = Model(brief, list(targets), len(prompts), decisions)
        agent = Agent(config, ToolDispatcher(config, workspace_access=access), self.model, profile.build_scaffolds())
        agent.record_edits = record
        with contextlib.redirect_stdout(io.StringIO()):
            for prompt in prompts:
                turn = await agent.ask(prompt)
        self.events = [event.data for event in turn.trace.events if event.kind.value == "prompt_expanded"]
        return turn

    async def test_the_brief_is_added_next_to_the_users_own_words(self):
        await self.ask(BRIEF, REQUEST)
        shown = self.model.expansions[0][-1]["content"]
        self.assertIn(REQUEST, shown)
        self.assertIn("return value * 2", shown)
        messages = self.model.calls[0]["messages"]
        brief = next(item["content"] for item in messages if "Detailed version of the user's request" in item["content"])
        self.assertIn("the user's message decides", brief)
        self.assertEqual(brief.count("double returns 0 for None."), 1)  # No duplicates.
        self.assertIn("- double(None) -> 0\n", brief)
        self.assertNotIn("Left open", brief)
        self.assertIn({"role": "user", "content": REQUEST}, messages)
        self.assertEqual((self.events[0]["status"], self.events[0]["files"]), ("added", ["code_file.py"]))
        self.assertEqual(self.events[0]["items"], {"requirements": 1, "examples": 1, "keep": 1, "open_points": 0})
        self.assertIn("double(3) stays 6.", self.events[0]["brief"])

    async def test_a_failed_expansion_leaves_the_turn_as_it_was(self):
        for brief in ("not json", "[]", '{"requirements": "text"}', ModelError("down")):
            with self.subTest(brief=str(brief)):
                turn = await self.ask(brief, REQUEST)
                self.assertTrue(turn.answer.startswith("Done."))
                self.assertEqual(self.events[0]["status"], "failed")
                self.assertFalse(any("Detailed version" in item["content"] for item in self.model.calls[0]["messages"]))
        await self.ask({name: [] for name in BRIEF}, REQUEST)
        self.assertEqual(self.events[0]["status"], "empty")

    async def test_only_source_files_named_by_task_state_are_shown(self):
        await self.ask(BRIEF, REQUEST, targets=("tests/test_code.py", ".env", "../outside.py", "missing.py", "code_file.py"))
        shown = self.model.expansions[0][-1]["content"]
        self.assertEqual(self.events[0]["files"], ["code_file.py"])
        self.assertNotIn("SECRET_TEST", shown)
        self.assertNotIn("hidden-value", shown)

    async def test_a_follow_up_is_not_expanded_but_a_new_task_is(self):
        await self.ask(BRIEF, REQUEST, "yes, do that", decisions=("start", "continue"))
        self.assertEqual((len(self.model.expansions), self.events), (1, []))

    async def test_without_workspace_access_or_the_add_on_nothing_changes(self):
        await self.ask(BRIEF, "Say hello.", access=False)
        self.assertEqual(self.model.expansions, [])
        self.assertNotIn("prompt_expansion", profiles.resolve("full").scaffolds)

    async def test_the_brief_stays_out_of_a_users_own_trace(self):
        await self.ask(BRIEF, REQUEST, record=False)
        self.assertNotIn("brief", self.events[0])

    def test_long_files_keep_what_the_request_names(self):
        source = "LIMIT = 3\n\nclass Store:\n    size: int = 1\n\n" + "".join(
            f"    def step_{n}(self, value):\n        a = {n}\n        b = value\n        return a + b\n\n" for n in range(3)
        )
        folded = fold(source, "Fix `Store.step_1`.")
        for kept in ("LIMIT = 3", "size: int = 1", "def step_0(self, value):", "a = 1", "...  # lines 7-9 left out"):
            self.assertIn(kept, folded)
        self.assertNotIn("a = 0", folded)
        self.assertEqual(fold("def broken(:", ""), "def broken(:")

    def test_the_code_shown_has_a_limit(self):
        (self.root / "big.txt").write_text("x" * (MAX_FILE_CHARS * 2), encoding="utf-8")
        ctx = SimpleNamespace(
            state={"files_to_modify": ["big.txt"]}, prompt="", read_workspace_file=lambda path: (self.root / path).read_text(),
        )
        shown = PromptExpansionScaffold._files(ctx)["big.txt"]
        self.assertLess(len(shown), MAX_FILE_CHARS + 100)
        self.assertIn("the rest of the file is cut", shown)


if __name__ == "__main__":
    unittest.main()
