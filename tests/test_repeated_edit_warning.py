"""repeated_edit_warning: a failing edit that is sent again gets a message saying why it can't work."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from local_agent_lab.prompts import PromptLibrary
from local_agent_lab.scaffolds import ScaffoldSet
from local_agent_lab.scaffolds.base import ToolCall, TurnContext

INVALID = {"error": "edit_file failed: ValueError: the result would not be valid Python (line 4: 'continue' not properly "
                    "in loop: ''); no changes made. Fix the replacement text."}
NO_MATCH = {"error": "edit_file failed: ValueError: Expected exactly one matching block, found 0; no changes made. Closest..."}


class RepeatedEditWarningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.scaffolds = ScaffoldSet.build(["repeated_edit_warning"])
        self.ctx = TurnContext(*[SimpleNamespace()] * 5, history=[], prompts=PromptLibrary(["repeated_edit_warning"]))
        await self.scaffolds.start_turn(self.ctx)

    def send(self, result, name="edit_file", **arguments) -> str:
        """The warning that follows this call, or an empty string."""
        self.scaffolds.after_tool(self.ctx, ToolCall(name, {"path": "a.py", **arguments}, json.dumps(result)))
        queued = self.ctx.take_queued()
        self.assertLessEqual(len(queued), 1)
        if queued:
            self.assertEqual(queued[0]["role"], "user")
        return queued[0]["content"] if queued else ""

    def test_the_second_identical_failure_is_explained(self):
        self.assertEqual(self.send(INVALID, old_text="x", new_text="continue"), "")
        warning = self.send(INVALID, new_text="continue", old_text="x")  # Argument order does not matter.
        self.assertIn("same edit_file call for a.py 2 times", warning)
        self.assertIn("'continue' not properly in loop", warning)
        self.assertNotIn("no changes made", warning)
        self.assertIn("3 times", self.send(INVALID, old_text="x", new_text="continue"))

    def test_a_different_attempt_is_not_a_repeat(self):
        self.assertEqual(self.send(INVALID, old_text="x", new_text="one"), "")
        self.assertEqual(self.send(INVALID, old_text="x", new_text="two"), "")
        self.assertEqual(self.send(INVALID, old_text="x", new_text="one", path="b.py"), "")

    def test_old_text_that_is_not_in_the_file_counts_whatever_the_new_text(self):
        self.assertEqual(self.send(NO_MATCH, old_text="import json\n\n", new_text="one"), "")
        warning = self.send(NO_MATCH, old_text="import json\n\n", new_text="two")
        self.assertIn("same old_text in a.py 2 times", warning)
        self.assertIn("read_file", warning)

    def test_a_successful_change_to_the_file_starts_the_count_again(self):
        self.send(NO_MATCH, old_text="x", new_text="y")
        self.send({"status": "ok"}, old_text="z", new_text="x", path="b.py")
        self.assertIn("2 times", self.send(NO_MATCH, old_text="x", new_text="y"))
        self.send({"status": "ok"}, old_text="z", new_text="x", path="./a.py")
        self.assertEqual(self.send(NO_MATCH, old_text="x", new_text="y"), "")

    async def test_a_new_turn_starts_the_count_again(self):
        self.send(INVALID, old_text="x", new_text="y")
        await self.scaffolds.start_turn(self.ctx)
        self.assertEqual(self.send(INVALID, old_text="x", new_text="y"), "")

    def test_other_editing_tools_count_and_reading_does_not(self):
        failed = {"error": "insert_code failed: ValueError: code must contain only whole functions."}
        self.assertEqual(self.send(failed, name="insert_code", code="import os"), "")
        self.assertIn("code must contain only whole functions", self.send(failed, name="insert_code", code="import os"))
        for _ in range(3):
            self.assertEqual(self.send({"error": "read_file failed: ValueError: no"}, name="read_file"), "")

    def test_the_limit_is_an_option(self):
        self.scaffolds = ScaffoldSet.build(["repeated_edit_warning"], {"repeated_edit_warning": {"after": 3}})
        results = [bool(self.send(INVALID, old_text="x", new_text="y")) for _ in range(3)]
        self.assertEqual(results, [False, False, True])
        with self.assertRaises(ValueError):
            ScaffoldSet.build(["repeated_edit_warning"], {"repeated_edit_warning": {"after": 1}})


if __name__ == "__main__":
    unittest.main()
