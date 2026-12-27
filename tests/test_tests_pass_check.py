"""tests_pass_check: new test failures go back to the model; a normal session never runs tests."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab.scaffolds import ScaffoldSet, TurnContext
from local_agent_lab.scaffolds.tests_pass import TestsPassCheckScaffold, run_tests
from local_agent_lab.tools import ToolDispatcher
from local_agent_lab.trace import RunTrace
from tests.test_tool_dispatch import settings

COMMAND = "python -m unittest discover -s tests -v"
HEADER = "import unittest\n\n\nclass ATests(unittest.IsolatedAsyncioTestCase):\n"
GOOD = HEADER + "    def test_ok(self):\n        self.assertEqual(1, 1)\n"
BAD = GOOD + "\n    def test_new(self):\n        self.assertEqual(0, 1)\n\n    async def test_null(self):\n        self.assertIsNone(null)\n"


class TestsPassCheckTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "tests" / "test_a.py"
        self.path.parent.mkdir()
        self.path.write_text(GOOD, encoding="utf-8")

    async def turn(self, command=COMMAND, **options):
        config = replace(settings(), workspace_root=self.root)
        self.scaffold = TestsPassCheckScaffold(**options)
        self.checks = ScaffoldSet.build(["task_state", "completion_check"]).get("completion_check")
        ctx = TurnContext(config, "", RunTrace("test", record_edits=True), None, ToolDispatcher(config, workspace_access=True),
                          [], test_command=command)
        ctx.state["edit_reminder"] = " Use insert_code."
        await self.checks.start_turn(ctx)
        await self.scaffold.start_turn(ctx)
        return ctx

    def edit(self, ctx, text):
        self.path.write_text(text, encoding="utf-8")
        ctx.modified_paths.append("tests/test_a.py")

    async def test_new_failures_are_sent_back_until_they_pass(self):
        ctx = await self.turn()
        self.edit(ctx, BAD)
        nudge = self.checks.check_final(ctx, "All done.", 0)
        self.assertRegex(nudge, "2 now fail")
        self.assertIn("AssertionError: 0 != 1", nudge)
        self.assertIn("name 'null' is not defined", nudge)
        self.assertIn('File "tests/test_a.py"', nudge)
        self.assertNotIn(str(self.root), nudge)
        self.assertNotIn("asyncio", nudge)
        self.assertNotIn("insert_code", nudge)
        event = ctx.trace.events[-1].data
        self.assertEqual((event["reason"], event["draft"], len(event["failing_tests"])), ("tests_failing", "All done.", 2))
        self.edit(ctx, GOOD)
        self.assertIsNone(self.checks.check_final(ctx, "Fixed.", 1))
        self.assertEqual(self.scaffold.completion_summary(ctx), ({"tests_pass": True, "failing_tests": []}, False))

    async def test_reminders_are_limited_and_the_failure_is_still_recorded(self):
        ctx = await self.turn(max_nudges=1)
        self.edit(ctx, BAD)
        self.assertIsNotNone(self.checks.check_final(ctx, "", 0))
        self.assertIsNone(self.checks.check_final(ctx, "", 1))
        self.assertTrue(self.scaffold.completion_summary(ctx)[1])

    async def test_failures_from_before_the_edit_are_ignored(self):
        self.path.write_text(BAD, encoding="utf-8")
        ctx = await self.turn()
        self.edit(ctx, BAD + "\n    def test_other(self):\n        pass\n")
        self.assertIsNone(self.checks.check_final(ctx, "", 0))

    async def test_a_test_that_never_ends_is_reported(self):
        ctx = await self.turn(timeout_seconds=2)
        self.edit(ctx, GOOD + "\n    def test_loop(self):\n        while True:\n            pass\n")
        self.assertRegex(self.checks.check_final(ctx, "", 0), "did not finish within 2 seconds")

    async def test_nothing_runs_without_a_command_or_an_edit(self):
        ctx = await self.turn(command=None)
        self.edit(ctx, BAD)
        self.assertIsNone(self.checks.check_final(ctx, "", 0))
        self.path.write_text(BAD, encoding="utf-8")
        ctx = await self.turn()
        self.assertIsNone(self.checks.check_final(ctx, "", 0))

    def test_credentials_are_not_passed_to_the_tests(self):
        import os
        from unittest.mock import patch
        self.path.write_text(HEADER + "    def test_env(self):\n        import os\n        self.assertNotIn('LAB_API_KEY', os.environ)\n")
        with patch.dict(os.environ, {"LAB_API_KEY": "x"}):
            self.assertTrue(run_tests(COMMAND, self.root, 30).passed)


if __name__ == "__main__":
    unittest.main()
