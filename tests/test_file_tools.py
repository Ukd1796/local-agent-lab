"""The edit-guard scaffolds (overwrite_guard, compile_guard, edit_hints) and the plain tools they wrap."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab.scaffolds import ScaffoldSet, ToolCall, TurnContext
from local_agent_lab.tools import ToolDispatcher
from local_agent_lab.trace import RunTrace
from tests.test_tool_dispatch import settings

GUARDS = ["overwrite_guard", "compile_guard", "edit_hints"]

SOURCE = '''import json


def record_search(query, result):
    payload = json.loads(result)
    results = payload.get("results", [])
    for item in results:
        print(item)
'''


class FileToolCase(unittest.IsolatedAsyncioTestCase):
    """A small workspace, and tool calls that go through the scaffolds."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "pkg").mkdir()
        self.path = self.root / "pkg" / "state.py"
        self.path.write_text(SOURCE, encoding="utf-8")
        self.config = replace(settings(), workspace_root=self.root)
        self.dispatcher = ToolDispatcher(self.config, workspace_access=True)

    def tearDown(self):
        self.directory.cleanup()

    async def call(self, name, arguments, scaffolds=GUARDS):
        """Run one tool call the way the runtime does: before_tool, the tool, then after_tool."""
        enabled = ScaffoldSet.build(scaffolds)
        ctx = TurnContext(self.config, "", RunTrace(model_name="test"), None, self.dispatcher, [])
        call = ToolCall(name, arguments)
        blocked = await enabled.before_tool(ctx, call)
        call.result = blocked if blocked is not None else await self.dispatcher.dispatch(name, arguments)
        enabled.after_tool(ctx, call)
        return json.loads(call.result)


class FileToolGuardTests(FileToolCase):
    # overwrite_guard ----------------------------------------------------------------
    async def test_write_file_refuses_to_overwrite_existing_file(self):
        # Run 174624Z: write_file replaced a 651-line test file.
        result = await self.call("write_file", {"path": "pkg/state.py", "content": "x = 1\n"})
        self.assertRegex(result["error"], r"already exists \(8 lines\).*edit_file.*overwrite=true")
        self.assertEqual(self.path.read_text(encoding="utf-8"), SOURCE)

    async def test_write_file_creates_new_files_and_overwrites_when_explicit(self):
        created = await self.call("write_file", {"path": "pkg/new.py", "content": "x = 1\n"})
        replaced = await self.call("write_file", {"path": "pkg/state.py", "content": "x = 2\n", "overwrite": True})

        self.assertEqual((created["action"], replaced["action"]), ("created", "updated"))
        self.assertEqual(self.path.read_text(encoding="utf-8"), "x = 2\n")

    # compile_guard ------------------------------------------------------------------
    async def test_write_file_rejects_invalid_python(self):
        result = await self.call("write_file", {"path": "pkg/broken.py", "content": "def f(:\n"})
        self.assertIn("would not be valid Python", result["error"])
        self.assertFalse((self.root / "pkg" / "broken.py").exists())

    async def test_edit_that_breaks_python_is_rejected_and_file_unchanged(self):
        # Run 174801Z: an edit left `continue` outside the loop.
        result = await self.call("edit_file", {
            "path": "pkg/state.py",
            "old_text": "    for item in results:\n        print(item)\n",
            "new_text": "    if not isinstance(results, list):\n        continue\n",
        })
        self.assertRegex(result["error"], r"would not be valid Python \(line \d+: .*continue")
        self.assertEqual(self.path.read_text(encoding="utf-8"), SOURCE)

    async def test_valid_edit_is_applied(self):
        await self.call("edit_file", {
            "path": "pkg/state.py",
            "old_text": '    results = payload.get("results", [])\n',
            "new_text": '    results = payload.get("results", [])\n    if not isinstance(results, list):\n        results = []\n',
        })
        self.assertIn("isinstance(results, list)", self.path.read_text(encoding="utf-8"))

    async def test_already_broken_file_can_still_be_edited(self):
        self.path.write_text("def f(:\n    pass\n", encoding="utf-8")
        await self.call("edit_file", {"path": "pkg/state.py", "old_text": "def f(:", "new_text": "def f():"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), "def f():\n    pass\n")

    # edit_hints ---------------------------------------------------------------------
    async def test_whitespace_mismatch_points_to_the_closest_lines(self):
        result = await self.call("edit_file", {
            "path": "pkg/state.py",
            "old_text": 'results = payload.get("results", [])\nfor item in results:',  # indentation lost
            "new_text": "pass",
        })
        message = result["error"]
        self.assertIn("found 0", message)
        self.assertIn("Closest block is lines 6-7", message)
        self.assertIn("only in indentation or whitespace", message)
        self.assertIn('6:     results = payload.get("results", [])', message)

    async def test_unrelated_old_text_says_to_reread(self):
        result = await self.call("edit_file", {"path": "pkg/state.py", "old_text": "zzz qqq unrelated", "new_text": "x"})
        self.assertIn("No similar block was found", result["error"])

    async def test_a_long_mismatch_in_a_long_file_is_answered_quickly(self):
        import time

        block = "".join(
            f"    def test_case_{number}(self):\n        value = compute({number}, 'name {number * 7}')\n"
            f"        self.assertEqual(value, {number * 3})\n\n" for number in range(200)
        )
        self.path.write_text("class T:\n" + block, encoding="utf-8")
        old_text = "\n".join(self.path.read_text(encoding="utf-8").splitlines()[401:447]).replace("value", "result")
        started = time.perf_counter()
        result = await self.call("edit_file", {"path": "pkg/state.py", "old_text": old_text, "new_text": "x"})
        self.assertLess(time.perf_counter() - started, 5)  # Took over 20 seconds when every block was compared.
        self.assertIn("Closest block is lines 402-447", result["error"])

    async def test_new_code_passed_as_old_text_explains_how_to_add_it(self):
        result = await self.call("edit_file", {"path": "pkg/state.py", "old_text": "zzz qqq unrelated", "new_text": "x"})
        self.assertIn("To add new code, set old_text to an existing line", result["error"])

    async def test_ambiguous_old_text_lists_line_numbers(self):
        self.path.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
        result = await self.call("edit_file", {"path": "pkg/state.py", "old_text": "x = 1", "new_text": "x = 3"})
        self.assertIn("matches 2 places (starting at lines 1, 3)", result["error"])

    # Without the guards: the plain tools --------------------------------------------
    async def test_plain_tools_overwrite_and_allow_invalid_python(self):
        replaced = await self.call("write_file", {"path": "pkg/state.py", "content": "def f(:\n"}, scaffolds=[])
        self.assertEqual(replaced["action"], "updated")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "def f(:\n")

    async def test_plain_edit_mismatch_has_no_hint(self):
        result = await self.call("edit_file", {"path": "pkg/state.py", "old_text": "zzz", "new_text": "x"}, scaffolds=[])
        self.assertEqual(
            result["error"],
            "edit_file failed: ValueError: Expected exactly one matching block, found 0; no changes made.",
        )

    async def test_each_guard_works_alone(self):
        overwrite = await self.call("write_file", {"path": "pkg/state.py", "content": "x = 1\n"}, scaffolds=["overwrite_guard"])
        compiled = await self.call("write_file", {"path": "pkg/new.py", "content": "def f(:\n"}, scaffolds=["compile_guard"])
        hinted = await self.call("edit_file", {"path": "pkg/state.py", "old_text": "zzz", "new_text": "x"}, scaffolds=["edit_hints"])
        self.assertIn("already exists", overwrite["error"])
        self.assertIn("would not be valid Python", compiled["error"])
        self.assertIn("No similar block was found", hinted["error"])

    def test_guard_text_appears_in_tool_descriptions_only_when_enabled(self):
        def describe(names):
            built = ScaffoldSet.build(names)
            self.dispatcher.set_scaffold_tools(set(built.names), built.library.tool_texts())
            return {tool.name: tool for tool in self.dispatcher.list_tools()}

        plain, guarded = describe([]), describe(GUARDS)
        self.assertNotIn("overwrite", plain["write_file"].parameters["properties"])
        self.assertIn("overwrite", guarded["write_file"].parameters["properties"])
        self.assertNotIn("valid Python", plain["edit_file"].description)
        self.assertIn("closest matching lines", guarded["edit_file"].description)


if __name__ == "__main__":
    unittest.main()
