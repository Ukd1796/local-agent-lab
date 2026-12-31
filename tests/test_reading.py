"""Reading code by name, and the reminder when a read shows nothing new."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab import profiles
from local_agent_lab.core.runtime import Runtime
from local_agent_lab.scaffolds import TurnContext
from local_agent_lab.scaffolds.base import ToolCall
from local_agent_lab.tools import ToolDispatcher
from local_agent_lab.trace import RunTrace
from tests.test_tool_dispatch import settings

CODE = '''"""Maths."""

from __future__ import annotations

import json
from pathlib import Path


def double(value):
    return value * 2


class Store:
    def add(self, value):
        return json.dumps(value)

    def get(self):
        return Path(".")
'''
TESTS = '''import unittest

from code_file import double


class DoubleTests(unittest.TestCase):
    def test_double(self):
        self.assertEqual(double(2), 4)


if __name__ == "__main__":
    unittest.main()
'''


class ReadingCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("code_file.py", CODE)
        self.write("tests/test_code.py", TESTS)
        await self.start("full_read")

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def text(self, path):
        return (self.root / path).read_text(encoding="utf-8")

    async def start(self, profile, test_command=None):
        """A turn with the profile's scaffolds, without the task-state model call."""
        resolved = profiles.resolve(profile)
        config = replace(resolved.apply_settings(settings()), workspace_root=self.root, max_tool_result_chars=12_000)
        self.scaffolds = resolved.build_scaffolds()
        self.tools = ToolDispatcher(config, workspace_access=True)
        self.tools.set_scaffold_tools(set(self.scaffolds.names), self.scaffolds.library.tool_texts())
        self.ctx = TurnContext(config, "", RunTrace("test", record_edits=True), None, self.tools, [],
                               prompts=self.scaffolds.library, test_command=test_command,
                               bound_result=Runtime(config, None, self.tools)._tool_result_for_model,
                               is_truncated=Runtime._is_truncated_tool_result)
        self.ctx.state["files_to_modify"] = ["code_file.py", "tests/test_code.py"]
        for scaffold in self.scaffolds.scaffolds:
            if scaffold.name not in {"task_state", "workspace_evidence"}:
                await scaffold.start_turn(self.ctx)

    async def call(self, name, /, **arguments):
        """One tool call, as the runtime makes it."""
        call = ToolCall(name, arguments)
        blocked = await self.scaffolds.before_tool(self.ctx, call)
        call.result = blocked if blocked is not None else await self.tools.dispatch(name, arguments)
        if call.succeeded and name in {"edit_file", "write_file", "insert_code"}:
            self.ctx.modified_paths.append(arguments["path"])
        self.scaffolds.after_tool(self.ctx, call)
        self.ctx.trace.record_tool_result(name, call.result)
        self.reminders = [item["content"] for item in self.ctx.take_queued()]
        return json.loads(call.result)


class ReadByNameTests(ReadingCase):
    async def test_a_name_gives_its_code_and_imports_in_one_call(self):
        result = await self.call("read_file", path="code_file.py", name="def add(self, value):")
        self.assertEqual((result["name"], result["start_line"], result["end_line"]), ("Store.add", 14, 15))
        self.assertEqual(result["content"], "    def add(self, value):\n        return json.dumps(value)\n")
        self.assertIn("import json", result["imports"])

    async def test_the_file_is_found_when_no_path_is_given(self):
        self.assertEqual((await self.call("read_file", name="Store.get"))["path"], "code_file.py")
        self.assertEqual((await self.call("read_file", name="Store"))["start_line"], 13)

    async def test_several_none_and_text_only(self):
        self.write("other.py", "def double():\n    pass\n\nLIMIT = 3\n")
        several = await self.call("read_file", name="double")
        self.assertEqual({item["path"] for item in several["matches"]}, {"code_file.py", "other.py"})
        self.assertIn("LIMIT = 3", (await self.call("read_file", name="LIMIT"))["matches"][0]["text"])
        self.assertIn("Similar names: double", (await self.call("read_file", path="code_file.py", name="duble"))["error"])
        self.assertIn("error", await self.call("read_file", path="../secret.py", name="x"))

    async def test_a_long_file_comes_back_as_imports_and_an_outline(self):
        self.write("long.py", CODE + "".join(f"\n\ndef f{n}():\n    return {'x' * 200!r}\n" for n in range(80)))
        result = await self.call("read_file", path="long.py")
        self.assertNotIn("content", result)
        self.assertIn("import json", result["imports"])
        self.assertIn("  14-15: def add(self, value):", result["outline"])
        self.assertIn("content", await self.call("read_file", path="long.py", start_line=1, end_line=5))
        self.write("data.py", "x = 1\n" * 6000)  # Nothing to outline.
        self.assertIn("content", await self.call("read_file", path="data.py"))

    async def test_a_long_class_comes_back_as_its_methods(self):
        body = "".join(f"    def m{n}(self):\n        return {'x' * 200!r}\n\n" for n in range(50))
        self.write("big.py", f"class Big:\n{body}")
        result = await self.call("read_file", name="Big")
        self.assertIn("def m49(self):", result["outline"])
        self.assertIn("content", await self.call("read_file", name="Big.m49"))

    async def test_tools_offered(self):
        offered = {tool.name: tool for tool in self.tools.list_tools()}
        self.assertNotIn("find_function_or_method", offered)
        self.assertIn("name", offered["read_file"].parameters["properties"])
        self.assertIn("error", await self.call("find_function_or_method", path="code_file.py", name="double"))
        shown = self.scaffolds.system_prompt() + "".join(tool.description for tool in offered.values())
        self.assertNotIn("find_function_or_method", shown)
        await self.start("full")
        offered = {tool.name: tool for tool in self.tools.list_tools()}
        self.assertIn("find_function_or_method", offered)
        self.assertNotIn("name", offered["read_file"].parameters["properties"])


class TestsAfterEachEditTests(ReadingCase):
    COMMAND = "python -m unittest discover -s tests -v"

    async def edit(self, old, new, path="code_file.py"):
        return await self.call("edit_file", path=path, old_text=old, new_text=new)

    async def test_the_result_of_an_edit_says_which_tests_fail(self):
        await self.start("full_read_tests", self.COMMAND)
        result = await self.edit("value * 2", "value * 3")
        self.assertIn("1 now fail", result["tests"])
        self.assertIn("AssertionError: 6 != 4", result["tests"])
        event = [event for event in self.ctx.trace.events if event.kind.value == "tool_result"][-1]
        self.assertIn("6 != 4", event.data["tests"])
        self.assertIn("nothing that worked before fails", (await self.edit("value * 3", "value * 2"))["tests"])
        self.assertNotIn("tests", await self.edit("not in the file", "x"))

    async def test_a_new_test_that_fails_and_a_broken_test_file_are_reported(self):
        await self.start("full_read_tests", self.COMMAND)
        result = await self.call("insert_code", path="tests/test_code.py", after="DoubleTests",
                                 code="def test_new(self):\n    self.assertEqual(double(3), 7)")
        self.assertIn("test_new", result["tests"])
        self.assertIn("6 != 7", result["tests"])
        result = await self.edit("from code_file import double", "from code_file import missing", "tests/test_code.py")
        self.assertIn("missing", result["tests"])

    async def test_nothing_runs_without_a_command_or_in_the_other_profiles(self):
        await self.start("full_read_tests")
        self.assertNotIn("tests", await self.edit("value * 2", "value * 3"))
        for profile in ("full", "full_read"):
            await self.start(profile, self.COMMAND)
            self.assertNotIn("tests", await self.edit("value * 3", "value * 4"))
            await self.edit("value * 4", "value * 3")


class RereadReminderTests(ReadingCase):
    async def read(self, start=None, end=None, **arguments):
        result = await self.call("read_file", path="code_file.py", **({"start_line": start, "end_line": end} if start else {}), **arguments)
        self.assertIn("content", result)  # The result is always returned, with or without a reminder.
        return bool(self.reminders)

    async def test_only_lines_already_shown_get_a_reminder(self):
        self.assertFalse(await self.read(1, 5))
        self.assertFalse(await self.read(4, 10))  # Partly new.
        self.assertTrue(await self.read(2, 9))  # Shown by the two reads together.
        self.assertIn("already read lines 2-9 of code_file.py", self.reminders[0])
        self.assertFalse(await self.read())
        self.assertTrue(await self.read(name="double"))
        self.assertTrue(await self.read())

    async def test_an_edit_makes_that_file_new_again(self):
        await self.read()
        await self.call("read_file", path="tests/test_code.py")
        await self.call("edit_file", path="code_file.py", old_text="nothing like this", new_text="x")
        self.assertTrue(await self.read(1, 5))  # The edit failed, so nothing changed.
        await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="2 * value")
        self.assertFalse(await self.read(1, 5))
        await self.call("read_file", path="tests/test_code.py")
        self.assertTrue(self.reminders)

    async def test_the_same_search_again(self):
        await self.call("search_files", query="double")
        self.assertFalse(self.reminders)
        await self.call("search_files", query="Store")
        self.assertFalse(self.reminders)
        await self.call("search_files", query="double")
        self.assertIn("exact search_files call", self.reminders[0])
        await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="2 * value")
        await self.call("search_files", query="double")
        self.assertFalse(self.reminders)

    async def test_no_reminder_when_the_model_saw_only_part_or_in_a_new_turn(self):
        self.write("data.py", "x = 1\n" * 6000)
        for _ in range(2):
            await self.call("read_file", path="data.py")
            self.assertFalse(self.reminders)
        await self.read()
        for scaffold in self.scaffolds.scaffolds:
            if scaffold.name == "reread_reminder":
                await scaffold.start_turn(self.ctx)
        self.assertFalse(await self.read())

    async def test_full_sends_no_reminder(self):
        await self.start("full")
        await self.read()
        self.assertFalse(await self.read())


if __name__ == "__main__":
    unittest.main()
