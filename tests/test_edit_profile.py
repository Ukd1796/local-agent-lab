"""The edit profile: reading by name, reading before editing, imports, clearer errors, tests after edits, joint reminders."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from local_agent_lab import profiles
from local_agent_lab.models import LocalOllama
from local_agent_lab.scaffolds import ScaffoldSet, TurnContext
from local_agent_lab.scaffolds.base import ToolCall
from local_agent_lab.tools import ToolDispatcher
from local_agent_lab.trace import RunTrace
from tests.test_tool_dispatch import settings

COMMAND = "python -m unittest discover -s tests -v"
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


class EditProfileCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("code_file.py", CODE)
        self.write("tests/test_code.py", TESTS)
        await self.start("edit")

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def text(self, path):
        return (self.root / path).read_text(encoding="utf-8")

    async def start(self, profile):
        """A turn with the profile's scaffolds, without the task-state model call."""
        resolved = profiles.resolve(profile)
        config = replace(resolved.apply_settings(settings()), workspace_root=self.root, max_tool_result_chars=12_000)
        self.scaffolds = resolved.build_scaffolds()
        self.tools = ToolDispatcher(config, workspace_access=True)
        self.tools.set_scaffold_tools(set(self.scaffolds.names), self.scaffolds.library.tool_texts())
        self.ctx = TurnContext(config, "", RunTrace("test", record_edits=True), None, self.tools, [],
                               prompts=self.scaffolds.library, test_command=COMMAND)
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
        return json.loads(call.result)

    async def read_both(self):
        await self.call("read_file", path="code_file.py")
        await self.call("read_file", path="tests/test_code.py")


class ReadByNameTests(EditProfileCase):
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


    async def test_a_long_test_file_comes_with_set_up_and_short_tests(self):
        many = "".join(f"    def test_long{n}(self):\n        self.assertTrue({'x' * 900!r})\n\n" for n in range(20))
        self.write("tests/test_code.py", TESTS.replace("    def test_double", (
            "    def setUp(self):\n        self.two = 2\n\n" + many + "    def test_double")))
        result = await self.call("read_file", path="tests/test_code.py")
        self.assertIn("class DoubleTests(unittest.TestCase):\n\n    def setUp(self):\n        self.two = 2", result["example_tests"])
        self.assertIn("def test_double(self):\n        self.assertEqual(double(2), 4)", result["example_tests"])
        self.assertLessEqual(len(result["example_tests"]), 1800)


class UnreadableReplyTests(EditProfileCase):
    async def test_an_empty_reply_is_explained_at_most_twice_in_a_row(self):
        check = lambda: self.scaffolds.check_final(self.ctx, " ", 0)  # noqa: E731
        self.assertIn("could not be read", check())
        self.assertIn("could not be read", check())
        self.assertIn("Task State lists files", check())
        await self.call("read_file", path="code_file.py")
        self.assertIn("could not be read", check())


class ReadBeforeEditTests(EditProfileCase):
    EDIT = {"path": "code_file.py", "old_text": "return value * 2", "new_text": "return 2 * value"}

    async def test_the_first_edit_shows_the_file_and_the_next_one_works(self):
        refused = (await self.call("edit_file", **self.EDIT))["error"]
        self.assertIn("nothing was changed", refused)
        self.assertIn("def double(value):", refused)
        self.assertEqual(self.text("code_file.py"), CODE)
        self.assertNotIn("error", await self.call("edit_file", **self.EDIT))

    async def test_reading_first_or_a_new_file_needs_no_extra_step(self):
        await self.call("read_file", name="double")
        self.assertNotIn("error", await self.call("edit_file", **{**self.EDIT, "path": "./code_file.py"}))
        self.assertNotIn("error", await self.call("write_file", path="new.py", content="x = 1\n"))
        self.assertNotIn("error", await self.call("edit_file", path="new.py", old_text="x = 1", new_text="x = 2"))

    async def test_a_long_file_is_shown_as_imports_and_outline(self):
        self.write("long.py", CODE + "\n\ndef last():\n    return " + repr("y" * 7000) + "\n")
        refused = (await self.call("insert_code", path="long.py", after="last", code="def new():\n    pass"))["error"]
        self.assertIn("import json", refused)
        self.assertIn("def last():", refused)
        self.assertNotIn("yyy", refused)


class InsertImportsTests(EditProfileCase):
    async def insert(self, code, after="DoubleTests"):
        await self.read_both()
        return await self.call("insert_code", path="tests/test_code.py", after=after, code=code)

    async def test_new_imports_go_to_the_top_and_known_ones_are_left_out(self):
        result = await self.insert(
            "import unittest\nimport json\nfrom code_file import double, Store\n\n\nclass StoreTests(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(json.loads(Store().add(1)), 1)\n\n\n"
            'if __name__ == "__main__":\n    unittest.main()\n'
        )
        self.assertEqual(result["imports_added"], ["import json", "from code_file import Store"])
        text = self.text("tests/test_code.py")
        self.assertEqual(text.count("import unittest\n"), 1)
        self.assertEqual(text.count("__main__"), 1)
        self.assertIn("import double\nimport json\nfrom code_file import Store\n\n\nclass DoubleTests", text)
        lines = text.splitlines()
        self.assertEqual(lines[result["start_line"] - 1], "class StoreTests(unittest.TestCase):")
        self.assertIn("assertEqual", lines[result["end_line"] - 1])
        self.assertIn("nothing that worked before fails", result["tests"])

    async def test_refusals_change_nothing(self):
        test = "def test_x(self):\n    pass\n"
        for code, reason in {
            "import pytest\n" + test: "pytest is not installed",
            "from json import dumps as double\n" + test: "already imported from somewhere else",
            "import json\n": "no function, method or class",
            "import json\nx = 1\n" + test: "only whole functions",
        }.items():
            self.assertIn(reason, (await self.insert(code))["error"])
        self.assertEqual(self.text("tests/test_code.py"), TESTS)

    async def test_full_still_refuses_imports(self):
        await self.start("full")
        self.assertIn("'import json'", (await self.insert("import json\n\ndef test_x(self):\n    pass\n"))["error"])


class CheckImportsTests(EditProfileCase):
    TEST = "def test_x(self):\n    pass\n"

    async def insert(self, code):
        await self.read_both()
        return await self.call("insert_code", path="tests/test_code.py", after="DoubleTests", code=code)

    async def test_a_name_that_does_not_exist_is_refused_and_located(self):
        self.write("package/__init__.py", "from .parts import Part\n")
        self.write("package/parts.py", "class Part:\n    pass\n\n\nclass Hidden:\n    pass\n")
        error = (await self.insert("from package import Hidden\n\n" + self.TEST))["error"]
        self.assertIn("package has no Hidden", error)
        self.assertIn("Hidden is defined in package/parts.py.", error)
        self.assertIn("no module package.other", (await self.insert("import package.other\n\n" + self.TEST))["error"])
        self.assertIn("no module package.other", (await self.insert("def test_x(self):\n    from package.other import a\n"))["error"])
        self.assertEqual(self.text("tests/test_code.py"), TESTS)
        self.assertNotIn("error", await self.insert("from package import Part, parts\nfrom code_file import json\n\n" + self.TEST))

    async def test_edit_file_and_write_file_are_checked_too(self):
        await self.read_both()
        change = {"path": "tests/test_code.py", "old_text": "import unittest\n"}
        for line, reason in {"import pytest": "pytest is not installed", "from code_file import triple": "code_file has no triple"}.items():
            error = (await self.call("edit_file", **change, new_text=f"import unittest\n{line}\n"))["error"]
            self.assertIn(reason, error)
        self.assertIn("error", await self.call("write_file", path="new.py", content="from code_file import triple\n"))
        self.assertNotIn("error", await self.call("edit_file", **change, new_text="import unittest\nimport json\n"))

    async def test_what_cannot_be_told_is_allowed(self):
        self.write("dynamic.py", "from json import *\n")
        self.write("broken.py", "def (:\n")
        code = "from dynamic import dumps\nfrom broken import x\n\n" + self.TEST
        self.assertNotIn("error", await self.insert(code))
        optional = "def test_y(self):\n    try:\n        import missing_package\n    except ImportError:\n        pass\n"
        self.assertNotIn("error", await self.insert(optional))

    async def test_an_old_broken_import_does_not_block_other_edits(self):
        self.write("tests/test_code.py", "from code_file import gone\n" + TESTS)
        await self.read_both()
        self.assertNotIn("error", await self.call("edit_file", path="tests/test_code.py", old_text="double(2), 4", new_text="double(3), 6"))


class ClearErrorTests(EditProfileCase):
    async def edit(self, old, new="x", path="code_file.py"):
        await self.read_both()
        return (await self.call("edit_file", path=path, old_text=old, new_text=new))["error"]

    async def test_the_lines_that_differ_are_named(self):
        error = await self.edit("def double(value):\n    return value*2")
        self.assertIn("line 10 is '    return value * 2', but old_text has '    return value*2'", error)
        self.assertNotIn("line 9 is", error)

    async def test_new_code_sent_as_old_text(self):
        new = "class NewTests(unittest.TestCase):\n    def test_new(self):\n        pass\n"
        error = await self.edit(new, new, "tests/test_code.py")
        self.assertIn("call insert_code with after set to DoubleTests", error)
        self.assertNotIn("edit_file anchored", error)
        self.assertNotIn("To add new code", error)

    async def test_no_change_and_nothing_similar(self):
        self.assertIn("are the same", await self.edit("return value * 2", "return value * 2"))
        self.assertIn("Nothing in code_file.py looks like", await self.edit("@@@ ??? !!!"))

    async def test_every_place_is_shown_as_a_block_that_works(self):
        self.write("twice.py", "def a():\n    x = 1\n    return x\n\n\ndef b():\n    x = 1\n    return x\n")
        await self.call("read_file", path="twice.py")
        error = (await self.call("edit_file", path="twice.py", old_text="    x = 1\n", new_text="    x = 2\n"))["error"]
        self.assertIn("is in twice.py 2 times", error)
        self.assertIn("Lines 6-7:\ndef b():\n    x = 1", error)
        self.assertNotIn("error", await self.call(
            "edit_file", path="twice.py", old_text="def b():\n    x = 1", new_text="def b():\n    x = 2"))

    async def test_spacing_only(self):
        error = await self.edit("class Store:\n\n  def add(self, value):\n    return json.dumps(value)")
        self.assertIn("same text as lines 13-15, but different spacing", error)
        self.assertIn("    def add(self, value):\n        return json.dumps(value)", error)

    async def test_the_block_starts_at_the_right_line(self):
        error = await self.edit("class Store:\n    # Added\n    def add(self, value):\n        return json.dumps(value)\n    def get(self):")
        self.assertIn("lines 13-17", error)
        self.assertIn("old_text has '    # Added', which is not there", error)
        self.assertNotIn("line 13 is", error)

    async def test_no_change_names_the_failing_test(self):
        await self.read_both()
        await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="value * 3")
        same = {"path": "code_file.py", "old_text": "value * 3", "new_text": "value * 3"}
        error = (await self.call("edit_file", **same))["error"]
        self.assertIn("FAIL: test_double - AssertionError: 6 != 4", error)
        await self.call("edit_file", path="code_file.py", old_text="value * 3", new_text="value * 2")
        same = {"path": "code_file.py", "old_text": "value * 2", "new_text": "value * 2"}
        self.assertNotIn("still fail", (await self.call("edit_file", **same))["error"])

    async def test_a_syntax_error_shows_the_result_and_a_repeat_shows_the_file(self):
        await self.read_both()
        bad = {"path": "code_file.py", "old_text": "    return value * 2", "new_text": "    continue"}
        first = (await self.call("edit_file", **bad))["error"]
        self.assertIn("10:     continue", first)
        self.assertNotIn("has these lines there now", first)
        again = (await self.call("edit_file", **bad))["error"]
        self.assertIn("10:     return value * 2", again.split("has these lines there now")[1])

    async def test_a_wrong_after_name(self):
        await self.read_both()
        send = lambda after, code: self.call("insert_code", path="tests/test_code.py", after=after, code=code)  # noqa: E731
        own = (await send("test_new", "def test_new(self):\n    pass"))["error"]
        self.assertIn("test_new is the name of your new code", own)
        self.assertIn("after set to DoubleTests", own)
        self.assertIn("after set to DoubleTests.test_double", (await send("test_doubl", "def test_new(self):\n    pass"))["error"])

    async def test_a_helper_class_is_not_suggested_for_a_test(self):
        self.write("tests/test_code.py", TESTS.replace("class DoubleTests", "class FakeCode:\n    pass\n\n\nclass DoubleTests"))
        await self.read_both()
        error = (await self.call("insert_code", path="tests/test_code.py", after="FakeCodes", code="def test_new(self):\n    pass"))["error"]
        self.assertIn("after set to DoubleTests.", error)

    async def test_a_repeated_failure_still_gets_the_warning(self):
        await self.edit("@@@ ??? !!!")
        self.ctx.take_queued()
        await self.edit("@@@ ??? !!!")
        self.assertIn("same old_text", self.ctx.take_queued()[0]["content"])


class TestsAndRemindersTests(EditProfileCase):
    async def test_the_result_of_an_edit_says_which_tests_fail(self):
        await self.read_both()
        result = await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="value * 3")
        self.assertIn("1 now fail", result["tests"])
        self.assertIn("AssertionError: 6 != 4", result["tests"])
        self.assertIn("6 != 4", self.ctx.trace.events[-1].data["tests"])
        result = await self.call("edit_file", path="code_file.py", old_text="value * 3", new_text="value * 2")
        self.assertIn("nothing that worked before fails", result["tests"])

    async def test_no_tests_run_without_a_command(self):
        self.ctx.test_command = None
        for scaffold in self.scaffolds.scaffolds:
            if scaffold.name == "tests_pass_check":
                await scaffold.start_turn(self.ctx)
        await self.read_both()
        self.assertNotIn("tests", await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="value * 3"))

    async def test_one_reminder_has_every_problem(self):
        await self.read_both()
        await self.call("edit_file", path="tests/test_code.py", old_text="double(2), 4", new_text="double(2), 5")
        reminder = self.scaffolds.check_final(self.ctx, "Done.", 0)
        self.assertIn("There are 3 problems", reminder)
        for part in ("code_file.py", "no new test will be collected", "4 != 5"):
            self.assertIn(part, reminder)
        event = self.ctx.trace.events[-1].data
        self.assertEqual(event["reasons"], ["missing_files", "no_new_tests", "tests_failing"])
        self.assertEqual((event["missing_files"], len(event["failing_tests"])), (["code_file.py"], 1))

    async def test_a_new_problem_is_still_reported_after_the_others_used_their_reminders(self):
        self.assertIsNotNone(self.scaffolds.check_final(self.ctx, "Done.", 0))
        self.assertIsNotNone(self.scaffolds.check_final(self.ctx, "Done.", 1))
        self.assertIsNone(self.scaffolds.check_final(self.ctx, "Done.", 2))
        await self.read_both()
        await self.call("edit_file", path="code_file.py", old_text="value * 2", new_text="value * 3")
        self.assertIn("6 != 4", self.scaffolds.check_final(self.ctx, "Done.", 2))


class ReplyLimitTests(unittest.TestCase):
    def test_only_sent_when_set(self):
        self.assertNotIn("num_predict", LocalOllama(settings())._model_options())
        limited = profiles.resolve("edit").apply_settings(settings())
        self.assertEqual(LocalOllama(limited)._model_options()["num_predict"], 4096)

    def test_new_options_do_not_change_the_full_fingerprint(self):
        options = ScaffoldSet.build(["task_state", "completion_check", "tests_pass_check"]).describe()["scaffold_options"]
        self.assertEqual(options["completion_check"], {"max_nudges": 2})
        self.assertEqual(options["tests_pass_check"], {"max_nudges": 2, "timeout_seconds": 120})


if __name__ == "__main__":
    unittest.main()
