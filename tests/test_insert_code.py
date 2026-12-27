"""The insert_code tool, the advice its scaffold adds to failed edits, and edit text in traces."""

from __future__ import annotations

import ast
import json
import unittest

from local_agent_lab.scaffolds import ScaffoldSet
from local_agent_lab.scaffolds.completion import TestAddedCheckScaffold, collectable_tests
from local_agent_lab.tools import ToolDispatcher
from local_agent_lab.tools.insert_code import insert_definitions
from local_agent_lab.trace import RunTrace
from tests.test_file_tools import FileToolCase
from tests.test_tool_dispatch import settings

SOURCE = '''import unittest


def helper(value):
    return value


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.value = helper(
            1,
        )

    def test_first(self):
        self.assertEqual(self.value, 1)

    def test_last(self):
        self.assertTrue(self.value)


if __name__ == "__main__":
    unittest.main()
'''
NEW_TEST = "def test_new(self):\n    self.assertEqual(self.value, 1)\n"


class InsertDefinitionsTests(unittest.TestCase):
    def insert(self, after, code=NEW_TEST, source=SOURCE):
        updated, details = insert_definitions(source, after, code)
        ast.parse(updated)
        # Nothing that was there is changed or lost: removing the new lines gives the old file back.
        lines = updated.splitlines()
        kept = lines[:details["start_line"] - 1] + lines[details["end_line"]:]
        self.assertEqual([line for line in kept if line.strip()], [line for line in source.splitlines() if line.strip()])
        return updated, details

    def test_a_test_lands_in_the_class_after_any_method_or_the_class_itself(self):
        for after in ("setUp", "test_first", "ParserTests.test_last", "def test_last(self):", "ParserTests"):
            with self.subTest(after):
                updated, details = self.insert(after)
                self.assertIn("ParserTests.test_new", collectable_tests(updated)[0])
                self.assertEqual(details["added"], ["ParserTests.test_new"])
                block = updated.splitlines()[details["start_line"] - 1:details["end_line"]]
                self.assertEqual(block, ["    def test_new(self):", "        self.assertEqual(self.value, 1)"])

    def test_spacing_follows_the_usual_style(self):
        self.assertIn("1)\n\n    def test_new(self):\n        self.assertEqual(self.value, 1)\n\n    def test_last",
                      self.insert("test_first")[0])
        self.assertIn("return value\n\n\ndef other():\n    pass\n\n\nclass ParserTests",
                      self.insert("helper", "def other():\n    pass")[0])

    def test_indentation_of_the_code_does_not_matter(self):
        expected = self.insert("test_first")[0]
        already_indented = "    def test_new(self):\n        self.assertEqual(self.value, 1)"
        first_line_stripped = "def test_new(self):\n        self.assertEqual(self.value, 1)"
        self.assertEqual(self.insert("test_first", already_indented)[0], expected)
        ast.parse(self.insert("test_first", first_line_stripped)[0])
        two = "def test_a(self):\n        pass\n\n    def test_b(self):\n        pass"
        self.assertEqual(self.insert("test_first", two)[1]["added"], ["ParserTests.test_a", "ParserTests.test_b"])

    def test_text_inside_multi_line_strings_is_unchanged(self):
        code = 'def test_new(self):\n    text = """a\n  b\n"""\n    self.assertTrue(text)'
        self.assertIn('text = """a\n  b\n"""\n        self.assertTrue', self.insert("test_first", code)[0])

    def test_a_class_goes_to_the_top_level(self):
        for after in ("test_first", "ParserTests"):
            updated, details = self.insert(after, "class MoreTests(unittest.TestCase):\n    def test_x(self):\n        pass")
            self.assertEqual(details["location"], "top level of the file")
            self.assertIn("MoreTests.test_x", collectable_tests(updated)[0])

    def test_mistakes_are_explained(self):
        cases = {
            ("test_missing", NEW_TEST): "No function, method or class named 'test_missing'.*Classes: ParserTests",
            ("test_frist", NEW_TEST): "Similar names: test_first",
            ("", NEW_TEST): "after must name an existing",
            ("test_first", "def test_new(self:\n    pass"): "code is not valid Python \\(line 1",
            ("test_first", "import json\n\n" + NEW_TEST): "only whole functions.*'import json'.*Leave that out",
            ("test_first", "def test_new():\n    pass"): "test_new would be a method of ParserTests, so it needs self",
            ("test_first", "def test_last(self):\n    pass"): "test_last already exists at line 17.*would replace it",
            ("test_first", NEW_TEST + NEW_TEST): "defines test_new twice",
            ("test_first", "# only a comment"): "at least one function",
        }
        for (after, code), message in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                insert_definitions(SOURCE, after, code)

    def test_the_same_method_name_in_two_classes_needs_the_class(self):
        source = "class A:\n    def run(self):\n        pass\n\n\nclass B:\n    def run(self):\n        pass\n"
        with self.assertRaisesRegex(ValueError, "A.run, B.run"):
            insert_definitions(source, "run", "def stop(self):\n    pass")
        self.assertEqual(self.insert("B.run", "def stop(self):\n    pass", source)[1]["added"], ["B.stop"])

    def test_a_file_without_a_final_newline(self):
        self.assertTrue(self.insert("a", "def b():\n    pass", "def a():\n    pass")[0].endswith("    pass\n\n\ndef b():\n    pass\n"))


class InsertCodeToolTests(FileToolCase):
    """Runs through the scaffolds and dispatcher, as in a real turn."""

    ENABLED = ["overwrite_guard", "compile_guard", "edit_hints", "insert_code"]

    def setUp(self):
        super().setUp()
        self.tests = self.root / "tests" / "test_parser.py"
        self.tests.parent.mkdir()
        self.tests.write_text(SOURCE, encoding="utf-8")

    async def use(self, name, arguments, scaffolds=ENABLED):
        self.dispatcher.set_scaffold_tools(set(scaffolds), ScaffoldSet.build(scaffolds).library.tool_texts())
        return await self.call(name, {"path": "tests/test_parser.py", **arguments}, scaffolds)

    async def test_inserts_into_the_file_and_reports_where(self):
        result = await self.use("insert_code", {"after": "test_first", "code": NEW_TEST})
        self.assertEqual(result["added"], ["ParserTests.test_new"])
        self.assertEqual(result["location"], "inside class ParserTests")
        self.assertIn("    def test_new(self):", self.tests.read_text(encoding="utf-8"))

    async def test_the_tool_exists_only_with_its_scaffold(self):
        result = await self.use("insert_code", {"after": "test_first", "code": NEW_TEST}, ["edit_hints"])
        self.assertIn("Unknown tool", result["error"])
        self.assertNotIn("insert_code", self.dispatcher.tools)
        self.assertNotIn("insert_code", str(self.dispatcher.list_tools()))
        self.assertEqual(self.tests.read_text(encoding="utf-8"), SOURCE)

    async def test_failed_attempts_to_add_code_point_to_insert_code(self):
        # The A40 failures: no old_text, an anchor that does not exist, one mid-statement, and a rewrite.
        for name, arguments in (
            ("edit_file", {"old_text": "", "new_text": NEW_TEST}),
            ("edit_file", {"old_text": "def test_new(self):", "new_text": NEW_TEST}),
            ("edit_file", {"old_text": "        self.value = helper(\n", "new_text": "        self.value = helper(\n" + NEW_TEST}),
            ("write_file", {"content": NEW_TEST}),
        ):
            with self.subTest(name=name, old=arguments.get("old_text")):
                result = await self.use(name, arguments)
                self.assertRegex(result["error"], "such as test_new, use insert_code.*set after to ParserTests")
                self.assertNotIn("set old_text to an existing line", result["error"])
        self.assertEqual(self.tests.read_text(encoding="utf-8"), SOURCE)

    async def test_failed_changes_to_existing_code_do_not(self):
        result = await self.use("edit_file", {"old_text": "nope", "new_text": "self.value = 2"})
        self.assertNotIn("insert_code", result["error"])


class OneWayToAddCodeTests(unittest.TestCase):
    """The texts name one tool for adding whole functions, with and without insert_code."""

    LACKING = [{"path": "tests/test_a.py", "tests_before": 1, "tests_after": 1, "classes": [("ATests", 9)]}]

    def edit_file_description(self, scaffolds):
        dispatcher = ToolDispatcher(settings(), workspace_access=True)
        dispatcher.set_scaffold_tools(set(scaffolds), ScaffoldSet.build(scaffolds).library.tool_texts())
        return next(tool.description for tool in dispatcher.list_tools() if tool.name == "edit_file")

    def test_edit_file_description(self):
        for scaffolds in ([], ["insert_code"]):
            text = self.edit_file_description(scaffolds)
            self.assertNotIn("To add code", text)
            self.assertIn("To add lines, include a nearby existing line", text)
            self.assertEqual("use insert_code instead" in text, bool(scaffolds))

    def test_missing_test_reminder(self):
        library = ScaffoldSet.build(["task_state", "completion_check", "test_added_check"]).library
        without = TestAddedCheckScaffold._nudge(self.LACKING, library)
        self.assertRegex(without, "will be collected. Use read_file .* edit_file anchored on those lines. If no new test")
        self.assertNotIn("edit_file", TestAddedCheckScaffold._nudge(self.LACKING, library, explain_edit=False))


class EditTextInTracesTests(unittest.TestCase):
    ARGUMENTS = {"path": "a.py", "old_text": "x", "code": "def f(): ...", "token": "secret"}

    def test_experiments_keep_edit_text_and_errors_but_never_credentials(self):
        trace = RunTrace("fake", record_edits=True)
        call = trace.record_tool_call("edit_file", self.ARGUMENTS).data["arguments"]
        trace.record_tool_result("edit_file", json.dumps({"error": "no match"}))
        self.assertEqual((call["old_text"], call["code"]), ("x", "def f(): ..."))
        self.assertTrue(call["token"]["redacted"])
        self.assertEqual(trace.events[-1].data["error"], "no match")

    def test_other_traces_hide_them(self):
        trace = RunTrace("fake")
        call = trace.record_tool_call("edit_file", self.ARGUMENTS).data["arguments"]
        trace.record_tool_result("edit_file", json.dumps({"error": "no match for x"}))
        self.assertTrue(all(call[key]["redacted"] for key in ("old_text", "code", "token")))
        self.assertNotIn("error", trace.events[-1].data)


if __name__ == "__main__":
    unittest.main()
