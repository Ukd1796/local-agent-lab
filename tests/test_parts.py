"""The separate parts of an edit task, and how summary.md shows them."""

import unittest

from local_agent_lab.experiments.parts import PARTS, edit_parts, parts_met
from local_agent_lab.experiments.summary import markdown, summarize

BEFORE = {"tests/test_a.py": "class T:\n    def test_one(self): pass\n    def test_two(self): pass\n", "a.py": "def test_no(): pass\n"}


def parts(after: str, **options) -> dict:
    options = {"fixed": True, "tests_pass": True, "expects_test": True, **options}
    return edit_parts(BEFORE, {**BEFORE, "tests/test_a.py": after}, **options)


class PartsTests(unittest.TestCase):
    def test_an_added_test_is_seen_and_existing_ones_are_kept(self):
        found = parts(BEFORE["tests/test_a.py"] + "    async def test_three(self): pass\n")
        self.assertEqual((found["test_added"], found["tests_kept"]), (True, True))
        self.assertEqual(found["added_tests"], ["tests/test_a.py::T.test_three"])

    def test_a_replaced_test_is_lost_even_when_the_count_is_unchanged(self):
        found = parts("class T:\n    def test_one(self): pass\n    def test_new(self): pass\n")
        self.assertEqual((found["test_added"], found["tests_kept"]), (True, False))
        self.assertEqual(found["lost_tests"], ["tests/test_a.py::T.test_two"])

    def test_a_file_that_no_longer_parses_loses_its_tests(self):
        found = parts("class T(:\n")
        self.assertEqual((found["test_added"], len(found["lost_tests"])), (False, 2))

    def test_with_unittest_only_tests_in_a_class_count(self):
        after = BEFORE["tests/test_a.py"] + "def test_three(): pass\n"
        self.assertTrue(parts(after)["test_added"])
        self.assertFalse(parts(after, in_classes_only=True)["test_added"])

    def test_with_unittest_a_class_without_a_base_does_not_count(self):
        # An 8B run on research-state-small-cap: unittest never ran its test.
        for header, counted in (("class New:", False), ("class New(unittest.TestCase):", True), ("class New(T):", True)):
            after = BEFORE["tests/test_a.py"] + f"\n{header}\n    def test_three(self): pass\n"
            with self.subTest(header):
                self.assertEqual(parts(after, in_classes_only=True)["test_added"], counted)

    def test_every_part_that_applies_must_be_met(self):
        added = BEFORE["tests/test_a.py"] + "    def test_three(self): pass\n"
        self.assertTrue(parts_met(parts(added)))
        self.assertFalse(parts_met(parts(BEFORE["tests/test_a.py"])))
        self.assertTrue(parts_met(parts(BEFORE["tests/test_a.py"], expects_test=False)))
        self.assertFalse(parts_met(parts(added, fixed=False)))

    def test_the_summary_shows_each_part(self):
        def result(repeat, fixed):
            return {"task_id": "fix", "repeat": repeat, "status": "failed", "agent_seconds": 1,
                    "evaluator": {"runtime_metrics": {"tool_calls": 1}},
                    "parts": {**dict.fromkeys(PARTS, False), "fixed": fixed}}

        summary = summarize([result(1, True), result(2, False)])
        self.assertEqual(summary["tasks"]["fix"]["parts"]["fixed"], {"yes": 1, "of": 2})
        text = markdown([{"model": "m", "profile": {"name": "full"}, "summary": summary}], ["fix"])
        self.assertIn("| fix | fixed | 1/2 |", text)
        self.assertIn("| fix | test added | 0/2 |", text)


if __name__ == "__main__":
    unittest.main()
