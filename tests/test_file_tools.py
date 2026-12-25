from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent_lab.tools.filesystem import WorkspaceFiles

SOURCE = '''import json


def record_search(query, result):
    payload = json.loads(result)
    results = payload.get("results", [])
    for item in results:
        print(item)
'''


class FileToolGuardTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "pkg").mkdir()
        self.path = self.root / "pkg" / "state.py"
        self.path.write_text(SOURCE, encoding="utf-8")
        self.files = WorkspaceFiles(self.root)

    def tearDown(self):
        self.directory.cleanup()

    # write_file ------------------------------------------------------------------
    def test_write_file_refuses_to_overwrite_existing_file(self):
        # Run 174624Z: write_file replaced a 651-line test file.
        with self.assertRaisesRegex(ValueError, r"already exists \(8 lines\).*edit_file.*overwrite=true"):
            self.files.write_file({"path": "pkg/state.py", "content": "x = 1\n"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), SOURCE)

    def test_write_file_creates_new_files_and_overwrites_when_explicit(self):
        created = self.files.write_file({"path": "pkg/new.py", "content": "x = 1\n"})
        replaced = self.files.write_file({"path": "pkg/state.py", "content": "x = 2\n", "overwrite": True})

        self.assertEqual((created["action"], replaced["action"]), ("created", "updated"))
        self.assertEqual(self.path.read_text(encoding="utf-8"), "x = 2\n")

    def test_write_file_rejects_invalid_python(self):
        with self.assertRaisesRegex(ValueError, "would not be valid Python"):
            self.files.write_file({"path": "pkg/broken.py", "content": "def f(:\n"})
        self.assertFalse((self.root / "pkg" / "broken.py").exists())

    # edit_file syntax guard --------------------------------------------------------
    def test_edit_that_breaks_python_is_rejected_and_file_unchanged(self):
        # Run 174801Z: an edit left `continue` outside the loop.
        with self.assertRaisesRegex(ValueError, r"would not be valid Python \(line \d+: .*continue"):
            self.files.edit_file({
                "path": "pkg/state.py",
                "old_text": "    for item in results:\n        print(item)\n",
                "new_text": "    if not isinstance(results, list):\n        continue\n",
            })
        self.assertEqual(self.path.read_text(encoding="utf-8"), SOURCE)

    def test_valid_edit_is_applied(self):
        self.files.edit_file({
            "path": "pkg/state.py",
            "old_text": '    results = payload.get("results", [])\n',
            "new_text": '    results = payload.get("results", [])\n    if not isinstance(results, list):\n        results = []\n',
        })
        self.assertIn("isinstance(results, list)", self.path.read_text(encoding="utf-8"))

    def test_already_broken_file_can_still_be_edited(self):
        self.path.write_text("def f(:\n    pass\n", encoding="utf-8")
        self.files.edit_file({"path": "pkg/state.py", "old_text": "def f(:", "new_text": "def f():"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), "def f():\n    pass\n")

    # edit_file mismatch hints ------------------------------------------------------
    def test_whitespace_mismatch_points_to_the_closest_lines(self):
        with self.assertRaises(ValueError) as caught:
            self.files.edit_file({
                "path": "pkg/state.py",
                "old_text": 'results = payload.get("results", [])\nfor item in results:',  # indentation lost
                "new_text": "pass",
            })
        message = str(caught.exception)
        self.assertIn("found 0", message)
        self.assertIn("Closest block is lines 6-7", message)
        self.assertIn("only in indentation or whitespace", message)
        self.assertIn('6:     results = payload.get("results", [])', message)

    def test_unrelated_old_text_says_to_reread(self):
        with self.assertRaisesRegex(ValueError, "No similar block was found"):
            self.files.edit_file({"path": "pkg/state.py", "old_text": "zzz qqq unrelated", "new_text": "x"})

    def test_ambiguous_old_text_lists_line_numbers(self):
        self.path.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"matches 2 places \(starting at lines 1, 3\)"):
            self.files.edit_file({"path": "pkg/state.py", "old_text": "x = 1", "new_text": "x = 3"})


if __name__ == "__main__":
    unittest.main()
