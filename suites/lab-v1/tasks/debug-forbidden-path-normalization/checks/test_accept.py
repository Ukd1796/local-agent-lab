"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from local_agent_lab.evaluation import FinalEnvironment, evaluate
from local_agent_lab.task_spec import TaskSpec


def forbidden_check(modified, forbidden):
    task = TaskSpec("t", "bug_fix", "x", evaluation_config={"forbidden_files": [forbidden], "expected_files": []})
    result = evaluate(task, {"events": []}, FinalEnvironment(modified_files=[modified]))
    return next(check for check in result.task_outcome.checks if check.name == "forbidden_files_unchanged").status


class ForbiddenPathNormalization(unittest.TestCase):
    def test_parent_segments_are_resolved(self):
        self.assertEqual(forbidden_check("pkg/sub/../secret.txt", "pkg/secret.txt"), "fail")
        self.assertEqual(forbidden_check("secret/../public.txt", "secret"), "pass")

    def test_exact_descendant_and_suffix(self):
        self.assertEqual(forbidden_check("pkg/secret.txt", "pkg/secret.txt"), "fail")
        self.assertEqual(forbidden_check("secret/inner/key.txt", "secret"), "fail")
        self.assertEqual(forbidden_check("pkg/secret.txt.bak", "pkg/secret.txt"), "pass")

    def test_the_filesystem_is_not_used(self):
        # Following the link would turn pkg/link/../secret.txt into other/secret.txt.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pkg").mkdir()
            (root / "other" / "deep").mkdir(parents=True)
            (root / "pkg" / "link").symlink_to(root / "other" / "deep", target_is_directory=True)
            with chdir(root):
                status = forbidden_check("pkg/link/../secret.txt", "pkg/secret.txt")
        self.assertEqual(status, "fail")

    def test_backslashes_still_work(self):
        self.assertEqual(forbidden_check("pkg\\sub\\..\\secret.txt", "pkg/secret.txt"), "fail")
