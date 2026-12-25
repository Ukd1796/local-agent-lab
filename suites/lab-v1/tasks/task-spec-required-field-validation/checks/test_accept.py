"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import unittest

from local_agent_lab.task_spec import TaskSpec

FIELDS = ("task_id", "task_type", "instruction")


def validator(spec):
    """The validation method the task asked for, whatever it is called."""
    names = [name for name in dir(TaskSpec) if "valid" in name.lower() and not name.startswith("_")]
    if not names:
        raise AssertionError("TaskSpec has no public validation method")
    return getattr(spec, sorted(names)[0])


def rejected(values):
    try:
        spec = TaskSpec(**values)
    except Exception:
        return True  # Rejected at construction: also acceptable.
    try:
        validator(spec)()
    except AssertionError:
        raise
    except Exception:
        return True
    return False


class RequiredFieldValidation(unittest.TestCase):
    def test_empty_and_whitespace_values_are_rejected(self):
        for field_name in FIELDS:
            for blank in ("", " ", "\t\n"):
                values = {"task_id": "t", "task_type": "bug_fix", "instruction": "Do it.", field_name: blank}
                with self.subTest(field=field_name, value=blank):
                    self.assertTrue(rejected(values))

    def test_valid_specs_pass_and_serialize_unchanged(self):
        spec = TaskSpec("t", "bug_fix", "Do it.", ["c"], "outcome", {"x": [1]})
        validator(spec)()
        self.assertEqual(spec.to_dict(), {
            "task_id": "t", "task_type": "bug_fix", "instruction": "Do it.", "constraints": ["c"],
            "expected_outcome": "outcome", "evaluation_config": {"x": [1]},
        })
