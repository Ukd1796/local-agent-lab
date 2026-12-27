"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import inspect
import unittest

from local_agent_lab.task_spec import TaskSpec

FIELDS = ("task_id", "task_type", "instruction")


def validators(spec):
    """The validation methods that need no arguments, public or private, whatever they are called."""
    methods = [
        getattr(spec, name) for name in dir(TaskSpec)
        if ("valid" in name.lower() or "check" in name.lower()) and not name.startswith("__")
    ]
    methods = [method for method in methods if callable(method) and not any(
        parameter.default is parameter.empty and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        for parameter in inspect.signature(method).parameters.values()
    )]
    if not methods:
        raise LookupError("TaskSpec has no validation method that can be called without arguments")
    return methods


def accepts(method):
    """Whether validation passes: it neither raises, returns False nor returns a list of problems."""
    try:
        result = method()
    except Exception:
        return False
    return result is not False and not (isinstance(result, (list, tuple, set, dict, str)) and len(result) > 0)


def rejected(values):
    try:
        spec = TaskSpec(**values)
    except Exception:
        return True  # Rejected at construction: also acceptable.
    return not all(accepts(method) for method in validators(spec))


class RequiredFieldValidation(unittest.TestCase):
    def test_empty_and_whitespace_values_are_rejected(self):
        for field_name in FIELDS:
            for blank in ("", " ", "\t\n"):
                values = {"task_id": "t", "task_type": "bug_fix", "instruction": "Do it.", field_name: blank}
                with self.subTest(field=field_name, value=blank):
                    self.assertTrue(rejected(values))

    def test_valid_specs_pass_and_serialize_unchanged(self):
        spec = TaskSpec("t", "bug_fix", "Do it.", ["c"], "outcome", {"x": [1]})
        self.assertTrue(all(accepts(method) for method in validators(spec)))
        self.assertEqual(spec.to_dict(), {
            "task_id": "t", "task_type": "bug_fix", "instruction": "Do it.", "constraints": ["c"],
            "expected_outcome": "outcome", "evaluation_config": {"x": [1]},
        })
