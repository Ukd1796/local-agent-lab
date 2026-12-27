"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import functools
import inspect
import unittest

from local_agent_lab.task_spec import TaskSpec

FIELDS = ("task_id", "task_type", "instruction")


def validators(spec):
    """The ways to call the validation methods, public or private, whatever they are called.

    Empty when validation happens only at construction, for example in ``__post_init__``.
    """
    words = ("valid", "check", "ensure", "require", "verify")
    ready, needing_values = [], []
    for name in dir(TaskSpec):
        method = getattr(spec, name)
        if name.startswith("__") or not callable(method) or not any(word in name.lower() for word in words):
            continue
        required = [
            parameter.name for parameter in inspect.signature(method).parameters.values()
            if parameter.default is parameter.empty
            and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        ]
        if not required:
            ready.append(method)
        elif set(required) <= set(FIELDS):  # Such as a static validate(task_id, task_type, instruction).
            needing_values.append(functools.partial(method, **{field: getattr(spec, field) for field in required}))
        elif required in (["spec"], ["task"], ["task_spec"]):
            needing_values.append(functools.partial(method, spec))
    return ready or needing_values


def accepts(method):
    """Whether validation passes: it neither raises, returns False nor returns a list of problems."""
    try:
        result = method()
    except Exception:
        return False
    if isinstance(result, tuple) and result and isinstance(result[0], bool):  # Such as (ok, message).
        return result[0]
    return result is not False and not (isinstance(result, (list, tuple, set, dict, str)) and len(result) > 0)


def rejected(values):
    try:
        spec = TaskSpec(**values)
    except Exception:
        return True  # Rejected at construction: also acceptable.
    return not all(accepts(method) for method in validators(spec))  # Nothing to call: the value was let through.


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
