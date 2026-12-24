"""Extract a compact summary from unittest or pytest output.

Parse the full output before truncating it: failing test names can appear
far from the tail that is kept for display.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_FAILED_TESTS = 25

_UNITTEST_FAILURE = re.compile(r"^(FAIL|ERROR): (\S+)(?: \(([^)]+)\))?", re.MULTILINE)
_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
_PYTEST_FAILURE = re.compile(r"^(FAILED|ERROR) (\S+)", re.MULTILINE)
_PYTEST_COUNTS = re.compile(r"(\d+) (passed|failed|errors?)\b")
_PYTEST_SUMMARY = re.compile(r"^=+ .*\b(?:passed|failed|errors?)\b.* in [\d.]+s.*=+$", re.MULTILINE)


@dataclass(frozen=True)
class TestOutputSummary:
    tests_run: int | None = None
    failed_tests: list[str] = field(default_factory=list)


def summarize_test_output(output: str | None) -> TestOutputSummary:
    """Return the test count and failing test identifiers, when recognizable."""
    if not output:
        return TestOutputSummary()
    failed: list[str] = []
    tests_run: int | None = None

    for kind, name, qualified in _UNITTEST_FAILURE.findall(output):
        failed.append(f"{kind}: {qualified or name}")
    if ran := _UNITTEST_RAN.findall(output):
        tests_run = int(ran[-1])

    if not failed:
        failed.extend(f"{kind}: {name}" for kind, name in _PYTEST_FAILURE.findall(output))
    if tests_run is None and (summary := _PYTEST_SUMMARY.findall(output)):
        line = summary[-1] if isinstance(summary[-1], str) else ""
        tests_run = sum(int(count) for count, _ in _PYTEST_COUNTS.findall(line)) or None

    return TestOutputSummary(tests_run=tests_run, failed_tests=list(dict.fromkeys(failed))[:MAX_FAILED_TESTS])
