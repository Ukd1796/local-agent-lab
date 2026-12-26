"""The separate parts of an edit task: was the bug fixed, was a test added, does everything still pass.

One pass or fail hides which part went wrong. These parts explain a status; they do not change it.
"""

from __future__ import annotations

import ast
from pathlib import PurePosixPath
from typing import Any

PARTS = ("fixed", "test_added", "tests_kept", "tests_pass")


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def test_names(files: dict[str, str]) -> set[str]:
    """``path::Class.test_name`` for every test in the test files. A file that does not parse has none."""
    names: set[str] = set()

    def visit(node: ast.AST, path: str, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, path, (*scope, child.name))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test"):
                names.add(f"{path}::{'.'.join((*scope, child.name))}")

    for path, content in files.items():
        if is_test_file(path):
            try:
                visit(ast.parse(content), path, ())
            except (SyntaxError, ValueError):
                continue
    return names


def edit_parts(
    before: dict[str, str], after: dict[str, str], *,
    fixed: bool | None, tests_pass: bool | None, expects_test: bool,
) -> dict[str, Any]:
    """``fixed``: the hidden checks passed. ``tests_pass``: the suite's own tests pass after the run."""
    old, new = test_names(before), test_names(after)
    return {
        "fixed": fixed,
        "test_added": bool(new - old) if expects_test else None,
        "tests_kept": not old - new,
        "tests_pass": tests_pass,
        "added_tests": sorted(new - old),
        "lost_tests": sorted(old - new),
    }
