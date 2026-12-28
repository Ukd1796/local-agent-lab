"""Completion checks: send the model back when it stops before the Task State work is done.

``completion_check`` owns the reminder loop and the trace events. It always checks that every
``files_to_modify`` path was changed. Other scaffolds add criteria by appending themselves to
``ctx.state["completion_criteria"]`` in ``start_turn``: ``test_added_check`` and ``tests_pass_check``.
"""

from __future__ import annotations

import ast
from pathlib import PurePosixPath
from typing import Any

from ..prompts import PromptLibrary
from .base import Scaffold, TurnContext


def same_workspace_path(left: str, right: str) -> bool:
    a = left.replace("\\", "/").removeprefix("./").strip("/")
    b = right.replace("\\", "/").removeprefix("./").strip("/")
    return bool(a and b) and (a == b or a.endswith("/" + b) or b.endswith("/" + a))


class CompletionCheckScaffold(Scaffold):
    name = "completion_check"
    summary = (
        "When Task State lists files to modify, sends the model back (up to max_nudges times) if it stops before "
        "changing them, and records whether the turn completed."
    )
    requires = ("task_state",)
    reason = "missing_files"

    def __init__(self, max_nudges: int = 2, report_together: bool = False) -> None:
        self.max_nudges = max_nudges
        self.report_together = report_together
        self.nudges_used = 0

    def options(self) -> dict[str, Any]:
        # Listed only when on, so setups without it keep the fingerprint of their earlier runs.
        return {"max_nudges": self.max_nudges, **({"report_together": True} if self.report_together else {})}

    async def start_turn(self, ctx: TurnContext) -> None:
        self.nudges_used = 0
        ctx.state.setdefault("completion_criteria", [])

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self.nudges_used = 0

    def missing_files(self, ctx: TurnContext) -> list[str]:
        if not ctx.workspace_access:
            return []
        return [
            target for target in ctx.state.get("files_to_modify", [])
            if not any(same_workspace_path(target, path) for path in ctx.modified_paths)
        ]

    def completion_failure(self, ctx: TurnContext) -> dict[str, Any] | None:
        missing = self.missing_files(ctx)
        if not missing:
            return None
        return {
            "event": {"missing_files": missing},
            "nudge": ctx.prompts.text("completion_check.missing_files", files=", ".join(missing)),
        }

    def check_final(self, ctx: TurnContext, draft: str, nudges_so_far: int) -> str | None:
        if self.report_together:
            return self._check_all(ctx, draft, nudges_so_far)
        for criterion in [self, *ctx.state.get("completion_criteria", [])]:
            failure = criterion.completion_failure(ctx)
            if failure is None:
                continue
            if criterion.nudges_used >= criterion.max_nudges:
                return None
            criterion.nudges_used += 1
            if ctx.trace.record_edits:
                failure["event"]["draft"] = draft
            ctx.trace.completion_check(
                status="nudged", reason=criterion.reason, **failure["event"],
                nudge=nudges_so_far + 1, draft_chars=len(draft),
            )
            # How to add code only helps when code is missing, not when something has to be repaired.
            return failure["nudge"] + (ctx.state.get("edit_reminder", "") if failure.get("adds_code", True) else "")
        return None

    def _check_all(self, ctx: TurnContext, draft: str, nudges_so_far: int) -> str | None:
        """One reminder with every problem, sent while any of them has reminders left."""
        failures = [
            (criterion, failure) for criterion in [self, *ctx.state.get("completion_criteria", [])]
            if (failure := criterion.completion_failure(ctx)) is not None
        ]
        if not any(criterion.nudges_used < criterion.max_nudges for criterion, _ in failures):
            return None
        event: dict[str, Any] = {}
        for criterion, failure in failures:
            criterion.nudges_used += 1
            event.update({key: value for key, value in failure["event"].items() if value or key not in event})
        if ctx.trace.record_edits:
            event["draft"] = draft
        ctx.trace.completion_check(
            status="nudged", reason=failures[0][0].reason, reasons=[criterion.reason for criterion, _ in failures],
            **event, nudge=nudges_so_far + 1, draft_chars=len(draft),
        )
        texts = [failure["nudge"].strip() for _, failure in failures]
        if len(texts) > 1:
            problems = "\n\n".join(f"{number}. {text}" for number, text in enumerate(texts, 1))
            texts = [ctx.prompts.text("completion_check.several", count=len(texts), problems=problems)]
        adds_code = any(failure.get("adds_code", True) for _, failure in failures)
        return texts[0] + (ctx.state.get("edit_reminder", "") if adds_code else "")

    def finish_turn(self, ctx: TurnContext, answer: str) -> str:
        if not (ctx.state.get("files_to_modify") and ctx.workspace_access):
            return answer
        missing = self.missing_files(ctx)
        reason = self.reason if missing else None
        fields: dict[str, Any] = {}
        for criterion in ctx.state.get("completion_criteria", []):
            summary, failing = criterion.completion_summary(ctx)
            fields.update(summary)
            if reason is None and failing:
                reason = criterion.reason
        ctx.trace.completion_check(
            status="unresolved" if reason else "complete",
            reason=reason,
            missing_files=missing,
            files_to_modify=list(ctx.state["files_to_modify"]),
            modified_files=list(dict.fromkeys(ctx.modified_paths)),
            **fields,
        )
        return answer


def is_test_file(path: str) -> bool:
    """A Python file named test_*.py / *_test.py, or any .py file under a tests/ directory."""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if not parts or not parts[-1].endswith(".py"):
        return False
    name = parts[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "tests" in parts[:-1]


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def collectable_tests(source: str) -> tuple[set[str], list[tuple[str, int]]]:
    """Tests a runner would collect from ``source``, plus each TestCase class and its last line.

    Counts ``test*`` methods of top-level classes subclassing ``*TestCase`` (a repeated name
    replaces the earlier one, as in Python). Without TestCase classes, counts top-level
    ``test*`` functions (pytest style). Unparseable source has no tests.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set(), []
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    names: set[str] = set()
    classes: list[tuple[str, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(_base_name(base).endswith("TestCase") for base in node.bases):
            classes.append((node.name, node.end_lineno or node.lineno))
            names.update(
                f"{node.name}.{item.name}" for item in node.body
                if isinstance(item, functions) and item.name.startswith("test")
            )
    if not classes:
        names = {node.name for node in tree.body if isinstance(node, functions) and node.name.startswith("test")}
    return names, classes


class TestAddedCheckScaffold(Scaffold):
    name = "test_added_check"
    summary = (
        "When a test file is in Task State's files to modify, the edit must add a test the runner will collect "
        "(AST count before and after); otherwise the model is sent back with the test classes and their end lines."
    )
    requires = ("task_state", "completion_check")
    reason = "no_new_tests"
    __test__ = False  # Not a unittest/pytest test class, despite the name.

    def __init__(self, max_nudges: int = 2) -> None:
        self.max_nudges = max_nudges
        self.nudges_used = 0
        self.baselines: dict[str, set[str]] = {}

    def options(self) -> dict[str, Any]:
        return {"max_nudges": self.max_nudges}

    async def start_turn(self, ctx: TurnContext) -> None:
        self.nudges_used = 0
        self.baselines = {
            target: collectable_tests(ctx.read_workspace_file(target) or "")[0]
            for target in (ctx.state.get("files_to_modify", []) if ctx.workspace_access else [])
            if is_test_file(target)
        }
        ctx.state.setdefault("completion_criteria", []).append(self)

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self.nudges_used = 0

    def status(self, ctx: TurnContext) -> list[dict[str, Any]]:
        """Per test-file target: collected tests before and after, for targets that were edited."""
        report = []
        for target, before in self.baselines.items():
            written = next((path for path in reversed(ctx.modified_paths) if same_workspace_path(target, path)), None)
            if written is None:
                continue  # Still unmodified; the missing-files check covers it.
            after, classes = collectable_tests(ctx.read_workspace_file(written) or "")
            report.append({
                "path": target,
                "tests_before": len(before),
                "tests_after": len(after),
                "new_tests": sorted(after - before),
                "classes": classes,
            })
        return report

    @staticmethod
    def _event_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{key: value for key, value in item.items() if key != "classes"} for item in items]

    def completion_failure(self, ctx: TurnContext) -> dict[str, Any] | None:
        lacking = [item for item in self.status(ctx) if not item["new_tests"]]
        if not lacking:
            return None
        return {
            "event": {"missing_files": [], "tests": self._event_items(lacking)},
            "nudge": self._nudge(lacking, ctx.prompts, explain_edit="edit_reminder" not in ctx.state),
        }

    def completion_summary(self, ctx: TurnContext) -> tuple[dict[str, Any], bool]:
        tests = self._event_items(self.status(ctx))
        return {"tests": tests}, any(not item["new_tests"] for item in tests)

    @staticmethod
    def _nudge(lacking: list[dict[str, Any]], prompts: PromptLibrary, explain_edit: bool = True) -> str:
        parts = []
        for item in lacking:
            where = (
                prompts.text(
                    "test_added_check.with_classes",
                    classes=", ".join(f"{name} (ends at line {end})" for name, end in item["classes"]),
                )
                if item["classes"] else prompts.text("test_added_check.without_classes")
            )
            parts.append(prompts.text(
                "test_added_check.item",
                path=item["path"], before=item["tests_before"], after=item["tests_after"], where=where,
            ))
        how = prompts.text("test_added_check.with_edit_file") if explain_edit else ""
        return " ".join(parts) + prompts.text("test_added_check.add") + how + prompts.text("test_added_check.suffix")
