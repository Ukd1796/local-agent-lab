"""test_agent: one agent changes the code, then a second one, with its own prompt and context, writes the tests.

The harness hands over, not the model. The second agent starts with the request, the difference the first one made
and examples of the project's tests, and can change test files only.
"""

from __future__ import annotations

import difflib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from ..tools import python_outline as python
from .base import Scaffold, ToolCall, TurnContext
from .completion import is_test_file, same_workspace_path
from .reading import EDIT_TOOLS, file_basics
from .tests_pass import run_tests

MAX_DIFF_CHARS = 6_000
_NOT_COPIED = shutil.ignore_patterns(".git", ".venv", "venv", "node_modules", "__pycache__", "*.pyc")


def _is_test_path(path: str) -> bool:
    return is_test_file(path) or "tests" in PurePosixPath(path.replace("\\", "/")).parts[:-1]


class TestAgentScaffold(Scaffold):
    name = "test_agent"
    summary = (
        "When a request needs both code and tests, splits the turn: the first agent may change only code, then a test "
        "agent with its own prompt and fresh context may change only tests. Its new test must fail on the original code."
    )
    requires = ("task_state", "completion_check", "test_added_check", "tests_pass_check")
    reason = "test_passes_without_change"
    __test__ = False  # Not a unittest/pytest test class, despite the name.

    def __init__(self, code_calls: int = 12, max_nudges: int = 2) -> None:
        self.code_calls = code_calls
        self.max_nudges = max_nudges
        self._start()

    def _start(self) -> None:
        self.stage = ""  # "code", then "test"; empty when the turn is not split.
        self.nudges_used = 0
        self._targets: list[str] = []
        self._originals: dict[str, str | None] = {}
        self._checked: tuple[int, bool | None] | None = None

    def options(self) -> dict[str, Any]:
        return {"code_calls": self.code_calls, "max_nudges": self.max_nudges}

    def uses_system_prompt(self) -> bool:
        return False

    def reset(self) -> None:
        self._start()

    async def start_turn(self, ctx: TurnContext) -> None:
        self._start()
        self._targets = list(ctx.state.get("files_to_modify", []))
        code = [path for path in self._targets if not _is_test_path(path)]
        if not ctx.workspace_access or not code or len(code) == len(self._targets):
            ctx.trace.handover(status="not_needed", files_to_modify=self._targets)
            return
        self.stage = "code"
        ctx.state.setdefault("completion_criteria", []).append(self)
        ctx.add_system_message(ctx.prompts.text("test_agent.code_role", files=", ".join(code)))

    # --- the two stages, driven by Agent.ask -----------------------------------------------

    def first_stage_calls(self, ctx: TurnContext) -> int | None:
        return min(self.code_calls, ctx.settings.max_tool_iterations - 1) if self.stage == "code" else None

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self.stage = stage
        self.nudges_used = 0
        ctx.state["files_to_modify"] = [path for path in self._targets if _is_test_path(path) == (stage == "test")]
        ctx.state["files_shown"] = ctx.state["files_to_modify"] if stage == "test" else []

    def hand_over(self, ctx: TurnContext, calls_used: int) -> list[dict[str, Any]] | None:
        changes = {
            path: (before, after) for path, before in self._originals.items()
            if (after := ctx.read_workspace_file(path)) != before
        }
        if not changes:
            ctx.trace.handover(status="skipped", reason="no_code_change", calls_used=calls_used)
            return None
        diff = "\n".join(self._diff(path, before or "", after or "") for path, (before, after) in changes.items())
        shown = diff if len(diff) <= MAX_DIFF_CHARS else diff[:MAX_DIFF_CHARS] + "\n[... the rest of the change is cut]"
        names = tuple(dict.fromkeys(name for path, texts in changes.items() for name in self._changed_names(path, *texts)))
        files = []
        for path in self._targets:
            if _is_test_path(path):
                source = ctx.read_workspace_file(path)
                files.append(f"{path}\n" + (
                    file_basics(path, source, names) if source is not None else ctx.prompts.text("test_agent.new_file")
                ))
        failing = ctx.state.get("failing_test")
        message = ctx.prompts.text(
            "test_agent.handover", request=ctx.prompt, diff=shown, files="\n\n".join(files),
            failing=ctx.prompts.text("test_agent.already_failing", failing=failing) if failing else "",
        )
        ctx.trace.handover(
            status="started", calls_used=calls_used, changed_files=list(changes), changed_names=list(names),
            handover_chars=len(message), tests_failing_before=failing,
            **({"message": message} if ctx.trace.record_edits else {}),
        )
        return [{"role": "system", "content": ctx.prompts.text("test_agent.system_prompt")}, {"role": "user", "content": message}]

    @staticmethod
    def _diff(path: str, before: str, after: str) -> str:
        return "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(), f"before/{path}", f"after/{path}", lineterm=""))

    @staticmethod
    def _changed_names(path: str, before: str | None, after: str | None) -> list[str]:
        """Functions and classes the change touches, to pick example tests that use them."""
        tree = python.parse(after) if after and path.endswith(".py") else None
        if tree is None:
            return []
        matcher = difflib.SequenceMatcher(None, (before or "").splitlines(), after.splitlines(), autojunk=False)
        changed = {line for tag, _, _, start, end in matcher.get_opcodes() if tag != "equal" for line in range(start + 1, max(end, start + 1) + 1)}
        return [
            part for item in python.definitions(after, tree) if changed & set(range(item.start, item.end + 1))
            for part in item.name.split(".")
        ]

    # --- which files each agent may change --------------------------------------------------

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        if not self.stage or call.name not in EDIT_TOOLS or not isinstance(call.arguments, dict):
            return None
        path = Path(str(call.arguments.get("path", ""))).as_posix()
        if _is_test_path(path) != (self.stage == "test"):
            message = ctx.prompts.text(f"test_agent.refused_{self.stage}", path=path, files=", ".join(ctx.state["files_to_modify"]))
            return json.dumps({"error": f"{call.name} failed: ValueError: {message}"}, ensure_ascii=False)
        if self.stage == "code" and path not in self._originals:
            self._originals[path] = ctx.read_workspace_file(path)
        return None

    # --- the new test has to notice the change ----------------------------------------------

    def _criterion(self, ctx: TurnContext, reason: str) -> Any:
        return next((item for item in ctx.state.get("completion_criteria", []) if item.reason == reason), None)

    def _fails_on_original(self, ctx: TurnContext) -> bool | None:
        """Whether the changed tests fail on the original code; None while they are missing, failing or can't be run."""
        added, passing = self._criterion(ctx, "no_new_tests"), self._criterion(ctx, "tests_failing")
        if self.stage != "test" or not ctx.test_command or added is None or passing is None:
            return None
        if not any(item["new_tests"] for item in added.status(ctx)) or passing.completion_failure(ctx):
            return None
        edits = len(ctx.modified_paths)
        if self._checked is None or self._checked[0] != edits:
            with tempfile.TemporaryDirectory(prefix="agent-lab-original-") as directory:
                copy = Path(directory).resolve() / "workspace"
                shutil.copytree(ctx.workspace_root, copy, ignore=_NOT_COPIED, symlinks=True)
                for path, text in self._originals.items():
                    target = copy / path
                    if text is None:
                        target.unlink(missing_ok=True)
                    elif target.resolve().is_relative_to(copy):
                        target.write_text(text, encoding="utf-8")
                run = run_tests(ctx.test_command, copy, passing.timeout_seconds)
            self._checked = (edits, passing.new_failures(run)[0])
        return self._checked[1]

    def completion_failure(self, ctx: TurnContext) -> dict[str, Any] | None:
        if self._fails_on_original(ctx) is not False:
            return None
        return {
            "event": {"missing_files": [], "fails_on_original": False},
            "nudge": ctx.prompts.text("test_agent.passes_without_change"),
            "adds_code": False,
        }

    def completion_summary(self, ctx: TurnContext) -> tuple[dict[str, Any], bool]:
        fails = self._fails_on_original(ctx)
        return {"fails_on_original": fails}, fails is False

    def finish_turn(self, ctx: TurnContext, answer: str) -> str:
        if self.stage:
            ctx.state["files_to_modify"] = self._targets  # The final completion check covers both agents.
        return answer
