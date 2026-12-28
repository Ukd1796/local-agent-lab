"""tests_pass_check: run the project's tests after the agent's edits, and send new failures back to the model.

The tests execute code the model wrote, so they run only when ``ctx.test_command`` is set. Experiments set it,
because their workspace is a temporary copy; a normal session never does.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..evaluation.test_output import summarize_test_output
from ..suites.folder import python_command, test_environment
from .base import Scaffold, ToolCall, TurnContext

MAX_FAILURES_SHOWN = 3
MAX_FAILURE_CHARS = 700

_BLOCK = re.compile(r"^={70}\n((?:FAIL|ERROR): .*?)(?=^={70}$|^-{70}\nRan )", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class TestRun:
    passed: bool
    timed_out: bool
    failed: tuple[str, ...]
    output: str
    seconds: float
    __test__ = False


def run_tests(command: str, root: Path, timeout: float) -> TestRun:
    started = time.monotonic()
    timed_out = False
    try:
        result = subprocess.run(
            python_command(command), cwd=root, env=test_environment(root), stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=timeout, check=False,
        )
        passed, output = result.returncode == 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        passed, timed_out, output = False, True, f"The tests did not finish within {timeout:g} seconds."
    except OSError as exc:
        passed, output = False, f"The test command could not start: {exc}"
    # Paths as the model knows them: relative to the workspace.
    for prefix in dict.fromkeys((str(root.resolve()), str(root))):
        output = output.replace(prefix + "/", "")
    failed = tuple(summarize_test_output(output).failed_tests)
    return TestRun(passed, timed_out, failed, output.strip(), round(time.monotonic() - started, 2))


def _own_frames(traceback: str) -> str:
    """Leave out frames in files outside the workspace, such as asyncio's (workspace paths are relative by now)."""
    kept, outside = [], False
    for line in traceback.splitlines():
        if line.startswith('  File "'):
            outside = Path(line.split('"')[1]).is_absolute()
        elif not line.startswith("    "):
            outside = False
        if not outside:
            kept.append(line)
    return "\n".join(kept)


def failure_details(output: str, failed: list[str]) -> str:
    """The end of each new failure's traceback: the failing line and the message."""
    shown = []
    for block in _BLOCK.findall(output):
        if any(name.split(": ", 1)[-1] in block.split("\n", 1)[0] for name in failed):
            heading, _, body = block.strip().partition("\n")
            body = _own_frames(body.strip("-\n "))
            if len(body) > MAX_FAILURE_CHARS:
                body = "..." + body[-MAX_FAILURE_CHARS:]
            shown.append(f"{heading}\n{body}")
    if not shown:  # Not unittest output.
        return output[-MAX_FAILURE_CHARS * 2:]
    more = len(shown) - MAX_FAILURES_SHOWN
    return "\n\n".join(shown[:MAX_FAILURES_SHOWN]) + (f"\n\n({more} more failing)" if more > 0 else "")


class TestsPassCheckScaffold(Scaffold):
    name = "tests_pass_check"
    summary = (
        "After edits, runs the project's tests and sends the model back with any test that passed before and fails now. "
        "Only runs in experiments, where the workspace is a temporary copy."
    )
    requires = ("task_state", "completion_check")
    reason = "tests_failing"
    __test__ = False  # Not a unittest/pytest test class, despite the name.

    def __init__(self, max_nudges: int = 2, timeout_seconds: int = 120, after_each_edit: bool = False) -> None:
        self.after_each_edit = after_each_edit
        self.max_nudges = max_nudges
        self.timeout_seconds = timeout_seconds
        self.nudges_used = 0
        self._before: TestRun | None = None
        self._latest: tuple[int, TestRun] | None = None

    def options(self) -> dict[str, Any]:
        # Listed only when on, so setups without it keep the fingerprint of their earlier runs.
        extra = {"after_each_edit": True} if self.after_each_edit else {}
        return {"max_nudges": self.max_nudges, "timeout_seconds": self.timeout_seconds, **extra}

    async def start_turn(self, ctx: TurnContext) -> None:
        self.nudges_used, self._before, self._latest = 0, None, None
        if ctx.workspace_access and ctx.test_command:
            self._before = await asyncio.to_thread(run_tests, ctx.test_command, ctx.workspace_root, self.timeout_seconds)
            ctx.state.setdefault("completion_criteria", []).append(self)

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self.nudges_used = 0

    def _run(self, ctx: TurnContext) -> TestRun:
        """The tests' result for the files as they are now; edits are counted to avoid running them twice."""
        edits = len(ctx.modified_paths)
        if self._latest is None or self._latest[0] != edits:
            self._latest = (edits, run_tests(ctx.test_command or "", ctx.workspace_root, self.timeout_seconds))
        return self._latest[1]

    def new_failures(self, run: TestRun) -> tuple[bool, list[str]]:
        """Whether the edits broke something, and which tests."""
        if run.passed or self._before is None:
            return False, []
        new = [name for name in run.failed if name not in self._before.failed]
        # Without test names (a crash or a timeout), compare whole runs.
        return bool(new) or (not run.failed and (self._before.passed or bool(self._before.failed))), new

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        """With ``after_each_edit``, put the tests' outcome in the result of the edit that caused it."""
        if not self.after_each_edit or self._before is None or call.name not in {"edit_file", "write_file", "insert_code"}:
            return
        payload = call.payload()
        if not call.succeeded or not isinstance(payload, dict):
            return
        run = self._run(ctx)
        broken, new = self.new_failures(run)
        self._publish(ctx, run, broken, new)
        if broken:
            text = ctx.prompts.text(
                "tests_pass_check.edit_failing" if new else "tests_pass_check.edit_not_finished",
                details=failure_details(run.output, new), **({"count": len(new)} if new else {}),
            )
        else:
            text = ctx.prompts.text("tests_pass_check.edit_passing")
        call.result = json.dumps({**payload, "tests": text}, ensure_ascii=False)

    @staticmethod
    def _publish(ctx: TurnContext, run: TestRun, broken: bool, new: list[str]) -> None:
        """Share the first new failure in one line, for scaffolds that explain a failed edit."""
        ctx.state.pop("failing_test", None)
        if broken and new:
            first = failure_details(run.output, new[:1]).strip().splitlines()
            ctx.state["failing_test"] = " - ".join(dict.fromkeys([first[0].split(" (", 1)[0], first[-1].strip()]))[:400]

    def completion_failure(self, ctx: TurnContext) -> dict[str, Any] | None:
        if not ctx.modified_paths:
            return None
        run = self._run(ctx)
        broken, new = self.new_failures(run)
        self._publish(ctx, run, broken, new)
        if not broken:
            return None
        details = failure_details(run.output, new)
        event: dict[str, Any] = {"missing_files": [], "failing_tests": new, "test_seconds": run.seconds}
        if ctx.trace.record_edits:
            event["test_details"] = details
        nudge = (
            ctx.prompts.text("tests_pass_check.failing", count=len(new), details=details) if new
            else ctx.prompts.text("tests_pass_check.not_finished", details=details)
        )
        return {"event": event, "nudge": nudge, "adds_code": False}

    def completion_summary(self, ctx: TurnContext) -> tuple[dict[str, Any], bool]:
        if not ctx.modified_paths:
            return {}, False
        run = self._run(ctx)
        broken, new = self.new_failures(run)
        return {"tests_pass": run.passed, "failing_tests": new}, broken
