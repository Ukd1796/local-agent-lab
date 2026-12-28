"""Edits that say what went wrong: insert_code with imports, and errors that name the cause and one next step."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..tools import python_outline as python
from ..tools.insert_code import split_imports
from .base import Scaffold, ToolCall, TurnContext
from .completion import collectable_tests, is_test_file
from .edit_guards import EditHintsScaffold, closest_block
from .insert_code import _DEFINITION

MAX_DIFFERENCES = 3
MAX_BLOCK_CHARS = 1_500


def _error(tool: str, message: str) -> str:
    return json.dumps({"error": f"{tool} failed: ValueError: {message}"}, ensure_ascii=False)


class InsertImportsScaffold(Scaffold):
    name = "insert_imports"
    summary = (
        "insert_code accepts code that starts with imports: missing ones are added at the top of the file, and a "
        "__main__ block is left out. Packages that are not installed are refused."
    )
    requires = ("insert_code",)

    def uses_system_prompt(self) -> bool:
        return False

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        filesystem = getattr(ctx.tools, "filesystem", None)
        if call.name != "insert_code" or not isinstance(call.arguments, dict) or filesystem is None or not ctx.workspace_access:
            return None
        code = call.arguments.get("code")
        try:
            if not isinstance(code, str) or not code.strip() or split_imports(code)[1] == code:
                return None  # Nothing to take out: the tool handles it.
            return json.dumps(filesystem.insert_code(dict(call.arguments), with_imports=True), ensure_ascii=False)
        except (ValueError, OSError, SyntaxError) as exc:
            return _error("insert_code", str(exc))


class ClearEditErrorsScaffold(Scaffold):
    name = "clear_edit_errors"
    summary = (
        "Rewrites failed edit_file and insert_code errors to name the cause and one next step: the lines of old_text that "
        "differ, new code passed as old_text, an edit that changes nothing, or an after name that doesn't exist."
    )
    requires = ("edit_hints", "insert_code")
    NO_NAME = "insert_code failed: ValueError: No function, method or class named "

    def uses_system_prompt(self) -> bool:
        return False

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        arguments = call.arguments
        if call.name != "edit_file" or not isinstance(arguments, dict):
            return None
        old, new = arguments.get("old_text"), arguments.get("new_text")
        source = ctx.read_workspace_file(str(arguments.get("path", "")))
        # When old_text isn't in the file either, that is the more useful thing to say.
        if not isinstance(old, str) or not old or old != new or source is None or old not in source:
            return None
        return _error("edit_file", ctx.prompts.text("clear_edit_errors.no_change"))

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        payload = call.payload()
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, str) or not isinstance(call.arguments, dict):
            return
        path = str(call.arguments.get("path", ""))
        source = ctx.read_workspace_file(path)
        if source is None:
            return
        message = None
        if call.name == "edit_file" and error.startswith(EditHintsScaffold.PREFIX + "0;"):
            message = f"{EditHintsScaffold.PREFIX}0; no changes made. {self._no_match(ctx, path, source, call.arguments)}"
        elif call.name == "insert_code" and error.startswith(self.NO_NAME):
            message = "insert_code failed: ValueError: " + self._no_name(ctx, path, source, call.arguments)
        if message:
            call.result = json.dumps({**payload, "error": message}, ensure_ascii=False)

    @staticmethod
    def _places(path: str, source: str) -> list[str]:
        """Where new code can go: the test classes of a test file, or else the last definitions."""
        if is_test_file(path) and (classes := [name for name, _ in collectable_tests(source)[1]]):
            return classes
        tree = python.parse(source) if path.endswith(".py") else None
        return [item.name for item in python.definitions(source, tree)][-3:] if tree is not None else []

    def _no_match(self, ctx: TurnContext, path: str, source: str, arguments: dict[str, Any]) -> str:
        old = str(arguments.get("old_text", ""))
        existing = set(_DEFINITION.findall(source))
        names = [name for name in dict.fromkeys(_DEFINITION.findall(old)) if name not in existing]
        places = self._places(path, source)
        if names and places and path.endswith(".py"):
            return ctx.prompts.text(
                "clear_edit_errors.new_code", path=path, names=", ".join(names[:3]), after=" or ".join(places),
            )
        ratio, start, size = closest_block(source, old)
        if ratio < 0.5:
            return ctx.prompts.text("clear_edit_errors.nothing_similar", path=path)
        lines, sent = source.splitlines()[start:start + size], old.splitlines() or [old]
        different = [
            f"line {start + offset + 1} is {actual!r}, but old_text has {given!r}"
            for offset, (actual, given) in enumerate(zip(lines, sent)) if actual != given
        ]
        more = len(different) - MAX_DIFFERENCES
        block = "\n".join(lines)
        if len(block) > MAX_BLOCK_CHARS:
            block = block[:MAX_BLOCK_CHARS] + "\n[... cut]"
        return ctx.prompts.text(
            "clear_edit_errors.differs", start=start + 1, end=start + len(lines), block=block,
            differences="; ".join(different[:MAX_DIFFERENCES]) + (f"; and {more} more" if more > 0 else ""),
        )

    def _no_name(self, ctx: TurnContext, path: str, source: str, arguments: dict[str, Any]) -> str:
        after = python.clean_name(str(arguments.get("after", "")))
        tree = python.parse(source)
        items = python.definitions(source, tree) if tree is not None else []
        own = after in _DEFINITION.findall(str(arguments.get("code", "")))
        places = self._places(path, source)
        near = [] if own else python.similar(items, after)
        if is_test_file(path):  # Not a helper class that happens to have a similar name.
            near = [name for name in near if name.split(".")[0] in places]
        return ctx.prompts.text(
            "clear_edit_errors.no_name_own" if own else "clear_edit_errors.no_name",
            path=Path(path).as_posix(), after=after, places=" or ".join(near or places) or "an existing name",
        )
