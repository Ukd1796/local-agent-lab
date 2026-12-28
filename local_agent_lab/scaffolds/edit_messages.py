"""Edits that say what went wrong: insert_code with imports, and errors that name the cause and one next step."""

from __future__ import annotations

import difflib
import json
import re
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
MAX_LINE_CHARS = 200
MAX_PLACES = 3
MAX_EXTRA_LINES = 12


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [... cut]"


def _error(tool: str, message: str) -> str:
    return json.dumps({"error": f"{tool} failed: ValueError: {message}"}, ensure_ascii=False)


def unique_blocks(source: str, old: str) -> list[tuple[int, int, str]]:
    """Each place ``old`` is found, with as many lines around it as make the block unique: first line, last line, text."""
    lines, blocks, index = source.splitlines(), [], source.find(old)
    while index != -1 and len(blocks) < MAX_PLACES:
        start = source.count("\n", 0, index)
        end = start + old.rstrip("\n").count("\n") + 1
        for step in range(MAX_EXTRA_LINES):
            if source.count("\n".join(lines[start:end])) == 1:
                break
            # Lines above come first: they usually include the name of the function.
            if (step % 3 < 2 and start > 0) or end >= len(lines):
                start = max(0, start - 1)
            else:
                end += 1
        blocks.append((start + 1, end, "\n".join(lines[start:end])))
        index = source.find(old, index + 1)
    return blocks


def matching_block(source: str, old: str) -> tuple[int, int] | None:
    """The first and last line (from 0) of the text ``old`` was most likely copied from, or None.

    Whole lines are matched without their spacing, so added blank lines or indentation don't move the block.
    """
    file = [(number, line.strip()) for number, line in enumerate(source.splitlines()) if line.strip()]
    sent = [line.strip() for line in old.splitlines() if line.strip()]
    where: dict[str, list[int]] = {}
    for position, (_, text) in enumerate(file):
        where.setdefault(text, []).append(position)
    starts = {
        position - offset for offset, text in enumerate(sent[:8]) for position in where.get(text, [])[:20]
        if position >= offset
    }
    best, best_score = None, 0.0
    for start in sorted(starts):
        window = [text for _, text in file[start:start + len(sent)]]
        score = difflib.SequenceMatcher(None, window, sent, autojunk=False).ratio()
        if score > best_score:
            best, best_score = start, score
    if best is not None and best_score >= 0.5:
        end = min(best + len(sent), len(file)) - 1
        # With lines left out or added, the block starts and ends where the first and last lines that were sent are.
        firsts = [position for position in where.get(sent[0], []) if abs(position - best) <= 5]
        best = min(firsts, key=lambda position: abs(position - best)) if firsts else best
        ends = [position for position in where.get(sent[-1], []) if best <= position and abs(position - end) <= 5]
        end = min(ends, key=lambda position: abs(position - end)) if ends else end
        return file[best][0], file[end][0]
    ratio, first, size = closest_block(source, old)
    return (first, min(first + size, len(source.splitlines())) - 1) if ratio >= 0.5 else None


def line_differences(lines: list[str], first: int, old: str) -> list[str]:
    """How ``old`` differs from ``lines`` (the file, from line ``first``), leaving out differences in spacing."""
    actual = [(first + offset, line) for offset, line in enumerate(lines) if line.strip()]
    sent = [line for line in old.splitlines() if line.strip()]
    matcher = difflib.SequenceMatcher(None, [line.strip() for _, line in actual], [line.strip() for line in sent], autojunk=False)
    found: list[str] = []
    shown = lambda line: shorten(repr(line), MAX_LINE_CHARS)  # noqa: E731
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        pairs = min(a2 - a1, b2 - b1)
        found += [f"line {number} is {shown(line)}, but old_text has {shown(sent[b1 + index])}"
                  for index, (number, line) in enumerate(actual[a1:a1 + pairs])]
        found += [f"line {number}, {shown(line)}, is missing from old_text" for number, line in actual[a1 + pairs:a2]]
        found += [f"old_text has {shown(line)}, which is not there" for line in sent[b1 + pairs:b2]]
    return found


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
        failing = ctx.state.get("failing_test")
        if failing:
            return _error("edit_file", ctx.prompts.text("clear_edit_errors.no_change_failing", failing=failing))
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
        elif call.name == "edit_file" and error.startswith(EditHintsScaffold.PREFIX):
            message = self._several(ctx, path, source, str(call.arguments.get("old_text", "")))
        elif call.name == "edit_file" and (broken := re.search(r"would not be valid Python \(line (\d+)", error)):
            message = error + self._broken_result(ctx, source, call.arguments, int(broken[1]))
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

    @staticmethod
    def _several(ctx: TurnContext, path: str, source: str, old: str) -> str:
        count = source.count(old)
        blocks = "\n\n".join(f"Lines {start}-{end}:\n{text}" for start, end, text in unique_blocks(source, old))
        return f"{EditHintsScaffold.PREFIX}{count}; no changes made. " + ctx.prompts.text(
            "clear_edit_errors.several", path=path, count=count, blocks=shorten(blocks, 2 * MAX_BLOCK_CHARS),
        )

    @staticmethod
    def _broken_result(ctx: TurnContext, source: str, arguments: dict[str, Any], line: int) -> str:
        """The lines around the syntax error, as they would be after the edit."""
        lines = source.replace(str(arguments.get("old_text", "")), str(arguments.get("new_text", "")), 1).splitlines()
        shown = "\n".join(f"{number + 1}: {lines[number]}" for number in range(max(0, line - 7), min(len(lines), line + 2)))
        return ctx.prompts.text("clear_edit_errors.broken_result", lines=shorten(shown, MAX_BLOCK_CHARS))

    def _no_match(self, ctx: TurnContext, path: str, source: str, arguments: dict[str, Any]) -> str:
        old = str(arguments.get("old_text", ""))
        existing = set(_DEFINITION.findall(source))
        names = [name for name in dict.fromkeys(_DEFINITION.findall(old)) if name not in existing]
        places = self._places(path, source)
        if names and places and path.endswith(".py"):
            return ctx.prompts.text(
                "clear_edit_errors.new_code", path=path, names=", ".join(names[:3]), after=" or ".join(places),
            )
        found = matching_block(source, old)
        if found is None:
            return ctx.prompts.text("clear_edit_errors.nothing_similar", path=path)
        start, end = found
        lines = source.splitlines()[start:end + 1]
        different = line_differences(lines, start + 1, old)
        more = len(different) - MAX_DIFFERENCES
        block = shorten("\n".join(lines), MAX_BLOCK_CHARS)
        if not different:
            return ctx.prompts.text("clear_edit_errors.spacing", start=start + 1, end=end + 1, block=block)
        return ctx.prompts.text(
            "clear_edit_errors.differs", start=start + 1, end=end + 1, block=block,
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
