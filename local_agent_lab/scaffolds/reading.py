"""Reading code in fewer calls: by name, as an outline when a file is long, and without reading it twice."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..tools import python_outline as python
from .base import Scaffold, ToolCall, TurnContext

SHORT_CHARS = 6_000  # A class up to this size is shown whole rather than as an outline.
MAX_MATCHES = 10


def _error(tool: str, message: str) -> str:
    return json.dumps({"error": f"{tool} failed: ValueError: {message}"}, ensure_ascii=False)


def _file_text(ctx: TurnContext, path: str) -> str | None:
    """An existing file's text, or None when the tool itself should handle the call (and report any error)."""
    filesystem = getattr(ctx.tools, "filesystem", None)
    if filesystem is None or not ctx.workspace_access:
        return None
    try:
        return filesystem.existing_text(path)
    except (ValueError, OSError):
        return None


class ReadByNameScaffold(Scaffold):
    name = "read_by_name"
    summary = (
        "read_file also takes the name of a function, class or test and returns its code, finding the file if no path "
        "is given. A long Python file read without a range comes back as imports and an outline. Replaces "
        "find_function_or_method; use it instead of reading_strategy."
    )

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        arguments = call.arguments
        if call.name != "read_file" or not isinstance(arguments, dict) or not ctx.workspace_access:
            return None
        path = str(arguments.get("path") or "").strip()
        name = python.clean_name(str(arguments.get("name") or ""))
        if name:
            return self._by_name(ctx, path, name)
        if arguments.get("start_line") is None and arguments.get("end_line") is None:
            return self._long_file(ctx, path)
        return None

    def _long_file(self, ctx: TurnContext, path: str) -> str | None:
        source = _file_text(ctx, path) if path.endswith(".py") else None
        if source is None or len(json.dumps(source, ensure_ascii=False)) < ctx.settings.max_tool_result_chars - 200:
            return None
        tree = python.parse(source)
        if tree is None or not python.definitions(source, tree):
            return None
        return self._result(
            path=Path(path).as_posix(), total_lines=len(source.splitlines()), imports=python.imports(source, tree),
            outline=python.outline(source, tree),
            note=ctx.prompts.text("read_by_name.long_file"),
        )

    def _by_name(self, ctx: TurnContext, path: str, name: str) -> str | None:
        filesystem = getattr(ctx.tools, "filesystem", None)
        if filesystem is None:
            return None
        last = name.rsplit(".", 1)[-1]
        try:
            # With a file, look only there. Otherwise look in every Python file that mentions the name.
            found = filesystem.search_files({"query": last, "pattern": path or "*.py", "limit": 50})["matches"]
            if path:
                filesystem.existing_text(path)
        except (ValueError, OSError) as exc:
            return _error("read_file", str(exc))
        matches, near = [], []
        for file in [path] if path else dict.fromkeys(item["path"] for item in found):
            source = _file_text(ctx, file)
            tree = python.parse(source) if source is not None and file.endswith(".py") else None
            if source is None or tree is None:
                continue
            items = python.definitions(source, tree)
            matches += [(file, source, tree, item) for item in python.find(items, name)]
            near += python.similar(items, name)
        if len(matches) == 1:
            return self._definition(ctx, *matches[0])
        if matches:
            return self._result(
                name=name, note=ctx.prompts.text("read_by_name.several"),
                matches=[{"path": file, "name": item.name, "line": item.start, "text": item.signature}
                         for file, _, _, item in matches[:MAX_MATCHES]],
            )
        if found:
            return self._result(name=name, matches=found[:MAX_MATCHES], note=ctx.prompts.text("read_by_name.text_only", name=name))
        where = path or "any Python file"
        return _error("read_file", ctx.prompts.text(
            "read_by_name.not_found", name=name, where=where,
            similar=f" Similar names: {', '.join(near[:3])}." if near else "",
        ))

    def _definition(self, ctx: TurnContext, path: str, source: str, tree: Any, item: python.Definition) -> str:
        lines = source.splitlines(keepends=True)
        code = "".join(lines[item.start - 1:item.end])
        fields: dict[str, Any] = {
            "path": Path(path).as_posix(), "name": item.name, "start_line": item.start, "end_line": item.end,
            "total_lines": len(lines), "imports": python.imports(source, tree),
        }
        if len(code) > SHORT_CHARS and not item.is_function:
            return self._result(
                **fields, outline=python.outline(source, tree, inside=item.name),
                note=ctx.prompts.text("read_by_name.long_class", name=item.name),
            )
        return self._result(**fields, content=code)

    @staticmethod
    def _result(**fields: Any) -> str:
        return json.dumps(fields, ensure_ascii=False)


class RereadReminderScaffold(Scaffold):
    name = "reread_reminder"
    summary = (
        "When a read or search only returns what the model has already been shown this turn, and no file has changed "
        "since, says so and asks for the next step. The result itself is still returned."
    )

    EDITS = {"edit_file", "write_file", "insert_code"}
    SEARCHES = {"search_files", "find_function_or_method", "list_files"}

    def __init__(self) -> None:
        self._lines: defaultdict[str, set[int]] = defaultdict(set)
        self._searches: set[str] = set()

    def uses_system_prompt(self) -> bool:
        return False

    async def start_turn(self, ctx: TurnContext) -> None:
        self.reset()

    def reset(self) -> None:
        self._lines.clear()
        self._searches.clear()

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        if not call.succeeded or not isinstance(call.arguments, dict):
            return
        payload = call.payload()
        if call.name in self.EDITS:
            # Line numbers move, and a search may now find something else.
            self._lines.pop(Path(str(payload.get("path") or call.arguments.get("path", ""))).as_posix(), None)
            self._searches.clear()
        elif ctx.is_truncated(ctx.bound_result(call.result)):
            return  # The model saw only part of it.
        elif call.name == "read_file" and "content" in payload:
            # A read of the whole file has no line numbers in its result.
            path, start = str(payload.get("path")), payload.get("start_line", 1)
            end = payload.get("end_line", len(str(payload["content"]).splitlines()))
            lines, seen = set(range(start, end + 1)), self._lines[path]
            if lines and lines <= seen:
                ctx.queue_message(ctx.prompts.text("reread_reminder.read", path=path, start=start, end=end))
            seen |= lines
        elif call.name in self.SEARCHES or call.name == "read_file":  # An outline or a list of matches.
            key = json.dumps([call.name, call.arguments], sort_keys=True, default=str)
            if key in self._searches:
                ctx.queue_message(ctx.prompts.text("reread_reminder.search", tool=call.name))
            self._searches.add(key)
