"""Reading code in fewer calls: by name, as an outline when a file is long, and before editing it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..tools import python_outline as python
from .base import Scaffold, ToolCall, TurnContext
from .completion import collectable_tests, is_test_file

EDIT_TOOLS = {"edit_file", "write_file", "insert_code"}
SHORT_CHARS = 6_000  # Up to this size, code is shown whole rather than as an outline.
MAX_MATCHES = 10
MAX_EXAMPLE_CHARS = 1_800
SETUP = {"setUp", "asyncSetUp", "setUpClass"}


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


def example_tests(path: str, source: str, names: tuple[str, ...] = ()) -> str:
    """Set-up code and one or two short, complete tests from a test file, to show how its tests are written.

    Tests that mention one of ``names`` come first. Empty for files without tests.
    """
    tree = python.parse(source) if is_test_file(path) else None
    if tree is None:
        return ""
    lines, items = source.splitlines(), {item.name: item for item in python.definitions(source, tree)}
    code = {name: "\n".join(lines[item.start - 1:item.end]) for name, item in items.items()}
    tests = [name for name in collectable_tests(source)[0] if name in items]
    # A test of three lines or fewer shows little of how the others are set up.
    tests.sort(key=lambda name: (
        -sum(wanted in code[name] for wanted in names), code[name].count("\n") < 3, len(code[name]), name,
    ))
    shown: list[str] = []
    for name in tests:
        parts = [name]
        if not shown and "." in name:
            owner = name.rsplit(".", 1)[0]
            parts = [owner, *(item for item in items if item.rsplit(".", 1)[0] == owner and item.rsplit(".", 1)[-1] in SETUP), name]
        text = "\n\n".join(
            lines[items[part].start - 1] if not items[part].is_function else code[part] for part in parts
        )
        if len("\n\n".join([*shown, text])) > MAX_EXAMPLE_CHARS:
            continue
        shown.append(text)
        if len(shown) == 2:
            break
    return "\n\n".join(shown)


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
        examples = example_tests(path, source)
        return self._result(
            path=Path(path).as_posix(), total_lines=len(source.splitlines()), imports=python.imports(source, tree),
            outline=python.outline(source, tree), **({"example_tests": examples} if examples else {}), note=ctx.prompts.text("read_by_name.long_file"),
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


def file_basics(path: str, source: str, names: tuple[str, ...] = ()) -> str:
    """A short file whole, or a long one's imports, outline and (for tests) examples, preferring ones that use ``names``."""
    if len(source) <= SHORT_CHARS:
        return f"The whole file:\n{source}"
    tree = python.parse(source) if path.endswith(".py") else None
    if tree is None:
        return f"The start of the file:\n{source[:SHORT_CHARS // 2]}"
    examples = example_tests(path, source, names)
    return (
        f"Its imports:\n{python.imports(source, tree)}\n\nWhat it contains, by line:\n{python.outline(source, tree)}"
        + (f"\n\nExamples of its tests:\n{examples}" if examples else "")
    )


class ReadBeforeEditScaffold(Scaffold):
    name = "read_before_edit"
    summary = (
        "The first edit to an existing file the model hasn't read this turn is not applied: the error shows the file, "
        "or its imports and outline when it is long, so the model can correct its edit and send it again."
    )

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def uses_system_prompt(self) -> bool:
        return False

    async def start_turn(self, ctx: TurnContext) -> None:
        self._seen.clear()

    def reset(self) -> None:
        self._seen.clear()

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        # Another agent's reads don't count, but files shown in the handover do.
        self._seen = {Path(path).as_posix() for path in ctx.state.get("files_shown", [])}

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        if call.name not in EDIT_TOOLS or not isinstance(call.arguments, dict):
            return None
        path = Path(str(call.arguments.get("path", ""))).as_posix()
        if path in self._seen:
            return None
        source = _file_text(ctx, path)
        if source is None:
            return None  # A new file, or a path the tool will refuse.
        self._seen.add(path)
        return _error(call.name, ctx.prompts.text("read_before_edit.error", path=path, shown=file_basics(path, source)))

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        if call.name not in EDIT_TOOLS | {"read_file"} or not call.succeeded:
            return
        path = call.payload().get("path")
        if isinstance(path, str):
            self._seen.add(Path(path).as_posix())
