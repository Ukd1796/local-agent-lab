"""Edit guards: protections around write_file and edit_file, applied as tool hooks.

The plain tools in tools/filesystem.py simply write. These scaffolds reproduce the guarded
behaviour (and its exact error text) by checking a call before it runs or by enriching its
error afterwards, so each guard can be switched off and measured on its own.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

from ..tools.filesystem import MAX_FILE_BYTES
from .base import Scaffold, ToolCall, TurnContext

_SKIP = object()


def _tool_error(tool: str, message: str) -> str:
    # Same shape as ToolDispatcher's error for a handler that raised ValueError.
    return json.dumps({"error": f"{tool} failed: ValueError: {message}"}, ensure_ascii=False)


def _existing_text(ctx: TurnContext, relative: str) -> Any:
    """The file's text, None if it doesn't exist, or _SKIP if the tool itself should handle the call."""
    filesystem = getattr(ctx.tools, "filesystem", None)
    if filesystem is None:
        return _SKIP
    try:
        return filesystem.existing_text(relative)
    except (ValueError, OSError):
        return _SKIP


def python_error(path: Path, content: str, original: str | None) -> str | None:
    """Why ``content`` would leave a previously valid Python file uncompilable, or None.

    compile() (not ast.parse) is used because some errors, such as `continue` outside a
    loop, are only raised by the compiler. Nothing is executed.
    """
    if path.suffix != ".py":
        return None
    if original is not None:
        try:
            compile(original, path.name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            return None  # Already broken: don't block attempts to repair it.
    try:
        compile(content, path.name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        source_line = (exc.text or "").rstrip("\n")
        return (
            f"the result would not be valid Python (line {exc.lineno}: {exc.msg}: {source_line!r}); "
            "no changes made. Fix the replacement text, keeping the surrounding indentation."
        )
    return None


def mismatch_hint(content: str, old_text: str, occurrences: int) -> str:
    """Explain an edit_file mismatch so the model can correct old_text instead of guessing."""
    if occurrences > 1:
        starts, index = [], content.find(old_text)
        while index != -1 and len(starts) < 10:
            starts.append(content.count("\n", 0, index) + 1)
            index = content.find(old_text, index + 1)
        return (
            f"old_text matches {occurrences} places (starting at lines {', '.join(map(str, starts))}). "
            "Include more surrounding lines so it matches exactly once."
        )
    lines = content.splitlines()
    target = old_text.splitlines() or [old_text]
    size = len(target)
    best_ratio, best_start = 0.0, 0
    for start in range(max(1, len(lines) - size + 1)):
        window = "\n".join(lines[start:start + size])
        matcher = difflib.SequenceMatcher(None, window, old_text, autojunk=False)
        if matcher.real_quick_ratio() <= best_ratio or matcher.quick_ratio() <= best_ratio:
            continue
        if (ratio := matcher.ratio()) > best_ratio:
            best_ratio, best_start = ratio, start
    if best_ratio < 0.5:
        return "No similar block was found. Read the relevant line range again and copy old_text exactly."
    window_lines = lines[best_start:best_start + size]
    whitespace_only = [line.strip() for line in window_lines] == [line.strip() for line in target]
    excerpt = "\n".join(f"{best_start + offset + 1}: {line}" for offset, line in enumerate(window_lines))
    if len(excerpt) > 1_500:
        excerpt = excerpt[:1_500] + "\n[... excerpt truncated ...]"
    reason = "It differs only in indentation or whitespace." if whitespace_only else f"Similarity {best_ratio:.0%}."
    return (
        f"No exact match. Closest block is lines {best_start + 1}-{best_start + size}. {reason} "
        "Copy old_text exactly from these lines (line-number prefixes are not part of the file):\n" + excerpt
    )


class OverwriteGuardScaffold(Scaffold):
    name = "overwrite_guard"
    summary = "write_file refuses to replace an existing file unless overwrite=true, steering the model to edit_file."

    def tool_text(self) -> set[str]:
        return {self.name}

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        arguments = call.arguments
        if call.name != "write_file" or not isinstance(arguments, dict) or not isinstance(arguments.get("content"), str):
            return None
        if len(arguments["content"].encode("utf-8")) > MAX_FILE_BYTES or arguments.get("overwrite") is True:
            return None
        relative = str(arguments.get("path", ""))
        original = _existing_text(ctx, relative)
        if original is _SKIP or original is None:
            return None
        return _tool_error("write_file", (
            f"{Path(relative).as_posix()} already exists ({len(original.splitlines())} lines); no changes made. "
            "Use edit_file to change part of it. Pass overwrite=true only to replace the entire file."
        ))


class CompileGuardScaffold(Scaffold):
    name = "compile_guard"
    summary = "Rejects an edit_file or write_file that would leave a valid Python file uncompilable."

    def tool_text(self) -> set[str]:
        return {self.name}

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        arguments = call.arguments
        if call.name not in {"edit_file", "write_file"} or not isinstance(arguments, dict):
            return None
        relative = str(arguments.get("path", ""))
        original = _existing_text(ctx, relative)
        if original is _SKIP:
            return None
        if call.name == "edit_file":
            old_text, new_text = arguments.get("old_text"), arguments.get("new_text")
            if original is None or not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
                return None
            if original.count(old_text) != 1:
                return None  # The tool reports the mismatch.
            content = original.replace(old_text, new_text, 1)
        else:
            content = arguments.get("content")
            if not isinstance(content, str):
                return None
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            return None  # The tool reports the size limit first.
        error = python_error(Path(relative), content, original)
        return _tool_error(call.name, error) if error else None


class EditHintsScaffold(Scaffold):
    name = "edit_hints"
    summary = (
        "When edit_file's old_text doesn't match exactly once, adds the matching line numbers or the closest block "
        "(with line numbers) to the error."
    )
    PREFIX = "edit_file failed: ValueError: Expected exactly one matching block, found "

    def tool_text(self) -> set[str]:
        return {self.name}

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        payload = call.payload()
        if call.name != "edit_file" or not isinstance(payload, dict) or not isinstance(call.arguments, dict):
            return
        error = payload.get("error")
        if not isinstance(error, str) or not error.startswith(self.PREFIX):
            return
        occurrences = int(error[len(self.PREFIX):].split(";", 1)[0])
        content = _existing_text(ctx, str(call.arguments.get("path", "")))
        old_text = call.arguments.get("old_text")
        if content is _SKIP or content is None or not isinstance(old_text, str):
            return
        call.result = json.dumps({"error": f"{error} {mismatch_hint(content, old_text, occurrences)}"}, ensure_ascii=False)
