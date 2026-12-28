"""Edit guards: protections around write_file and edit_file, applied as tool hooks.

The plain tools in tools/filesystem.py simply write. These scaffolds reproduce the guarded
behaviour (and its exact error text) by checking a call before it runs or by enriching its
error afterwards, so each guard can be switched off and measured on its own.
"""

from __future__ import annotations

import difflib
import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..prompts import PromptLibrary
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


def python_error(path: Path, content: str, original: str | None, prompts: PromptLibrary | None = None) -> str | None:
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
        return (prompts or PromptLibrary.default()).text(
            "compile_guard.error", line=exc.lineno, message=exc.msg, source=repr(source_line),
        )
    return None


_TOKEN = re.compile(r"\w+|[^\w\s]")
_HINT_CANDIDATES = 3
_MAX_CHARS_COMPARED = 4_000


def _line_features(line: str) -> Counter[Any]:
    tokens = _TOKEN.findall(line)
    return Counter(tokens) + Counter(zip(tokens, tokens[1:]))


def _candidate_starts(lines: list[str], target: list[str]) -> list[int]:
    """Where in ``lines`` the blocks sharing most tokens with ``target`` start, best first.

    Comparing every block character by character takes minutes on a long file, so this counts shared
    tokens and token pairs in a sliding window, and only the best few blocks are compared in full.
    """
    size = len(target)
    features = [_line_features(line) for line in lines]
    wanted: Counter[Any] = Counter()
    for line in target:
        wanted.update(_line_features(line))
    window: Counter[Any] = Counter()
    for item in features[:size]:
        window.update(item)
    shared = sum(min(count, window[key]) for key, count in wanted.items())
    total = sum(window.values())
    scores = []
    for start in range(max(1, len(lines) - size + 1)):
        if start:
            for item, step in ((features[start - 1], -1), (features[start + size - 1], 1)):
                for key, count in item.items():
                    before = min(window[key], wanted[key]) if key in wanted else 0
                    window[key] += step * count
                    total += step * count
                    if key in wanted:
                        shared += min(window[key], wanted[key]) - before
        scores.append((shared / (total + sum(wanted.values()) or 1), -start))
    return [-start for _, start in heapq.nlargest(_HINT_CANDIDATES, scores)]


def _similarity(block: str, old_text: str) -> float:
    """Similarity by characters, or by tokens when the text is too long for that to be quick."""
    if max(len(block), len(old_text)) <= _MAX_CHARS_COMPARED:
        return difflib.SequenceMatcher(None, block, old_text, autojunk=False).ratio()
    return difflib.SequenceMatcher(None, _TOKEN.findall(block), _TOKEN.findall(old_text), autojunk=False).ratio()


def closest_block(content: str, old_text: str) -> tuple[float, int, int]:
    """The block of ``content`` most like ``old_text``: similarity, 0-based first line, number of lines."""
    lines, target = content.splitlines(), old_text.splitlines() or [old_text]
    size = len(target)
    best_ratio, best_start = 0.0, 0
    for start in _candidate_starts(lines, target):
        ratio = _similarity("\n".join(lines[start:start + size]), old_text)
        if ratio > best_ratio:
            best_ratio, best_start = ratio, start
    return best_ratio, best_start, size


def mismatch_hint(content: str, old_text: str, occurrences: int, prompts: PromptLibrary | None = None) -> str:
    """Explain an edit_file mismatch so the model can correct old_text instead of guessing."""
    prompts = prompts or PromptLibrary.default()
    if occurrences > 1:
        starts, index = [], content.find(old_text)
        while index != -1 and len(starts) < 10:
            starts.append(content.count("\n", 0, index) + 1)
            index = content.find(old_text, index + 1)
        return prompts.text("edit_hints.multiple", count=occurrences, lines=", ".join(map(str, starts)))
    lines = content.splitlines()
    target = old_text.splitlines() or [old_text]
    best_ratio, best_start, size = closest_block(content, old_text)
    if best_ratio < 0.5:
        return prompts.text("edit_hints.no_similar") + prompts.text("edit_hints.adding")
    window_lines = lines[best_start:best_start + size]
    whitespace_only = [line.strip() for line in window_lines] == [line.strip() for line in target]
    excerpt = "\n".join(f"{best_start + offset + 1}: {line}" for offset, line in enumerate(window_lines))
    if len(excerpt) > 1_500:
        excerpt = excerpt[:1_500] + "\n[... excerpt truncated ...]"
    reason = (
        prompts.text("edit_hints.whitespace_only") if whitespace_only
        else prompts.text("edit_hints.similarity", percent=f"{best_ratio:.0%}")
    )
    hint = prompts.text("edit_hints.closest", start=best_start + 1, end=best_start + size, reason=reason, excerpt=excerpt)
    # Text this different is often new code passed as old_text, rather than a miscopied block.
    return hint + (prompts.text("edit_hints.adding") if best_ratio < 0.8 else "")


class OverwriteGuardScaffold(Scaffold):
    name = "overwrite_guard"
    summary = "write_file refuses to replace an existing file unless overwrite=true, steering the model to edit_file."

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
        return _tool_error("write_file", ctx.prompts.text(
            "overwrite_guard.error", path=Path(relative).as_posix(), lines=len(original.splitlines()),
        ))


class CompileGuardScaffold(Scaffold):
    name = "compile_guard"
    summary = "Rejects an edit_file or write_file that would leave a valid Python file uncompilable."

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
        error = python_error(Path(relative), content, original, ctx.prompts)
        return _tool_error(call.name, error) if error else None


class EditHintsScaffold(Scaffold):
    name = "edit_hints"
    summary = (
        "When edit_file's old_text doesn't match exactly once, adds the matching line numbers or the closest block "
        "(with line numbers) to the error."
    )
    PREFIX = "edit_file failed: ValueError: Expected exactly one matching block, found "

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
        call.result = json.dumps({"error": f"{error} {mismatch_hint(content, old_text, occurrences, ctx.prompts)}"}, ensure_ascii=False)


class RepeatedEditWarningScaffold(Scaffold):
    name = "repeated_edit_warning"
    summary = "When the same edit fails again without the file having changed, tells the model to stop resending it."

    def __init__(self, after: int = 2, show_lines: bool = False) -> None:
        if after < 2:
            raise ValueError("repeated_edit_warning: after must be 2 or more")
        self.after = after
        self.show_lines = show_lines
        self._failures: Counter[tuple[str, str]] = Counter()

    def options(self) -> dict[str, Any]:
        # Listed only when on, so setups without it keep the fingerprint of their earlier runs.
        return {"after": self.after, **({"show_lines": True} if self.show_lines else {})}

    def uses_system_prompt(self) -> bool:
        return False

    async def start_turn(self, ctx: TurnContext) -> None:
        self._failures.clear()

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self._failures.clear()

    def reset(self) -> None:
        self._failures.clear()

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        arguments = call.arguments
        if call.name not in {"edit_file", "write_file", "insert_code"} or not isinstance(arguments, dict):
            return
        path = Path(str(arguments.get("path", ""))).as_posix()
        if call.succeeded:  # The file is different now, so an edit that failed before may work.
            self._failures = Counter({key: count for key, count in self._failures.items() if key[0] != path})
            return
        payload = call.payload()
        error = str(payload.get("error", "")) if isinstance(payload, dict) else ""
        # When old_text is not found, a different new_text cannot help, so only old_text counts.
        no_match = error.startswith(EditHintsScaffold.PREFIX)
        what = arguments.get("old_text") if no_match else [call.name, arguments]
        key = (path, json.dumps(what, sort_keys=True, default=str))
        self._failures[key] += 1
        count = self._failures[key]
        if count < self.after:
            return
        if no_match:
            ctx.queue_message(ctx.prompts.text("repeated_edit_warning.no_match", path=path, count=count))
            return
        if self.show_lines and (lines := self._current_lines(ctx, call.name, arguments, error)):
            shown = ctx.prompts.text("repeated_edit_warning.current", path=path, lines=lines)
            call.result = json.dumps({**payload, "error": error + shown}, ensure_ascii=False)
        reason = error.split("; no changes made", 1)[0].removeprefix(f"{call.name} failed: ").removeprefix("ValueError: ")
        ctx.queue_message(ctx.prompts.text(
            "repeated_edit_warning.same_call", tool=call.name, path=path, count=count, reason=reason[:300].rstrip(". "),
        ))

    @staticmethod
    def _current_lines(ctx: TurnContext, tool: str, arguments: dict[str, Any], error: str) -> str:
        """The numbered lines the call is about, as they are in the file now."""
        source = ctx.read_workspace_file(str(arguments.get("path", "")))
        old = arguments.get("old_text")
        if source is None:
            return ""
        if tool == "edit_file" and isinstance(old, str) and old and old in source:
            first = source.count("\n", 0, source.index(old))
            last = first + old.rstrip("\n").count("\n")
        elif found := re.search(r"already exists at line (\d+)", error):
            first = last = int(found[1]) - 1
            last += 8
        else:
            return ""
        lines = source.splitlines()
        start, end = max(0, first - 3), min(len(lines), last + 4, first + 40)
        return "\n".join(f"{number + 1}: {lines[number]}" for number in range(start, end))[:2_000]
