"""Guidance for reading large files in focused ranges, plus a follow-up when a result is truncated."""

from __future__ import annotations

from typing import Any

from .base import PromptFragment, Scaffold, ToolCall, TurnContext

READING_STRATEGY_BULLET = """- Do not start with an unrestricted read of a large source file. When a request names a Python function, method,
  class, or test and its file, first use find_function_or_method on that file and symbol, then read the returned
  line range. For a test or symbol that is not a Python definition, use search_files with the symbol and file
  pattern, then read a focused range around the match. For integration questions, search for relevant references
  before reading their surrounding code. Search results locate evidence; read the matching source before making
  claims. Avoid rereading a whole file or scanning adjacent chunks to locate a symbol."""

TRUNCATION_BULLET = """- If a result is truncated, use symbol lookup or search_files to find the relevant lines before another read.
  Use narrower line ranges only when you already know the relevant location or the task truly requires whole-file
  coverage. Do not treat truncation as an error or ask the user to do the follow-up."""


class ReadingStrategyScaffold(Scaffold):
    name = "reading_strategy"
    summary = (
        "Prompt guidance for focused reads (symbol lookup or search before whole-file reads) and a follow-up "
        "instruction after every truncated tool result."
    )

    def prompt_fragments(self, settings) -> list[PromptFragment]:
        return [
            PromptFragment("workspace", 20, READING_STRATEGY_BULLET),
            PromptFragment("workspace", 40, TRUNCATION_BULLET),
        ]

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        if not ctx.is_truncated(ctx.bound_result(call.result)):
            return
        ctx.queue_message(truncation_follow_up(call.name, call.arguments))


def truncation_follow_up(name: str, arguments: Any) -> str:
    if name == "read_file":
        full_file_read = (
            isinstance(arguments, dict)
            and arguments.get("start_line") is None
            and arguments.get("end_line") is None
        )
        next_step = (
            "Do not repeat the full-file read or scan adjacent chunks. For a named Python "
            "function, method, class, or test, call find_function_or_method with this path "
            "and symbol; for other test names or text, call search_files with a narrow file "
            "pattern. Then read only the matching line range. If the task truly requires the "
            "whole file, continue with bounded ranges after locating the relevant sections."
            if full_file_read else
            "Use find_function_or_method or search_files to locate the exact relevant symbol "
            "before another read. If its location is already known, reduce this range and avoid "
            "overlapping adjacent chunks."
        )
    else:
        next_step = "Use a narrower query or pattern to retrieve only the relevant matches."
    return (
        f"The {name} tool returned a successful but truncated result; this is not an error. "
        f"{next_step} Do not ask the user to perform this follow-up."
    )
