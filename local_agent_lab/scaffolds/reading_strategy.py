"""Guidance for reading large files in focused ranges, plus a follow-up when a result is truncated.

The two halves can be measured separately: ``prompt = false`` drops the system-prompt bullets,
``follow_ups = false`` drops the follow-up messages.
"""

from __future__ import annotations

from typing import Any

from ..prompts import PromptLibrary
from .base import Scaffold, ToolCall, TurnContext


class ReadingStrategyScaffold(Scaffold):
    name = "reading_strategy"
    summary = (
        "Prompt guidance for focused reads (symbol lookup or search before whole-file reads) and a follow-up "
        "instruction after every truncated tool result."
    )

    def __init__(self, prompt: bool = True, follow_ups: bool = True) -> None:
        self.prompt, self.follow_ups = prompt, follow_ups

    def options(self) -> dict[str, Any]:
        return {"prompt": self.prompt, "follow_ups": self.follow_ups}

    def uses_system_prompt(self) -> bool:
        return self.prompt

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        if not self.follow_ups or not ctx.is_truncated(ctx.bound_result(call.result)):
            return
        ctx.queue_message(truncation_follow_up(call.name, call.arguments, ctx.prompts))


def truncation_follow_up(name: str, arguments: Any, prompts: PromptLibrary | None = None) -> str:
    prompts = prompts or PromptLibrary.default()
    if name == "read_file":
        full_file_read = (
            isinstance(arguments, dict)
            and arguments.get("start_line") is None
            and arguments.get("end_line") is None
        )
        next_step = prompts.text(
            "reading_strategy.next_step_full_read" if full_file_read else "reading_strategy.next_step_range"
        )
    else:
        next_step = prompts.text("reading_strategy.next_step_search")
    return prompts.text("reading_strategy.follow_up", tool=name, next_step=next_step)
