"""unreadable_reply: tell the model when its reply was lost."""

from __future__ import annotations

from typing import Any

from .base import Scaffold, ToolCall, TurnContext


class UnreadableReplyScaffold(Scaffold):
    name = "unreadable_reply"
    summary = (
        "When a reply is still empty after its retries (Ollama drops tool calls it cannot parse), tells the model so and "
        "asks for one smaller tool call, up to max_nudges times in a row."
    )

    def __init__(self, max_nudges: int = 2) -> None:
        self.max_nudges = max_nudges
        self._in_a_row = 0

    def options(self) -> dict[str, Any]:
        return {"max_nudges": self.max_nudges}

    def uses_system_prompt(self) -> bool:
        return False

    async def start_turn(self, ctx: TurnContext) -> None:
        self._in_a_row = 0

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        self._in_a_row = 0

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        self._in_a_row = 0

    def check_final(self, ctx: TurnContext, draft: str, nudges_so_far: int) -> str | None:
        if draft.strip() or self._in_a_row >= self.max_nudges:
            return None
        self._in_a_row += 1
        ctx.trace.completion_check(status="nudged", reason="empty_reply", missing_files=[], nudge=nudges_so_far + 1, draft_chars=0)
        return ctx.prompts.text("unreadable_reply.notice")
