"""insert_code: a tool for adding whole functions, methods, tests and classes to a Python file."""

from __future__ import annotations

import json
import re

from .base import Scaffold, ToolCall, TurnContext
from .completion import collectable_tests, is_test_file

_DEFINITION = re.compile(r"^[ \t]*(?:async[ \t]+def|def|class)[ \t]+(\w+)", re.MULTILINE)


class InsertCodeScaffold(Scaffold):
    name = "insert_code"
    summary = (
        "Adds the insert_code tool, which puts new functions, methods or classes after a named definition, and points "
        "to it when an edit_file or write_file call that adds code fails."
    )

    async def start_turn(self, ctx: TurnContext) -> None:
        if ctx.workspace_access:
            ctx.state["edit_reminder"] = ctx.prompts.text("insert_code.reminder")

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        payload = call.payload()
        if call.name not in {"edit_file", "write_file"} or not isinstance(call.arguments, dict):
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("error"), str):
            return
        path = str(call.arguments.get("path", ""))
        new_code = call.arguments.get("new_text" if call.name == "edit_file" else "content")
        source = ctx.read_workspace_file(path) if path.endswith(".py") else None
        if source is None or not isinstance(new_code, str):
            return
        existing = set(_DEFINITION.findall(source))
        names = [name for name in dict.fromkeys(_DEFINITION.findall(new_code)) if name not in existing]
        if not names:
            return  # A change to existing code: insert_code would not help.
        classes = [name for name, _ in collectable_tests(source)[1]] if is_test_file(path) else []
        where = ctx.prompts.text("insert_code.where", classes=" or ".join(classes)) if classes else ""
        advice = ctx.prompts.text("insert_code.failed_edit", names=", ".join(names[:3]), where=where)
        # edit_hints explains how to add code with edit_file; give one method, not two.
        error = payload["error"].replace(ctx.prompts.text("edit_hints.adding"), "")
        call.result = json.dumps({**payload, "error": error + advice}, ensure_ascii=False)
