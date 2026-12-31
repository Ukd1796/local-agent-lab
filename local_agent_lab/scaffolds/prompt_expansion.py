"""prompt_expansion: before the agent starts, the model turns the request into a detailed brief, with the code in view."""

from __future__ import annotations

import ast
import json
import re
import time
from pathlib import PurePosixPath
from typing import Any

from ..models import ModelError
from .base import Scaffold, TurnContext
from .completion import is_test_file

MAX_FILE_CHARS = 20_000
MAX_CODE_CHARS = 36_000
MAX_ITEM_CHARS = 600
#: List name -> (heading in the message, most items kept).
SECTIONS = {
    "requirements": ("What is asked", 10),
    "examples": ("Examples", 8),
    "keep": ("Keep as it is", 6),
    "open_points": ("Left open by the request", 4),
}
_TEXT_LIST = {"type": "array", "items": {"type": "string"}}
EXPANSION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "requirements": {**_TEXT_LIST, "maxItems": SECTIONS["requirements"][1]},
        "examples": {
            "type": "array", "maxItems": SECTIONS["examples"][1],
            "items": {
                "type": "object",
                "properties": {"input": {"type": "string"}, "expected": {"type": "string"}},
                "required": ["input", "expected"], "additionalProperties": False,
            },
        },
        "keep": {**_TEXT_LIST, "maxItems": SECTIONS["keep"][1]},
        "open_points": {**_TEXT_LIST, "maxItems": SECTIONS["open_points"][1]},
    },
    "required": list(SECTIONS),
    "additionalProperties": False,
}


def fold(source: str, request: str) -> str:
    """A long Python file with the bodies of functions the request doesn't name left out."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return source
    words = set(re.findall(r"\w+", request))
    lines: list[str | None] = list(source.splitlines())

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in words:
                first, last = node.body[0].lineno, node.end_lineno or node.lineno
                if first > node.lineno and last - first >= 2:  # A shorter body costs no more than the note.
                    indent = " " * node.body[0].col_offset
                    lines[first - 1:last] = [f"{indent}...  # lines {first}-{last} left out", *[None] * (last - first)]

    visit(tree.body)
    return "\n".join(line for line in lines if line is not None)


class PromptExpansionScaffold(Scaffold):
    name = "prompt_expansion"
    summary = (
        "Before the agent starts, an extra model call turns the request and the code it names into a detailed brief: "
        "what is asked, concrete examples, what to keep and what is left open. The user's own message still decides."
    )
    requires = ("task_state",)

    def __init__(self) -> None:
        self._objective: str | None = None

    def uses_system_prompt(self) -> bool:
        return False

    def artifacts(self) -> dict[str, Any]:
        return {"schema": EXPANSION_SCHEMA}

    def reset(self) -> None:
        self._objective = None

    async def start_turn(self, ctx: TurnContext) -> None:
        objective = ctx.state.get("objective")
        if not ctx.workspace_access or objective == self._objective:
            return  # A follow-up such as "yes, do that" has no request of its own to expand.
        self._objective = objective
        files = self._files(ctx)
        code = "\n\n".join(f"{path}\n{text}" for path, text in files.items()) or ctx.prompts.text("prompt_expansion.no_code")
        messages = [
            {"role": "system", "content": ctx.prompts.text("prompt_expansion.expand_system")},
            {"role": "user", "content": ctx.prompts.text("prompt_expansion.expand_user", request=ctx.prompt, code=code)},
        ]
        ctx.trace.model_request(
            stage=self.name, message_count=len(messages), think=False,
            context_chars=sum(len(message["content"]) for message in messages),
        )
        started = time.perf_counter()
        content, brief, error = "", {}, None
        try:
            if ctx.show_context:
                ctx.show_context(messages)
            response = await ctx.model.chat(messages, think=False, format=EXPANSION_SCHEMA)
            content = getattr(getattr(response, "message", None), "content", "") or ""
            brief = self._parse(content)
        except (ModelError, ValueError, TypeError) as exc:
            error = type(exc).__name__  # The turn goes on with the user's own words.
        ctx.trace.model_response(
            stage=self.name, content_chars=len(content), elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            **({"error_type": error} if error else {}),
        )
        text = self._render(brief)
        ctx.trace.prompt_expanded(
            status="failed" if error else "added" if text else "empty", files=list(files), brief_chars=len(text),
            items={name: len(brief.get(name, [])) for name in SECTIONS},
            **({"brief": text} if ctx.trace.record_edits else {}),
        )
        if text:
            ctx.add_system_message(ctx.prompts.text("prompt_expansion.message", brief=text))

    @staticmethod
    def _files(ctx: TurnContext) -> dict[str, str]:
        """The source files Task State names, long ones folded, within a total limit."""
        avoid = set(ctx.state.get("files_to_avoid", []))
        shown: dict[str, str] = {}
        left = MAX_CODE_CHARS
        for path in dict.fromkeys([*ctx.state.get("files_to_modify", []), *ctx.state.get("files_to_inspect", [])]):
            hidden = any(part.startswith(".") for part in PurePosixPath(path).parts)  # Such as .env.
            if path in avoid or hidden or is_test_file(path) or left <= 0:
                continue
            source = ctx.read_workspace_file(path)
            if not source:
                continue
            if len(source) > MAX_FILE_CHARS and path.endswith(".py"):
                source = fold(source, ctx.prompt)
            limit = min(MAX_FILE_CHARS, left)
            shown[path] = source if len(source) <= limit else source[:limit] + "\n[... the rest of the file is cut]"
            left -= len(shown[path])
        return shown

    @staticmethod
    def _parse(content: str) -> dict[str, list[str]]:
        data = json.loads(content)
        if not isinstance(data, dict):
            raise TypeError("the brief must be a JSON object")
        brief: dict[str, list[str]] = {}
        for name, (_, most) in SECTIONS.items():
            items = data.get(name, [])
            if not isinstance(items, list):
                raise TypeError(f"{name} must be a list")
            texts = []
            for item in items:
                if isinstance(item, dict) and str(item.get("input") or "").strip() and str(item.get("expected") or "").strip():
                    item = f"{str(item['input']).strip()} -> {str(item['expected']).strip()}"
                if isinstance(item, str) and item.strip():
                    texts.append(" ".join(item.split())[:MAX_ITEM_CHARS])
            brief[name] = list(dict.fromkeys(texts))[:most]
        return brief

    @staticmethod
    def _render(brief: dict[str, list[str]]) -> str:
        return "\n\n".join(
            f"{heading}:\n" + "\n".join(f"- {item}" for item in brief[name])
            for name, (heading, _) in SECTIONS.items() if brief.get(name)
        )
