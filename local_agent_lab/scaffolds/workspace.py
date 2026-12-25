"""Workspace scaffolds: a file inventory each turn, and evidence requirements for workspace questions."""

from __future__ import annotations

import asyncio
import json
import re

from .base import Scaffold, TurnContext

WORKSPACE_FILE_RE = re.compile(r"\b[\w./-]+\.(?:py|toml|md|json|yaml|yml|txt)\b", re.IGNORECASE)
NO_ACCESS_ANSWER = "I couldn't verify this workspace-specific answer because workspace access wasn't granted."
VERIFICATION_MESSAGE = (
    "Workspace verification is required for this request. Use the available workspace tools and "
    "successfully read the relevant source before answering. Base claims about the workspace on "
    "what the read source supports. If inspection is incomplete or a claim is unsupported, say so "
    "instead of guessing. The harness will attach the inspected source path and line range."
)


def requires_workspace_evidence(prompt: str, objective: str = "") -> bool:
    """Conservatively recognize questions about this workspace's implementation."""
    text = f"{prompt}\n{objective}".casefold()
    if WORKSPACE_FILE_RE.search(text):
        return True
    if re.search(r"\b(codebase|repository|repo|workspace|source code|implementation)\b", text):
        return True
    refers_to_project_agent = re.search(
        r"\b(?:our|this|current|existing|local)\s+(?:agent|project|repo|codebase|workspace)\b|"
        r"\b(?:agent|project|repo)\b.{0,60}\b(?:we have|in place|in this project|in this repo)\b",
        text,
    )
    refers_to_code_artifact = re.search(
        r"\b(?:this|that|the|our|current|existing)\s+(?:file|function|method|class|implementation)\b",
        text,
    )
    named_code_symbol = re.search(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*\b", text)
    asks_about_implementation = re.search(
        r"\b(?:how|where|which|what|inspect|explain|show|store|save|keep|retain|history|memory|tool|work)\b",
        text,
    )
    return bool(
        named_code_symbol
        or refers_to_code_artifact
        or (refers_to_project_agent and asks_about_implementation)
    )


class WorkspaceEvidenceScaffold(Scaffold):
    name = "workspace_evidence"
    summary = (
        "Detects questions about the workspace and requires reading source before answering (refusing when "
        "workspace access is off). The answer is published after the turn, with the inspected line ranges appended."
    )

    async def start_turn(self, ctx: TurnContext) -> None:
        objective = f"{ctx.state.get('objective') or ''} {ctx.state.get('current_subtask') or ''}"
        required = requires_workspace_evidence(ctx.prompt, objective)
        ctx.state["workspace_required"] = required
        if not required:
            return
        if not ctx.workspace_access:
            ctx.end_turn(NO_ACCESS_ANSWER)
            return
        ctx.add_system_message(VERIFICATION_MESSAGE)
        ctx.defer_answer = True

    def finish_turn(self, ctx: TurnContext, answer: str) -> str:
        inspected_sources = list(dict.fromkeys(
            (item.source, item.start_line, item.end_line)
            for item in ctx.trace.tool_evidence
            if item.tool == "read_file" and item.success and item.source
        ))
        if not inspected_sources:
            return answer
        label = "Inspected source" if len(inspected_sources) == 1 else "Inspected sources"
        source_notes = ", ".join(f"{path}:L{start}-L{end}" for path, start, end in inspected_sources)
        return f"{answer.rstrip()}\n\n{label}: {source_notes}"


class WorkspaceInventoryScaffold(Scaffold):
    name = "workspace_inventory"
    summary = "Sends a fresh listing of up to 100 workspace files to the model at the start of every turn."

    async def start_turn(self, ctx: TurnContext) -> None:
        if not ctx.workspace_access:
            return
        if ctx.on_event:
            ctx.on_event("tool_start", "workspace inventory")
        provider = getattr(ctx.tools, "workspace_inventory", None)
        inventory = await asyncio.to_thread(provider) if callable(provider) else None
        if ctx.on_event:
            ctx.on_event("tool_end", "workspace inventory")
        if inventory is not None:
            ctx.trace.record_workspace_inventory(inventory)
            ctx.add_system_message(
                "Fresh workspace inventory collected before this request:\n" + json.dumps(inventory, ensure_ascii=False)
            )
