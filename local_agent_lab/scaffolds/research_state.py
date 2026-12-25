"""Small search-candidate ledger scoped to the active task objective."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from ..prompts import PromptLibrary
from .base import Scaffold, ToolCall, TurnContext


@dataclass
class ResearchState:
    objective: str = ""
    candidate_sources: list[dict[str, str]] = field(default_factory=list)
    candidate_snippets: list[dict[str, str]] = field(default_factory=list)


class ResearchStateManager:
    """Keep unverified search candidates with their task until its objective changes."""

    def __init__(self, prompts: PromptLibrary | None = None) -> None:
        self.state = ResearchState()
        self.prompts = prompts or PromptLibrary.default()

    def reset(self) -> None:
        self.state = ResearchState()

    def set_objective(self, objective: str) -> None:
        """Keep candidate search results scoped to the active task objective."""
        if objective != self.state.objective:
            self.state = ResearchState(objective=objective)

    def record_search(self, query: str, result: str) -> None:
        try:
            payload: Any = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            payload = {}
        results = payload.get("results", []) if isinstance(payload, dict) else []
        for item in results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            source = {key: str(item.get(key) or "") for key in ("title", "url")}
            if source not in self.state.candidate_sources:
                self.state.candidate_sources.append(source)
            snippet = str(item.get("snippet") or "").strip()
            candidate = {"text": snippet, "source": source["url"], "query": query}
            if snippet and candidate not in self.state.candidate_snippets:
                self.state.candidate_snippets.append(candidate)
    def state_message(self) -> dict[str, str]:
        return {
            "role": "system",
            "content": self.prompts.text(
                "research_state.state_message", state=json.dumps(asdict(self.state), ensure_ascii=False),
            ),
        }


class ResearchStateScaffold(Scaffold):
    name = "research_state"
    summary = (
        "Keeps a ledger of web-search candidate sources and snippets for the current objective and shows it "
        "to the model; it resets when the Task State objective changes."
    )

    def __init__(self) -> None:
        self.manager = ResearchStateManager()

    async def start_turn(self, ctx: TurnContext) -> None:
        self.manager.prompts = ctx.prompts
        self.manager.set_objective(ctx.state.get("objective") or "")
        ctx.add_system_message(self.manager.state_message()["content"], key="research_state")

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        if call.name != "web_search":
            return
        query = call.arguments.get("query", ctx.prompt) if isinstance(call.arguments, dict) else ctx.prompt
        self.manager.record_search(str(query), call.result)
        ctx.replace_system_message("research_state", self.manager.state_message()["content"])

    def reset(self) -> None:
        self.manager.reset()
