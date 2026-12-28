"""The scaffold interface: optional harness behaviour layered on the base agent.

A scaffold is one self-contained piece of help for the model, such as a task-state ledger, a
completion reminder or an edit guard. The base harness runs without any; a profile chooses
which to enable. Each scaffold owns its prompt text (``local_agent_lab/prompts/<name>.toml``,
read through ``ctx.prompts``), its trace fields and its options, so turning it off removes all
of them. Every hook is optional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar

from ..prompts import PromptLibrary

if TYPE_CHECKING:
    from ..config import Settings
    from ..models import ModelClient
    from ..tools.interface import ToolInterface
    from ..trace import RunTrace


@dataclass
class ToolCall:
    """One tool call in flight. ``after_tool`` hooks may replace ``result`` before it is recorded."""

    name: str
    arguments: Any
    result: str = ""

    def payload(self) -> Any:
        try:
            return json.loads(self.result)
        except (TypeError, json.JSONDecodeError):
            return None

    @property
    def succeeded(self) -> bool:
        payload = self.payload()
        return isinstance(payload, dict) and "error" not in payload


@dataclass
class TurnContext:
    """Everything a scaffold may read or change during one user turn."""

    settings: Settings
    prompt: str
    trace: RunTrace
    model: ModelClient
    tools: ToolInterface
    history: list[list[dict[str, Any]]]
    on_event: Callable[[str, str], None] | None = None
    show_context: Callable[[list[dict[str, Any]]], None] | None = None
    bound_result: Callable[[str], str] = lambda result: result
    is_truncated: Callable[[str], bool] = lambda result: False
    #: The prompt library for this agent: ``ctx.prompts.text("<owner>.<key>", **values)``.
    prompts: PromptLibrary = field(default_factory=PromptLibrary.default)
    #: Request messages for this turn (system prompt first; the runtime appends to it).
    messages: list[dict[str, Any]] = field(default_factory=list)
    #: Shared per-turn data, such as ``files_to_modify`` published by the task_state scaffold.
    state: dict[str, Any] = field(default_factory=dict)
    #: Workspace paths changed by a successful edit_file, write_file or insert_code call this turn.
    modified_paths: list[str] = field(default_factory=list)
    #: Command that runs the project's tests, or None. It executes code the model wrote: set it only for a disposable copy.
    test_command: str | None = None
    #: When True, the answer is not streamed and is published once the turn is finished.
    defer_answer: bool = False
    #: Set by ``end_turn`` to stop the turn before the model is asked to answer.
    early_answer: str | None = None
    early_status: str = "completed"
    early_remember: bool = True
    _keyed: dict[str, int] = field(default_factory=dict)
    _queued: list[dict[str, Any]] = field(default_factory=list)

    @property
    def workspace_access(self) -> bool:
        return bool(getattr(self.tools, "workspace_access", False))

    @property
    def workspace_root(self) -> Path:
        return self.settings.workspace_root

    def add_system_message(self, content: str, *, key: str | None = None) -> None:
        """Add a system message to this turn's request, optionally under a key for replacement."""
        if key is not None:
            self._keyed[key] = len(self.messages)
        self.messages.append({"role": "system", "content": content})

    def replace_system_message(self, key: str, content: str) -> None:
        self.messages[self._keyed[key]] = {"role": "system", "content": content}

    def queue_message(self, content: str) -> None:
        """Add an automatic message right after the current tool result (use from ``after_tool``)."""
        self._queued.append(self.prompts.automatic_message(content))

    def take_queued(self) -> list[dict[str, Any]]:
        queued, self._queued = self._queued, []
        return queued

    def end_turn(self, answer: str, *, status: str = "completed", remember: bool = True) -> None:
        """Answer without calling the model (from ``start_turn``)."""
        self.early_answer, self.early_status, self.early_remember = answer, status, remember

    def read_workspace_file(self, path: str) -> str | None:
        """Read a workspace text file directly (not a tool call). None if missing, outside the root or unreadable."""
        root = self.workspace_root.resolve()
        candidate = Path(path)
        target = (candidate if candidate.is_absolute() else root / candidate).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return None
        try:
            return target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None


class Scaffold:
    """Base class. Subclasses set ``name`` and ``summary`` and override the hooks they need.

    Options are keyword arguments to ``__init__`` with defaults; a profile's
    ``[scaffold_options.<name>]`` table supplies values. One instance lives for an agent's
    whole session, so it may keep state across turns (reset by ``reset``).
    """

    name: ClassVar[str]
    summary: ClassVar[str]
    #: Scaffolds that must also be enabled for this one to work.
    requires: ClassVar[tuple[str, ...]] = ()

    def options(self) -> dict[str, Any]:
        """The option values in use (recorded in provenance)."""
        return {}

    def uses_system_prompt(self) -> bool:
        """Whether this scaffold's ``[system.*]`` fragments go into the system prompt."""
        return True

    def artifacts(self) -> dict[str, Any]:
        """Other model-facing data that isn't prompt text, such as a JSON schema (fingerprinted)."""
        return {}

    async def start_turn(self, ctx: TurnContext) -> None:
        """Before the model is called: add messages, publish shared state or end the turn early."""

    def first_stage_calls(self, ctx: TurnContext) -> int | None:
        """To split the turn between two agents, return how many tool calls the first one may use."""
        return None

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        """In a split turn, an agent is about to start ("code" or "test"): forget what the previous one did."""

    def hand_over(self, ctx: TurnContext, calls_used: int) -> list[dict[str, Any]] | None:
        """In a split turn, the first agent stopped: the second one's messages, or None to end the turn."""
        return None

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        """Return a result to use instead of running the tool (for example, to block a call)."""
        return None

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        """After a tool ran: observe it, replace ``call.result`` or ``ctx.queue_message`` a follow-up."""

    def check_final(self, ctx: TurnContext, draft: str, nudges_so_far: int) -> str | None:
        """The model replied without tool calls. Return a reminder to send the turn back."""
        return None

    def finish_turn(self, ctx: TurnContext, answer: str) -> str:
        """The turn is ending normally: record outcomes or annotate the answer."""
        return answer

    def reset(self) -> None:
        """Forget session state (the user started over)."""
