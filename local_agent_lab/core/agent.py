"""The base agent: one user turn, assembled from the base harness plus enabled scaffolds."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .. import provenance
from ..config import Settings
from ..models import ModelClient
from ..scaffolds.base import Scaffold, TurnContext
from ..scaffolds.registry import ScaffoldSet
from ..tools.interface import ToolInterface
from ..trace import RunTrace
from .runtime import Runtime, RuntimeResult


logger = logging.getLogger("local-agent-lab")


@dataclass
class TurnResult:
    answer: str
    called_tools: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    trace: RunTrace | None = None


class Agent:
    """Runs user turns: the base model/tool loop plus the hooks of the enabled scaffolds.

    With no ``scaffolds`` (the ``minimal`` profile) the agent is the bare harness: a generic
    system prompt, history, plain tools, bounded tool results and the tool-call limit.
    """

    def __init__(
        self,
        settings: Settings,
        dispatcher: ToolInterface,
        ollama: ModelClient,
        scaffolds: ScaffoldSet | None = None,
    ) -> None:
        self.settings = settings
        self.dispatcher = dispatcher
        self.tools = dispatcher
        self.model = ollama
        # Keep the old attribute available for callers that inspect the agent.
        self.ollama = ollama
        self.history: list[list[dict[str, Any]]] = []
        self.scaffolds = scaffolds if scaffolds is not None else ScaffoldSet([], {"name": "minimal"})
        self.prompts = self.scaffolds.library
        configure = getattr(dispatcher, "set_scaffold_tools", None)
        if callable(configure):
            configure(set(self.scaffolds.names), self.prompts.tool_texts())
        # Caller-defined labels recorded in each trace's run_context (e.g. an experiment variant).
        self.harness_options: dict[str, Any] = {}
        # Keep edit text and tool errors in traces (see RunTrace.record_edits).
        self.record_edits = False
        # Lets tests_pass_check run the workspace's tests (see TurnContext.test_command).
        self.test_command: str | None = None
        self.last_context: tuple[list[dict[str, Any]], list[Any] | None, int, int | None] | None = None
        self.runtime = Runtime(settings, ollama, dispatcher, self._remember_runtime_context)

    def _remember_runtime_context(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None,
        current_user_index: int,
        prompt_eval_count: int | None,
    ) -> None:
        self.last_context = (messages, tools, current_user_index, prompt_eval_count)

    @staticmethod
    def _message_chars(message: dict[str, Any]) -> int:
        return len(str(message.get("content", ""))) + len(str(message.get("tool_calls", "")))

    def _trim_history(self) -> None:
        history_budget = max(
            1000,
            self.settings.max_context_chars - self.settings.max_tool_result_chars - 4000,
        )
        while self.history and (
            len(self.history) > self.settings.max_history_turns
            or sum(self._message_chars(message) for turn in self.history for message in turn)
            > history_budget
        ):
            self.history.pop(0)

    def _remember_turn(self, messages: list[dict[str, Any]]) -> None:
        self.history.append(messages)
        self._trim_history()

    async def _finish_turn(
        self,
        answer: str,
        current_turn: list[dict[str, Any]],
        called_tools: list[str],
        tool_results: list[str],
        on_event: Callable[[str, str], None] | None,
        *,
        publish: bool,
        trace: RunTrace,
        ctx: TurnContext | None = None,
    ) -> TurnResult:
        trace.assistant_response = answer
        if ctx is not None:
            answer = self.scaffolds.finish_turn(ctx, answer)
        if publish and on_event:
            on_event("content", answer)
        assistant_message = {"role": "assistant", "content": answer}
        current_turn.append(assistant_message)
        self._remember_turn(current_turn)
        trace.finish(status="completed", answer_chars=len(answer))
        return TurnResult(answer, called_tools, tool_results, trace)

    def system_prompt(self) -> str:
        """The base prompt plus every enabled scaffold's fragments (see local_agent_lab/prompts/)."""
        return self.scaffolds.system_prompt()

    def run_context(self) -> dict[str, Any]:
        """Fingerprint of the code, prompts, tools, model, settings and scaffolds behind a turn."""
        prompts: dict[str, Any] = {"system_prompt": self.system_prompt(), **self.scaffolds.prompts()}
        return provenance.run_context(
            settings=self.settings,
            model=self.model,
            tool_definitions=self.dispatcher.list_tools(),
            prompts=prompts,
            harness={**self.harness_options, **self.scaffolds.describe()},
        )

    def set_seed(self, seed: int | None) -> None:
        """Sample later turns with ``seed``, and record it in their traces."""
        self.settings = self.runtime.settings = replace(self.settings, seed=seed)
        self.model.set_seed(seed)

    def reset(self) -> None:
        self.history.clear()
        self.scaffolds.reset()

    def _system_message(self) -> dict[str, str]:
        content = self.system_prompt()
        if not getattr(self.tools, "workspace_access", False):
            content += self.prompts.text("base.no_workspace_access")
        return {"role": "system", "content": content}

    def _context_messages(self) -> list[dict[str, Any]]:
        return [message for turn in self.history[-self.settings.max_history_turns:] for message in turn]

    def _show_context(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None,
        current_user_index: int,
        prompt_eval_count: int | None = None,
    ) -> None:
        """Display a character-based breakdown of an Ollama request payload."""
        groups: dict[str, list[dict[str, Any]]] = {
            "System prompt": [], "Task State": [], "Research State": [], "History": [],
            "Tool results": [], "Current message": [],
        }
        # Recognise scaffold messages by the fixed text before their first placeholder.
        prefixes = [
            (self.prompts.raw(prompt_id).split("$", 1)[0], group)
            for prompt_id, group in (
                ("task_state.state_message", "Task State"),
                ("research_state.state_message", "Research State"),
                ("workspace_inventory.inventory", "Tool results"),
            )
        ]
        for index, message in enumerate(messages):
            if message.get("role") == "system":
                body = str(message.get("content", ""))
                group = next((name for prefix, name in prefixes if prefix and body.startswith(prefix)), "System prompt")
            elif index == current_user_index:
                group = "Current message"
            elif message.get("role") == "tool":
                group = "Tool results"
            else:
                group = "History"
            groups[group].append(message)

        def chars(value: Any) -> int:
            return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) if value else 0

        sizes = {name: chars(group) for name, group in groups.items()}
        tool_chars = chars([getattr(item, "__dict__", item) for item in (tools or [])])
        total = sum(sizes.values()) + tool_chars
        estimated_tokens = (total + 3) // 4
        capacity = self.settings.num_ctx
        filled = min(10, round(10 * estimated_tokens / capacity))
        bar = "█" * filled + "░" * (10 - filled)
        lines = [
            "┌──────────── QWEN CONTEXT ────────────┐",
            f"│ System prompt       {sizes['System prompt']:>7,} chars      │",
            f"│ Task State          {sizes['Task State']:>7,} chars      │",
            f"│ History             {sizes['History']:>7,} chars      │",
            f"│ Research State      {sizes['Research State']:>7,} chars      │",
            f"│ Tool results        {sizes['Tool results']:>7,} chars      │",
            f"│ Current message     {sizes['Current message']:>7,} chars      │",
            f"│ Tools               {tool_chars:>7,} chars      │",
            "│                                     │",
            f"│ Total:              {total:>7,} chars      │",
            f"│ Estimated tokens (÷4): ~{estimated_tokens:<5,}           │",
            f"│ Context: {estimated_tokens / 1000:.1f}K / {capacity / 1024:.0f}K  [{bar}]  │",
        ]
        if prompt_eval_count is not None:
            lines.insert(-1, f"│ Ollama prompt tokens: {prompt_eval_count:>6,}           │")
        lines.append("└─────────────────────────────────────┘")
        print("\n".join(lines), flush=True)

    def _show_state_update_context(self, messages: list[dict[str, Any]]) -> None:
        self._show_context(messages, None, len(messages) - 1)

    def show_last_context(self) -> bool:
        """Display the most recent payload sent to Ollama, if one exists."""
        if self.last_context is None:
            return False
        messages, tools, current_user_index, prompt_eval_count = self.last_context
        self._show_context(messages, tools, current_user_index, prompt_eval_count)
        return True

    async def _run_two_agents(
        self, splitter: Scaffold, first_calls: int, messages: list[dict[str, Any]], current_user_index: int,
        shared: dict[str, Any],
    ) -> RuntimeResult:
        """The code agent, then the test agent with fresh messages and the tool calls that are left."""
        ctx, trace = shared["ctx"], shared["trace"]
        trace.agent = "code"
        self.scaffolds.start_stage(ctx, "code")
        first = await self.runtime.run(
            messages=messages, current_user_index=current_user_index, max_rounds=first_calls, answer_at_limit=False, **shared,
        )
        handover = splitter.hand_over(ctx, first.rounds)
        if handover is None:
            if first.limit_reached:
                first.answer = await self.runtime.answer_at_limit(trace, messages, ctx, shared["on_event"], shared["emit_content"])
            trace.agent = None
            return first
        trace.agent = "test"
        ctx.messages = handover
        self.scaffolds.start_stage(ctx, "test")
        if shared["on_event"] and shared["emit_content"] and first.answer:
            shared["on_event"]("content", "\n\n")
        second = await self.runtime.run(
            messages=handover, current_user_index=len(handover) - 1,
            max_rounds=self.settings.max_tool_iterations - first.rounds, **shared,
        )
        trace.agent = None
        return RuntimeResult(
            "\n\n".join(filter(None, [first.answer, second.answer])), trace,
            [*first.called_tools, *second.called_tools], [*first.tool_results, *second.tool_results],
            rounds=first.rounds + second.rounds, limit_reached=second.limit_reached,
        )

    async def ask(
        self,
        prompt: str,
        on_event: Callable[[str, str], None] | None = None,
    ) -> TurnResult:
        trace = RunTrace(model_name=getattr(self.model, "model_name", type(self.model).__name__), record_edits=self.record_edits)
        trace.run_context = self.run_context()
        trace.user_prompt = prompt
        trace.start(prompt_chars=len(prompt))
        self._trim_history()
        ctx = TurnContext(
            settings=self.settings,
            prompt=prompt,
            trace=trace,
            model=self.model,
            tools=self.tools,
            history=self.history,
            on_event=on_event,
            show_context=self._show_state_update_context,
            bound_result=self.runtime._tool_result_for_model,
            is_truncated=Runtime._is_truncated_tool_result,
            prompts=self.prompts,
            test_command=self.test_command,
        )
        ctx.messages.append(self._system_message())
        await self.scaffolds.start_turn(ctx)
        current_turn: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

        if ctx.early_answer is not None:
            answer = ctx.early_answer
            if not ctx.early_remember:
                trace.assistant_response = answer
                if on_event:
                    on_event("content", answer)
                trace.finish(status=ctx.early_status, answer_chars=len(answer))
                return TurnResult(answer=answer, trace=trace)
            return await self._finish_turn(answer, current_turn, [], [], on_event, publish=True, trace=trace)

        messages = ctx.messages
        messages.extend([*self._context_messages(), current_turn[0]])
        current_user_index = len(messages) - 1
        shared: dict[str, Any] = {
            "trace": trace, "current_turn": current_turn, "on_event": on_event,
            "emit_content": not ctx.defer_answer, "scaffolds": self.scaffolds, "ctx": ctx,
        }
        split = self.scaffolds.first_stage(ctx)
        if split is None:
            runtime_result = await self.runtime.run(messages=messages, current_user_index=current_user_index, **shared)
        else:
            runtime_result = await self._run_two_agents(*split, messages, current_user_index, shared)
        return await self._finish_turn(
            runtime_result.answer,
            current_turn,
            runtime_result.called_tools,
            runtime_result.tool_results,
            on_event,
            publish=ctx.defer_answer,
            trace=trace,
            ctx=ctx,
        )
