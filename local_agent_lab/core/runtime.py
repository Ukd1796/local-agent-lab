"""Model/tool execution loop, separated from assistant policy and state."""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..config import Settings
from ..models import ModelClient, ModelError
from ..prompts import PromptLibrary
from ..scaffolds.base import ToolCall, TurnContext
from ..tools.interface import ToolInterface
from ..trace import RunTrace

if TYPE_CHECKING:
    from ..scaffolds.registry import ScaffoldSet


logger = logging.getLogger("local-agent-lab")

EMPTY_REPLY_RETRIES = 2
EMPTY_REPLY_SEED_STEP = 10_000_000  # Keeps retry seeds apart from those of repeats and attempts.
READ_TRUNCATED_MARKER = "\n[read_file content truncated; use a narrower line range to inspect more.]"


@dataclass
class RuntimeResult:
    answer: str
    trace: RunTrace
    called_tools: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    rounds: int = 0
    limit_reached: bool = False


class Runtime:
    """Execute model responses and tool calls until a final answer is ready."""

    def __init__(
        self,
        settings: Settings,
        model: ModelClient,
        tools: ToolInterface,
        on_context: Callable[[list[dict[str, Any]], list[Any] | None, int, int | None], None] | None = None,
    ) -> None:
        self.settings = settings
        self.model = model
        self.tools = tools
        self.on_context = on_context

    @staticmethod
    def _assistant_tool_message(content: str, tool_calls: list[Any]) -> dict[str, Any]:
        calls = []
        for tool_call in tool_calls:
            name, arguments = Runtime._tool_call_parts(tool_call)
            calls.append({"function": {"name": name, "arguments": arguments}})
        return {"role": "assistant", "content": content, "tool_calls": calls}

    @staticmethod
    def _tool_call_parts(tool_call: Any) -> tuple[str, Any]:
        function = getattr(tool_call, "function", None)
        if function is None and isinstance(tool_call, dict):
            function = tool_call.get("function", {})
        if isinstance(function, dict):
            return str(function.get("name", "")), function.get("arguments", {})
        return str(getattr(function, "name", "")), getattr(function, "arguments", {})

    def _tool_result_for_model(self, result: str) -> str:
        """Bound tool output without cutting serialized JSON in the middle."""
        limit = self.settings.max_tool_result_chars
        if len(result) <= limit:
            return result
        try:
            payload = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            payload = None

        if isinstance(payload, dict) and isinstance(payload.get("content"), str):
            original = payload["content"]
            marker = READ_TRUNCATED_MARKER
            payload["content_truncated"] = True
            low, high = 0, len(original)
            best = ""
            while low <= high:
                middle = (low + high) // 2
                payload["content"] = original[:middle] + marker
                encoded = json.dumps(payload, ensure_ascii=False)
                if len(encoded) <= limit:
                    best = encoded
                    low = middle + 1
                else:
                    high = middle - 1
            if best:
                return best

        if isinstance(payload, dict) and isinstance(payload.get("matches"), list):
            matches = payload["matches"]
            payload["truncated"] = True
            payload["matches"] = [
                {**item, "text": str(item.get("text", ""))[:160]}
                for item in matches[:10] if isinstance(item, dict)
            ]
            while payload["matches"] and len(json.dumps(payload, ensure_ascii=False)) > limit:
                payload["matches"].pop()
            encoded = json.dumps(payload, ensure_ascii=False)
            if len(encoded) <= limit:
                return encoded

        fallback = {"truncated": True, "preview": result[: max(0, limit - 60)]}
        encoded = json.dumps(fallback, ensure_ascii=False)
        return encoded if len(encoded) <= limit else json.dumps({"truncated": True})

    @staticmethod
    def _is_truncated_tool_result(result: str) -> bool:
        try:
            payload = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            return False
        return isinstance(payload, dict) and bool(
            payload.get("content_truncated") or payload.get("truncated")
        )

    @staticmethod
    def _last_line_seen(model_result: str) -> int | None:
        """The last complete line of a file read that reached the model, when its result was cut."""
        try:
            payload = json.loads(model_result)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or not payload.get("content_truncated"):
            return None
        start = payload.get("start_line", 1)
        return start - 1 + str(payload.get("content", "")).removesuffix(READ_TRUNCATED_MARKER).count("\n")

    async def _reply(self, trace: RunTrace, *args: Any, **kwargs: Any) -> tuple[str, list[Any]]:
        """One model reply, asked for again when it has neither text nor a tool call.

        Ollama drops output it cannot parse, such as a malformed tool call, so an empty reply is
        often lost rather than blank. The request stays the same; only a fixed seed changes,
        because with the same seed the retry would be lost in the same way.
        """
        seed = self.settings.seed
        set_seed = getattr(self.model, "set_seed", None) if seed is not None else None
        retry = 0
        try:
            for retry in range(EMPTY_REPLY_RETRIES + 1):
                if retry and set_seed:
                    set_seed(seed + retry * EMPTY_REPLY_SEED_STEP)
                content, tool_calls = await self._stream_chat(trace, *args, empty_reply_retry=retry, **kwargs)
                if content.strip() or tool_calls:
                    break
                logger.warning("The model's reply was empty (retry %d of %d)", retry, EMPTY_REPLY_RETRIES)
            return content, tool_calls
        finally:
            if retry and set_seed:
                set_seed(seed)

    async def _stream_chat(
        self,
        trace: RunTrace,
        messages: list[dict[str, Any]],
        tools: list[Any] | None,
        on_event: Callable[[str, str], None] | None,
        current_user_index: int,
        *,
        emit_content: bool,
        empty_reply_retry: int = 0,
    ) -> tuple[str, list[Any]]:
        content_parts: list[str] = []
        thinking_chars = 0
        eval_count: int | None = None
        done_reason: str | None = None
        tool_calls: list[Any] = []
        prompt_eval_count: int | None = None
        if self.on_context:
            self.on_context(copy.deepcopy(messages), copy.deepcopy(tools), current_user_index, None)
        trace.model_request(
            stage="answer_generation",
            message_count=len(messages),
            tool_names=[item.name for item in (tools or [])],
            context_chars=sum(len(str(item.get("content", ""))) for item in messages),
            think=self.settings.ollama_think,
        )
        started = time.perf_counter()
        try:
            async for chunk in self.model.stream_chat(
                messages,
                tools=tools,
                think=self.settings.ollama_think,
            ):
                count = getattr(chunk, "prompt_eval_count", None)
                if count is not None:
                    prompt_eval_count = count
                eval_count = getattr(chunk, "eval_count", None) or eval_count
                done_reason = getattr(chunk, "done_reason", None) or done_reason
                message = chunk.message
                thinking = getattr(message, "thinking", None) or ""
                content = getattr(message, "content", None) or ""
                thinking_chars += len(thinking)
                if thinking and on_event:
                    on_event("thinking", thinking)
                if content:
                    content_parts.append(content)
                    if on_event and emit_content:
                        on_event("content", content)
                if calls := (getattr(message, "tool_calls", None) or []):
                    tool_calls = list(calls)
        except ModelError as exc:
            raise RuntimeError(f"Model chat failed ({self.model.model_name}): {exc}") from exc
        answer_part = "".join(content_parts)
        call_names = [self._tool_call_parts(call)[0] for call in tool_calls]
        trace.model_response(
            stage="answer_generation",
            content_chars=len(answer_part),
            tool_calls=call_names,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            done_reason=done_reason,
            thinking_chars=thinking_chars,
            empty_reply=not answer_part.strip() and not tool_calls,
            empty_reply_retry=empty_reply_retry,
        )
        if self.on_context:
            self.on_context(copy.deepcopy(messages), copy.deepcopy(tools), current_user_index, prompt_eval_count)
        return answer_part, tool_calls

    async def run(
        self,
        *,
        trace: RunTrace,
        messages: list[dict[str, Any]],
        current_turn: list[dict[str, Any]],
        current_user_index: int,
        on_event: Callable[[str, str], None] | None = None,
        emit_content: bool = True,
        scaffolds: ScaffoldSet | None = None,
        ctx: TurnContext | None = None,
        max_rounds: int | None = None,
        answer_at_limit: bool = True,
    ) -> RuntimeResult:
        """Run the bounded model/tool cycle and return its final draft and trace.

        With ``scaffolds`` and their turn ``ctx``, each tool call goes through ``before_tool``
        and ``after_tool``, and a reply without tool calls goes through ``check_final``: a
        returned reminder adds the draft and the reminder to the context and the loop
        continues (each scaffold owns its reminder budget). ``max_rounds`` replaces the tool-call limit;
        without ``answer_at_limit`` the answer is empty when that limit is reached.
        """
        called_tools: list[str] = []
        tool_results: list[str] = []
        tool_definitions = self.tools.list_tools()
        tool_iterations = 0
        nudges = 0
        while tool_iterations < (self.settings.max_tool_iterations if max_rounds is None else max_rounds):
            content, tool_calls = await self._reply(
                trace, messages, tool_definitions, on_event, current_user_index,
                emit_content=emit_content,
            )
            if not tool_calls:
                nudge = scaffolds.check_final(ctx, content, nudges) if scaffolds and ctx else None
                if nudge:
                    nudges += 1
                    # Transient: kept in this request's context, not in conversation history.
                    messages.append({"role": "assistant", "content": content})
                    messages.append(ctx.prompts.automatic_message(nudge))
                    continue
                answer = content.strip() or "Qwen returned an empty response. Please try again."
                return RuntimeResult(answer, trace, called_tools, tool_results, rounds=tool_iterations)

            tool_iterations += 1
            messages.append(self._assistant_tool_message(content, tool_calls))
            current_turn.append(messages[-1])
            for tool_call in tool_calls:
                name, arguments = self._tool_call_parts(tool_call)
                trace.record_tool_call(name, arguments)
                if on_event:
                    on_event("tool_start", name)
                call = ToolCall(name, arguments)
                blocked = await scaffolds.before_tool(ctx, call) if scaffolds and ctx else None
                call.result = blocked if blocked is not None else await self.tools.dispatch(name, arguments)
                if ctx is not None:
                    if name in {"edit_file", "write_file", "insert_code"} and isinstance(arguments, dict) and call.succeeded:
                        ctx.modified_paths.append(str(arguments.get("path", "")))
                    if scaffolds:
                        scaffolds.after_tool(ctx, call)
                result = call.result
                called_tools.append(name)
                tool_results.append(result)
                model_result = self._tool_result_for_model(result)
                result_truncated = self._is_truncated_tool_result(model_result)
                trace.record_tool_result(
                    name, result, model_result_truncated=result_truncated,
                    last_line_seen=self._last_line_seen(model_result),
                )
                tool_message = {
                    "role": "tool",
                    "tool_name": name,
                    "content": model_result,
                }
                messages.append(tool_message)
                current_turn.append(tool_message)
                if ctx is not None:
                    # Follow-ups queued by after_tool hooks (e.g. reading_strategy's truncation guidance).
                    messages.extend(ctx.take_queued())
                logger.info("[TOOL] %s completed", name)
                if on_event:
                    on_event("tool_end", name)

        answer = await self.answer_at_limit(trace, messages, ctx, on_event, emit_content) if answer_at_limit else ""
        return RuntimeResult(answer, trace, called_tools, tool_results, rounds=tool_iterations, limit_reached=True)

    async def answer_at_limit(
        self, trace: RunTrace, messages: list[dict[str, Any]], ctx: TurnContext | None,
        on_event: Callable[[str, str], None] | None, emit_content: bool,
    ) -> str:
        """Ask for the final answer, without tools, once the tool-call limit is reached."""
        prompts = ctx.prompts if ctx is not None else PromptLibrary.default()
        messages.append(prompts.automatic_message(prompts.text("base.tool_limit")))
        final_message_index = len(messages) - 1
        content, _ = await self._reply(
            trace, messages, tools=None, on_event=on_event,
            current_user_index=final_message_index,
            emit_content=emit_content,
        )
        return content.strip() or "Qwen returned an empty response. Please try again."
