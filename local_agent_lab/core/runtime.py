"""Model/tool execution loop, separated from assistant policy and state."""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Settings
from ..models import ModelClient, ModelError
from ..tools.interface import ToolInterface
from ..trace import RunTrace


logger = logging.getLogger("local-agent-lab")


@dataclass
class RuntimeResult:
    answer: str
    trace: RunTrace
    called_tools: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)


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
            marker = "\n[read_file content truncated; use a narrower line range to inspect more.]"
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

    async def _stream_chat(
        self,
        trace: RunTrace,
        messages: list[dict[str, Any]],
        tools: list[Any] | None,
        on_event: Callable[[str, str], None] | None,
        current_user_index: int,
        *,
        emit_content: bool,
    ) -> tuple[str, list[Any]]:
        content_parts: list[str] = []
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
                message = chunk.message
                thinking = getattr(message, "thinking", None) or ""
                content = getattr(message, "content", None) or ""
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
        on_tool_result: Callable[[str, Any, str], None] | None = None,
        completion_check: Callable[[str, int], str | None] | None = None,
    ) -> RuntimeResult:
        """Run the bounded model/tool cycle and return its final draft and trace.

        ``completion_check(draft, nudges_so_far)`` runs whenever the model replies without
        tool calls. A returned message means required work is still unapplied: the draft and
        the message are added to the context and the loop continues. The callback owns the
        nudge budget; returning None accepts the draft as the final answer.
        """
        called_tools: list[str] = []
        tool_results: list[str] = []
        tool_definitions = self.tools.list_tools()
        tool_iterations = 0
        nudges = 0
        while tool_iterations < self.settings.max_tool_iterations:
            content, tool_calls = await self._stream_chat(
                trace, messages, tool_definitions, on_event, current_user_index,
                emit_content=emit_content,
            )
            if not tool_calls:
                nudge = completion_check(content, nudges) if completion_check else None
                if nudge:
                    nudges += 1
                    # Transient: kept in this request's context, not in conversation history.
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "system", "content": nudge})
                    continue
                answer = content.strip() or "Qwen returned an empty response. Please try again."
                return RuntimeResult(answer, trace, called_tools, tool_results)

            tool_iterations += 1
            messages.append(self._assistant_tool_message(content, tool_calls))
            current_turn.append(messages[-1])
            for tool_call in tool_calls:
                name, arguments = self._tool_call_parts(tool_call)
                trace.record_tool_call(name, arguments)
                if on_event:
                    on_event("tool_start", name)
                result = await self.tools.dispatch(name, arguments)
                called_tools.append(name)
                tool_results.append(result)
                model_result = self._tool_result_for_model(result)
                result_truncated = self._is_truncated_tool_result(model_result)
                trace.record_tool_result(name, result, model_result_truncated=result_truncated)
                if on_tool_result:
                    on_tool_result(name, arguments, result)
                tool_message = {
                    "role": "tool",
                    "tool_name": name,
                    "content": model_result,
                }
                messages.append(tool_message)
                current_turn.append(tool_message)
                if result_truncated:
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
                    messages.append({
                        "role": "system",
                        "content": (
                            f"The {name} tool returned a successful but truncated result; this is not an error. "
                            f"{next_step} Do not ask the user to perform this follow-up."
                        ),
                    })
                logger.info("[TOOL] %s completed", name)
                if on_event:
                    on_event("tool_end", name)

        final_instruction = {
            "role": "system",
            "content": (
                "The tool-call limit has been reached. Answer now using the tool results already provided. "
                "If a result was truncated, clearly limit claims to the inspected portion and disclose that limitation."
            ),
        }
        messages.append(final_instruction)
        final_message_index = len(messages) - 1
        content, _ = await self._stream_chat(
            trace, messages, tools=None, on_event=on_event,
            current_user_index=final_message_index,
            emit_content=emit_content,
        )
        answer = content.strip() or "Qwen returned an empty response. Please try again."
        return RuntimeResult(answer, trace, called_tools, tool_results)
