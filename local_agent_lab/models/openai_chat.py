"""OpenAI models as the agent, for comparison with local ones: ``--models openai:gpt-6-luna``.

The turn loop speaks Ollama's message format, so this client translates in both directions.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from dotenv import load_dotenv

from ..config import Settings
from ..tools.interface import ToolDefinition
from .interface import ModelError
from .ollama import LocalOllama

PREFIX = "openai:"
API_URL = "https://api.openai.com/v1"
AGENT_DIR = Path(__file__).resolve().parents[2]
# Permanent for this run, although OpenAI sends them as a 429 like a rate limit.
OUT_OF_CREDIT = {"insufficient_quota", "credit_balance_exhausted"}
MAX_ATTEMPTS = 5
MAX_WAIT_SECONDS = 60.0


def _reasons(model_name: str) -> bool:
    """GPT-6 models reason unless told not to, and Chat Completions only takes their tool calls without it."""
    return model_name.removeprefix(PREFIX).startswith("gpt-6")


def context_tokens(model_name: str) -> int:
    """The model's window. Recorded in reports; OpenAI has no setting for it."""
    return 1_050_000 if _reasons(model_name) else 128_000


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the call IDs OpenAI needs: each tool result answers the oldest call still open."""
    converted: list[dict[str, Any]] = []
    open_calls: list[str] = []
    held: list[dict[str, Any]] = []  # Messages between results; OpenAI wants all results first.
    number = 0
    for message in messages:
        role, content = message["role"], message.get("content") or ""
        if role == "tool":
            if not open_calls:
                raise ModelError("a tool result has no matching tool call")
            converted.append({"role": "tool", "tool_call_id": open_calls.pop(0), "content": content})
            if not open_calls:
                converted.extend(held)
                held = []
            continue
        item: dict[str, Any] = {"role": role, "content": content}
        if calls := message.get("tool_calls"):
            item["content"] = content or None
            item["tool_calls"] = []
            for call in calls:
                arguments = call["function"]["arguments"]
                item["tool_calls"].append({"id": f"call_{number}", "type": "function", "function": {
                    "name": call["function"]["name"],
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
                }})
                open_calls.append(f"call_{number}")
                number += 1
            converted.append(item)
        else:
            (held if open_calls else converted).append(item)
    return converted + held


def _arguments(text: str) -> Any:
    try:
        return json.loads(text or "{}")
    except json.JSONDecodeError:
        return text  # The dispatcher tells the model that arguments must be an object.


class OpenAIChat:
    def __init__(
        self, settings: Settings, *, api_key: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        load_dotenv(AGENT_DIR / ".env")  # Never print or log the key, response bodies or headers.
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._transport = transport
        self.settings = settings
        self.model_digest: str | None = None
        self.model_context_length: int | None = context_tokens(settings.ollama_model)
        self.model_details: dict[str, Any] = {"provider": "openai", "served_models": [], "retries": 0}

    @property
    def model_name(self) -> str:
        return self.settings.ollama_model

    @property
    def _model(self) -> str:
        return self.model_name.removeprefix(PREFIX)

    def set_seed(self, seed: int | None) -> None:
        self.settings = replace(self.settings, seed=seed)

    async def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        problem = ""
        async with httpx.AsyncClient(
            base_url=API_URL, timeout=180, transport=self._transport,
            headers={"Authorization": f"Bearer {self._api_key}"},
        ) as client:
            for attempt in range(MAX_ATTEMPTS):
                wait = min(2.0 ** attempt, MAX_WAIT_SECONDS)
                try:
                    response = await client.request(method, API_URL + path, json=body)
                    if response.is_success:
                        return response.json()
                    try:
                        error = response.json().get("error") or {}
                        code = error.get("code") or error.get("type") or "unknown error"
                    except (ValueError, AttributeError):
                        code = "unknown error"
                    problem = f"HTTP {response.status_code} ({code})"
                    if code in OUT_OF_CREDIT or (response.status_code != 429 and response.status_code < 500):
                        break
                    try:
                        wait = min(float(response.headers.get("retry-after", wait)), MAX_WAIT_SECONDS)
                    except ValueError:
                        pass
                except (httpx.HTTPError, ValueError) as exc:
                    problem = type(exc).__name__
                if attempt + 1 < MAX_ATTEMPTS:
                    self.model_details["retries"] += 1
                    await asyncio.sleep(wait)
        raise ModelError(f"OpenAI request failed: {problem}")

    async def check_model(self) -> None:
        """Check the key and the model name. Uses no tokens."""
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is required for openai: models")
        await self._request("GET", f"/models/{self._model}")
        self.model_digest = self._model  # No weights to fingerprint; a dated name is the closest thing.

    async def server_version(self) -> str | None:
        return None

    async def load(self) -> dict[str, Any]:
        return {}

    async def chat(
        self, messages: list[Any], tools: list[ToolDefinition] | None = None, *,
        think: bool = True, format: str | dict[str, Any] | None = None,
    ) -> Any:
        """One reply, shaped like Ollama's. ``think`` is ignored: these models always run without reasoning."""
        body: dict[str, Any] = {"model": self._model, "messages": openai_messages(messages)}
        body.update({key: value for key, value in self.settings.sampling().items() if key != "top_k"})
        if _reasons(self._model):
            body["reasoning_effort"] = "none"
        if tools:
            body["tools"] = LocalOllama._format_tools(tools)
        if isinstance(format, dict):
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": format}}
        data = await self._request("POST", "/chat/completions", body)
        try:
            choice = data["choices"][0]
            message = choice["message"]
            calls = [
                {"function": {"name": call["function"]["name"], "arguments": _arguments(call["function"]["arguments"])}}
                for call in message.get("tool_calls") or []
            ]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError("OpenAI returned a reply in an unexpected format") from exc
        if (served := data.get("model")) and served not in self.model_details["served_models"]:
            self.model_details["served_models"].append(served)
        usage = data.get("usage") or {}
        return SimpleNamespace(
            message=SimpleNamespace(
                content=message.get("content") or message.get("refusal") or "", tool_calls=calls, thinking=None,
            ),
            prompt_eval_count=usage.get("prompt_tokens"), eval_count=usage.get("completion_tokens"),
            done_reason=choice.get("finish_reason"),
        )

    async def stream_chat(
        self, messages: list[Any], tools: list[ToolDefinition] | None = None, *, think: bool = True,
    ) -> AsyncIterator[Any]:
        """The whole reply as a single chunk."""
        yield await self.chat(messages, tools, think=think)
