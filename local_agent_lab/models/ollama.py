"""Small async wrapper around the official Ollama Python client."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from ollama import AsyncClient, ResponseError

from ..config import Settings
from .interface import ModelError
from ..tools.interface import ToolDefinition


class LocalOllama:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AsyncClient(host=settings.ollama_host)
        self.model_digest: str | None = None  # Set by check_model().
        self.model_context_length: int | None = None  # Set by check_model().

    @property
    def model_name(self) -> str:
        """Configured Ollama model identifier, exposed through ModelClient."""
        return self.settings.ollama_model

    @staticmethod
    def _format_tools(tools: list[ToolDefinition | dict[str, Any]] | None) -> list[dict[str, Any]]:
        formatted = []
        for tool in tools or []:
            if isinstance(tool, ToolDefinition):
                formatted.append({"type": "function", "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }})
            else:
                # Keep the former Ollama-schema input working for direct callers.
                formatted.append(tool)
        return formatted

    async def check_model(self) -> None:
        """Check that Ollama responds and the configured model is present."""
        response = await self.client.list()
        models = getattr(response, "models", [])
        names = {
            getattr(model, "model", None) or getattr(model, "name", None)
            for model in models
        }
        if self.settings.ollama_model not in names:
            available = ", ".join(sorted(name for name in names if name)) or "none"
            raise RuntimeError(
                f"Model {self.settings.ollama_model!r} is not installed in Ollama. "
                f"Available models: {available}. Run: ollama pull {self.settings.ollama_model}"
            )
        # A tag such as qwen3:8b can be re-pulled to new weights; the digest pins them.
        self.model_digest = next(
            (
                getattr(model, "digest", None) for model in models
                if (getattr(model, "model", None) or getattr(model, "name", None)) == self.settings.ollama_model
            ),
            None,
        )
        self.model_context_length = await self._model_context_length()
        if self.model_context_length and self.settings.num_ctx > self.model_context_length:
            raise RuntimeError(
                f"Context window {self.settings.num_ctx} exceeds the {self.model_context_length} tokens "
                f"{self.settings.ollama_model} supports. Choose a smaller OLLAMA_NUM_CTX / --num-ctx."
            )

    async def _model_context_length(self) -> int | None:
        """The model's maximum context length as reported by Ollama, if available."""
        try:
            info = getattr(await self.client.show(self.settings.ollama_model), "modelinfo", None) or {}
        except (ResponseError, httpx.HTTPError):
            return None
        return next(
            (int(value) for key, value in info.items() if key.endswith(".context_length") and isinstance(value, int)),
            None,
        )

    async def chat(
        self,
        messages: list[Any],
        tools: list[ToolDefinition] | None = None,
        *,
        think: bool = True,
        format: str | dict[str, Any] | None = None,
    ) -> Any:
        options: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": self.settings.num_ctx},
        }
        if tools:
            options["tools"] = self._format_tools(tools)
        options["think"] = think
        if format is not None:
            options["format"] = format
        try:
            return await self.client.chat(**options)
        except (ResponseError, httpx.HTTPError) as exc:
            raise ModelError(f"Ollama chat failed: {exc}") from exc

    async def stream_chat(
        self,
        messages: list[Any],
        tools: list[ToolDefinition] | None = None,
        *,
        think: bool = True,
    ) -> AsyncIterator[Any]:
        """Yield Ollama chat chunks, including separate thinking and answer text."""
        options: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {"num_ctx": self.settings.num_ctx},
        }
        if tools:
            options["tools"] = self._format_tools(tools)
        try:
            stream = await self.client.chat(**options)
            async for chunk in stream:
                yield chunk
        except (ResponseError, httpx.HTTPError) as exc:
            raise ModelError(f"Ollama chat failed: {exc}") from exc
