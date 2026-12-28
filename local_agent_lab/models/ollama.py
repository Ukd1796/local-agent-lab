"""Small async wrapper around the official Ollama Python client."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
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
        # What the model file says, set by check_model(): quantisation and default sampling parameters.
        self.model_details: dict[str, Any] = {}

    @property
    def model_name(self) -> str:
        """Configured Ollama model identifier, exposed through ModelClient."""
        return self.settings.ollama_model

    def set_seed(self, seed: int | None) -> None:
        """Use ``seed`` for every later call (experiments change it per repeat and attempt)."""
        self.settings = replace(self.settings, seed=seed)

    def _model_options(self) -> dict[str, Any]:
        limit = {"num_predict": self.settings.max_reply_tokens} if self.settings.max_reply_tokens else {}
        return {"num_ctx": self.settings.num_ctx, **limit, **self.settings.sampling()}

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

    @staticmethod
    def _format_messages(messages: list[Any]) -> list[Any]:
        """Leave out the text of replies that also call tools.

        Templates such as qwen3's print a reply's text or its tool calls, never both, so with the text
        the model could not see its own calls.
        """
        return [
            {**message, "content": ""} if isinstance(message, dict) and message.get("tool_calls") else message
            for message in messages
        ]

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
            shown = await self.client.show(self.settings.ollama_model)
        except (ResponseError, httpx.HTTPError):
            return None
        details = getattr(shown, "details", None)
        self.model_details = {
            "quantization": getattr(details, "quantization_level", None),
            "parameter_size": getattr(details, "parameter_size", None),
            "default_parameters": getattr(shown, "parameters", None),
        }
        info = getattr(shown, "modelinfo", None) or {}
        return next(
            (int(value) for key, value in info.items() if key.endswith(".context_length") and isinstance(value, int)),
            None,
        )

    async def server_version(self) -> str | None:
        """Version of the Ollama server (the Python client has no call for it)."""
        try:
            response = await self.client._client.get("/api/version")
            response.raise_for_status()
            return response.json().get("version")
        except (AttributeError, ValueError, httpx.HTTPError):
            return None

    async def load(self) -> dict[str, Any]:
        """Load the model with this context window and report how much of it is on the GPU.

        Loading first also keeps the load time out of the first task's timing.
        """
        try:
            await self.client.chat(model=self.settings.ollama_model, messages=[], options=self._model_options())
            running = getattr(await self.client.ps(), "models", [])
        except (ResponseError, httpx.HTTPError) as exc:
            raise ModelError(f"Ollama could not load {self.settings.ollama_model}: {exc}") from exc
        for item in running:
            if self.settings.ollama_model in (getattr(item, "model", None), getattr(item, "name", None)):
                size, vram = int(item.size or 0), int(item.size_vram or 0)
                return {
                    "size_bytes": size, "gpu_bytes": vram,
                    "gpu_fraction": round(vram / size, 3) if size else None,
                    "context_length": getattr(item, "context_length", None),
                }
        return {}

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
            "messages": self._format_messages(messages),
            "stream": False,
            "options": self._model_options(),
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
            "messages": self._format_messages(messages),
            "stream": True,
            "think": think,
            "options": self._model_options(),
        }
        if tools:
            options["tools"] = self._format_tools(tools)
        try:
            stream = await self.client.chat(**options)
            async for chunk in stream:
                yield chunk
        except (ResponseError, httpx.HTTPError) as exc:
            raise ModelError(f"Ollama chat failed: {exc}") from exc
