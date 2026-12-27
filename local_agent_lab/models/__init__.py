"""Model interfaces and provider adapters."""

from .interface import ModelClient, ModelError
from .ollama import LocalOllama
from .openai_chat import OpenAIChat

__all__ = ["LocalOllama", "ModelClient", "ModelError", "OpenAIChat"]
