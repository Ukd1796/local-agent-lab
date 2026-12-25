"""Environment-backed configuration for the local Qwen agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv


AGENT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(AGENT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    workspace_root: Path
    ollama_model: str
    ollama_host: str
    timezone: str
    max_tool_iterations: int
    max_history_turns: int
    max_context_chars: int
    max_tool_result_chars: int
    verbose: bool
    ollama_think: bool = True
    # Context window (tokens) requested from Ollama for every call. Ollama's own default is
    # much smaller and silently drops the start of longer prompts (system prompt, task state).
    num_ctx: int = 32_768


# Selectable context-window sizes. Larger windows use more memory and process prompts slower.
NUM_CTX_PRESETS: dict[str, int] = {"4k": 4_096, "8k": 8_192, "16k": 16_384, "32k": 32_768, "40k": 40_960}
MIN_NUM_CTX, MAX_NUM_CTX = 2_048, 262_144


def parse_num_ctx(value: str | int) -> int:
    """Accept a preset name (4k, 8k, 16k, 32k, 40k) or an exact token count."""
    text = str(value).strip().lower()
    if text in NUM_CTX_PRESETS:
        return NUM_CTX_PRESETS[text]
    try:
        tokens = int(text)
    except ValueError:
        raise ValueError(
            f"Context window must be one of {', '.join(NUM_CTX_PRESETS)} or a number of tokens, got {value!r}"
        ) from None
    if not MIN_NUM_CTX <= tokens <= MAX_NUM_CTX:
        raise ValueError(f"Context window must be between {MIN_NUM_CTX} and {MAX_NUM_CTX} tokens, got {tokens}")
    return tokens


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false, yes/no, on/off, or 1/0)")


def load_settings() -> Settings:
    configured_root = Path(os.getenv("WORKSPACE_ROOT", ".")).expanduser()
    workspace_root = (AGENT_DIR / configured_root).resolve() if not configured_root.is_absolute() else configured_root.resolve()
    if not workspace_root.exists() or not workspace_root.is_dir():
        raise ValueError(f"WORKSPACE_ROOT must point to an existing directory: {workspace_root}")

    try:
        iterations = int(os.getenv("MAX_TOOL_ITERATIONS", os.getenv("MAX_RESEARCH_ITERATIONS", "10")))
    except ValueError as exc:
        raise ValueError("MAX_TOOL_ITERATIONS must be an integer") from exc
    if not 1 <= iterations <= 20:
        raise ValueError("MAX_TOOL_ITERATIONS must be between 1 and 20")

    try:
        history_turns = int(os.getenv("MAX_HISTORY_TURNS", "6"))
        context_chars = int(os.getenv("MAX_CONTEXT_CHARS", "48000"))
        tool_result_chars = int(os.getenv("MAX_TOOL_RESULT_CHARS", "12000"))
    except ValueError as exc:
        raise ValueError("History and context limits must be integers") from exc
    if not 1 <= history_turns <= 50:
        raise ValueError("MAX_HISTORY_TURNS must be between 1 and 50")
    if not 4000 <= context_chars <= 200000:
        raise ValueError("MAX_CONTEXT_CHARS must be between 4000 and 200000")
    if not 500 <= tool_result_chars <= context_chars:
        raise ValueError("MAX_TOOL_RESULT_CHARS must be between 500 and MAX_CONTEXT_CHARS")

    timezone = os.getenv("USER_TIMEZONE", "Asia/Kolkata")
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"USER_TIMEZONE must be a valid IANA timezone: {timezone}") from exc

    ollama_think = _env_bool("OLLAMA_THINK", True)
    num_ctx = parse_num_ctx(os.getenv("OLLAMA_NUM_CTX", "32k"))

    return Settings(
        workspace_root=workspace_root,
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        timezone=timezone,
        max_tool_iterations=iterations,
        max_history_turns=history_turns,
        max_context_chars=context_chars,
        max_tool_result_chars=tool_result_chars,
        verbose=os.getenv("VERBOSE", "false").lower() in {"1", "true", "yes", "on"},
        ollama_think=ollama_think,
        num_ctx=num_ctx,
    )
