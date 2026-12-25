"""Command-line interface for the local-agent-lab agent."""

from __future__ import annotations

import asyncio
import argparse
import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx
from ollama import ResponseError

from .core.agent import Agent
from .config import NUM_CTX_PRESETS, Settings, load_settings, parse_num_ctx
from .models import LocalOllama
from .trace import RunTrace
from .tools import ToolDispatcher


TRACE_DIR = Path(__file__).resolve().parents[1] / "traces"


def _write_session_trace(path: Path, session_data: dict[str, object]) -> None:
    """Atomically update the session JSON after a completed interaction."""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(session_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _terminal_event(state: dict[str, str | None], event: str, text: str) -> None:
    channel = state["channel"]
    if event in {"thinking", "content"}:
        if channel != event:
            if channel is not None:
                print()
            label = "Thinking" if event == "thinking" else "Agent"
            print(f"\n{label}: ", end="", flush=True)
            state["channel"] = event
        print(text, end="", flush=True)
    elif event == "tool_start":
        if channel is not None:
            print()
        print(f"\n[tool] Calling {text}...", flush=True)
        state["channel"] = None
    elif event == "tool_end":
        print(f"[tool] {text} finished.", flush=True)
        state["channel"] = None


async def run_interactive(settings: Settings, *, workspace_access: bool = False) -> None:
    dispatcher = ToolDispatcher(settings, workspace_access=workspace_access)
    if workspace_access:
        inventory = await asyncio.to_thread(dispatcher.workspace_inventory)
        files = inventory.get("files", []) if inventory else []
        directories = inventory.get("directories", []) if inventory else []
        print(f"Workspace access granted: {settings.workspace_root}")
        print(f"Initial scan found {len(directories)} folders and {len(files)} files" + (" (list capped)." if inventory and inventory.get("truncated") else "."))
    else:
        print("Workspace access not granted; local file and command tools are disabled.")

    ollama = LocalOllama(settings)
    try:
        await ollama.check_model()
    except (ResponseError, httpx.HTTPError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not use Ollama at {settings.ollama_host}: {exc}. "
            "Make sure Ollama is running and the configured model is pulled."
        ) from exc

    agent = Agent(settings, dispatcher, ollama)
    print("local-agent-lab: local research and coding agent")
    print(f"Model: {settings.ollama_model}")
    if workspace_access:
        print(f"Workspace: {settings.workspace_root}")
    print("Search: Tavily API (direct)")
    print("Available tools:")
    for name in dispatcher.tools:
        print(f"  - {name}")
    print("Type /exit to quit.\n")
    print(f"Conversation context: up to {settings.max_history_turns} prior turns are retained.")
    print("Type /reset to clear it.\n")
    print("Type /context to show the latest Ollama context usage.\n")

    session_started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    session_id = uuid4().hex
    session_filename_time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    session_trace_path = TRACE_DIR / f"session_{session_filename_time}_{session_id}.json"
    session_trace: dict[str, object] = {
        "session_id": session_id,
        "started_at": session_started_at,
        "model_name": settings.ollama_model,
        "turns": [],
    }

    while True:
        try:
            prompt = await asyncio.to_thread(input, "You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        prompt = prompt.strip()
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if prompt.lower() == "/reset":
            agent.reset()
            print("Conversation context cleared.\n")
            continue
        if prompt.lower() == "/context":
            if not agent.show_last_context():
                print("No context has been sent to Ollama yet.\n")
            else:
                print()
            continue
        stream_state: dict[str, str | None] = {"channel": None}
        try:
            turn = await agent.ask(
                prompt,
                on_event=lambda event, text: _terminal_event(stream_state, event, text),
            )
        except RuntimeError as exc:
            if stream_state["channel"] is not None:
                print()
            print(f"Agent error: {exc}")
            continue
        if turn.trace is not None:
            try:
                turns = session_trace["turns"]
                assert isinstance(turns, list)
                turns.append(turn.trace.to_dict())
                await asyncio.to_thread(_write_session_trace, session_trace_path, session_trace)
                print(f"[trace] Updated session trace: {session_trace_path}")
            except OSError as exc:
                logging.exception("Could not save interaction trace")
                print(f"[trace] Could not save interaction: {exc}")
        print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the local-agent-lab agent.")
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Ollama thinking output for answer generation (overrides OLLAMA_THINK).",
    )
    parser.add_argument(
        "--num-ctx",
        type=parse_num_ctx,
        default=None,
        metavar="SIZE",
        help=(
            f"Context window: {', '.join(NUM_CTX_PRESETS)} or a token count (overrides OLLAMA_NUM_CTX; "
            "default 32k). Larger windows use more memory."
        ),
    )
    args = parser.parse_args()
    try:
        settings = load_settings()
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc
    if args.think is not None:
        settings = replace(settings, ollama_think=args.think)
    if args.num_ctx is not None:
        settings = replace(settings, num_ctx=args.num_ctx)
    logging.basicConfig(
        level=logging.DEBUG if settings.verbose else logging.INFO,
        format="%(message)s",
    )
    print(f"Ollama thinking: {'enabled' if settings.ollama_think else 'disabled'}")
    print(f"Context window: {settings.num_ctx:,} tokens")
    print(f"Workspace access request: {settings.workspace_root}")
    print("If granted, the agent can list, read, search, create, and edit files in this workspace.")
    print("It will only make file changes when you ask it to change something.")
    print("For Python code, it can locate named functions or methods in a specific file before reading them.")
    try:
        response = input("Allow workspace access for this session? [Y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        response = ""
    workspace_access = response in {"y", "yes"}
    try:
        asyncio.run(run_interactive(settings, workspace_access=workspace_access))
    except RuntimeError as exc:
        raise SystemExit(f"Startup error: {exc}") from exc
    except KeyboardInterrupt:
        print("\nGoodbye.")
