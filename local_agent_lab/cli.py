"""Command-line interface for the local-agent-lab agent."""

from __future__ import annotations

import asyncio
import argparse
import json
import logging
import sys
import textwrap
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx
from ollama import ResponseError

from . import profiles
from .core.agent import Agent
from .scaffolds import REGISTRY, ScaffoldSet, join_scaffolds_flag, parse_changes
from .scaffolds.registry import scaffold_option_defaults
from .config import NUM_CTX_PRESETS, SAMPLING, Settings, add_sampling_arguments, load_settings, parse_num_ctx
from .models import LocalOllama
from .prompts import PromptError
from .suites import SuiteError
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


async def run_interactive(
    settings: Settings, *, workspace_access: bool = False, scaffolds: ScaffoldSet | None = None,
) -> None:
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

    agent = Agent(settings, dispatcher, ollama, scaffolds)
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


COMMANDS = ("chat", "experiment", "scaffolds", "profiles", "prompt", "suite")
USAGE = """usage: agent-lab [chat] [options]        chat with the agent (default)
       agent-lab experiment [options]    run a suite's tasks (see agent-lab experiment --help)
       agent-lab scaffolds               list the scaffolds a profile can enable
       agent-lab profiles [list|show NAME|new NAME]   list, inspect or create profiles
       agent-lab prompt [list|show|diff A B]          inspect the prompt text a profile sends
       agent-lab suite [list|show|validate|new|init]  inspect, check or create task suites"""


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in COMMANDS else "chat"
    if argv[:1] in (["help"],):
        print(USAGE)
        return
    try:
        if command == "experiment":
            from .experiments.runner import main as run_experiment

            run_experiment(argv)
        elif command == "scaffolds":
            print_scaffolds()
        elif command == "profiles":
            profiles_command(argv)
        elif command == "prompt":
            prompt_command(argv)
        elif command == "suite":
            from .suite_cli import suite_command

            suite_command(argv)
        else:
            chat(argv)
    except profiles.ProfileError as exc:
        raise SystemExit(f"Profile error: {exc}") from None
    except PromptError as exc:
        raise SystemExit(f"Prompt error: {exc}") from None
    except SuiteError as exc:
        raise SystemExit(f"Suite error: {exc}") from None


def print_scaffolds() -> None:
    for name, scaffold in REGISTRY.items():
        print(name)
        print(textwrap.indent(textwrap.fill(scaffold.summary, 96), "    "))
        details = []
        if scaffold.requires:
            details.append(f"requires: {', '.join(scaffold.requires)}")
        if options := scaffold_option_defaults(name):
            details.append("options: " + ", ".join(f"{key}={value!r}" for key, value in options.items()))
        if details:
            print("    " + "; ".join(details))
    print("\nHooks run in the order above. Enable scaffolds with a profile (agent-lab profiles) or --scaffolds.")


def _where(profile: profiles.Profile) -> str:
    if profile.builtin:
        return "built-in"
    try:
        return str(profile.source.relative_to(profiles.AGENT_DIR))
    except ValueError:
        return str(profile.source)


def profiles_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="agent-lab profiles", description="List, inspect or create harness profiles.")
    sub = parser.add_subparsers(dest="action")
    sub.add_parser("list", help="list profiles (the default)")
    show = sub.add_parser("show", help="show a fully resolved profile")
    show.add_argument("name")
    new = sub.add_parser("new", help="write a starter profile file into profiles/")
    new.add_argument("name")
    new.add_argument("--from", dest="base", default="full", help="profile to extend (default: full)")
    new.add_argument("--model", action="append", default=[], help="model name or glob to auto-select it for (repeatable)")
    new.add_argument("--description", default="")
    args = parser.parse_args(argv)

    if args.action == "show":
        resolved = profiles.resolve(args.name)
        print(json.dumps({"description": resolved.description, **resolved.to_dict()}, indent=2))
        return
    if args.action == "new":
        if not args.name or " " in args.name or "/" in args.name:
            raise profiles.ProfileError("profile names must not contain spaces or slashes")
        profiles.resolve(args.base)  # The base must exist.
        path = profiles.PROJECT_DIR / f"{args.name}.toml"
        if path.exists():
            raise profiles.ProfileError(f"{path} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(profiles.starter_profile(args.name, args.base, args.model, args.description), encoding="utf-8")
        try:
            profiles.resolve(args.name)
        except profiles.ProfileError:
            path.unlink()
            raise
        print(f"Created {path}. Edit it, then use it with --profile {args.name}"
              + (f" (or just run with --model {args.model[0]})." if args.model else "."))
        return
    loaded = profiles.load_profiles()
    for name in sorted(loaded, key=lambda item: (not loaded[item].builtin, item)):
        profile = loaded[name]
        resolved = profiles.resolve(name, loaded)
        models = f"  models: {', '.join(profile.models)}" if profile.models else ""
        print(f"{name}  [{_where(profile)}]{models}")
        if profile.description:
            print(textwrap.indent(textwrap.fill(profile.description, 96), "    "))
        print(f"    scaffolds ({len(resolved.scaffolds)}): {', '.join(resolved.scaffolds) or 'none'}")
        if resolved.settings:
            print("    settings: " + ", ".join(f"{key}={value}" for key, value in resolved.settings.items()))


def _profile_prompts(name: str | None, model: str | None, changes: str = "") -> tuple[profiles.ResolvedProfile, ScaffoldSet]:
    resolved = profiles.select(model or "", name).with_scaffold_changes(parse_changes(changes))
    return resolved, resolved.build_scaffolds()


def _prompt_texts(scaffolds: ScaffoldSet) -> dict[str, str]:
    """What the model is sent, by ID: the assembled system prompt, then every other enabled text."""
    library = scaffolds.library
    fragments = {fragment.id for fragment in library.fragment_order()}
    return {
        "system_prompt": scaffolds.system_prompt(),
        **{prompt_id: text for prompt_id, text in library.active_texts().items() if prompt_id not in fragments},
    }


def prompt_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="agent-lab prompt",
        description="Inspect the prompt text a profile sends. Text lives in local_agent_lab/prompts/*.toml; "
        "a profile's [prompts] table overrides it by ID.",
    )
    sub = parser.add_subparsers(dest="action")
    for action, help_text in (("list", "list prompt IDs and their placeholders (the default)"),
                              ("show", "print the system prompt, labelled by fragment, then every other text")):
        command = sub.add_parser(action, help=help_text)
        command.add_argument("--profile", help="profile (default: the one matching --model, else minimal)")
        command.add_argument("--model", help="pick the profile that matches this model")
        command.add_argument("--scaffolds", default="", metavar="CHANGES", help='e.g. "-reading_strategy"')
        if action == "show":
            command.add_argument("--id", dest="prompt_id", help="print only this prompt's template")
    diff = sub.add_parser("diff", help="show how the prompt text of two profiles differs")
    diff.add_argument("first")
    diff.add_argument("second")
    args = parser.parse_args(join_scaffolds_flag(argv or ["list"]))

    if args.action == "diff":
        import difflib

        left, right = (_prompt_texts(_profile_prompts(name, None)[1]) for name in (args.first, args.second))
        changed = 0
        for prompt_id in list(dict.fromkeys([*left, *right])):
            before, after = left.get(prompt_id), right.get(prompt_id)
            if before == after:
                continue
            changed += 1
            print("".join(difflib.unified_diff(
                (before or "").splitlines(keepends=True), (after or "").splitlines(keepends=True),
                f"{args.first}: {prompt_id}" + ("" if before is not None else " (not sent)"),
                f"{args.second}: {prompt_id}" + ("" if after is not None else " (not sent)"),
            )).rstrip("\n") + "\n")
        print(f"{changed} prompt(s) differ." if changed else "The prompt text is identical.")
        return

    resolved, scaffolds = _profile_prompts(args.profile, args.model, args.scaffolds)
    library = scaffolds.library
    if args.action == "show":
        if args.prompt_id:
            print(library.raw(args.prompt_id))
            return
        print(f"# profile: {resolved.name}; scaffolds: {', '.join(scaffolds.names) or 'none'}")
        if library.overrides:
            print(f"# overridden: {', '.join(sorted(library.overrides))}")
        print("\n## system prompt\n")
        print(scaffolds.system_prompt(annotate=True))
        fragments = {fragment.id for fragment in library.fragment_order()}
        for prompt_id, text in library.active_texts().items():
            if prompt_id not in fragments and not prompt_id.startswith("base.section.") and prompt_id != "base.intro":
                print(f"\n## {prompt_id}\n\n{text}")
        return
    from .prompts import placeholders

    print(f"Prompt IDs for profile {resolved.name} (scaffolds: {', '.join(scaffolds.names) or 'none'}):")
    owner = None
    for prompt_id in library.ids():
        if prompt_id.split(".", 1)[0] != owner:
            owner = prompt_id.split(".", 1)[0]
            print(f"\n{owner}")
        names = ", ".join(sorted("$" + name for name in placeholders(library.default_text(prompt_id))))
        mark = "  [overridden]" if prompt_id in library.overrides else ""
        print(f"  {prompt_id}" + (f"  ({names})" if names else "") + mark)


def chat(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="agent-lab", description="Chat with the local-agent-lab agent.", epilog=USAGE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--profile",
        default=None,
        help="harness profile (agent-lab profiles). Default: a profile matching the model, else minimal.",
    )
    parser.add_argument(
        "--scaffolds",
        default="",
        metavar="CHANGES",
        help='adjust the profile\'s scaffolds, e.g. "+test_added_check,-research_state" (agent-lab scaffolds)',
    )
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
    add_sampling_arguments(parser)
    args = parser.parse_args(join_scaffolds_flag(argv))
    try:
        settings = load_settings()
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc
    profile = profiles.select(settings.ollama_model, args.profile).with_scaffold_changes(parse_changes(args.scaffolds))
    settings = profile.apply_settings(settings, ollama_think=args.think, num_ctx=args.num_ctx,
                                      **{name: getattr(args, name) for name in SAMPLING})
    scaffolds = profile.build_scaffolds()
    logging.basicConfig(
        level=logging.DEBUG if settings.verbose else logging.INFO,
        format="%(message)s",
    )
    print(f"Profile: {profile.name} ({profile.selected_by}); scaffolds: {', '.join(scaffolds.names) or 'none'}")
    print(f"Ollama thinking: {'enabled' if settings.ollama_think else 'disabled'}")
    print(f"Context window: {settings.num_ctx:,} tokens")
    sampling = ", ".join(f"{key}={value}" for key, value in settings.sampling().items())
    print(f"Sampling: {sampling or 'model defaults'}")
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
        asyncio.run(run_interactive(settings, workspace_access=workspace_access, scaffolds=scaffolds))
    except RuntimeError as exc:
        raise SystemExit(f"Startup error: {exc}") from exc
    except KeyboardInterrupt:
        print("\nGoodbye.")
