"""Known scaffolds, their canonical hook order, and the ScaffoldSet the agent runs."""

from __future__ import annotations

import inspect
from typing import Any

from ..prompts import PromptError, PromptLibrary
from ..provenance import fingerprint
from .base import Scaffold, ToolCall, TurnContext
from .check_imports import CheckImportsScaffold
from .completion import CompletionCheckScaffold, TestAddedCheckScaffold
from .edit_guards import CompileGuardScaffold, EditHintsScaffold, OverwriteGuardScaffold, RepeatedEditWarningScaffold
from .edit_messages import ClearEditErrorsScaffold, InsertImportsScaffold
from .insert_code import InsertCodeScaffold
from .reading import ReadBeforeEditScaffold, ReadByNameScaffold
from .reading_strategy import ReadingStrategyScaffold
from .research_state import ResearchStateScaffold
from .task_state import TaskStateScaffold
from .test_agent import TestAgentScaffold
from .tests_pass import TestsPassCheckScaffold
from .unreadable_reply import UnreadableReplyScaffold
from .workspace import WorkspaceEvidenceScaffold, WorkspaceInventoryScaffold

# Hooks run in this order whatever order a profile lists scaffolds in. It matters in places:
# start_turn messages appear in this order, test_agent needs Task State and decides which files may be edited, edit_hints and insert_code extend an error before
# reading_strategy checks it for truncation, read_before_edit comes before the other edit guards,
# check_imports comes before insert_imports (which makes the edit), unreadable_reply before the completion checks, and completion criteria follow task_state.
REGISTRY: dict[str, type[Scaffold]] = {
    scaffold.name: scaffold
    for scaffold in (
        TaskStateScaffold,
        TestAgentScaffold,
        ResearchStateScaffold,
        WorkspaceEvidenceScaffold,
        WorkspaceInventoryScaffold,
        ReadByNameScaffold,
        ReadBeforeEditScaffold,
        OverwriteGuardScaffold,
        CompileGuardScaffold,
        EditHintsScaffold,
        InsertCodeScaffold,
        CheckImportsScaffold,
        InsertImportsScaffold,
        ClearEditErrorsScaffold,
        RepeatedEditWarningScaffold,
        ReadingStrategyScaffold,
        UnreadableReplyScaffold,
        CompletionCheckScaffold,
        TestAddedCheckScaffold,
        TestsPassCheckScaffold,
    )
}


class ScaffoldError(ValueError):
    """An unknown scaffold or option, or a missing requirement."""


def scaffold_option_defaults(name: str) -> dict[str, Any]:
    signature = inspect.signature(REGISTRY[name].__init__)
    return {
        key: parameter.default for key, parameter in signature.parameters.items()
        if key != "self" and parameter.default is not inspect.Parameter.empty
    }


def apply_changes(base: list[str], changes: list[str]) -> list[str]:
    """Apply a scaffold list: plain names replace ``base``; "+name" / "-name" entries adjust it."""
    entries = [entry.strip() for entry in changes if entry.strip()]
    signed = [entry for entry in entries if entry[0] in "+-"]
    if signed and len(signed) != len(entries):
        raise ScaffoldError(f"Use either plain scaffold names or +name/-name changes, not both: {changes}")
    if not signed:
        result = entries
    else:
        result = list(base)
        for entry in signed:
            name = entry[1:].strip()
            if entry[0] == "+" and name not in result:
                result.append(name)
            elif entry[0] == "-":
                result = [item for item in result if item != name]
    unknown = [name for name in result if name not in REGISTRY]
    if unknown:
        raise ScaffoldError(f"Unknown scaffold(s): {', '.join(unknown)}. Known: {', '.join(REGISTRY)}")
    return [name for name in REGISTRY if name in result]  # canonical order, no duplicates


def join_scaffolds_flag(argv: list[str]) -> list[str]:
    """Turn ``--scaffolds -name`` into ``--scaffolds=-name`` so argparse doesn't read it as a flag."""
    joined, items = [], iter(argv)
    for item in items:
        if item == "--scaffolds":
            value = next(items, None)
            joined.append(item if value is None else f"--scaffolds={value}")
        else:
            joined.append(item)
    return joined


def parse_changes(text: str) -> list[str]:
    """Parse a command-line value such as "+test_added_check,-research_state"."""
    return [part for part in text.split(",") if part.strip()]


class ScaffoldSet:
    """The enabled scaffolds, called in canonical order at each hook."""

    def __init__(
        self,
        scaffolds: list[Scaffold],
        profile: dict[str, Any] | None = None,
        prompts: dict[str, str] | None = None,
    ) -> None:
        self.scaffolds = scaffolds
        self.profile = profile or {"name": "custom"}
        try:
            self.library = PromptLibrary(self.names, prompts)
        except PromptError as exc:
            raise ScaffoldError(str(exc)) from None

    @classmethod
    def build(
        cls,
        names: list[str],
        options: dict[str, dict[str, Any]] | None = None,
        profile: dict[str, Any] | None = None,
        prompts: dict[str, str] | None = None,
    ) -> ScaffoldSet:
        """Check requirements and options, then create the scaffolds. ``prompts`` overrides texts by ID."""
        options = options or {}
        names = apply_changes([], list(names))
        for name in names:
            missing = [required for required in REGISTRY[name].requires if required not in names]
            if missing:
                raise ScaffoldError(f"Scaffold {name} requires {', '.join(missing)}, which is not enabled")
        for name, values in options.items():
            if name not in REGISTRY:
                raise ScaffoldError(f"Options given for unknown scaffold {name}")
            unknown = set(values) - set(scaffold_option_defaults(name))
            if unknown:
                raise ScaffoldError(
                    f"Unknown option(s) for {name}: {', '.join(sorted(unknown))}. "
                    f"Known: {', '.join(scaffold_option_defaults(name)) or 'none'}"
                )
        return cls([REGISTRY[name](**options.get(name, {})) for name in names], profile, prompts)

    @property
    def names(self) -> list[str]:
        return [scaffold.name for scaffold in self.scaffolds]

    def get(self, name: str) -> Scaffold | None:
        return next((scaffold for scaffold in self.scaffolds if scaffold.name == name), None)

    def describe(self) -> dict[str, Any]:
        """Provenance: the profile and the exact scaffolds and options in use."""
        options = {scaffold.name: scaffold.options() for scaffold in self.scaffolds if scaffold.options()}
        return {
            "profile": self.profile,
            "scaffolds": self.names,
            "scaffold_options": options,
            "scaffolds_fingerprint": fingerprint({"scaffolds": self.names, "options": options}),
            "prompt_overrides": sorted(self.library.overrides),
        }

    def system_prompt(self, *, annotate: bool = False) -> str:
        owners = ["base", *(scaffold.name for scaffold in self.scaffolds if scaffold.uses_system_prompt())]
        return self.library.system_prompt(owners, annotate=annotate)

    def prompts(self) -> dict[str, Any]:
        """Every enabled prompt template and artifact by ID, for provenance fingerprints."""
        artifacts = {
            f"{scaffold.name}.{key}": value for scaffold in self.scaffolds for key, value in scaffold.artifacts().items()
        }
        return {**self.library.active_texts(), **artifacts}

    async def start_turn(self, ctx: TurnContext) -> None:
        for scaffold in self.scaffolds:
            await scaffold.start_turn(ctx)
            if ctx.early_answer is not None:
                return

    def first_stage(self, ctx: TurnContext) -> tuple[Scaffold, int] | None:
        """The scaffold that splits this turn between two agents, and the first one's tool calls."""
        for scaffold in self.scaffolds:
            calls = scaffold.first_stage_calls(ctx)
            if calls is not None:
                return scaffold, calls
        return None

    def start_stage(self, ctx: TurnContext, stage: str) -> None:
        for scaffold in self.scaffolds:
            scaffold.start_stage(ctx, stage)

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        for scaffold in self.scaffolds:
            result = await scaffold.before_tool(ctx, call)
            if result is not None:
                return result
        return None

    def after_tool(self, ctx: TurnContext, call: ToolCall) -> None:
        for scaffold in self.scaffolds:
            scaffold.after_tool(ctx, call)

    def check_final(self, ctx: TurnContext, draft: str, nudges_so_far: int) -> str | None:
        for scaffold in self.scaffolds:
            nudge = scaffold.check_final(ctx, draft, nudges_so_far)
            if nudge:
                return nudge
        return None

    def finish_turn(self, ctx: TurnContext, answer: str) -> str:
        for scaffold in self.scaffolds:
            answer = scaffold.finish_turn(ctx, answer)
        return answer

    def reset(self) -> None:
        for scaffold in self.scaffolds:
            scaffold.reset()
