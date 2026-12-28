"""Profiles: named, shareable harness setups (scaffolds, their options and settings) for models.

A profile is a TOML file. Built-in profiles live next to this module. Put your own in the
project's ``profiles/`` folder, or in a folder named by ``AGENT_LAB_PROFILES`` (several folders
may be separated by the OS path separator). A file is registered by being there.

    name = "qwen3-8b"
    description = "Tuned for qwen3:8b"
    extends = "full"                      # optional: start from another profile
    models = ["qwen3:8b", "qwen3:8b-*"]   # optional: auto-selected for these models (glob patterns)
    scaffolds = ["-research_state"]       # plain names replace the parent's list; +name / -name adjust it
    [settings]
    num_ctx = "32k"
    think = false
    [scaffold_options.completion_check]
    max_nudges = 3
    [prompts]                             # replace any prompt text by ID (see `agent-lab prompt list`)
    "completion_check.missing_files" = "You stopped before editing $files. Edit them now."

Which profile applies: ``--profile NAME`` if given, else the one profile whose ``models``
pattern matches the model, else ``minimal``.
"""

from __future__ import annotations

import fnmatch
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..config import AGENT_DIR, SAMPLING, Settings, parse_num_ctx
from ..provenance import fingerprint
from ..scaffolds.registry import REGISTRY, ScaffoldError, ScaffoldSet, apply_changes

BUILTIN_DIR = Path(__file__).resolve().parent
PROJECT_DIR = AGENT_DIR / "profiles"
DEFAULT_PROFILE = "minimal"
TOP_LEVEL_KEYS = {"name", "description", "extends", "models", "scaffolds", "settings", "scaffold_options", "prompts"}


def _int_in(low: int, high: int):
    def check(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"must be an integer between {low} and {high}")
        return value
    return check


def _boolean(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be true or false")
    return value


# Profile setting -> (Settings field, validator).
SETTINGS: dict[str, tuple[str, Any]] = {
    "num_ctx": ("num_ctx", parse_num_ctx),
    "think": ("ollama_think", _boolean),
    "max_tool_iterations": ("max_tool_iterations", _int_in(1, 20)),
    "max_reply_tokens": ("max_reply_tokens", _int_in(256, 32768)),
    "max_history_turns": ("max_history_turns", _int_in(1, 50)),
    "max_context_chars": ("max_context_chars", _int_in(4000, 200000)),
    "max_tool_result_chars": ("max_tool_result_chars", _int_in(500, 200000)),
    **{name: (name, check) for name, (check, _) in SAMPLING.items()},
}


class ProfileError(ValueError):
    """A profile file that cannot be loaded or resolved."""


@dataclass(frozen=True)
class Profile:
    """One profile file as written (before ``extends`` is resolved)."""

    name: str
    source: Path
    description: str = ""
    extends: str | None = None
    models: tuple[str, ...] = ()
    scaffolds: tuple[str, ...] | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    scaffold_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompts: dict[str, str] = field(default_factory=dict)

    @property
    def builtin(self) -> bool:
        return self.source.parent == BUILTIN_DIR


@dataclass(frozen=True)
class ResolvedProfile:
    """A profile with its ``extends`` chain applied: what actually runs."""

    name: str
    source: Path
    description: str
    chain: tuple[str, ...]
    models: tuple[str, ...]
    scaffolds: tuple[str, ...]
    settings: dict[str, Any]
    scaffold_options: dict[str, dict[str, Any]]
    prompts: dict[str, str] = field(default_factory=dict)
    selected_by: str = "default"

    def to_dict(self) -> dict[str, Any]:
        body = {
            "name": self.name,
            "chain": list(self.chain),
            "models": list(self.models),
            "scaffolds": list(self.scaffolds),
            "settings": self.settings,
            "scaffold_options": self.scaffold_options,
            "prompts": self.prompts,
        }
        return {
            **body,
            "source": str(self.source),
            "selected_by": self.selected_by,
            "fingerprint": fingerprint(body),
        }

    def build_scaffolds(self) -> ScaffoldSet:
        return ScaffoldSet.build(list(self.scaffolds), self.scaffold_options, profile=self.to_dict(), prompts=self.prompts)

    def apply_settings(self, settings: Settings, **explicit: Any) -> Settings:
        """Apply this profile's settings; ``explicit`` values (from command-line flags) win."""
        updates = {SETTINGS[key][0]: value for key, value in self.settings.items()}
        updates.update({key: value for key, value in explicit.items() if value is not None})
        return replace(settings, **updates)

    def with_scaffold_changes(self, changes: list[str]) -> ResolvedProfile:
        """Apply command-line ``--scaffolds`` changes on top of this profile."""
        if not changes:
            return self
        try:
            scaffolds = tuple(apply_changes(list(self.scaffolds), changes))
        except ScaffoldError as exc:
            raise ProfileError(str(exc)) from None
        changed = replace(self, scaffolds=scaffolds, name=f"{self.name}{''.join(' ' + c.strip() for c in changes)}")
        try:
            changed.build_scaffolds()
        except ScaffoldError as exc:
            raise ProfileError(f"Profile {self.name!r} with {', '.join(changes)}: {exc}") from None
        return changed


def profile_dirs() -> list[Path]:
    extra = [Path(item).expanduser() for item in os.environ.get("AGENT_LAB_PROFILES", "").split(os.pathsep) if item]
    return [BUILTIN_DIR, PROJECT_DIR, *extra]


def _parse(path: Path) -> Profile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ProfileError(f"{path}: {exc}") from None
    unknown = set(data) - TOP_LEVEL_KEYS
    if unknown:
        raise ProfileError(f"{path}: unknown key(s) {', '.join(sorted(unknown))}")
    name = data.get("name", path.stem)
    if not isinstance(name, str) or not name.strip() or " " in name:
        raise ProfileError(f"{path}: name must be a non-empty string without spaces")
    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        raise ProfileError(f"{path}: [settings] must be a table")
    checked: dict[str, Any] = {}
    for key, value in settings.items():
        if key not in SETTINGS:
            raise ProfileError(f"{path}: unknown setting {key!r}. Known: {', '.join(SETTINGS)}")
        try:
            checked[key] = SETTINGS[key][1](value)
        except ValueError as exc:
            raise ProfileError(f"{path}: setting {key} {exc}") from None
    options = data.get("scaffold_options", {})
    if not isinstance(options, dict) or not all(isinstance(value, dict) for value in options.values()):
        raise ProfileError(f"{path}: [scaffold_options.<scaffold>] entries must be tables")
    scaffolds = data.get("scaffolds")
    if scaffolds is not None and (not isinstance(scaffolds, list) or not all(isinstance(item, str) for item in scaffolds)):
        raise ProfileError(f"{path}: scaffolds must be a list of names")
    models = data.get("models", [])
    if not isinstance(models, list) or not all(isinstance(item, str) and item for item in models):
        raise ProfileError(f"{path}: models must be a list of model names or glob patterns")
    prompts = data.get("prompts", {})
    if not isinstance(prompts, dict) or not all(isinstance(value, str) for value in prompts.values()):
        raise ProfileError(f"{path}: [prompts] maps prompt IDs to replacement text")
    extends = data.get("extends")
    if extends is not None and not isinstance(extends, str):
        raise ProfileError(f"{path}: extends must be a profile name")
    return Profile(
        name=name, source=path, description=str(data.get("description", "")), extends=extends,
        models=tuple(models), scaffolds=tuple(scaffolds) if scaffolds is not None else None,
        settings=checked, scaffold_options=options, prompts=prompts,
    )


def load_profiles(dirs: list[Path] | None = None) -> dict[str, Profile]:
    """Every profile in the profile folders, checked for duplicate names and model patterns."""
    profiles: dict[str, Profile] = {}
    for directory in dirs if dirs is not None else profile_dirs():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.toml")):
            profile = _parse(path)
            if profile.name in profiles:
                raise ProfileError(
                    f"Profile {profile.name!r} is defined twice: {profiles[profile.name].source} and {path}"
                )
            profiles[profile.name] = profile
    claimed: dict[str, str] = {}
    for profile in profiles.values():
        for pattern in profile.models:
            if pattern in claimed:
                raise ProfileError(f"Model pattern {pattern!r} is claimed by both {claimed[pattern]} and {profile.name}")
            claimed[pattern] = profile.name
    return profiles


def resolve(name: str, profiles: dict[str, Profile] | None = None, *, selected_by: str = "flag") -> ResolvedProfile:
    profiles = load_profiles() if profiles is None else profiles
    chain: list[Profile] = []
    current: str | None = name
    while current is not None:
        if current not in profiles:
            known = ", ".join(sorted(profiles))
            raise ProfileError(f"Unknown profile {current!r}" + (f" (extended by {chain[-1].name})" if chain else "") + f". Known: {known}")
        if any(item.name == current for item in chain):
            raise ProfileError(f"Profile extends cycle: {' -> '.join(item.name for item in chain)} -> {current}")
        chain.append(profiles[current])
        current = profiles[current].extends
    scaffolds: list[str] = []
    settings: dict[str, Any] = {}
    options: dict[str, dict[str, Any]] = {}
    prompts: dict[str, str] = {}
    for profile in reversed(chain):  # Root first, the named profile last.
        try:
            if profile.scaffolds is not None:
                scaffolds = apply_changes(scaffolds, list(profile.scaffolds))
        except ScaffoldError as exc:
            raise ProfileError(f"{profile.source}: {exc}") from None
        settings.update(profile.settings)
        for scaffold, values in profile.scaffold_options.items():
            options.setdefault(scaffold, {}).update(values)
        prompts.update(profile.prompts)
    top = chain[0]
    resolved = ResolvedProfile(
        name=top.name, source=top.source, description=top.description,
        chain=tuple(item.name for item in chain), models=top.models, scaffolds=tuple(scaffolds),
        settings=settings, scaffold_options=options, prompts=prompts, selected_by=selected_by,
    )
    try:
        resolved.build_scaffolds()  # Checks requirements and options now, not mid-run.
    except ScaffoldError as exc:
        raise ProfileError(f"Profile {name!r}: {exc}") from None
    return resolved


def select(model: str, requested: str | None = None, profiles: dict[str, Profile] | None = None) -> ResolvedProfile:
    """The profile to use for ``model``: the requested one, else a model match, else the default."""
    profiles = load_profiles() if profiles is None else profiles
    if requested:
        return resolve(requested, profiles, selected_by="flag")
    matches = sorted(
        profile.name for profile in profiles.values()
        if any(fnmatch.fnmatchcase(model, pattern) for pattern in profile.models)
    )
    if len(matches) > 1:
        raise ProfileError(f"Several profiles match model {model!r}: {', '.join(matches)}. Choose one with --profile.")
    if matches:
        return resolve(matches[0], profiles, selected_by=f"model:{model}")
    return resolve(DEFAULT_PROFILE, profiles, selected_by="default")


def starter_profile(name: str, base: str, models: list[str], description: str = "") -> str:
    """Text of a new profile file that extends ``base`` (used by ``agent-lab profiles new``)."""
    known = ", ".join(REGISTRY)
    model_list = ", ".join(f'"{model}"' for model in models)
    return f'''name = "{name}"
description = "{description or f'Profile for {", ".join(models) or "my setup"}'}"
extends = "{base}"
models = [{model_list}]

# Adjust the scaffolds inherited from "{base}": "+name" adds one, "-name" removes one.
# A list of plain names replaces the inherited list. Known scaffolds: {known}
# scaffolds = ["-research_state"]

[settings]
# num_ctx = "32k"            # 4k, 8k, 16k, 32k, 40k or a token count
# think = false
# max_tool_iterations = 10
# temperature = 0.6         # also top_p, top_k and seed; unset means the model's own default

# [scaffold_options.completion_check]
# max_nudges = 2

# Replace prompt text by ID; `agent-lab prompt list` shows the IDs and their placeholders.
# [prompts]
# "completion_check.missing_files" = "You stopped before editing $files. Edit them now with edit_file."
'''
