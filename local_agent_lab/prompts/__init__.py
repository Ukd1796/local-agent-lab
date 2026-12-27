"""The prompt library: every piece of text the harness sends to the model, by name.

Text lives in TOML files next to this module, one per owner (``base`` or a scaffold name):

- ``[system.<key>]``: a system-prompt fragment, ``<owner>.system.<key>``, with a ``section`` and
  optionally ``after`` / ``before`` naming another fragment. Base fragments keep their file order;
  each scaffold's fragments are placed next to their anchor (or at the end of their section).
- ``[text]``: messages, reminders and error templates, ``<owner>.<key>``.
- ``[tool]``: tool-description sentences, ``<owner>.tool.<key>``, shown while the owner is enabled.
- ``base.toml`` also has ``intro`` (``base.intro``) and ``[sections]`` (``base.section.<name>``).

Templates use ``$name`` placeholders (``string.Template``); ``$$`` is a literal dollar sign. A
profile's ``[prompts]`` table replaces texts by ID. An override may only use the placeholders its
default uses, and may only target the base or an enabled scaffold.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any

PROMPTS_DIR = Path(__file__).resolve().parent
BASE = "base"


class PromptError(ValueError):
    """An unknown prompt ID, a bad anchor, or an override that doesn't fit its default."""


@dataclass(frozen=True)
class Fragment:
    id: str
    owner: str
    section: str
    after: str | None = None
    before: str | None = None


@dataclass(frozen=True)
class _Catalog:
    texts: dict[str, str]  # every ID's default text, fragments included
    fragments: dict[str, Fragment]  # in file order
    owners: dict[str, str]  # ID -> owner
    sections: tuple[str, ...]


def placeholders(template: str) -> set[str]:
    parsed = Template(template)
    if not parsed.is_valid():
        raise PromptError(f"Invalid placeholder in prompt text (write $$ for a literal $): {template[:80]!r}")
    return set(parsed.get_identifiers())


@lru_cache(maxsize=4)
def _catalog(directory: Path = PROMPTS_DIR) -> _Catalog:
    texts: dict[str, str] = {}
    fragments: dict[str, Fragment] = {}
    owners: dict[str, str] = {}
    sections: tuple[str, ...] = ()

    def add(prompt_id: str, owner: str, text: Any, path: Path) -> None:
        if not isinstance(text, str):
            raise PromptError(f"{path.name}: {prompt_id} must be a string")
        if prompt_id in texts:
            raise PromptError(f"{path.name}: {prompt_id} is defined twice")
        placeholders(text)
        texts[prompt_id], owners[prompt_id] = text, owner

    paths = sorted(directory.glob("*.toml"), key=lambda path: (path.stem != BASE, path.stem))
    for path in paths:
        owner = path.stem
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        unknown = set(data) - {"intro", "sections", "system", "text", "tool"}
        if unknown or (owner != BASE and {"intro", "sections"} & set(data)):
            raise PromptError(f"{path.name}: unexpected key(s) {', '.join(sorted(unknown or {'intro/sections'}))}")
        if owner == BASE:
            add("base.intro", owner, data.get("intro", ""), path)
            sections = tuple(data.get("sections", {}))
            for name, title in data.get("sections", {}).items():
                add(f"base.section.{name}", owner, title, path)
        for key, spec in data.get("system", {}).items():
            prompt_id = f"{owner}.system.{key}"
            if not isinstance(spec, dict) or set(spec) - {"section", "text", "after", "before"}:
                raise PromptError(f"{path.name}: [system.{key}] takes section, text and after or before")
            if "after" in spec and "before" in spec:
                raise PromptError(f"{path.name}: [system.{key}] has both after and before")
            add(prompt_id, owner, spec.get("text"), path)
            fragments[prompt_id] = Fragment(prompt_id, owner, spec.get("section", ""), spec.get("after"), spec.get("before"))
        for table, prefix in (("text", f"{owner}."), ("tool", f"{owner}.tool.")):
            for key, text in data.get(table, {}).items():
                add(prefix + key, owner, text, path)

    for fragment in fragments.values():
        if fragment.section not in sections:
            raise PromptError(f"{fragment.id}: unknown section {fragment.section!r}. Known: {', '.join(sections)}")
        anchor = fragment.after or fragment.before
        if anchor is not None:
            if anchor not in fragments:
                raise PromptError(f"{fragment.id}: anchor {anchor!r} is not a system-prompt fragment")
            if fragments[anchor].section != fragment.section:
                raise PromptError(f"{fragment.id}: anchor {anchor} is in another section")
    return _Catalog(texts, fragments, owners, sections)


class PromptLibrary:
    """The default texts plus a profile's overrides, for the base and the enabled scaffolds."""

    def __init__(
        self,
        enabled: list[str] | tuple[str, ...] = (),
        overrides: dict[str, str] | None = None,
        directory: Path = PROMPTS_DIR,
    ) -> None:
        self._catalog = _catalog(directory)
        self.enabled = (BASE, *[name for name in enabled if name != BASE])
        self.overrides = dict(overrides or {})
        for prompt_id, text in self.overrides.items():
            if prompt_id not in self._catalog.texts:
                raise PromptError(f"Unknown prompt {prompt_id!r}. See `agent-lab prompt list`")
            owner = self._catalog.owners[prompt_id]
            if owner not in self.enabled:
                raise PromptError(f"Prompt {prompt_id} belongs to scaffold {owner}, which is not enabled")
            if not isinstance(text, str):
                raise PromptError(f"Override for {prompt_id} must be a string")
            extra = placeholders(text) - placeholders(self._catalog.texts[prompt_id])
            if extra:
                known = ", ".join(sorted("$" + name for name in placeholders(self._catalog.texts[prompt_id])))
                raise PromptError(
                    f"Override for {prompt_id} uses unknown placeholder(s) "
                    f"{', '.join(sorted('$' + name for name in extra))}; available: {known or 'none'}"
                )

    @classmethod
    def default(cls) -> PromptLibrary:
        """Every owner enabled, no overrides: for code used outside an agent turn."""
        return cls(sorted(set(_catalog().owners.values())))

    def ids(self, owner: str | None = None) -> list[str]:
        """Prompt IDs of the enabled owners (or one owner), in catalog order."""
        owners = self.enabled if owner is None else (owner,)
        return [prompt_id for prompt_id, item in self._catalog.owners.items() if item in owners]

    def raw(self, prompt_id: str) -> str:
        """The template, with any override applied."""
        try:
            return self.overrides.get(prompt_id, self._catalog.texts[prompt_id])
        except KeyError:
            raise PromptError(f"Unknown prompt {prompt_id!r}") from None

    def default_text(self, prompt_id: str) -> str:
        return self._catalog.texts[prompt_id]

    def text(self, prompt_id: str, **values: Any) -> str:
        """The text with its placeholders filled in."""
        try:
            return Template(self.raw(prompt_id)).substitute({key: str(value) for key, value in values.items()})
        except KeyError as exc:
            raise PromptError(f"Prompt {prompt_id} needs a value for ${exc.args[0]}") from None

    def automatic_message(self, text: str) -> dict[str, str]:
        """A message the harness adds during a turn, such as a reminder.

        It is a user message, marked as automatic: Ollama moves every system message to the top of the
        prompt, so the model would read a reminder before the work it is about.
        """
        return {"role": "user", "content": self.text("base.automatic_message", text=text)}

    def fragment_order(self, owners: list[str] | tuple[str, ...] | None = None) -> list[Fragment]:
        """System-prompt fragments of ``owners`` (default: the enabled ones), placed by their anchors."""
        owners = tuple(self.enabled if owners is None else owners)
        placed: list[Fragment] = []
        ordered_owners = [BASE] + [owner for owner in self.enabled if owner != BASE and owner in owners]
        for owner in ordered_owners:
            if owner not in owners:
                continue
            for fragment in (item for item in self._catalog.fragments.values() if item.owner == owner):
                anchor = fragment.after or fragment.before
                index = next((i for i, item in enumerate(placed) if item.id == anchor), None) if anchor else None
                if index is None:
                    # No anchor, or its owner is off: go to the end of the section.
                    last = [i for i, item in enumerate(placed) if item.section == fragment.section]
                    index = (last[-1] + 1) if last else len(placed)
                elif fragment.after:
                    index += 1
                placed.insert(index, fragment)
        return sorted(placed, key=lambda item: self._catalog.sections.index(item.section))

    def system_prompt(self, owners: list[str] | tuple[str, ...] | None = None, *, annotate: bool = False) -> str:
        """The intro, then each section's fragments in order; empty sections are omitted."""
        fragments = self.fragment_order(owners)
        text = self.text("base.intro")
        for section in self._catalog.sections:
            items = [item for item in fragments if item.section == section]
            if items:
                body = "\n".join(
                    (f"[{item.id}]\n" if annotate else "") + self.text(item.id) for item in items
                )
                text += f"\n\n{self.text(f'base.section.{section}')}\n{body}"
        return text

    def tool_texts(self) -> dict[str, str]:
        """Tool-description sentences of the enabled owners, by ID."""
        return {prompt_id: self.text(prompt_id) for prompt_id in self.ids() if ".tool." in prompt_id}

    def active_texts(self) -> dict[str, str]:
        """Every enabled template (overrides applied), by ID, for fingerprinting and display."""
        return {prompt_id: self.raw(prompt_id) for prompt_id in self.ids()}
