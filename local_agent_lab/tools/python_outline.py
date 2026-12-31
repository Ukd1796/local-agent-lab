"""What a Python file contains, without its full text: imports, definitions with line ranges, code by name."""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass

from .insert_code import FUNCTIONS, _definitions

MAX_OUTLINE_LINES = 200


@dataclass(frozen=True)
class Definition:
    name: str  # qualified, such as "Parser.read"
    start: int  # the first decorator's line, if any
    end: int
    signature: str
    is_function: bool

    def listing(self) -> str:
        return f"{'  ' * self.name.count('.')}{self.start}-{self.end}: {self.signature}"


def parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError):
        return None


def definitions(source: str, tree: ast.Module) -> list[Definition]:
    lines = source.splitlines()
    return [
        Definition(
            name=item.name,
            start=min([item.node.lineno, *(decorator.lineno for decorator in item.node.decorator_list)]),
            end=item.node.end_lineno or item.node.lineno,
            signature=lines[item.node.lineno - 1].strip(),
            is_function=isinstance(item.node, FUNCTIONS),
        )
        for item in _definitions(tree.body)
    ]


def imports(source: str, tree: ast.Module) -> str:
    lines = source.splitlines()
    return "\n".join(
        "\n".join(lines[node.lineno - 1:node.end_lineno])
        for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    )


def outline(source: str, tree: ast.Module, inside: str = "") -> str:
    """One line per class, method and function: ``12-30: def read(self):``."""
    listed = [item.listing() for item in definitions(source, tree) if not inside or item.name.startswith(inside + ".")]
    if len(listed) > MAX_OUTLINE_LINES:
        listed = [*listed[:MAX_OUTLINE_LINES], f"[... {len(listed) - MAX_OUTLINE_LINES} more]"]
    return "\n".join(listed)


def clean_name(name: str) -> str:
    """The name in ``def read(self):``, ``class Parser`` or ``Parser.read()``."""
    text = name.strip().removeprefix("async ").removeprefix("def ").removeprefix("class ")
    return text.split("(", 1)[0].strip(" :`")


def find(items: list[Definition], name: str) -> list[Definition]:
    exact = [item for item in items if item.name == name]
    return exact or [item for item in items if item.name.rsplit(".", 1)[-1] == name]


def similar(items: list[Definition], name: str) -> list[str]:
    names = {item.name.rsplit(".", 1)[-1]: item.name for item in items}
    return [names[match] for match in difflib.get_close_matches(name.rsplit(".", 1)[-1], names, n=3, cutoff=0.5)]
