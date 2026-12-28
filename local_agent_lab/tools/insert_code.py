"""Insert whole functions, methods or classes into Python source, next to a named definition.

The model names an existing definition instead of copying text or counting lines, so the code can't
land in the middle of a statement, and its indentation is adjusted to where it goes.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import io
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = (*FUNCTIONS, ast.ClassDef)
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


@dataclass(frozen=True)
class _Found:
    name: str  # qualified, such as "Parser.read"
    node: Definition
    parents: tuple[ast.ClassDef, ...]


def _definitions(body: list[ast.stmt], parents: tuple[ast.ClassDef, ...] = ()) -> list[_Found]:
    """Definitions at the top level or directly in a class; nested functions are not insertion points."""
    found = []
    for node in body:
        if isinstance(node, DEFINITIONS):
            found.append(_Found(".".join([*(item.name for item in parents), node.name]), node, parents))
            if isinstance(node, ast.ClassDef):
                found.extend(_definitions(node.body, (*parents, node)))
    return found


def _find(definitions: list[_Found], after: str) -> _Found:
    wanted = after.strip().removeprefix("async ").removeprefix("def ").removeprefix("class ")
    wanted = wanted.split("(", 1)[0].strip(" :`")
    if not wanted:
        raise ValueError("after must name an existing function, method or class in the file")
    matches = [item for item in definitions if item.name == wanted] or [
        item for item in definitions if item.node.name == wanted
    ]
    names = list(dict.fromkeys(item.name for item in matches))
    if len(names) > 1:
        raise ValueError(f"{wanted!r} matches several definitions: {', '.join(names)}. Use one of these full names.")
    if matches:
        return matches[-1]  # A repeated name replaces the earlier one, so the last is the one in use.
    close = difflib.get_close_matches(wanted, [item.node.name for item in definitions], n=3, cutoff=0.5)
    classes = [item.name for item in definitions if isinstance(item.node, ast.ClassDef)]
    raise ValueError(
        f"No function, method or class named {wanted!r} in this file; after must name one that already exists."
        + (f" Similar names: {', '.join(close)}." if close else "")
        + (f" Classes: {', '.join(classes[:10])}." if classes else "")
    )


def _parse_code(code: str) -> tuple[str, ast.Module]:
    """The code without its outer indentation, and its syntax tree."""
    text = code.strip("\n").rstrip() + "\n"
    first = text.lstrip()
    # Models sometimes leave out the indentation of the first line only.
    variants = [textwrap.dedent(text), *(textwrap.dedent(" " * width + first) for width in (4, 8))]
    error: SyntaxError | None = None
    for variant in variants:
        try:
            return variant, ast.parse(variant)
        except SyntaxError as exc:
            error = error or exc
    assert error is not None
    raise ValueError(
        f"code is not valid Python (line {error.lineno} of code: {error.msg}: {(error.text or '').strip()!r})"
    )


def _reindent(text: str, tree: ast.Module, column: int) -> str:
    """Indent the code, except for lines inside multi-line strings, whose text must not change."""
    inside_string: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and node.end_lineno and node.end_lineno > node.lineno:
            if isinstance(node, ast.JoinedStr) or isinstance(node.value, (str, bytes)):
                inside_string.update(range(node.lineno + 1, node.end_lineno + 1))
    return "".join(
        line if number in inside_string or not line.strip() else " " * column + line
        for number, line in enumerate(io.StringIO(text), 1)
    )


def _takes_self(node: ast.stmt) -> bool:
    if not isinstance(node, FUNCTIONS):
        return True
    decorated = any(isinstance(item, ast.Name) and item.id == "staticmethod" for item in node.decorator_list)
    return decorated or bool(node.args.posonlyargs or node.args.args or node.args.vararg)


def insert_definitions(source: str, after: str, code: str) -> tuple[str, dict[str, Any]]:
    """``source`` with ``code`` inserted, and where it went.

    After a function or method, the code becomes its next sibling. For a class, functions are added
    at the end of the class. Classes always go to the top level, after the enclosing class.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"the file is not valid Python (line {exc.lineno}: {exc.msg}); repair it with edit_file") from exc
    definitions = _definitions(tree.body)
    target = _find(definitions, after)
    text, added = _parse_code(code)
    if not added.body:
        raise ValueError("code must contain at least one function, method or class")
    other = next((node for node in added.body if not isinstance(node, DEFINITIONS)), None)
    if other is not None:
        line = text.splitlines()[other.lineno - 1].strip()
        raise ValueError(
            f"code must contain only whole functions, methods or classes, but it has: {line!r}. Leave that out. "
            "If the file needs a new import, add it with edit_file."
        )
    kinds = {isinstance(node, ast.ClassDef) for node in added.body}
    if len(kinds) > 1:
        raise ValueError("code has both functions and classes; insert them in separate calls")

    chain = (*target.parents, target.node) if isinstance(target.node, ast.ClassDef) else target.parents
    if kinds == {True}:
        parent, anchor = None, (chain[0] if chain else target.node)
    elif isinstance(target.node, ast.ClassDef):
        parent, anchor = target.node, target.node
    else:
        parent, anchor = (target.parents[-1] if target.parents else None), target.node

    names = [node.name for node in added.body if isinstance(node, DEFINITIONS)]
    if parent is not None and (bad := next((node for node in added.body if not _takes_self(node)), None)) is not None:
        raise ValueError(f"{bad.name} would be a method of {parent.name}, so it needs self as its first parameter")
    siblings = parent.body if parent is not None else tree.body
    taken = {node.name: node.lineno for node in siblings if isinstance(node, DEFINITIONS)}
    for index, name in enumerate(names):
        if name in taken:
            raise ValueError(
                f"{name} already exists at line {taken[name]}, and a second one would replace it. "
                "Use another name, or change the existing one with edit_file."
            )
        if name in names[:index]:
            raise ValueError(f"code defines {name} twice")

    column = parent.body[0].col_offset if parent is not None else 0
    gap = 1 if parent is not None else 2
    lines = list(io.StringIO(source))
    if not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    position = anchor.end_lineno or anchor.lineno
    block = _reindent(text, added, column)
    following = lines[position:]
    blank_after = next((count for count, line in enumerate(following) if line.strip()), len(following))
    trailing = "\n" * max(0, gap - blank_after) if any(line.strip() for line in following) else ""
    updated = "".join(lines[:position]) + "\n" * gap + block + trailing + "".join(following)
    try:
        compile(updated, "<updated file>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise ValueError(f"the result would not be valid Python (line {exc.lineno}: {exc.msg})") from exc
    start = position + gap + 1
    return updated, {
        "added": [f"{parent.name}.{name}" if parent is not None else name for name in names],
        "start_line": start,
        "end_line": start + block.count("\n") - 1,
        "location": f"inside class {parent.name}" if parent is not None else "top level of the file",
    }


def _is_main_block(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
    )


def split_imports(code: str) -> tuple[list[ast.Import | ast.ImportFrom], str]:
    """The top-level imports in ``code``, and the rest of it without them and without a ``__main__`` block."""
    text, tree = _parse_code(code)
    found = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    removed = [node for node in tree.body if node in found or _is_main_block(node)]
    if not removed:
        return [], code
    dropped = {line for node in removed for line in range(node.lineno, (node.end_lineno or node.lineno) + 1)}
    rest = "".join(line for number, line in enumerate(io.StringIO(text), 1) if number not in dropped)
    if not rest.strip():
        raise ValueError("code has no function, method or class; to add only an import, use edit_file")
    return found, rest


def _bound(alias: ast.alias, node: ast.Import | ast.ImportFrom) -> tuple[str, tuple[Any, ...]]:
    """The name an import defines, and what it refers to."""
    if isinstance(node, ast.ImportFrom):
        return alias.asname or alias.name, (node.level, node.module, alias.name)
    # `import a.b` defines `a`, and may be repeated for `a.c`.
    return (alias.asname, (0, alias.name, None)) if alias.asname else (alias.name, (0, alias.name, None))


def add_imports(source: str, nodes: list[ast.Import | ast.ImportFrom], root: Path) -> tuple[str, list[str]]:
    """``source`` with the imports it doesn't have yet added after its own, and those lines."""
    tree = ast.parse(source)
    existing = dict(
        _bound(alias, node) for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names
    )
    added: list[str] = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue  # Has to be the first statement, and changes how the whole file is read.
        missing = []
        for alias in node.names:
            name, target = _bound(alias, node)
            if existing.get(name, target) != target:
                raise ValueError(f"{name} is already imported from somewhere else in this file; use the existing one")
            if name not in existing:
                missing.append(alias)
                existing[name] = target
        for alias in missing:
            module = (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
            top = module.split(".", 1)[0]
            if getattr(node, "level", 0) or (root / top).is_dir() or (root / f"{top}.py").is_file():
                continue
            if importlib.util.find_spec(top) is None:
                hint = "; write tests with unittest, as in the rest of the project" if top == "pytest" else ""
                raise ValueError(f"the package {top} is not installed, so it cannot be imported{hint}")
        if missing:
            kept = ast.Import(missing) if isinstance(node, ast.Import) else ast.ImportFrom(node.module, missing, node.level)
            added.append(ast.unparse(kept))
    if not added:
        return source, []
    position = 0
    for index, node in enumerate(tree.body):
        docstring = index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if isinstance(node, (ast.Import, ast.ImportFrom)) or docstring:
            position = node.end_lineno or node.lineno
        elif isinstance(node, DEFINITIONS):
            break
    lines = list(io.StringIO(source))
    lines[position:position] = [line + "\n" for line in added]
    updated = "".join(lines)
    compile(updated, "<updated file>", "exec", dont_inherit=True)
    return updated, added
