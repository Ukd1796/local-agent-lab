"""Find imports that cannot work, by reading the workspace's files. Nothing is imported or run."""

from __future__ import annotations

import ast
import importlib.util
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

Import = ast.Import | ast.ImportFrom


@dataclass(frozen=True)
class ImportProblem:
    kind: str  # "package", "module" or "name"
    module: str
    name: str = ""


def _imports(tree: ast.AST) -> list[Import]:
    """Every import, except inside ``try``, where a missing name may be expected."""
    found: list[Import] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        elif not isinstance(node, ast.Try):
            found.extend(_imports(node))
    return found


def _targets(tree: ast.AST) -> Counter[tuple[str, str]]:
    """``(module, name)`` for each absolute import; the name is empty for ``import module``."""
    targets: Counter[tuple[str, str]] = Counter()
    for node in _imports(tree):
        if isinstance(node, ast.Import):
            targets.update((alias.name, "") for alias in node.names)
        elif not node.level and node.module and node.module != "__future__":
            targets.update((node.module, alias.name) for alias in node.names if alias.name != "*")
    return targets


def _module_path(module: str, roots: list[Path]) -> tuple[Path | None, bool]:
    """The module's file or folder in the workspace, and whether its top-level package is there."""
    parts = module.split(".")
    for root in roots:
        if not (root / parts[0]).is_dir() and not (root / f"{parts[0]}.py").is_file():
            continue
        target = root.joinpath(*parts)
        if (target / "__init__.py").is_file():
            return target / "__init__.py", True
        if target.with_name(target.name + ".py").is_file():
            return target.with_name(target.name + ".py"), True
        return (target if target.is_dir() else None), True
    return None, False


def _names(tree: ast.Module) -> set[str] | None:
    """Names a module defines at its top level, or None when that can't be told by reading it."""
    names: set[str] = set()
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        pending.extend(ast.iter_child_nodes(node))
    return None if "*" in names or "__getattr__" in names else names


def _problem(module: str, name: str, roots: list[Path]) -> ImportProblem | None:
    path, in_workspace = _module_path(module, roots)
    if not in_workspace:
        top = module.split(".", 1)[0]
        return None if importlib.util.find_spec(top) is not None else ImportProblem("package", top)
    if path is None:
        return ImportProblem("module", module)
    if not name:
        return None
    folder = path if path.is_dir() else path.parent if path.name == "__init__.py" else None
    if folder is not None and ((folder / name).is_dir() or (folder / f"{name}.py").is_file()):
        return None
    if path.is_dir():
        return ImportProblem("name", module, name)
    try:
        names = _names(ast.parse(path.read_text(encoding="utf-8")))
    except (OSError, SyntaxError, ValueError):
        return None
    return None if names is None or name in names else ImportProblem("name", module, name)


def new_import_problem(before: str | None, after: str, path: Path, root: Path) -> ImportProblem | None:
    """The first import that is in ``after`` but not in ``before`` and cannot work, if any."""
    try:
        new = _targets(ast.parse(after))
        if before:
            new -= _targets(ast.parse(before))
    except (SyntaxError, ValueError):
        return None  # The tool reports broken code.
    roots = list(dict.fromkeys([root, path.parent]))  # Test runners also add the test file's own folder.
    return next((found for module, name in new if (found := _problem(module, name, roots))), None)
