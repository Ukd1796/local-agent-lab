"""Task suites: where experiment tasks come from (see base.py for the interface).

Suites are found like profiles: ``suites/<name>/suite.toml`` in the project, plus folders named in
``AGENT_LAB_SUITES`` (separated by the OS path separator). A suite's ``kind`` selects its adapter;
only ``folder`` exists so far. An adapter for an existing benchmark would add a kind here.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from ..config import AGENT_DIR
from .base import CheckOutcome, Suite, SuiteError, SuiteScore, SuiteTask, ValidationIssue
from .folder import FolderSuite

PROJECT_DIR = AGENT_DIR / "suites"
DEFAULT_SUITE = "lab-v1"
KINDS: dict[str, type[Suite]] = {"folder": FolderSuite}

__all__ = [
    "DEFAULT_SUITE", "KINDS", "CheckOutcome", "FolderSuite", "Suite", "SuiteError", "SuiteScore", "SuiteTask",
    "ValidationIssue", "find_suites", "load_suite",
]


def suite_dirs() -> list[Path]:
    extra = [Path(item).expanduser() for item in os.environ.get("AGENT_LAB_SUITES", "").split(os.pathsep) if item]
    return [PROJECT_DIR, *extra]


def find_suites(dirs: list[Path] | None = None) -> dict[str, Path]:
    """Suite name -> folder, for every suite.toml in the suite folders."""
    found: dict[str, Path] = {}
    for directory in dirs if dirs is not None else suite_dirs():
        for path in sorted(directory.glob("*/suite.toml")) if directory.is_dir() else []:
            try:
                with path.open("rb") as handle:
                    name = str(tomllib.load(handle).get("name", path.parent.name))
            except (OSError, tomllib.TOMLDecodeError) as exc:
                raise SuiteError(f"{path}: {exc}") from None
            if name in found:
                raise SuiteError(f"Suite {name!r} is defined twice: {found[name]} and {path.parent}")
            found[name] = path.parent
    return found


def load_suite(name_or_path: str | Path | None = None, dirs: list[Path] | None = None) -> Suite:
    """A suite by name (from the suite folders) or by the path of its folder."""
    value = str(name_or_path or DEFAULT_SUITE)
    candidate = Path(value).expanduser()
    if (candidate / "suite.toml").is_file():
        root = candidate
    else:
        suites = find_suites(dirs)
        if value not in suites:
            raise SuiteError(f"Unknown suite {value!r}. Known: {', '.join(sorted(suites)) or 'none'}")
        root = suites[value]
    with (root / "suite.toml").open("rb") as handle:
        kind = str(tomllib.load(handle).get("kind", "folder"))
    if kind not in KINDS:
        raise SuiteError(f"{root / 'suite.toml'}: unknown kind {kind!r}. Known: {', '.join(KINDS)}")
    return KINDS[kind](root)
