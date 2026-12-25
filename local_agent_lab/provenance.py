"""Identify the agent code, prompts and settings a trace was produced with.

Two runs at the same git commit can execute different code (uncommitted edits,
an applied stash). ``source_sha256`` hashes the package source on disk, so it
distinguishes such variants; the git fields make them human-readable.

Code provenance is computed once per process, at the first call, so it reflects
the source that was loaded rather than later edits to the files.
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, is_dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
MAX_DIRTY_FILES = 50


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value: Any) -> str:
    """Short, stable hash of a string or JSON-compatible value."""
    data = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return _sha256(data.encode("utf-8"))[:16]


def _git(*args: str, strip: bool = True) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() if strip else result.stdout


def source_sha256(root: Path = PACKAGE_ROOT) -> str:
    """Hash every Python source file under ``root``, including its relative path."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


@functools.lru_cache(maxsize=1)
def code_provenance() -> dict[str, Any]:
    """Git state of the agent project plus a hash of the loaded package source."""
    commit = _git("rev-parse", "HEAD")
    # Porcelain lines are "XY path"; X may be a space, so the output must not be stripped.
    status = _git("status", "--porcelain", "--untracked-files=all", "--", ".", strip=False)
    dirty_files = [line[3:] for line in status.splitlines() if len(line) > 3] if status else []
    diff = _git("diff", "HEAD", "--", ".") if commit else None
    return {
        "git_commit": commit,
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(dirty_files) if status is not None else None,
        "git_dirty_files": dirty_files[:MAX_DIRTY_FILES],
        "git_dirty_files_truncated": len(dirty_files) > MAX_DIRTY_FILES,
        # Changes to tracked files only; untracked files are covered by source_sha256.
        "git_diff_sha256": _sha256(diff.encode("utf-8"))[:16] if diff else None,
        "source_sha256": source_sha256(),
    }


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _command_output(*command: str) -> str | None:
    try:
        result = subprocess.run(list(command), capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def hardware() -> dict[str, Any]:
    """GPUs (NVIDIA) or chip (macOS) of the machine running the lab, which may not be Ollama's."""
    gpus = _command_output("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    chip = _command_output("sysctl", "-n", "machdep.cpu.brand_string") if platform.system() == "Darwin" else None
    return {"gpus": gpus.splitlines() if gpus else [], "chip": chip, "platform": platform.platform()}


def settings_summary(settings: Any) -> dict[str, Any]:
    """JSON-friendly copy of run settings (Settings holds no credentials)."""
    if not is_dataclass(settings):
        return {}
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(settings).items()}


def run_context(
    *,
    settings: Any,
    model: Any,
    tool_definitions: list[Any],
    prompts: dict[str, Any],
    harness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything needed to tell apart two runs of the same task."""
    tools = [
        {"name": item.name, "description": item.description, "parameters": item.parameters}
        for item in tool_definitions
    ]
    return {
        "code": code_provenance(),
        "model": {
            "name": getattr(model, "model_name", type(model).__name__),
            "digest": getattr(model, "model_digest", None),
            **getattr(model, "model_details", {}),
        },
        "settings": settings_summary(settings),
        "prompt_fingerprints": {name: fingerprint(value) for name, value in prompts.items()},
        "tools": {"names": [item["name"] for item in tools], "fingerprint": fingerprint(tools)},
        "harness": dict(harness or {}),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "ollama_client": _package_version("ollama"),
        },
    }
