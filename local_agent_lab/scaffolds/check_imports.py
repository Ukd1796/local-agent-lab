"""check_imports: refuse an edit that adds an import which cannot work."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..tools.import_check import ImportProblem, new_import_problem
from ..tools.insert_code import _parse_code
from .base import Scaffold, ToolCall, TurnContext


class CheckImportsScaffold(Scaffold):
    name = "check_imports"
    summary = (
        "Refuses an edit that adds an import of a package that isn't installed, or of a module or name that doesn't "
        "exist in the workspace, and says where the name is defined. Files are read, never imported."
    )

    def uses_system_prompt(self) -> bool:
        return False

    async def before_tool(self, ctx: TurnContext, call: ToolCall) -> str | None:
        arguments = call.arguments
        filesystem = getattr(ctx.tools, "filesystem", None)
        if filesystem is None or not ctx.workspace_access or not isinstance(arguments, dict):
            return None
        path = str(arguments.get("path", ""))
        if not path.endswith(".py"):
            return None
        try:
            before = filesystem.existing_text(path)
        except (ValueError, OSError):
            return None
        after = self._after(call.name, arguments, before)
        if after is None:
            return None
        root = ctx.workspace_root.resolve()
        problem = new_import_problem(before, after, root / path, root)
        if problem is None:
            return None
        message = ctx.prompts.text(
            f"check_imports.{problem.kind}", module=problem.module, name=problem.name,
            hint=self._hint(ctx, filesystem, problem),
        )
        return json.dumps({"error": f"{call.name} failed: ValueError: {message}"}, ensure_ascii=False)

    @staticmethod
    def _after(tool: str, arguments: dict[str, Any], before: str | None) -> str | None:
        """Code to look for new imports in: the changed file, or only the new code for insert_code."""
        if tool == "write_file":
            return arguments["content"] if isinstance(arguments.get("content"), str) else None
        if tool == "insert_code" and isinstance(arguments.get("code"), str):
            try:
                return _parse_code(arguments["code"])[0]
            except ValueError:
                return None
        if tool == "edit_file" and before is not None:
            old, new = arguments.get("old_text"), arguments.get("new_text")
            if isinstance(old, str) and old and isinstance(new, str) and before.count(old) == 1:
                return before.replace(old, new, 1)
        return None

    @staticmethod
    def _hint(ctx: TurnContext, filesystem: Any, problem: ImportProblem) -> str:
        if problem.kind == "package":
            return ctx.prompts.text("check_imports.unittest") if problem.module == "pytest" else ""
        name = problem.name or problem.module.rsplit(".", 1)[-1]
        files = [
            Path(match["path"]).as_posix() for keyword in ("class", "def")
            for match in filesystem.search_files({"query": f"{keyword} {name}", "pattern": "*.py", "limit": 20})["matches"]
            if match["text"].strip().removeprefix("async ").startswith((f"{keyword} {name}(", f"{keyword} {name}:"))
        ]
        files = list(dict.fromkeys(files))[:3]
        return ctx.prompts.text("check_imports.defined_in", name=name, files=" and ".join(files)) if files else ""
