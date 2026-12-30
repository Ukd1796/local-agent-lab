"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from local_agent_lab.config import Settings
from local_agent_lab.tools import ToolDispatcher


def parsed(result):
    payload = json.loads(result)
    return payload


class ReadJsonTool(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "object.json").write_text('{"a": [1, {"b": null}]}', encoding="utf-8")
        (self.root / "array.json").write_text("[1, 2, 3]", encoding="utf-8")
        (self.root / "scalar.json").write_text('"text"', encoding="utf-8")
        (self.root / "bad.json").write_text("{not json", encoding="utf-8")
        (self.root / ".env").write_text('{"SECRET": "x"}', encoding="utf-8")
        self.settings = Settings(
            workspace_root=self.root, ollama_model="m", ollama_host="http://localhost:11434",
            timezone="UTC", max_tool_iterations=4, max_history_turns=6, max_context_chars=48000,
            max_tool_result_chars=12000, verbose=False,
        )

    def call(self, path, access=True):
        tools = ToolDispatcher(self.settings, workspace_access=access)
        return parsed(asyncio.run(tools.dispatch("read_json", {"path": path})))

    def test_registered_with_a_path_argument(self):
        tool = next((t for t in ToolDispatcher(self.settings, workspace_access=True).list_tools() if t.name == "read_json"), None)
        self.assertIsNotNone(tool, "read_json is not registered")
        self.assertIn("path", tool.parameters["properties"])

    def test_existing_tools_are_still_registered(self):
        names = {tool.name for tool in ToolDispatcher(self.settings, workspace_access=True).list_tools()}
        existing = {"calculator", "edit_file", "find_function_or_method", "get_current_time", "list_files",
                    "read_file", "search_files", "web_search", "write_file"}
        self.assertEqual(existing - names, set(), "existing tools were lost")

    def test_returns_parsed_values(self):
        for path, value in (("object.json", {"a": [1, {"b": None}]}), ("array.json", [1, 2, 3]), ("scalar.json", "text")):
            with self.subTest(path=path):
                result = self.call(path)
                # The value itself, or a field of a result object, as read_file returns its content.
                fields = list(result.values()) if isinstance(result, dict) else []
                self.assertTrue(result == value or value in fields, result)

    def test_errors_are_structured(self):
        for path in ("bad.json", "missing.json", "../outside.json", ".env"):
            with self.subTest(path=path):
                result = self.call(path)
                self.assertIsInstance(result, dict)
                self.assertIn("error", result)

    def test_denied_without_workspace_access(self):
        self.assertIn("error", self.call("object.json", access=False))
