"""Scaffold registry and profiles: resolution, model auto-selection, settings and validation."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from local_agent_lab import profiles
from local_agent_lab.core.agent import Agent
from local_agent_lab.profiles import ProfileError
from local_agent_lab.scaffolds import (
    REGISTRY, ScaffoldError, ScaffoldSet, apply_changes, join_scaffolds_flag, parse_changes,
)
from local_agent_lab.tools import ToolDispatcher
from tests.test_tool_dispatch import FakeOllama, response, settings, tool_call

ADD_ONS = ("read_by_name", "reread_reminder")  # Known, but not part of full.
FULL = tuple(name for name in REGISTRY if name not in ADD_ONS)


class RecordingOllama(FakeOllama):
    """FakeOllama that snapshots each request at call time (the runtime mutates the list afterwards)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[dict[str, Any]] = []

    async def chat(self, messages, tools=None, *, think=True, format=None):
        self.requests.append({"kind": "chat", "think": think, "messages": copy.deepcopy(messages)})
        return await super().chat(messages, tools, think=think, format=format)

    async def stream_chat(self, messages, tools=None, *, think=True):
        self.requests.append({
            "kind": "stream_chat", "think": think,
            "tools": [getattr(tool, "name", tool) for tool in tools or []],
            "messages": copy.deepcopy(messages),
        })
        async for chunk in super().stream_chat(messages, tools, think=think):
            yield chunk


class RegistryTests(unittest.TestCase):
    def test_changes_add_remove_and_keep_canonical_order(self):
        self.assertEqual(apply_changes([], ["completion_check", "task_state"]), ["task_state", "completion_check"])
        self.assertEqual(apply_changes(["task_state"], []), [])  # an empty plain list means none
        self.assertEqual(
            apply_changes(["task_state", "research_state"], parse_changes("+edit_hints,-research_state")),
            ["task_state", "edit_hints"],
        )

    def test_a_removal_after_the_scaffolds_flag_is_not_read_as_a_flag(self):
        self.assertEqual(
            join_scaffolds_flag(["--profile", "full", "--scaffolds", "-research_state", "--no-think"]),
            ["--profile", "full", "--scaffolds=-research_state", "--no-think"],
        )

    def test_mixing_plain_and_signed_entries_is_rejected(self):
        with self.assertRaisesRegex(ScaffoldError, "not both"):
            apply_changes([], ["task_state", "-edit_hints"])

    def test_unknown_scaffold_lists_the_known_ones(self):
        with self.assertRaisesRegex(ScaffoldError, "Unknown scaffold.*nonexistent.*Known: task_state"):
            apply_changes([], ["nonexistent"])

    def test_missing_requirement_and_unknown_option_are_rejected(self):
        with self.assertRaisesRegex(ScaffoldError, "test_added_check requires task_state, completion_check"):
            ScaffoldSet.build(["test_added_check"])
        with self.assertRaisesRegex(ScaffoldError, "Unknown option.*max_nudge.*Known: max_nudges"):
            ScaffoldSet.build(["task_state", "completion_check"], {"completion_check": {"max_nudge": 3}})

    def test_options_reach_the_scaffold_and_provenance(self):
        built = ScaffoldSet.build(["task_state", "completion_check"], {"completion_check": {"max_nudges": 5}})
        self.assertEqual(built.get("completion_check").max_nudges, 5)
        self.assertEqual(built.describe()["scaffold_options"], {"completion_check": {"max_nudges": 5}})

    def test_every_registered_scaffold_has_a_name_and_summary(self):
        for name, scaffold in REGISTRY.items():
            self.assertEqual(scaffold.name, name)
            self.assertTrue(scaffold.summary)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.user_dir = Path(temp.name)

    def write(self, name: str, text: str) -> Path:
        path = self.user_dir / f"{name}.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def load(self):
        return profiles.load_profiles([profiles.BUILTIN_DIR, self.user_dir])

    def test_builtins(self):
        loaded = self.load()
        self.assertEqual(profiles.resolve("minimal", loaded).scaffolds, ())
        self.assertEqual(profiles.resolve("full", loaded).scaffolds, FULL)
        self.assertEqual(set(profiles.resolve("full_read", loaded).scaffolds) ^ set(FULL), {*ADD_ONS, "reading_strategy"})

    def test_extends_chain_merges_scaffolds_settings_and_options(self):
        self.write("base8b", 'extends = "full"\nscaffolds = ["-research_state"]\n[settings]\nnum_ctx = "16k"\nthink = false\n'
                             '[scaffold_options.completion_check]\nmax_nudges = 3\n')
        self.write("tuned", 'extends = "base8b"\nscaffolds = ["-workspace_inventory"]\n[settings]\nnum_ctx = "32k"\n')
        resolved = profiles.resolve("tuned", self.load())

        self.assertEqual(resolved.chain, ("tuned", "base8b", "full"))
        self.assertNotIn("research_state", resolved.scaffolds)
        self.assertNotIn("workspace_inventory", resolved.scaffolds)
        self.assertEqual(resolved.settings, {"num_ctx": 32_768, "think": False})
        self.assertEqual(resolved.scaffold_options, {"completion_check": {"max_nudges": 3}})
        applied = resolved.apply_settings(settings())
        self.assertEqual((applied.num_ctx, applied.ollama_think), (32_768, False))
        # Explicit command-line values win over the profile.
        self.assertEqual(resolved.apply_settings(settings(), num_ctx=8_192, ollama_think=None).num_ctx, 8_192)

    def test_model_patterns_select_a_profile_and_flags_override(self):
        self.write("qwen-small", 'extends = "full"\nmodels = ["qwen3:8b", "qwen3:4b*"]\n')
        loaded = self.load()
        self.assertEqual(profiles.select("qwen3:4b-q4", profiles=loaded).name, "qwen-small")
        self.assertEqual(profiles.select("qwen3:4b-q4", profiles=loaded).selected_by, "model:qwen3:4b-q4")
        self.assertEqual(profiles.select("llama3.1:8b", profiles=loaded).name, "minimal")
        self.assertEqual(profiles.select("qwen3:8b", "minimal", loaded).name, "minimal")

    def test_the_luna_profile_is_full_read_tests_and_only_for_luna(self):
        loaded = self.load()
        luna, base = profiles.select("openai:gpt-6-luna", profiles=loaded), profiles.resolve("full_read_tests", loaded)
        self.assertEqual(luna.name, "gpt_6_luna")
        self.assertEqual((luna.scaffolds, luna.scaffold_options), (base.scaffolds, base.scaffold_options))
        self.assertEqual(profiles.select("openai:gpt-6.1-terra", profiles=loaded).name, "minimal")

    def test_two_profiles_matching_one_model_is_an_error(self):
        self.write("a", 'models = ["qwen3:*"]\n')
        self.write("b", 'models = ["qwen3:8b"]\n')
        with self.assertRaisesRegex(ProfileError, "Several profiles match model 'qwen3:8b': a, b"):
            profiles.select("qwen3:8b", profiles=self.load())

    def test_invalid_profiles_are_reported_with_their_file(self):
        cases = {
            "cycle": ('extends = "cycle2"\n', 'extends = "cycle"\n'),
            "badkey": ('colour = "blue"\n', None),
            "badsetting": ('[settings]\nmax_tool_iterations = 99\n', None),
            "badscaffold": ('scaffolds = ["+nope"]\n', None),
            "needs": ('scaffolds = ["completion_check"]\n', None),
            "dup": ('name = "full"\n', None),
            "badprompt": ('[prompts]\n"completion_check.missing_files" = "x"\n', None),
        }
        expected = {
            "cycle": "extends cycle", "badkey": "unknown key", "badsetting": "between 1 and 20",
            "badscaffold": "Unknown scaffold", "needs": "requires task_state", "dup": "defined twice",
            "badprompt": "belongs to scaffold completion_check, which is not enabled",
        }
        for name, (text, partner) in cases.items():
            with self.subTest(name=name):
                for path in self.user_dir.glob("*.toml"):
                    path.unlink()
                self.write(name, text)
                if partner:
                    self.write(name + "2", partner)
                with self.assertRaisesRegex(ProfileError, expected[name]):
                    profiles.resolve(name, self.load())

    def test_starter_profile_loads_back_and_matches_its_model(self):
        self.write("mine", profiles.starter_profile("mine", "full", ["qwen3:14b"]))
        resolved = profiles.select("qwen3:14b", profiles=self.load())
        self.assertEqual((resolved.name, resolved.scaffolds), ("mine", FULL))

    def test_environment_folder_is_searched(self):
        self.write("from-env", 'extends = "minimal"\n')
        with patch.dict(os.environ, {"AGENT_LAB_PROFILES": str(self.user_dir)}):
            self.assertIn("from-env", profiles.load_profiles())

    def test_command_line_changes_and_fingerprint(self):
        full = profiles.resolve("full", self.load())
        changed = full.with_scaffold_changes(["-research_state"])
        self.assertNotIn("research_state", changed.scaffolds)
        self.assertNotEqual(full.to_dict()["fingerprint"], changed.to_dict()["fingerprint"])
        self.assertEqual(changed.build_scaffolds().describe()["profile"]["name"], "full -research_state")


class MinimalProfileTests(unittest.IsolatedAsyncioTestCase):
    async def test_minimal_profile_is_the_bare_harness(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "state.py").write_text("x = 1\n", encoding="utf-8")
        config = replace(settings(), workspace_root=root, max_tool_iterations=10)
        model = RecordingOllama([
            response(tool_calls=[tool_call("write_file", {"path": "state.py", "content": "def f(:\n"})]),
            response("Rewrote state.py."),
        ])
        minimal = profiles.resolve("minimal").build_scaffolds()
        agent = Agent(config, ToolDispatcher(config, workspace_access=True), model, minimal)

        result = await agent.ask("Rewrite state.py and add a test.")

        self.assertEqual(result.answer, "Rewrote state.py.")
        self.assertFalse([request for request in model.requests if request["kind"] == "chat"])  # no task-state call
        system = [m["content"] for request in model.requests for m in request["messages"] if m["role"] == "system"]
        self.assertEqual(set(system), {agent.system_prompt()})  # only the base prompt, every request
        for text in ("Task State", "find_function_or_method", "truncated"):
            self.assertNotIn(text, agent.system_prompt())
        self.assertEqual((root / "state.py").read_text(encoding="utf-8"), "def f(:\n")  # no guards
        kinds = {event.kind.value for event in result.trace.events}
        self.assertNotIn("completion_check", kinds)
        self.assertNotIn("state_updated", kinds)
        self.assertEqual(result.trace.run_context["harness"]["scaffolds"], [])


if __name__ == "__main__":
    unittest.main()
