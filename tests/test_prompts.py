"""The prompt library: file loading, anchors, overrides, profiles and the prompt CLI."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from local_agent_lab import profiles
from local_agent_lab.cli import main as cli_main
from local_agent_lab.prompts import PROMPTS_DIR, PromptError, PromptLibrary
from local_agent_lab.scaffolds import REGISTRY, ScaffoldError, ScaffoldSet
from local_agent_lab.scaffolds.reading_strategy import ReadingStrategyScaffold
from tests.test_tool_dispatch import Agent, FakeDispatcher, FakeOllama, response, settings

BASE = (PROMPTS_DIR / "base.toml").read_text(encoding="utf-8")


class PromptLibraryTests(unittest.TestCase):
    def library_dir(self, **files: str) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        (directory / "base.toml").write_text(BASE, encoding="utf-8")
        for owner, text in files.items():
            (directory / f"{owner}.toml").write_text(text, encoding="utf-8")
        return directory

    def test_every_prompt_file_is_owned_by_the_base_or_a_scaffold(self):
        owners = {path.stem for path in PROMPTS_DIR.glob("*.toml")}
        self.assertEqual(owners - set(REGISTRY), {"base"})

    def test_fragments_are_placed_by_anchor_not_number(self):
        full = PromptLibrary(list(REGISTRY))
        self.assertEqual([fragment.id for fragment in full.fragment_order() if fragment.section == "workspace"], [
            "base.system.locate_files", "read_by_name.system.reading", "reading_strategy.system.focused_reads", "task_state.system.targets",
            "reading_strategy.system.truncation", "base.system.tool_failures",
        ])
        # Without the anchor's owner, a fragment still lands in its section.
        only = PromptLibrary(["reading_strategy"])
        self.assertIn("Workspace work:\n- Inventory", only.system_prompt())

    def test_bad_files_are_rejected(self):
        cases = {
            "missing anchor": ('[system.x]\nsection = "workspace"\nafter = "base.system.nope"\ntext = "- x"\n', "not a system-prompt"),
            "other section": ('[system.x]\nsection = "workspace"\nafter = "base.system.approvals"\ntext = "- x"\n', "another section"),
            "bad section": ('[system.x]\nsection = "nowhere"\ntext = "- x"\n', "unknown section"),
            "bad placeholder": ('[text]\nx = "costs $5"\n', "Invalid placeholder"),
            "unknown table": ('[extras]\nx = "y"\n', "unexpected key"),
        }
        for label, (text, message) in cases.items():
            with self.subTest(label), self.assertRaisesRegex(PromptError, message):
                PromptLibrary(["task_state"], directory=self.library_dir(task_state=text))

    def test_overrides_are_checked(self):
        cases = {
            "unknown id": ({"base.nope": "x"}, [], "Unknown prompt"),
            "disabled owner": ({"completion_check.missing_files": "x"}, ["task_state"], "not enabled"),
            "new placeholder": ({"completion_check.missing_files": "$files and $paths"},
                                ["task_state", "completion_check"], r"unknown placeholder\(s\) \$paths; available: \$files"),
        }
        for label, (overrides, enabled, message) in cases.items():
            with self.subTest(label), self.assertRaisesRegex(PromptError, message):
                PromptLibrary(enabled, overrides)

    def test_override_text_is_filled_in_and_may_drop_placeholders(self):
        library = PromptLibrary(["task_state", "completion_check"], {
            "completion_check.missing_files": "Edit $files now. Price: $$0.",
        })
        self.assertEqual(library.text("completion_check.missing_files", files="a.py"), "Edit a.py now. Price: $0.")
        self.assertEqual(PromptLibrary([], {"base.tool_limit": "Stop."}).text("base.tool_limit"), "Stop.")

    def test_scaffold_set_reports_override_errors_as_scaffold_errors(self):
        with self.assertRaisesRegex(ScaffoldError, "not enabled"):
            ScaffoldSet.build([], prompts={"edit_hints.no_similar": "x"})


class PromptBehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def test_profile_overrides_reach_the_model(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        Path(temp.name, "terse.toml").write_text(
            'extends = "full"\n[prompts]\n"base.system.approvals" = "- Approvals: act on yes."\n'
            '"base.tool_limit" = "Limit reached. Answer."\n', encoding="utf-8",
        )
        resolved = profiles.resolve("terse", profiles.load_profiles([profiles.BUILTIN_DIR, Path(temp.name)]))
        self.assertEqual(sorted(resolved.prompts), ["base.system.approvals", "base.tool_limit"])
        self.assertNotEqual(resolved.to_dict()["fingerprint"], profiles.resolve("full").to_dict()["fingerprint"])

        model = FakeOllama([response("Hello.")], task_updates=[
            {"decision": "start", "objective_update": "Greet.", "current_subtask": "Greet.", "constraints": [], "confidence": 1},
        ])
        agent = Agent(settings(), FakeDispatcher(), model, resolved.build_scaffolds())
        await agent.ask("Say hello.")

        system = model.calls[0]["messages"][0]["content"]
        self.assertIn("- Approvals: act on yes.", system)
        self.assertNotIn("Resolve short approvals", system)

    async def test_reading_strategy_prompt_and_follow_ups_are_separate_options(self):
        quiet = ScaffoldSet.build(["reading_strategy"], {"reading_strategy": {"prompt": False}})
        self.assertNotIn("unrestricted read", quiet.system_prompt())
        self.assertIn("unrestricted read", ScaffoldSet.build(["reading_strategy"]).system_prompt())
        self.assertFalse(ReadingStrategyScaffold(follow_ups=False).follow_ups)


class PromptCommandTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli_main(list(argv))
        return output.getvalue()

    def test_list_show_and_diff(self):
        listing = self.run_cli("prompt", "list", "--profile", "full")
        self.assertIn("completion_check.missing_files  ($files)", listing)
        shown = self.run_cli("prompt", "show", "--profile", "full")
        self.assertIn("[task_state.system.targets]\n- Follow the", shown)
        self.assertIn("## completion_check.missing_files", shown)
        self.assertEqual(self.run_cli("prompt", "show", "--id", "base.tool_limit").strip(),
                         PromptLibrary().raw("base.tool_limit"))
        self.assertIn("The prompt text is identical.", self.run_cli("prompt", "diff", "full", "full"))
        diff = self.run_cli("prompt", "diff", "minimal", "full")
        self.assertIn("full: completion_check.missing_files", diff)
        self.assertIn("(not sent)", diff)


if __name__ == "__main__":
    unittest.main()
