from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from local_agent_lab import provenance
from local_agent_lab.scaffolds import REGISTRY, ScaffoldSet
from tests.test_tool_dispatch import Agent, FakeDispatcher, FakeOllama, response, settings


class ProvenanceTests(unittest.IsolatedAsyncioTestCase):
    def test_source_hash_changes_with_code_but_not_with_bytecode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "agent.py").write_text("x = 1\n", encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "cached.py").write_text("ignored\n", encoding="utf-8")
            original = provenance.source_sha256(root)

            (root / "__pycache__" / "cached.py").write_text("still ignored\n", encoding="utf-8")
            self.assertEqual(provenance.source_sha256(root), original)

            (root / "agent.py").write_text("x = 2\n", encoding="utf-8")
            self.assertNotEqual(provenance.source_sha256(root), original)

    def test_fingerprint_is_stable_and_key_order_independent(self):
        self.assertEqual(provenance.fingerprint({"a": 1, "b": [2]}), provenance.fingerprint({"b": [2], "a": 1}))
        self.assertNotEqual(provenance.fingerprint("prompt v1"), provenance.fingerprint("prompt v2"))

    def test_code_provenance_describes_this_checkout(self):
        code = provenance.code_provenance()

        self.assertEqual(len(code["source_sha256"]), 64)
        self.assertEqual(code["source_sha256"], provenance.source_sha256())
        if not (provenance.PROJECT_ROOT / ".git").exists():
            # Experiment workspaces are `git archive` snapshots with no .git: git fields are simply empty.
            self.assertFalse(code["git_commit"])
            return
        self.assertRegex(code["git_commit"] or "", r"^[0-9a-f]{40}$")
        self.assertIsInstance(code["git_dirty"], bool)
        # Paths are repository-relative and intact: a stripped status line would cut the first
        # character of the first path, so its top-level folder or file would not exist.
        committed = set(subprocess.run(
            ["git", "-C", str(provenance.PROJECT_ROOT), "ls-tree", "--name-only", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.split())
        for path in code["git_dirty_files"]:
            top_level = path.split(" -> ")[-1].strip('"').split("/")[0]
            # Present now, or a deleted entry that exists in HEAD.
            self.assertTrue((provenance.PROJECT_ROOT / top_level).exists() or top_level in committed, path)

    async def test_each_trace_records_run_context(self):
        model = FakeOllama([response("Hello.")])
        model.model_digest = "sha256:abc"
        agent = Agent(settings(), FakeDispatcher(), model)
        agent.harness_options = {"variant": "task-state-refresh"}

        result = await agent.ask("Say hello.")

        context = result.trace.to_dict()["run_context"]
        json.dumps(context)
        self.assertEqual(context["code"], provenance.code_provenance())
        self.assertEqual(context["model"], {"name": "fake-model", "digest": "sha256:abc"})
        self.assertEqual(context["harness"]["variant"], "task-state-refresh")
        self.assertEqual(context["harness"]["profile"]["name"], "full")
        self.assertEqual(context["harness"]["scaffolds"], agent.scaffolds.names)
        self.assertEqual(len(context["harness"]["scaffolds_fingerprint"]), 16)
        self.assertEqual(context["settings"]["ollama_model"], "qwen3:8b")
        self.assertIsInstance(context["settings"]["workspace_root"], str)
        self.assertIn("system_prompt", context["prompt_fingerprints"])
        self.assertIn("task_state.update_system", context["prompt_fingerprints"])
        self.assertIn("task_state.schema", context["prompt_fingerprints"])
        self.assertEqual(context["harness"]["prompt_overrides"], [])
        self.assertEqual(context["tools"]["names"], [tool.name for tool in agent.dispatcher.list_tools()])

    async def test_prompt_override_changes_only_its_fingerprints(self):
        before = Agent(settings(), FakeDispatcher(), FakeOllama([])).run_context()
        changed = ScaffoldSet.build(list(REGISTRY), prompts={"base.system.approvals": "- Extra rule."})
        after = Agent(settings(), FakeDispatcher(), FakeOllama([]), changed).run_context()

        old, new = before["prompt_fingerprints"], after["prompt_fingerprints"]
        self.assertEqual({key for key in old if old[key] != new[key]}, {"system_prompt", "base.system.approvals"})
        self.assertEqual(after["harness"]["prompt_overrides"], ["base.system.approvals"])


if __name__ == "__main__":
    unittest.main()
