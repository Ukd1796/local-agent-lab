"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import json
import unittest
from dataclasses import asdict

from local_agent_lab.scaffolds.research_state import ResearchStateManager

SMALL = 100  # "A small fixed cap" gives no number: accept any round figure up to this.


class ResearchStateCap(unittest.TestCase):
    def fill(self, manager, count=300):
        for index in range(count):
            manager.record_search(f"q{index}", json.dumps({"results": [
                {"title": f"T{index}", "url": f"https://example.test/{index}", "snippet": f"snippet {index}"},
                {"title": f"T{index}", "url": f"https://example.test/{index}", "snippet": f"second {index}"},
            ]}))

    def test_sources_and_snippets_stay_bounded(self):
        manager = ResearchStateManager()
        self.fill(manager)
        self.assertGreater(len(manager.state.candidate_sources), 0)
        self.assertLessEqual(len(manager.state.candidate_sources), SMALL)
        self.assertLessEqual(len(manager.state.candidate_snippets), 2 * SMALL)

    def test_snippets_only_reference_kept_sources(self):
        manager = ResearchStateManager()
        self.fill(manager)
        urls = {source["url"] for source in manager.state.candidate_sources}
        self.assertTrue(all(snippet["source"] in urls for snippet in manager.state.candidate_snippets))

    def test_references_stay_consistent_when_some_results_have_no_snippet(self):
        manager = ResearchStateManager()
        for index in range(300):
            text = "" if index % 3 == 0 else f"snippet {index}"
            manager.record_search("q", json.dumps({"results": [
                {"title": f"T{index}", "url": f"https://example.test/{index}", "snippet": text},
            ]}))
        urls = {source["url"] for source in manager.state.candidate_sources}
        orphans = [item["source"] for item in manager.state.candidate_snippets if item["source"] not in urls]
        self.assertEqual(orphans, [], "snippets whose source was trimmed away")

    def test_deduplication_serialization_and_reset(self):
        manager = ResearchStateManager()
        manager.set_objective("one")
        same = json.dumps({"results": [{"title": "A", "url": "https://example.test/a", "snippet": "s"}]})
        manager.record_search("q", same)
        manager.record_search("q", same)
        self.assertEqual(len(manager.state.candidate_sources), 1)
        self.assertEqual(len(manager.state.candidate_snippets), 1)
        self.fill(manager)
        json.dumps(asdict(manager.state))
        manager.set_objective("two")
        self.assertEqual((manager.state.candidate_sources, manager.state.candidate_snippets), ([], []))
