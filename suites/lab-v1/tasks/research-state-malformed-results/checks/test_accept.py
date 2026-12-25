"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import json
import unittest

from local_agent_lab.scaffolds.research_state import ResearchStateManager

VALID = json.dumps({"results": [{"title": "kept", "url": "https://example.test/a", "snippet": "kept snippet"}]})


class MalformedSearchStatePayloads(unittest.TestCase):
    def test_non_list_results_are_ignored_and_candidates_kept(self):
        manager = ResearchStateManager()
        manager.record_search("valid", VALID)
        before = (list(manager.state.candidate_sources), list(manager.state.candidate_snippets))
        for payload in ('{"results": null}', '{"results": {}}', '{"results": "not-a-list"}', '{"results": 5}', "not-json"):
            manager.record_search("bad", payload)
        self.assertEqual((manager.state.candidate_sources, manager.state.candidate_snippets), before)

    def test_valid_lists_are_still_recorded(self):
        manager = ResearchStateManager()
        manager.record_search("bad", '{"results": null}')
        manager.record_search("valid", VALID)
        self.assertEqual([source["url"] for source in manager.state.candidate_sources], ["https://example.test/a"])

    def test_objective_change_still_clears(self):
        manager = ResearchStateManager()
        manager.set_objective("one")
        manager.record_search("valid", VALID)
        manager.set_objective("two")
        self.assertEqual(manager.state.candidate_sources, [])
