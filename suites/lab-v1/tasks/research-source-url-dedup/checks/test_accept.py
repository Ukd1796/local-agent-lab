"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import json
import unittest

from local_agent_lab.scaffolds.research_state import ResearchStateManager


def results(*items):
    return json.dumps({"results": list(items)})


class SourceUrlWhitespace(unittest.TestCase):
    def test_whitespace_variants_are_one_trimmed_source(self):
        manager = ResearchStateManager()
        manager.record_search("q", results({"title": "First", "url": "  https://example.test/a\t", "snippet": "same"}))
        manager.record_search("q", results({"title": "First", "url": "https://example.test/a", "snippet": "same"}))
        manager.record_search("q", results({"title": "First", "url": " https://example.test/a ", "snippet": "same"}))
        self.assertEqual([source["url"] for source in manager.state.candidate_sources], ["https://example.test/a"])
        self.assertEqual([snippet["source"] for snippet in manager.state.candidate_snippets], ["https://example.test/a"])

    def test_the_first_result_is_kept(self):
        manager = ResearchStateManager()
        manager.record_search("q", results({"title": "First", "url": " https://example.test/a", "snippet": "one"}))
        manager.record_search("q", results({"title": "Second", "url": "https://example.test/a ", "snippet": "one"}))
        # Another title may be stored as a second source, as before, but it must not replace the first one.
        self.assertEqual(manager.state.candidate_sources[0], {"title": "First", "url": "https://example.test/a"})

    def test_distinct_urls_stay_distinct_and_reset_still_works(self):
        manager = ResearchStateManager()
        manager.set_objective("one")
        manager.record_search("q", results({"title": "A", "url": "https://example.test/a"}, {"title": "B", "url": "https://example.test/b"}))
        self.assertEqual(len(manager.state.candidate_sources), 2)
        manager.set_objective("two")
        self.assertEqual(manager.state.candidate_sources, [])
        # A URL seen under the old objective is new again under this one.
        manager.record_search("q", results({"title": "A", "url": "https://example.test/a"}))
        self.assertEqual([source["url"] for source in manager.state.candidate_sources], ["https://example.test/a"])
