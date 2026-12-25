"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import unittest
from unittest.mock import patch

from local_agent_lab.tools.dispatcher import _search


class MalformedUpstreamResults(unittest.TestCase):
    def search(self, payload):
        with patch("local_agent_lab.tools.dispatcher.search_tavily", return_value=payload):
            return _search("query", 5, None, None)

    def test_malformed_results_give_an_empty_list_and_a_warning(self):
        for malformed in (None, "not-a-list", {"item": 1}, 7):
            with self.subTest(results=malformed):
                result = self.search({"results": malformed})
                self.assertEqual(result["results"], [])
                self.assertTrue(result["warnings"])

    def test_valid_results_are_still_filtered(self):
        result = self.search({"results": [
            {"title": "A", "url": "https://example.test/a", "content": "text"},
            {"title": "", "url": "https://example.test/no-title"},
            "not a dict",
        ]})
        self.assertEqual([item["url"] for item in result["results"]], ["https://example.test/a"])
