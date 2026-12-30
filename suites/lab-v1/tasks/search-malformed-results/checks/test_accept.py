"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import unittest
from unittest.mock import patch

from local_agent_lab.tools.dispatcher import _search


class MalformedUpstreamResults(unittest.TestCase):
    def search(self, payload, domain=None):
        with patch("local_agent_lab.tools.dispatcher.search_tavily", return_value=payload):
            return _search("query", 5, domain, None)

    def test_null_results_give_an_empty_list_and_a_warning(self):
        result = self.search({"results": None})  # The instruction names only null.
        self.assertEqual(result["results"], [])
        self.assertTrue(result["warnings"])

    def test_null_results_from_the_retry_without_the_domain(self):
        result = self.search({"results": None}, domain="example.test")
        self.assertEqual(result["results"], [])
        self.assertTrue(result["warnings"])

    def test_valid_results_are_still_filtered(self):
        result = self.search({"results": [
            {"title": "A", "url": "https://example.test/a", "content": "text"},
            {"title": "", "url": "https://example.test/no-title"},
            "not a dict",
        ]})
        self.assertEqual([item["url"] for item in result["results"]], ["https://example.test/a"])
