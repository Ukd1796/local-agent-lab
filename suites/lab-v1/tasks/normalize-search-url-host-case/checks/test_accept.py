"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import unittest
from unittest.mock import patch

from local_agent_lab.tools.dispatcher import _search


def titles(*urls):
    payload = {"results": [{"title": f"R{index}", "url": url} for index, url in enumerate(urls)]}
    with patch("local_agent_lab.tools.dispatcher.search_tavily", return_value=payload):
        return [item["title"] for item in _search("query", 5, None, None)["results"]]


class SearchUrlHostCase(unittest.TestCase):
    def test_scheme_and_host_case_deduplicate_keeping_the_first(self):
        self.assertEqual(titles("https://Example.COM/Path?Q=1", "HTTPS://example.com/Path?Q=1"), ["R0"])

    def test_path_and_query_case_stay_distinct(self):
        self.assertEqual(
            titles("https://example.com/Path?Q=1", "https://example.com/path?Q=1", "https://example.com/Path?q=1"),
            ["R0", "R1", "R2"],
        )

    def test_exact_duplicates_still_collapse(self):
        self.assertEqual(titles("https://example.com/a", "https://example.com/a"), ["R0"])
