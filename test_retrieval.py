import unittest
from retrieval import BM25


class SearchTests(unittest.TestCase):
    def test_pages(self):
        index = BM25(["", "cost", "cost", "revenue revenue"])
        self.assertEqual([p for p, _ in index.search("COST")], [1, 2])
        self.assertEqual(index.search("missing"), [])
        self.assertEqual(index.search("revenue")[0][0], 3)
        with self.assertRaises(ValueError):
            BM25([""])

    def test_query_policy(self):
        from queries import rewrite
        self.assertEqual(rewrite("Why sales?", "focus"), "Why sales?")
        self.assertEqual(rewrite("Quick ratio?", "raw"), "Quick ratio?")
        self.assertIn("receivables", rewrite("Quick ratio?", "focus"))
