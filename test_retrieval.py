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
