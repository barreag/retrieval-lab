import unittest

from queries import clean_query, decompose_query
from structured import (
    FieldBM25,
    extract_header,
    norm_token,
    normalize_text,
    rrf,
    search_decomposed,
    search_dual,
    tokens_with_bigrams,
)


class StructuredTests(unittest.TestCase):
    def test_normalize_text(self):
        self.assertEqual(normalize_text("inven-\ntories and Cash Flow s"), "inventories and Cash Flows")
        self.assertEqual(normalize_text("Consolidated Balance Sheet s"), "Consolidated Balance Sheets")

    def test_extract_header_anchored(self):
        page = (
            "Table of Contents\n"
            "59\n"
            "3M Company\n"
            "Consolidated Statement of Cash Flows\n"
            "Years ended December 31\n"
            "Operating activities\n"
            "Investing activities\n"
            "body line 1\nbody line 2\nbody line 3\nbody line 4\nbody line 5\nbody line 6\n"
            "Refer to Consolidated Balance Sheets for additional detail.\n"
            "Note 7. Debt\n"
        )
        header = extract_header(page)
        self.assertNotIn("Table of Contents", header)
        self.assertNotIn("\n59\n", header)
        self.assertIn("Consolidated Statement of Cash Flows", header)
        self.assertIn("Note 7. Debt", header)
        self.assertNotIn("Refer to Consolidated Balance Sheets", header)

    def test_clean_and_decompose_query(self):
        q1 = (
            "What drove gross margin change as of FY2022 for JnJ? "
            "If gross margin is not a useful metric for a company like this, then please state that and explain why."
        )
        c1 = clean_query(q1)
        self.assertNotIn("useful", c1)
        self.assertIn("gross margin", c1)

        q2 = "Has Verizon increased its debt on balance sheet between 2022 and the 2021 fiscal period?"
        cleaned, enriched, stmts = decompose_query(q2)
        self.assertIn("debt", cleaned)
        self.assertIn("long term debt", enriched)
        self.assertEqual(len(stmts), 1)
        self.assertIn("consolidated balance sheets", stmts[0])

        q3 = "We want to calculate a financial metric. What is the FY2019 cash conversion cycle (CCC)?"
        _, _, stmts3 = decompose_query(q3)
        self.assertEqual(len(stmts3), 2)
        self.assertTrue(any("cost of sales" in s for s in stmts3))
        self.assertTrue(any("accounts receivable" in s for s in stmts3))

        self.assertEqual(clean_query("the and of"), "the and of")
        self.assertEqual(decompose_query("Who is the CEO?")[2], [])

    def test_weighted_rrf(self):
        # Sharp k=12: single rank #1 (1/13) beats two rank #18 hits (2/30).
        r1 = [(99, 1.0)] + [(100 + i, 0.5) for i in range(16)] + [(7, 0.1)]
        r2 = [(200 + i, 0.5) for i in range(17)] + [(7, 0.1)]
        self.assertEqual(rrf(r1, r2, k=1, constant=12)[0][0], 99)

        weighted = rrf([(1, 1.0)], [(2, 1.0)], k=2, constant=10, weights=(1.0, 0.4))
        self.assertEqual([p for p, _ in weighted], [1, 2])
        self.assertAlmostEqual(weighted[0][1], 1.0 / 11)
        self.assertAlmostEqual(weighted[1][1], 0.4 / 11)
        self.assertEqual(rrf([(1, 1.0), (1, 0.5)], [(2, 1.0)], k=2, constant=0, weights=(1.0, 0.0)), [(1, 1.0)])
        self.assertEqual(rrf([(1, 1.0)], k=0, constant=12), [])
        with self.assertRaises(ValueError):
            rrf([(1, 1.0)], weights=(1.0, 2.0))
        with self.assertRaises(ValueError):
            rrf([(1, 1.0)], weights=(-1.0,))
        with self.assertRaises(ValueError):
            rrf([], constant=-1)

    def test_tokens_and_field_bm25(self):
        self.assertEqual(norm_token("statements"), "statement")
        self.assertEqual(norm_token("liabilities"), "liability")
        self.assertEqual(norm_token("loss"), "loss")
        toks = tokens_with_bigrams("Statement of Cash Flows; Balance Sheet")
        self.assertIn("statement_cash", toks)
        self.assertIn("cash_flow", toks)
        self.assertNotIn("flow_balance", toks)

        pages = [
            "Discussion prose.\n" * 6 + "See the consolidated statement of cash flows for details.",
            "Table of Contents\n12\nConsolidated Statements of Cash Flow s\nOperating activities\nPurchases of property, plant and equipment\n",
            "Unrelated appendix text about office leases.",
        ]
        index = FieldBM25(pages)
        res = search_decomposed(index, "What was FY2018 capital expenditure?")
        self.assertEqual(res[0][0], 1)

        dual = search_dual(index, "Unrelated appendix text about office leases?")
        self.assertEqual(dual[0][0], 2)

        self.assertEqual(index.search("", k=5), [])
        self.assertEqual(index.search("cash", k=0), [])
        with self.assertRaises(ValueError):
            FieldBM25(["   ", ""])


if __name__ == "__main__":
    unittest.main()
