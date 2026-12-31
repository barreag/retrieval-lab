import unittest

from router import (
    T1_WEIGHTS,
    compute_risk,
    extract_signals,
    route_decision,
    route_filing,
    route_query,
    search_slot_reserved,
)
from structured import FieldBM25, search_decomposed


class RouterTests(unittest.TestCase):
    def test_slot_reserved_multi_statement(self):
        pages = [
            "Consolidated Balance Sheets\nCurrent assets\nInventories\nTotal assets\n" * 3,
            "Consolidated Balance Sheets\nSupplemental inventories schedule\nCurrent assets\n" * 2,
            "Consolidated Balance Sheets\nInventories footnote details\nCurrent assets\n" * 2,
            "Consolidated Balance Sheets\nInventories aging\nCurrent assets\n" * 2,
            "Consolidated Balance Sheets\nInventory reserve rollforward\nCurrent assets\n" * 2,
            "Consolidated Balance Sheets\nRaw materials inventory\nCurrent assets\n" * 2,
            "Consolidated Statements of Earnings\nNet sales\nCost of sales\nGross profit\n",
        ]
        index = FieldBM25(pages)
        q = "What is the FY2022 inventory turnover ratio?"
        res = [p for p, _ in search_slot_reserved(index, q, k=5)]
        self.assertEqual(len(res), 5)
        self.assertEqual(len(set(res)), 5)
        self.assertIn(6, res)
        self.assertTrue(any(p in res for p in range(6)))

        # Single-statement query delegates cleanly to search_decomposed.
        q_single = "What was FY2018 capital expenditure?"
        self.assertEqual(
            search_slot_reserved(index, q_single, k=5),
            search_decomposed(index, q_single, k=5),
        )

    def test_extract_signals_bounds(self):
        pages = [
            "Consolidated Balance Sheets\nTotal assets 100\n",
            "Consolidated Statements of Income\nNet sales 200\n",
            "Unrelated appendix about leases.",
        ]
        index = FieldBM25(pages)
        sigs = extract_signals(
            "What drove gross margin change for Acme?",
            index,
            lex_pages=[0, 1, 2],
            sem_pages=[1, 2, 0],
        )
        self.assertEqual(sigs["judgment"], 1.0)
        self.assertEqual(sigs["low_overlap"], 0.0)
        for val in sigs.values():
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0)

        sigs_disjoint = extract_signals("zzzzunknown", index, lex_pages=[0, 1], sem_pages=[2])
        self.assertEqual(sigs_disjoint["flat_margin"], 1.0)
        self.assertEqual(sigs_disjoint["low_top1"], 1.0)
        self.assertEqual(sigs_disjoint["low_overlap"], 1.0)
        self.assertEqual(sigs_disjoint["no_stmt"], 1.0)

    def test_compute_risk_and_fail_safe_routing(self):
        self.assertAlmostEqual(compute_risk({"judgment": 1.0, "flat_margin": 0.5, "no_stmt": 0.0}, T1_WEIGHTS), 0.6)
        # Missing signal defaults to 1.0 (fail-safe).
        self.assertAlmostEqual(compute_risk({"judgment": 0.0, "no_stmt": 0.0}, T1_WEIGHTS), 0.4)
        with self.assertRaises(ValueError):
            compute_risk({"judgment": 1.5}, {"judgment": 1.0})
        with self.assertRaises(ValueError):
            compute_risk({}, {})
        with self.assertRaises(ValueError):
            compute_risk({"a": 0.5}, {"a": -1.0})

        self.assertEqual(route_decision(0.5, 0.7)["action"], "accept")
        self.assertEqual(route_decision(0.7, 0.7)["action"], "escalate")
        self.assertEqual(route_decision(0.1, 0.7, hard_rule=True)["reason"], "hard_rule")
        self.assertEqual(route_decision(0.1, None)["reason"], "no_feasible_threshold")
        self.assertEqual(
            route_decision(0.1, 0.7, policy_version="v2", fitted_policy_version="v1")["reason"],
            "stale_threshold_refit_required",
        )


    def test_route_query_fails_closed(self):
        empty = route_filing(["", "  "], "receivable")
        self.assertEqual(empty["decision"]["reason"], "no_searchable_text")
        index = FieldBM25(["Accounts receivable", "Cash and equivalents"])
        result = route_query(index, "zyxwmystery")
        self.assertEqual(result["ranking"], [])
        self.assertEqual(result["decision"]["reason"], "no_candidates")
        unavailable = route_query(index, "receivable", semantic_search=lambda pages, question: [])
        self.assertEqual(unavailable["decision"]["reason"], "no_semantic_candidates")
        for threshold in (float("nan"), float("inf"), -0.1, 1.1):
            self.assertEqual(route_query(index, "receivable", threshold=threshold)
                             ["decision"]["reason"], "invalid_threshold")
        regular = route_query(index, "receivable", threshold=1.0)
        self.assertEqual(regular["ranking"], search_slot_reserved(index, "receivable"))
        self.assertEqual(regular["decision"]["action"], "accept")


if __name__ == "__main__":
    unittest.main()
