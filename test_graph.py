"""Stdlib-only tests for deterministic PageIndex/cross-reference graph retrieval."""
import unittest

from graph import (
    NOTE_CACHE_SIZE,
    _cached_note_index,
    expand_note_hops,
    graph_answer_fallback,
    index_notes,
    insert_matched_hops,
    referenced_notes,
    search_graph,
)
from parsing import Heading, parse_filing_from_pages
from router import search_slot_reserved
from structured import FieldBM25
from tree import build_tree_with_meta


def _verizon_like_pages():
    pages = [
        "Cover\nACME FORM 10-K",
        "Table of Contents\nItem 8. Financial Statements\n3\nNote 7. Debt\n6",
        "Item 1. Business\nAcme sells industrial tools.",
        "Consolidated Balance Sheets\nLong-term debt 150639\nSee Note 7 for maturities.\nTotal assets 400000",
        "Consolidated Statements of Earnings\nNet sales 200000\nOperating income 30000",
        "MD&A\nLiquidity discussion without the maturity table.",
        "Note 7. Debt\nOutstanding long-term debt obligations as of December 31, 2022 and 2021.\n2022 150639\n2021 150868",
        "Note 8. Leases\nOperating lease liabilities 1200.",
        "Item 15. Exhibits\nExhibit 31.1 Certifications.",
    ]
    return pages


class GraphTests(unittest.TestCase):
    def test_note_suffix_matches_case_insensitively(self):
        pages = ["See note 2a and Note 2A.", "Note 2A. Financial Instruments"]
        self.assertEqual(referenced_notes(pages[0]), ["2a"])
        self.assertEqual(index_notes(pages), {"2a": [1]})
        self.assertEqual(expand_note_hops(pages, [0]), [1])
        self.assertEqual(expand_note_hops(pages, [0], {"2A": [1]}), [1])
        pages[0], pages[1] = "See Note 2A", "note 2a. Financial Instruments"
        self.assertEqual(expand_note_hops(pages, [0]), [1])

    def test_cache_tracks_replacements_reordering_and_append(self):
        pages = ["Cover", "Note 2A. Debt", "Other"]
        index_notes(pages)["2a"].append(10)
        self.assertEqual(index_notes(pages), {"2a": [1]})
        pages[1] = "Note 4. Debt"
        self.assertEqual(index_notes(pages), {"4": [1]})
        pages.reverse()
        pages.insert(0, "Amendment")
        pages.append("Note 7. Leases")
        self.assertEqual(index_notes(pages), {"4": [2], "7": [4]})

    def test_cache_is_bounded(self):
        for filing in range(NOTE_CACHE_SIZE + 3):
            index_notes([f"Filing {filing}", "Note 1. Debt"])
        self.assertEqual(_cached_note_index.cache_info().currsize, NOTE_CACHE_SIZE)

    def test_answer_fallback_expands_only_after_low_confidence(self):
        pages = _verizon_like_pages()
        lexical = [3, 5]
        question = "Has Acme increased its outstanding long-term debt?"
        untouched = graph_answer_fallback(pages, lexical, question, risk=0.715, answer_usable=True)
        self.assertEqual(untouched, (lexical, "below_threshold", []))
        expanded = graph_answer_fallback(pages, lexical, question, risk=0.716, answer_usable=True)
        self.assertEqual(expanded, ([3, 6], "risk_threshold", [6]))
        abstained = graph_answer_fallback(pages, lexical, question, risk=0.1, answer_usable=False)
        self.assertEqual(abstained, ([3, 6], "hard_rule", [6]))

    def test_note_index_and_one_hop_from_balance_sheet(self):
        pages = _verizon_like_pages()
        notes = index_notes(pages)
        self.assertEqual(notes["7"], [6])
        self.assertEqual(notes["8"], [7])
        hops = expand_note_hops(pages, seed_pages=[3])
        self.assertIn(6, hops)
        self.assertNotIn(3, hops)

    def test_graph_recovers_referenced_debt_note_without_dropping_top_hits(self):
        pages = _verizon_like_pages()
        index = FieldBM25(pages)
        question = "Has Acme increased its debt on balance sheet between 2022 and 2021?"
        slot = [page for page, _ in search_slot_reserved(index, question, k=5)]
        graph = [page for page, _ in search_graph(index, pages, question, k=5)]
        self.assertEqual(len(graph), 5)
        self.assertEqual(len(set(graph)), 5)
        self.assertIn(6, graph)
        self.assertIn(slot[0], graph)

    def test_weak_single_term_hop_does_not_replace_last_page(self):
        pages = [
            "Consolidated Statement of Cash Flows\nPurchases of property, plant and equipment 1577",
            "Unrelated appendix",
            "Note 4. Tax\nCapital investments in certain countries receive reduced tax rates.",
            "Cash flow statement continued\nCapital expenditure detail 1577",
        ]
        base = [0, 3, 1]
        hops = [2]
        inserted = insert_matched_hops(
            base, pages, "What is the FY2018 capital expenditure amount?", hops, min_terms=2
        )
        self.assertEqual(inserted, base)

    def test_running_toc_header_does_not_hide_note_openings(self):
        pages = [
            "Table of Contents\nCover\nACME FORM 10-K",
            "Table of Contents\nNote 1. Accounting\n3\nNote 7. Debt\n6\nNote 8. Leases\n7\nItem 8. Financial Statements\n3",
            "Table of Contents\nItem 1. Business\nAcme sells industrial tools.",
            "Table of Contents\nConsolidated Balance Sheets\nLong-term debt 150639\nSee Note 7 for maturities.",
            "Table of Contents\nNote 7. Debt\nOutstanding long-term debt obligations as of December 31, 2022 and 2021.",
        ]
        notes = index_notes(pages)
        self.assertEqual(notes["7"], [4])
        self.assertNotIn(1, notes.get("7", []))

    def test_numbered_note_headings_after_notes_section(self):
        pages = [
            "Cover",
            "Consolidated Balance Sheets\nCash (Notes 1 and 7)\nLong-term debt 10",
            "NOTES TO CONSOLIDATED FINANCIAL STATEMENTS\n1.\nSummary of Significant Accounting Policies\nThe Company consolidates subsidiaries.",
            "7.\nDebt\nOutstanding long-term debt obligations as of December 31, 2022 and 2021.",
        ]
        notes = index_notes(pages)
        self.assertEqual(notes["1"], [2])
        self.assertEqual(notes["7"], [3])
        self.assertEqual(referenced_notes(pages[1]), ["1", "7"])
        hops = expand_note_hops(pages, seed_pages=[1])
        self.assertIn(3, hops)

    def test_exhibit_numbered_lists_are_not_indexed_as_notes(self):
        pages = [
            "Cover",
            "Consolidated Balance Sheets\nCash (Notes 1 and 2)",
            "Notes to Condensed Consolidated Financial Statements\n1.   Basis of Presentation\nThe Company consolidates subsidiaries.",
            "2.\nRevenue\nThe Company sells products.",
            "Exhibit 31.1\nCERTIFICATION PURSUANT TO RULES 13a-14(a)\n1.\nI have reviewed this Quarterly Report of Best Buy Co., Inc.",
        ]
        notes = index_notes(pages)
        self.assertEqual(notes["1"], [2])
        self.assertEqual(notes["2"], [3])
        self.assertNotIn(4, notes.get("1", []))
        hops = expand_note_hops(pages, seed_pages=[1])
        self.assertNotIn(4, hops)

    def test_slot_parity_when_no_note_hops_match(self):
        pages = [
            "Highlights\nShare repurchase spend was 328 million in Q4.",
            "Segment results overview.",
            "Consolidated Statements of Income\nNet sales 1000",
        ]
        index = FieldBM25(pages)
        question = "What was FY2018 capital expenditure?"
        self.assertEqual(
            [page for page, _ in search_graph(index, pages, question, k=3)],
            [page for page, _ in search_slot_reserved(index, question, k=3)],
        )

    def test_tree_fusion_keeps_note_hop_and_does_not_hard_gate(self):
        pages = _verizon_like_pages()
        parsed = parse_filing_from_pages(
            pages,
            headings=[
                Heading(page=3, text="Consolidated Balance Sheets", level=2),
                Heading(page=6, text="Note 7. Debt", level=3),
            ],
        )
        nodes, _ = build_tree_with_meta(parsed)
        question = "Has Acme increased its debt on balance sheet between 2022 and 2021?"
        graph = [
            page
            for page, _ in search_graph(
                FieldBM25(pages), pages, question, k=5, nodes=nodes, tree_weight=0.20
            )
        ]
        self.assertEqual(len(graph), 5)
        self.assertEqual(len(set(graph)), 5)
        self.assertIn(6, graph)
        self.assertTrue(any(page in graph for page in (3, 4, 5)))


if __name__ == "__main__":
    unittest.main()
