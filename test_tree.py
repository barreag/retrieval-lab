"""Stdlib-only unit tests for PageIndex tree construction and top-layer navigation."""
import unittest

from parsing import Heading, parse_filing_from_pages
from structured import FieldBM25
from tree import (
    build_tree_with_meta,
    extract_printed_toc,
    flatten,
    navigate_tree_lexical,
    pageindex_prompt,
    parse_llm_selection,
    render_tree,
    search_pageindex,
)


def _synthetic_10k():
    pages = [
        "ACME CORP FORM 10-K\nAnnual Report",
        "Table of Contents\nPART I\nItem 1. Business\n4\nItem 7. MD&A\n6\n"
        "Item 8. Financial Statements\n8\nConsolidated Statement of Cash Flows\n9\n"
        "Note 2. Acquisitions\n10\nItem 15. Exhibits\n12",
        "Forward-looking statements overview.",
        "Item 1. Business\nAcme designs industrial tools worldwide.",
        "Employees and manufacturing overview.",
        "Item 7. MD&A\nResults of Operations and gross margin drivers.\nGross margin expanded due to pricing.",
        "Liquidity and capital resources discussion.",
        "Item 8. Financial Statements\nConsolidated Balance Sheets\nTotal assets 500\nCurrent assets 200",
        "Consolidated Statement of Cash Flows\nPurchases of property, plant and equipment 1577\nOperating cash flow 4200",
        "Note 2. Acquisitions\nIn FY2022 Acme acquired Beta Tools for 320 million cash.",
        "Note 3. Debt\nLong-term debt notes payable 900.",
        "Item 15. Exhibits\nExhibit 31.1 Certifications.",
    ]
    return parse_filing_from_pages(pages, parser="pymupdf")


class TreeTests(unittest.TestCase):
    def test_printed_toc_and_offset_calibration(self):
        parsed = _synthetic_10k()
        entries = extract_printed_toc(parsed.pages)
        by_title = {t: pg for _, t, pg in entries}
        # Printed page 4 maps to physical page 3 (offset = -1).
        self.assertEqual(by_title["Item 1. Business"], 3)
        self.assertEqual(by_title["Consolidated Statement of Cash Flows"], 8)
        self.assertEqual(by_title["Note 2. Acquisitions"], 9)

        nodes, source = build_tree_with_meta(parsed)
        self.assertEqual(source, "printed_toc")
        covered = set()
        for node, _ in flatten(nodes):
            self.assertGreaterEqual(node.start_page, 0)
            self.assertLess(node.end_page, len(parsed.pages))
            self.assertLessEqual(node.start_page, node.end_page)
            covered.update(range(node.start_page, node.end_page + 1))
        self.assertEqual(covered, set(range(len(parsed.pages))))

        # Render compact tree for LLM navigation.
        rendered = render_tree(nodes)
        self.assertIn("Consolidated Statement of Cash Flows", rendered)
        self.assertIn("pp.", rendered)

    def test_bookmarks_tier_and_navigation(self):
        parsed = _synthetic_10k()
        toc = [
            (1, "Part I", 0),
            (2, "Item 1. Business", 3),
            (1, "Item 7. MD&A", 5),
            (1, "Item 8. Financial Statements", 7),
            (2, "Consolidated Statement of Cash Flows", 8),
            (2, "Note 2. Acquisitions", 9),
            (1, "Item 15. Exhibits", 11),
        ]
        b_parsed = parse_filing_from_pages(parsed.pages, toc=toc, parser="pymupdf")
        nodes, source = build_tree_with_meta(b_parsed)
        self.assertEqual(source, "bookmarks")

        cf = navigate_tree_lexical(nodes, "What was FY2018 capital expenditure?", max_nodes=2)
        self.assertIn(8, [p for n in cf for p in range(n["start_page"], n["end_page"] + 1)])

        acq = navigate_tree_lexical(nodes, "What major acquisitions did Acme make?", max_nodes=2)
        self.assertIn(9, [p for n in acq for p in range(n["start_page"], n["end_page"] + 1)])

        mda = navigate_tree_lexical(nodes, "What drove gross margin change?", max_nodes=2)
        self.assertIn(5, [p for n in mda for p in range(n["start_page"], n["end_page"] + 1)])

    def test_headings_fallback_for_earnings_release(self):
        pages = [
            "EARNINGS RELEASE\nQ4 highlights: total net sales grew 12%. Share repurchase spend was 328 million.",
            "Segment performance overview for Q4.",
            "Consolidated Statements of Income\n| Net sales | 1000 | 900 |\n| Operating income | 200 | 150 |",
            "Consolidated Balance Sheets\n| Cash | 400 | 350 |",
        ]
        headings = [
            Heading(page=2, text="Consolidated Statements of Income", level=2, bold=True),
            Heading(page=3, text="Consolidated Balance Sheets", level=2, bold=True),
        ]
        parsed = parse_filing_from_pages(pages, headings=headings, parser="pymupdf-structured")
        nodes, source = build_tree_with_meta(parsed)
        self.assertEqual(source, "headings")
        # Opening narrative should be explicitly separated from back-page tables.
        self.assertEqual(nodes[0].start_page, 0)
        self.assertLess(nodes[0].end_page, 2)

    def test_llm_selection_validation_and_search_modes(self):
        parsed = _synthetic_10k()
        nodes, _ = build_tree_with_meta(parsed)
        messages, schema = pageindex_prompt(nodes, "What was capex?", max_nodes=3)
        self.assertEqual(schema["required"], ["nodes", "reason"])
        self.assertIn("Document Tree:", messages[1]["content"])

        by_title = {n.title: n.node_id for n, _ in flatten(nodes)}
        cf_id = by_title["Consolidated Statement of Cash Flows"]
        parsed_sel = parse_llm_selection(
            f'{{"nodes": ["{cf_id}", "bogus_id", "{cf_id}"], "reason": "Capex is in cash flows"}}',
            nodes,
            max_nodes=3,
        )
        self.assertEqual([n["node_id"] for n in parsed_sel], [cf_id])

        idx = FieldBM25(parsed.pages)
        strict_res = search_pageindex(idx, nodes, "What was capex?", selected_nodes=parsed_sel, mode="strict", k=5)
        self.assertEqual([p for p, _ in strict_res["ranking"]], [8])

        hybrid_res = search_pageindex(idx, nodes, "What was capex?", selected_nodes=parsed_sel, mode="hybrid", k=5)
        self.assertEqual(hybrid_res["ranking"][0][0], 8)
        self.assertGreater(len(hybrid_res["ranking"]), 1)


if __name__ == "__main__":
    unittest.main()
