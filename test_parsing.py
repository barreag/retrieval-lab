"""Stdlib-only unit tests for structured PDF parsing helpers (skips live PDF libs if absent)."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from parsing import (
    Heading,
    format_structured_page,
    load_parsed,
    parse_filing_from_pages,
    save_parsed,
)


class ParsingTests(unittest.TestCase):
    def test_coordinate_table_and_visual_heading(self):
        spans = [
            # Visual heading (bold, larger font)
            (72.0, 40.0, 320.0, 54.0, "Consolidated Statement of Cash Flows", 13.0, True),
            # Units line (body font)
            (72.0, 58.0, 180.0, 68.0, "(Amounts in millions)", 9.5, False),
            # Table header row
            (72.0, 80.0, 140.0, 90.0, "Line Item", 9.5, True),
            (310.0, 80.0, 332.0, 90.0, "2018", 9.5, True),
            (390.0, 80.0, 412.0, 90.0, "2017", 9.5, True),
            # Data row with separated currency sign
            (72.0, 96.0, 260.0, 106.0, "Purchases of property, plant and equipment", 9.5, False),
            (295.0, 96.0, 301.0, 106.0, "$", 9.5, False),
            (305.0, 96.0, 335.0, 106.0, "(1,577)", 9.5, False),
            (385.0, 96.0, 415.0, 106.0, "(1,373)", 9.5, False),
            # Narrative paragraph
            (72.0, 130.0, 480.0, 140.0, "Cash flows from operating activities increased year over year.", 9.5, False),
        ]
        text, headings = format_structured_page(spans, page_idx=59, median_size=9.5)
        self.assertEqual(len(headings), 1)
        self.assertEqual(headings[0].text, "Consolidated Statement of Cash Flows")
        self.assertEqual(headings[0].page, 59)
        self.assertTrue(headings[0].bold)
        self.assertIn("| Line Item | 2018 | 2017 |", text)
        self.assertIn("| --- | --- | --- |", text)
        self.assertIn("| Purchases of property, plant and equipment | $(1,577) | (1,373) |", text)
        self.assertIn("Cash flows from operating activities increased year over year.", text)

    def test_blank_page_and_roundtrip_serialization(self):
        parsed = parse_filing_from_pages(
            ["Cover page", "", "Item 8. Financial Statements\nRevenue 100"],
            toc=[(1, "Cover", 0), (1, "Item 8", 2), (1, "Bad page", 9)],
            headings=[Heading(page=2, text="Item 8. Financial Statements", level=2, font_size=12.0, bold=True)],
            parser="pymupdf-structured",
            build_ms=12.5,
        )
        self.assertEqual(len(parsed.pages), 3)
        self.assertEqual(parsed.pages[1], "")
        self.assertEqual(len(parsed.toc), 2)
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "parsed.json"
            save_parsed(parsed, fp)
            loaded = load_parsed(fp)
            self.assertEqual(loaded, parsed)

    @unittest.skipUnless(importlib.util.find_spec("pymupdf"), "PyMuPDF not installed")
    def test_pymupdf_structured_smoke(self):
        sample = Path(__file__).parent.parent / "eval-workspace" / "data" / "ULTABEAUTY_2023Q4_EARNINGS.pdf"
        if not sample.exists():
            self.skipTest("Sample PDF not cached")
        from parsing import parse_filing
        res = parse_filing(sample, parser="pymupdf-structured")
        self.assertEqual(len(res.pages), 9)
        self.assertGreater(len(res.headings), 0)
        self.assertIn("|", "\n".join(res.pages))


if __name__ == "__main__":
    unittest.main()
