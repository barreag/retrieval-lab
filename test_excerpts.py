import unittest

from excerpts import blocks, excerpt_candidates, pack_excerpts


class ExcerptTests(unittest.TestCase):
    def test_pdf_rows_keep_columns_and_signs(self):
        pieces = blocks(
            "Consolidated Statements of Cash Flows\nYears ended December 31\n"
            "(In millions)\n2019\n2018\nPurchases of property, plant and equipment\n"
            "$\n(250)\n$\n(175)\nNet cash provided by operating activities\n300\n350\n"
        )
        row = next(p for p in pieces if p.text.startswith("Purchases"))
        self.assertIn("2019 | 2018", row.header)
        self.assertIn("(In millions)", row.header)
        self.assertIn("$(250) | $(175)", row.text)
        self.assertNotIn("300", row.text)

    def test_markdown_header_inherits_without_merging_rows(self):
        pieces = blocks("# Financing\n| Item | 2020 | 2019 |\n|---|---|---|\n"
                        "| Debt | 200 | 196 |\n| Cash | 40 | 31 |")
        self.assertEqual(len(pieces), 2)
        self.assertIn("| Item | 2020 | 2019 |", pieces[1].header)
        self.assertIn("| Cash | 40 | 31 |", pieces[1].text)

    def test_shared_core_and_budget(self):
        units = ["Net revenues\n100\nOperations continued in 2019.",
                 "Property and equipment, net\n25\n20",
                 "Capital expenditures\n12\n7",
                 "Capital expenditures\n12\n7"]
        question = "What was fixed asset turnover and capex in 2019?"
        choices = excerpt_candidates(question, units, [0, 1, 2, 3])
        cost = lambda text: len(text.split())
        narrow, _, _ = pack_excerpts(choices, [0, 1], [0, 1], cost, 48)
        wide, text, size = pack_excerpts(choices, [0, 1, 2, 3], [0, 1], cost, 48)
        self.assertEqual(narrow[0], wide[0])
        self.assertIn(2, {item["page"] for item in wide})
        self.assertEqual(len({item["text"] for item in wide}), len(wide))
        self.assertEqual(size, cost(text))
        self.assertLessEqual(size, 48)
