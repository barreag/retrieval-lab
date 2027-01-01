import unittest

from excerpts import blocks, excerpt_candidates, pack_excerpts


class ExcerptTests(unittest.TestCase):
    def test_separate_annual_tables_update_the_year_without_consuming_heading_as_value(self):
        def table(year, sales, total):
            return (f"{year}\nCompany excluding\nFord Credit\nFord Credit\nConsolidated\n"
                    f"Vehicle sales\n$\n{sales}\n—\n{sales}\nTotal revenue\n{total}\n")

        text = ("NOTE 4. REVENUE\nThe following tables show revenue (in millions).\n"
                + table(2022, "1,200", "1,270") + table(2023, "1,300", "1,390")
                + table(2024, "1,455", "1,490") + "__________\nExtended service contracts are included.")
        pieces = blocks(text)
        rows = [piece for piece in pieces if piece.text.startswith(("Vehicle sales", "Total revenue"))]
        self.assertEqual(len(rows), 6)
        for year, pair in zip((2022, 2023, 2024), (rows[:2], rows[2:4], rows[4:]), strict=True):
            for row in pair:
                self.assertTrue(row.header.endswith(f"| {year}"), row.header)
                self.assertIn("(in millions)", row.header)
            self.assertNotIn(f"| {year + 1}", pair[1].text)
        self.assertNotIn("2024", pieces[-1].header)
        choices = excerpt_candidates("What was vehicle sales revenue for FY2024?", [text], [0])
        current = next(choice for choice in choices if "$1,455" in choice.text)
        self.assertIn("| 2024\nVehicle sales", current.text)
        self.assertNotIn("1,300", current.text)

    def test_four_digit_data_cell_beside_other_values_stays_in_row(self):
        rows = blocks("December 31,\n2024\n2023\nProduction units\n2024\n1800")
        self.assertEqual(rows[-1].text, "Production units | 2024 | 1800")
        self.assertTrue(rows[-1].header.endswith("2024 | 2023"))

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
