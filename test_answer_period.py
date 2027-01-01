import unittest

from answer_period import check_answer_year


class AnswerPeriodTests(unittest.TestCase):
    def check(self, source, text, value, *, question="What was total revenue for FY2024?", work=None):
        answer = {"a": value, "w": work if work is not None else value, "c": [1]}
        excerpt = {"id": 1, "page": 0, "text": text}
        return check_answer_year(question, answer, [excerpt], [source])

    def test_repeated_stacks_ignore_stale_packed_header(self):
        source = ("Fiscal disclosure\n2023\nBusiness units\nConsolidated\nTotal revenue\n$\n1,100\n"
                  "2024\nBusiness units\nConsolidated\nTotal revenue\n$\n1,240")
        result = self.check(source, "2022\nTotal revenue | $1,100 | $— | 2024", "1100")
        self.assertEqual(result, {"status": "mismatch", "requested_year": 2024, "source_years": [2023]})
        result = self.check(source, "2022\nTotal revenue | $1,240", "1240")
        self.assertEqual(result["status"], "matches")

    def test_aligned_year_columns_with_missing_cell(self):
        source = "Years Ended December 31,\n2024\n2023\n2022\nGross profit\n940\n—\n(237)"
        text = "Years Ended December 31, | 2024 | 2023 | 2022\nGross profit | 940 | — | (237)"
        self.assertEqual(self.check(source, text, "-237")["source_years"], [2022])
        self.assertEqual(self.check(source, text, "940")["status"], "matches")

    def test_same_value_in_both_periods_is_accepted(self):
        source = "December 31,\n2023\n2024\nTotal revenue\n511\n511"
        answer = self.check(source, "2023 | 2024\nTotal revenue | 511 | 511", "511")
        self.assertEqual(answer, {"status": "matches", "requested_year": 2024, "source_years": [2023, 2024]})

    def test_another_cited_prose_occurrence_leaves_mismatch_unresolved(self):
        source = "December 31,\n2023\n2024\nTotal revenue\n511\n612\nThe adjusted figure was 511."
        result = self.check(source, "Total revenue | 511 | 612\nThe adjusted figure was 511.", "511")
        self.assertEqual(result["status"], "unresolved")

    def test_missing_header_and_multi_period_or_derived_answers_are_not_flagged(self):
        source = "Total revenue\n511\n612"
        row = "Total revenue | 511 | 612"
        self.assertEqual(self.check(source, row, "511")["status"], "unresolved")
        self.assertEqual(self.check(source, row, "511", work="612 - 101")["status"], "unresolved")
        self.assertEqual(self.check(source, row, "511", question="How did FY2023 and FY2024 differ?")["status"],
                         "unchecked")
