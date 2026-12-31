import unittest
from pathlib import Path

from queries import clean_query, strip_boilerplate

try:
    from dense import Encoder, np, rrf
    from passages import ContextualPassages, score_candidate_pages, split_page_contextual
    from structured import FieldBM25, search_decomposed
    from tokenizers import Tokenizer
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Optional dense dependency missing: {error}")

DATA = Path(__file__).parent / "data"


class Track2Tests(unittest.TestCase):
    def test_strip_boilerplate(self):
        q = (
            "We want to calculate a financial metric. Here's the question: "
            "what was the FY2022 gross margin? "
            "If gross margin is not a useful metric for a company like this, then please state that and explain why."
        )
        stripped = strip_boilerplate(q)
        self.assertIn("what was the FY2022 gross margin", stripped)
        self.assertNotIn("calculate a financial metric", stripped)
        self.assertNotIn("useful metric", stripped)
        self.assertIn("gross margin", clean_query(q))
        self.assertEqual(strip_boilerplate("   "), "   ")

    @unittest.skipUnless((DATA / "bge-small/tokenizer.json").exists(), "fetch bge-small")
    def test_split_page_contextual(self):
        tok = Tokenizer.from_file(str(DATA / "bge-small/tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()

        short = "Consolidated Balance Sheets\nTotal assets 100"
        self.assertEqual(split_page_contextual(short, tok, limit=510), [short])

        long_page = (
            "Table of Contents\n"
            "49\n"
            "CONSOLIDATED BALANCE SHEETS\n"
            "Amounts in millions\n"
            + ("filler revenue narrative sentence. " * 25)
            + "Critical overlapping fact stays intact. "
            + ("appendix table line item. " * 30)
        )
        parts = split_page_contextual(long_page, tok, limit=80, overlap=16, header_limit=24)
        self.assertGreaterEqual(len(parts), 3)
        for idx, part in enumerate(parts):
            self.assertLessEqual(len(tok.encode(part, add_special_tokens=False).ids), 80)
            if idx > 0:
                self.assertTrue(part.startswith("CONSOLIDATED BALANCE SHEETS"))
        self.assertTrue(any("Critical overlapping fact" in p for p in parts))
        self.assertEqual(split_page_contextual("   \n ", tok, limit=80, overlap=16), [])
        with self.assertRaises(ValueError):
            split_page_contextual(short, tok, limit=80, overlap=50)

    @unittest.skipUnless((DATA / "bge-small/model_quantized.onnx").exists(), "fetch bge-small")
    def test_bge_small_encoder_and_contextual_hybrid(self):
        enc = Encoder.from_model("bge-small")
        self.assertEqual(enc.max_length, 512)
        self.assertEqual(enc.pooling, "cls")
        q = "capital expenditure"
        dv = enc.encode([q])
        qv = enc.encode_queries([q])
        self.assertEqual(qv.shape, (1, 384))
        np.testing.assert_allclose(np.linalg.norm(qv, axis=1), 1.0, atol=1e-5)
        self.assertFalse(np.allclose(dv, qv))

        pages = [
            "Marketing overview and store locations.\n" * 10,
            (
                "CONSOLIDATED STATEMENTS OF CASH FLOWS\n"
                + ("Operating activities adjustment line. " * 120)
                + "\nParis is the capital of France."
            ),
            "Board of directors biography and governance charter.\n" * 8,
        ]
        ctx = ContextualPassages(pages, enc, overlap=48)
        sem, _ = ctx.search("What is the capital of France?")
        self.assertEqual(sem[0][0], 1)
        lex = search_decomposed(FieldBM25(pages), "What is the capital of France?", k=20)
        fused = rrf(lex, sem[:20], k=5, constant=12, weights=(1.0, 0.45))
        self.assertEqual(fused[0][0], 1)

        # Lexical-first candidate scoring preserves original physical page IDs.
        five_pages = [
            "Intro page.",
            "Quarterly marketing commentary and store openings.\n" * 6,
            "Empty boilerplate page.",
            "Appendix leases.",
            "CONSOLIDATED STATEMENTS\n" + ("Financial line item. " * 120) + "\nParis is the capital of France.",
        ]
        cand_sem, _ = score_candidate_pages(five_pages, [1, 4], "What is the capital of France?", enc, overlap=48)
        self.assertEqual([p for p, _ in cand_sem], [4, 1])
        self.assertEqual(score_candidate_pages(five_pages, [], "query", enc), ([], {}))


if __name__ == "__main__":
    unittest.main()
