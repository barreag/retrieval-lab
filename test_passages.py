import unittest
from pathlib import Path

try:
    from cross import CrossEncoder
    from dense import Encoder
    from passages import Passages, pool, candidates, split_page
    from tokenizers import Tokenizer
except ModuleNotFoundError as error:
    raise unittest.SkipTest(str(error))

DATA = Path(__file__).parent / "data"


class PageTests(unittest.TestCase):
    def test_pool(self):
        ranked, best = pool([(0, .6), (1, .8), (2, .8), (3, .1)], [4, 4, 2, 1])
        self.assertEqual(ranked, [(2, .8), (4, .8), (1, .1)])
        self.assertEqual(candidates(ranked, best, ["a", "b", "c", "d"], 2), [(2, "c"), (4, "b")])
        self.assertEqual(pool([], []), ([], {}))

    @unittest.skipUnless((DATA/"tokenizer.json").exists(), "download encoder")
    def test_boundaries(self):
        tok = Tokenizer.from_file(str(DATA/"tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        text = "cash " * 15 + "\nITEM 3. DEBT\n" + "interest " * 50
        parts = split_page(text, tok, 24)
        self.assertEqual("".join(parts), text)
        self.assertTrue(parts[1].startswith("ITEM 3"))
        self.assertTrue(all(len(tok.encode(t).ids) <= 26 for t in parts))
        self.assertEqual(split_page("  ", tok), [])

    @unittest.skipUnless((DATA/"model_quantized.onnx").exists(), "download encoder")
    def test_late_evidence(self):
        index = Passages(["", "garden flowers", "garden " * 254 + "\nParis is the capital of France."], Encoder())
        ranking, best = index.search("What is the capital of France?")
        self.assertEqual(ranking[0][0], 2)
        self.assertIn("Paris", index.parts[best[2]])
        self.assertEqual(len(ranking), 2)

    @unittest.skipUnless((DATA/"cross/model_quantized.onnx").exists(), "download reranker")
    def test_cross(self):
        model = CrossEncoder()
        result = model.rerank("What is the capital of France?",
                              [(8, "The weather is nice."), (3, "Paris is the capital of France.")], 1)
        self.assertEqual([i for i, _ in result], [3])
        self.assertEqual(model.rerank("question", []), [])
        with self.assertRaises(ValueError):
            model.rerank("question", [(1, "x"), (1, "y")])

    @unittest.skipUnless((DATA/"bge/model_quantized.onnx").exists(), "download BGE reranker")
    def test_bge_cross(self):
        model = CrossEncoder.from_model("bge")
        result = model.rerank("What is the capital of France?",
                              [(8, "The weather is nice."), (3, "Paris is the capital of France.")], 2)
        self.assertEqual([page for page, _ in result], [3, 8])
