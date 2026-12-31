import unittest
from pathlib import Path

try:
    from dense import Dense, Encoder, rrf, np
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Optional dense dependency missing: {error}")


class FusionTests(unittest.TestCase):
    def test_reciprocal_ranks(self):
        result = rrf([(2, 100), (1, 10)], [(3, .9), (1, .4)], constant=1)
        self.assertEqual([x for x, _ in result], [1, 2, 3])
        self.assertAlmostEqual(result[0][1], 2/3)
        self.assertEqual(rrf([], [(3, 8), (3, 7)], constant=0), [(3, 1)])
        self.assertEqual(rrf([], []), [])
        self.assertEqual(rrf([(1, 0)], k=0), [])
        with self.assertRaises(ValueError):
            rrf([], constant=-1)

    @unittest.skipUnless(Path(__file__).with_name("data").joinpath("model_quantized.onnx").exists(),
                         "fetch model for integration test")
    def test_model(self):
        encoder = Encoder()
        texts = ["How to bake a pie", "Dividends paid to shareholders", "How to bake a pie"]
        vectors = encoder.encode(texts)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(vectors[0], vectors[2], atol=1e-5)
        index = Dense(texts, encoder)
        self.assertEqual(index.search("cash dividends")[0][0], 1)
        self.assertEqual(index.search(""), [])
        self.assertEqual(len(index.search("cash", 10)), 3)
