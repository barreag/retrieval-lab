"""CPU MiniLM sentence embeddings, exact cosine search and rank fusion."""
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class Encoder:
    def __init__(self, folder=Path(__file__).parent / "data"):
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                            options, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        # Batch similarly sized inputs to minimize padding. Restore document order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), 16):
            ids = order[start:start+16]
            batch = self.tokenizer.encode_batch([texts[i] for i in ids])
            tokens = np.array([t.ids for t in batch], dtype=np.int64)
            mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
            hidden = self.session.run(None, dict(input_ids=tokens, attention_mask=mask,
                                      token_type_ids=np.zeros_like(tokens)))[0]
            pooled = (hidden * mask[..., None].astype('f')).sum(axis=1)
            vectors[ids] = pooled / mask.sum(axis=1, keepdims=True)
        faiss.normalize_L2(vectors)
        return vectors


class Dense:
    def __init__(self, texts, encoder):
        self.encoder = encoder
        self.index = faiss.IndexFlatIP(384)
        self.index.add(encoder.encode(texts))

    @classmethod
    def from_index(cls, index, encoder):
        if index.d != 384 or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected 384-dimensional inner-product index")
        obj = cls.__new__(cls)
        obj.encoder, obj.index = encoder, index
        return obj

    def search(self, query, k=5):
        if k <= 0 or not self.index.ntotal or not query.strip():
            return []
        scores, ids = self.index.search(self.encoder.encode([query]), self.index.ntotal)
        pairs = zip(ids[0].tolist(), scores[0].tolist())
        return sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]


def rrf(*rankings, k=5, constant=60):
    """Fuse (id, score) lists using one-based ranks, ignoring score scales."""
    if constant < 0 or k < 0:
        raise ValueError("Expected nonnegative constant and result count")
    scores = Counter()
    for ranking in rankings:
        seen = set()
        for item, _ in ranking:
            if item not in seen:
                seen.add(item)
                scores[item] += 1 / (constant + len(seen))
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
