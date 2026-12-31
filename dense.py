"""CPU MiniLM sentence embeddings, exact cosine search and rank fusion."""
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from structured import rrf


EMBEDDERS = {
    "minilm": dict(subdir="", max_length=256, pooling="mean", query_prefix=""),
    "bge-small": dict(
        subdir="bge-small",
        max_length=512,
        pooling="cls",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
}


class Encoder:
    @classmethod
    def from_model(cls, name="minilm"):
        if name not in EMBEDDERS:
            raise ValueError(f"Unknown embedder: {name}")
        spec = EMBEDDERS[name]
        base = Path(__file__).parent / "data"
        folder = base / spec["subdir"] if spec["subdir"] else base
        return cls(folder=folder, max_length=spec["max_length"],
                   pooling=spec["pooling"], query_prefix=spec["query_prefix"])

    def __init__(self, folder=Path(__file__).parent / "data", max_length=256,
                 pooling="mean", query_prefix=""):
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unknown pooling mode: {pooling}")
        self.max_length = max_length
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                            options, providers=["CPUExecutionProvider"])
        self.input_names = [entry.name for entry in self.session.get_inputs()]

    def encode(self, texts):
        # Batch similarly sized inputs to minimize padding. Restore document order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), 16):
            ids = order[start:start+16]
            batch = self.tokenizer.encode_batch([texts[i] for i in ids])
            tokens = np.array([t.ids for t in batch], dtype=np.int64)
            mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
            feed = {"input_ids": tokens, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(tokens)
            hidden = self.session.run(None, feed)[0]
            if self.pooling == "cls":
                vectors[ids] = hidden[:, 0]
            else:
                pooled = (hidden * mask[..., None].astype('f')).sum(axis=1)
                vectors[ids] = pooled / mask.sum(axis=1, keepdims=True)
        faiss.normalize_L2(vectors)
        return vectors

    def encode_queries(self, queries):
        if self.query_prefix:
            return self.encode([self.query_prefix + q for q in queries])
        return self.encode(queries)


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
        scores, ids = self.index.search(self.encoder.encode_queries([query]), self.index.ntotal)
        pairs = zip(ids[0].tolist(), scores[0].tolist())
        return sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]
