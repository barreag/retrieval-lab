"""Local ONNX cross-encoders for page candidates."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_DIRS = {"minilm": "cross", "bge": "bge"}
INPUT_FIELDS = {
    "input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"
}


class CrossEncoder:
    @classmethod
    def from_model(cls, name):
        return cls(Path(__file__).parent / "data" / MODEL_DIRS[name])

    def __init__(self, folder=Path(__file__).parent / "data" / "cross"):
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                            options, providers=["CPUExecutionProvider"])
        self.input_names = [entry.name for entry in self.session.get_inputs()]

    def rerank(self, question, candidates, k=5):
        """Candidates are unique (page, passage text) pairs in first-stage order."""
        if not candidates or k <= 0 or not question.strip():
            return []
        pages = [p for p, _ in candidates]
        if len(set(pages)) != len(pages):
            raise ValueError("Duplicate page candidate")
        pairs = [(question, text) for _, text in candidates]
        batch = self.tokenizer.encode_batch(pairs)
        inputs = {name: np.asarray([getattr(t, INPUT_FIELDS[name]) for t in batch], dtype=np.int64)
                  for name in self.input_names}
        scores = self.session.run(["logits"], inputs)[0][:, 0]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite cross-encoder score")
        return sorted(zip(pages, scores.tolist()), key=lambda x: -x[1])[:k]
