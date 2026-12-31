# Retrieval Lab

Search one known PDF at a time with page-level BM25. Use Python 3.11+ in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest
python retrieval.py filing.pdf 'What was operating income?'
```

Output is a JSON array of up to five [zero-based physical page, score] pairs.
Add one for the PDF viewer. Printed page numbers may differ. Blank pages keep
their offsets. Image-only PDFs require upstream OCR. The baseline uses Unicode
word tokens, case folding, unique query terms, positive Robertson IDF, k1=1.2
and b=0.75. Equal scores prefer earlier pages. No matching terms returns [].

See [the protocol](PLAN.md) and [evaluation workspace](https://github.com/barreag/eval-workspace).

For financial filings, try `python retrieval.py filing.pdf 'What was the quick ratio?' --policy focus`.
The policy replaces recognized finance questions with likely table terms, falling
back to the original query on no match. It can discard dates and qualifiers.
Raw BM25 remains the default for general PDFs. See the
[measured gains and regressions](https://github.com/barreag/eval-workspace/blob/main/RESULTS.md).

## Dense retrieval and reciprocal rank fusion

Install the optional CPU stack in the same environment as the PDF reader.
The experiment used CPython 3.14 on ARM64 Linux.

```sh
python -m pip install -r requirements-dense.txt
./fetch-model.sh
python -m unittest
python retrieval.py filing.pdf 'What was operating income?' --arm dense
python retrieval.py filing.pdf 'What was operating income?' --arm rrf --policy focus
```

The [quantized MiniLM model](https://huggingface.co/Xenova/all-MiniLM-L6-v2)
runs locally with ONNX Runtime. Mean pooling excludes padding. FAISS IndexFlatIP
scores normalized 384-dimensional vectors by cosine similarity. Only the first
256 tokens per input are encoded, so dense search may miss text lower on long
pages. The CLI rebuilds indexes on each invocation. For repeated queries keep
the Encoder, Dense and BM25 instances alive.

Dense always reads the original question. The policy flag controls the lexical
branch only. For fusion each branch returns up to 20 hits. Sum 1/(60 + rank)
per result across branches, starting ranks at one and giving absent items zero.
Return five results, breaking ties by physical page offset. Use the explicit
focus flag to reproduce the [financial experiment](https://github.com/barreag/eval-workspace/blob/main/FUSION.md).
