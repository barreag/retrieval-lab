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
