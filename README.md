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

## Structure-aware passages and reranking

Install both dependency files and run the dense model fetcher above. The last
command below also needs the separate cross-encoder download.

```sh
./fetch-cross.sh
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm passages
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm passage-rrf --policy focus
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm rerank --policy focus
```

Passages never cross a physical page. The splitter looks for SEC item, note,
part and uppercase headings, paragraph breaks, sentence endings and line breaks
in extracted PDF text. Within the latter half of a 254-token window it prefers
higher-priority boundaries, then later offsets. Oversized lines fall back to
token boundaries. This heuristic neither reconstructs table cells nor performs
OCR. Blank pages stay out of the dense index without renumbering other pages.

Use the highest cosine score on each page. Collapse all passage hits before
selecting the first 20 pages, then fuse with the existing BM25 page ranking.
The [MS MARCO MiniLM cross-encoder](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2)
jointly scores the original question and the highest-cosine passage from each
of the first ten fused pages. Return five page IDs with raw logits, preserving
fusion order on ties. Scores across different arms are on different scales.
Indexing all passages can be slow on CPU. Reuse Passages and CrossEncoder
instances for repeated questions.

### Choose the cross-encoder

The reranking arm accepts `--reranker minilm` or `--reranker bge`.
Both use the same candidate passage per page and the same page cutoff.

```sh
./fetch-bge.sh
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm rerank --policy focus --reranker bge
```

The optional BGE model uses a pinned quantized ONNX export with its own tokenizer.
See the [FinanceBench reranker comparison](https://github.com/barreag/eval-workspace/blob/main/RERANKER_RESULTS.md).

## Structured lexical search

Run the stdlib-only Track 1 lexical pipeline without neural dependencies:

```sh
python retrieval.py filing.pdf 'What was FY2018 capital expenditure?' --arm structured
```

`--arm structured` combines index-time de-hyphenation and kerning normalization,
a precomputed header-weighted `FieldBM25` index with anchored heading extraction
and clause-bounded financial bigrams, boilerplate stripping, multi-statement
sub-query decomposition, and sharp weighted RRF (`k=12`) over the statement
sub-queries and concept-enriched raw query. Raw BM25 (`--arm bm25 --policy raw`)
remains the default for general PDFs. See the
[Track 1 ablation and FinQA transfer results](https://github.com/barreag/eval-workspace/blob/main/TRACK1_RESULTS.md).

## Contextual passages and hybrid search

Install `requirements-dense.txt`, fetch the pinned 512-token
[quantized BGE-small embedder](https://huggingface.co/Xenova/bge-small-en-v1.5),
and run contextual passage or Track 2 hybrid retrieval:

```sh
./fetch-bge-small.sh
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm contextual --embedder bge-small
python retrieval.py filing.pdf 'What was FY2022 capex?' --arm hybrid --embedder bge-small
```

`ContextualPassages` normalizes extracted text, keeps 48-token overlap across
adjacent chunks, and prepends the page's anchored structural header to every
continuation chunk within the encoder's token budget. `--arm hybrid` uses a
two-stage lexical-first flow: Stage 1 selects the top 15 candidate pages with
Track 1 `FieldBM25` + decomposed queries; Stage 2 encodes contextual
overlapping passages only for those 15 pages using boilerplate-stripped natural
queries; sharp weighted RRF (`k=12`, weights `1.0` lexical / `0.45` semantic)
fuses both rankings. See
[Track 2 results](https://github.com/barreag/eval-workspace/blob/main/TRACK2_RESULTS.md)
and the [recent-paper benchmark comparison](https://github.com/barreag/eval-workspace/blob/main/LITERATURE.md).

## Multi-statement slot reservation and runtime routing

Use `--arm slot` for round-robin slot allocation across multi-statement
sub-queries (`IS`, `BS`, `CF`) without neural inference, or `--arm routed` to
return rankings alongside normalized runtime risk signals and a fail-safe
`accept` / `escalate` decision:

```sh
python retrieval.py filing.pdf 'What is the FY2021 inventory turnover ratio?' --arm slot
python retrieval.py filing.pdf 'What drove gross margin change?' --arm routed
python retrieval.py filing.pdf 'What drove gross margin change?' --arm routed --route-hybrid --embedder bge-small
```

See the [slot-reservation and runtime router evaluation](https://github.com/barreag/eval-workspace/blob/main/ROUTER_RESULTS.md).

The routed arm escalates an empty ranking and rejects non-finite or
out-of-range thresholds. The CLI and the paired answer benchmark use
`router.route_query`. An escalation is a decision for the caller to act on.
Existing numeric thresholds are experimental policy settings.

## Evidence packets

`excerpts.excerpt_candidates` and `excerpts.pack_excerpts` select
source-linked passages for an answer model. The packer keeps table rows
together, includes local column headings and units, and avoids repeated or
overlapping excerpts. It spends up to half the caller's token budget on
the shared top-five core before considering additional pages. The caller
supplies the target model's tokenizer and remains responsible for answer
generation and citation validation.

## Structured PDF parsing and PageIndex top layer

Select an alternate extraction backend with `--parser` (default `pymupdf`) or
enable automatic hierarchy navigation with `--arm pageindex`:

```sh
python retrieval.py filing.pdf 'What was FY2018 capex?' --parser pymupdf-structured --arm pageindex
python -m pip install -r requirements-docling.txt   # optional separate venv for neural parsing
python retrieval.py filing.pdf 'What was FY2018 capex?' --parser docling --arm slot
```

`parsing.py` preserves exact 0-based physical page counts across `pymupdf`,
`pymupdf-structured` (layout rows, coordinate Markdown tables, visual headings),
and optional `docling` (`do_ocr=False`, `TableFormerMode.FAST`). `tree.py` is
stdlib-only and builds a PageIndex tree from embedded bookmarks, printed SEC
Table of Contents (with printed-to-physical offset calibration), or visual
heading fallback. It supports zero-LLM lexical navigation (`--arm pageindex`),
strict-JSON LLM navigation (`pageindex_prompt` / `parse_llm_selection`), and
soft hybrid fusion with whole-filing `FieldBM25 + slot`. See
[Track 3 results](https://github.com/barreag/eval-workspace/blob/main/TRACK3_RESULTS.md).

## Lazy Docling packing and PageIndex/cross-reference graph

Keep fast `PyMuPDF` extraction for search, then re-parse only the ranked pages
with Docling before packing evidence. `--arm graph` adds deterministic `Note N`
hops on top of `slot`. `--arm graph-tree` softly fuses the PageIndex tree
(weight `0.20`) and never locks search inside a chapter. `--arm graph-hybrid`
adds `bge-small` FAISS as a third voter on the graph candidate pool.

```sh
python retrieval.py filing.pdf 'Has Verizon increased its debt on balance sheet?' --arm graph
python retrieval.py filing.pdf 'Has Verizon increased its debt on balance sheet?' --arm graph-tree
python retrieval.py filing.pdf 'Has Verizon increased its debt on balance sheet?' --arm graph-hybrid --embedder bge-small
python -c "from parsing import refine_ranked_pages; print(refine_ranked_pages('filing.pdf', pages, [76], parser='docling')[2])"
```

`graph.py` indexes note openings (skipping table-of-contents pages), follows
`See Note N` citations from the top slot pages, and inserts at most one hop
page when its opening lines match at least two distinctive query terms and beat
the last ranked page. Unselected pages keep their scout text. Image-only PDFs
still escalate through `--arm routed` (`no_searchable_text`); Docling OCR remains
an explicit caller fallback. See
[Track 4 results](https://github.com/barreag/eval-workspace/blob/main/TRACK4_RESULTS.md).
