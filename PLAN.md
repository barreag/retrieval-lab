# Retrieval Lab research protocol

Decide which retrieval change earns its cost for a reader checking financial claims.
First measure finding the evidence within a five-page reading budget. Later measure
whether a fixed generator answers correctly using only retrieved evidence.

## First experiment

1. Freeze FinanceBench source hashes, physical page convention and company groups.
   Index every page of the supplied filing without using answers or evidence text.
   This isolates within-document search. Evaluate document routing separately.
2. Inspect dev misses. Check page offsets against quoted evidence and distinguish
   missing text, vocabulary mismatch, distractors and incomplete labels. Record the
   first failing stage. Review real examples before freezing graders.
3. Primary metric is mean per-question fraction of distinct annotated pages in the
   top five. Also report all-pages success, reciprocal rank and binary nDCG at five,
   usable-label coverage, build time, index bytes and warm p50/p95 query latency.
   Missing labels are unscored. An empty result for a labeled query scores zero.
4. Try at most three single-parameter changes on dev. Save configs, versions,
   timings, ranked IDs, losses and rationale. Reject invalid citations, lower
   coverage, lower all-pages success or more than twice baseline p95. Freeze the
   best eligible recall gain. Compare once on selection with a paired company
   bootstrap (95%, 10,000 draws). Require a positive lower bound and intact
   guardrails. Otherwise retain BM25 and leave test sealed. Report flips by company.
5. Evaluate a promoted configuration against baseline once on blind test. Report
   uncertainty and group sensitivity. Five test companies cannot settle small
   differences. Future rounds need fresh groups for independent confirmation.

## Subsequent experiments

- Add a fixed cited generator. Validate binary fact and citation checks with human
  passes and failures before using answer quality for decisions. Track unsupported
  additions, missing facts and abstentions separately. Log runs in local MLflow.
- Change parsing (Docling), chunking, dense retrieval, RRF and cross-encoder
  reranking separately. Collapse chunks to unique pages before cutoff and cap
  generator tokens equally. Pin model revisions and include indexing costs.
- Give PageIndex the same filing, answer model and budget. Plot quality against
  latency and dollars including amortized builds. Compare published accuracy only
  under matching questions, evidence access and answer grading.
- For EnterpriseRAG-Bench freeze a 10k-document slice with all positive documents
  and sampled distractors. Use stable document IDs, measure routing and compare
  supplied versus extracted metadata. Enforce synthetic access rules before
  retrieval and test denied documents never appear in results or citations.
  Report slice results separately from full-corpus numbers.
