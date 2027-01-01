"""Single-filing search. Page identifiers are physical PDF offsets, starting at zero."""
import math
import re
from collections import Counter, defaultdict


def pages(path):
    import pymupdf
    with pymupdf.open(path) as document:
        return [page.get_text() for page in document]


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.postings = defaultdict(list)
        self.lengths = []
        for page, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.lengths.append(counts.total())
            for word, tf in counts.items():
                self.postings[word].append((page, tf))
        n = len(self.lengths)
        if not sum(self.lengths):
            raise ValueError("No searchable text")
        avg = sum(self.lengths) / n
        self.norm = [k1 * (1 - b + b * size / avg) for size in self.lengths]
        self.k1 = k1

    def search(self, query, k=5):
        scores = Counter()
        for word in dict.fromkeys(tokenize(query)):
            hits = self.postings.get(word, ())
            idf = math.log((len(self.lengths) + 1) / (len(hits) + 0.5))
            for page, tf in hits:
                scores[page] += idf * tf * (self.k1 + 1) / (tf + self.norm[page])
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


if __name__ == "__main__":
    import argparse
    from queries import rewrite, strip_boilerplate
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("question")
    parser.add_argument("--policy", choices=["raw", "focus", "expand", "strip"], default="raw")
    parser.add_argument("--parser", choices=["pymupdf", "pymupdf-structured", "docling"], default="pymupdf",
                        help="PDF extraction backend (default: pymupdf)")
    parser.add_argument("--arm", choices=["bm25", "structured", "slot", "graph", "graph-tree", "graph-hybrid",
                                          "pageindex", "routed", "dense", "rrf",
                                          "passages", "passage-rrf", "contextual", "hybrid", "rerank"], default="bm25")
    parser.add_argument("--embedder", choices=["minilm", "bge-small"], default="minilm",
                        help="dense embedding model for semantic and hybrid arms")
    parser.add_argument("--reranker", choices=["minilm", "bge"], default="minilm",
                        help="model used by --arm rerank")
    parser.add_argument("--route-hybrid", action="store_true",
                        help="enable neural candidate comparison inside --arm routed")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override escalation risk threshold for --arm routed")
    args = parser.parse_args()
    parsed_filing = None
    if args.parser == "pymupdf":
        texts = pages(args.pdf)
    else:
        from parsing import parse_filing
        parsed_filing = parse_filing(args.pdf, parser=args.parser)
        texts = parsed_filing.pages
    if args.arm == "bm25":
        ranking = BM25(texts).search(rewrite(args.question, args.policy))
    elif args.arm == "structured":
        from structured import FieldBM25, search_decomposed
        ranking = search_decomposed(FieldBM25(texts), args.question)
    elif args.arm == "slot":
        from router import search_slot_reserved
        from structured import FieldBM25
        ranking = search_slot_reserved(FieldBM25(texts), args.question)
    elif args.arm in ("graph", "graph-tree", "graph-hybrid"):
        from graph import search_graph
        from parsing import parse_filing
        from structured import FieldBM25
        from tree import build_tree
        index = FieldBM25(texts)
        nodes = None
        tree_weight = 0.0
        if args.arm in ("graph-tree", "graph-hybrid"):
            if parsed_filing is None:
                parsed_filing = parse_filing(args.pdf, parser=args.parser)
            nodes = build_tree(parsed_filing)
            tree_weight = 0.20
        ranking = search_graph(index, texts, args.question, nodes=nodes, tree_weight=tree_weight)
        if args.arm == "graph-hybrid":
            from dense import Encoder, rrf
            from passages import score_candidate_pages
            pool = [page for page, _ in search_graph(
                index, texts, args.question, k=15, nodes=nodes, tree_weight=tree_weight
            )]
            semantic, _ = score_candidate_pages(texts, pool, strip_boilerplate(args.question),
                                                Encoder.from_model(args.embedder))
            ranking = rrf(ranking, semantic, k=5, constant=12, weights=(1.0, 0.45))
    elif args.arm == "pageindex":
        from parsing import parse_filing, parse_filing_from_pages
        from structured import FieldBM25
        from tree import build_tree, search_pageindex
        if parsed_filing is None:
            parsed_filing = parse_filing(args.pdf, parser="pymupdf")
        nodes = build_tree(parsed_filing)
        ranking = search_pageindex(FieldBM25(texts), nodes, args.question)["ranking"]
    elif args.arm == "routed":
        from router import route_filing

        options = {}
        if args.threshold is not None:
            options["threshold"] = args.threshold
        if args.route_hybrid or args.embedder != "minilm":
            from dense import Encoder
            from passages import score_candidate_pages

            def semantic_search(page_ids, question):
                encoder = Encoder.from_model(args.embedder)
                return score_candidate_pages(texts, page_ids, question, encoder)[0]

            options["semantic_search"] = semantic_search
        print(json.dumps(route_filing(texts, args.question, **options)))
        raise SystemExit(0)
    elif args.arm in ("contextual", "hybrid"):
        from dense import Encoder, rrf
        encoder = Encoder.from_model(args.embedder)
        clean_q = strip_boilerplate(args.question)
        if args.arm == "contextual":
            from passages import ContextualPassages
            semantic, _ = ContextualPassages(texts, encoder).search(clean_q)
            ranking = semantic[:5]
        else:
            from passages import score_candidate_pages
            from structured import FieldBM25, search_decomposed
            lexical = search_decomposed(FieldBM25(texts), args.question, k=15)
            semantic, _ = score_candidate_pages(texts, [p for p, _ in lexical], clean_q, encoder)
            ranking = rrf(lexical, semantic, k=5, constant=12, weights=(1.0, 0.45))
    elif args.arm in ("passages", "passage-rrf", "rerank"):
        from dense import Encoder, rrf
        from passages import Passages, candidates
        index = Passages(texts, Encoder.from_model(args.embedder))
        semantic, best = index.search(args.question)
        ranking = semantic[:5]
        if args.arm != "passages":
            lexical = BM25(texts).search(rewrite(args.question, args.policy), 20)
            fused = rrf(lexical, semantic[:20], k=10)
            ranking = fused[:5]
            if args.arm == "rerank":
                from cross import CrossEncoder
                ranking = CrossEncoder.from_model(args.reranker).rerank(
                    args.question, candidates(fused, best, index.parts))
    else:
        from dense import Dense, Encoder, rrf
        semantic = Dense(texts, Encoder.from_model(args.embedder)).search(args.question, 20)
        if args.arm == "dense":
            ranking = semantic[:5]
        else:
            lexical = BM25(texts).search(rewrite(args.question, args.policy), 20)
            ranking = rrf(lexical, semantic)
    print(json.dumps(ranking))
