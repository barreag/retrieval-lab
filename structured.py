"""Stdlib-only weighted RRF, text normalization, FieldBM25, and multi-query lexical search."""
from collections import Counter, defaultdict
import math
import re

from queries import CLAUSE_RE, STOPWORDS, clean_query, decompose_query, rewrite
from retrieval import tokenize

HYPHEN_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
KERN_RE = re.compile(r"\b(flow|statement|sheet|asset|liabilit|operation|earning|income|sale|cost|expense|revenue)\s+s\b", re.I)
HEADING_RE = re.compile(r"(?i)^(?:(?:item|note|part)\s+\w+|consolidated\s+(?:statements?|balance)|statements?\s+of\s+(?:operations|income|earnings|cash\s+flows|financial\s+position))")


def rrf(*rankings, k=5, constant=60, weights=None):
    """Fuse (id, score) lists using one-based ranks, optional branch weights, ignoring score scales."""
    if constant < 0 or k < 0:
        raise ValueError("Expected nonnegative constant and result count")
    if weights is None:
        weights = [1.0] * len(rankings)
    elif len(weights) != len(rankings) or any(w < 0 for w in weights):
        raise ValueError("Expected one nonnegative weight per ranking")
    scores = Counter()
    for ranking, w in zip(rankings, weights):
        if w == 0:
            continue
        seen = set()
        for item, _ in ranking:
            if item not in seen:
                seen.add(item)
                scores[item] += w / (constant + len(seen))
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def normalize_text(text):
    return KERN_RE.sub(r"\1s", HYPHEN_RE.sub(r"\1\2", text))


def extract_header(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    head = []
    for ln in lines[:12]:
        if ln.lower() == "table of contents" or ln.isdigit():
            continue
        head.append(ln)
        if len(head) >= 5:
            break
    for ln in lines[12:]:
        if len(ln) <= 95 and (HEADING_RE.match(ln) or (ln.isupper() and sum(c.isalpha() for c in ln) >= 6)):
            head.append(ln)
    return "\n".join(head)


def norm_token(token, stem=True):
    if not stem or len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokens_with_bigrams(text, use_bigrams=True, stem=True):
    out = []
    for clause in CLAUSE_RE.split(text):
        prev = None
        for t in tokenize(clause):
            nt = norm_token(t, stem)
            out.append(nt)
            if use_bigrams:
                if t not in STOPWORDS and not t.isdigit():
                    if prev is not None:
                        out.append(prev + "_" + nt)
                    prev = nt
                elif t.isdigit():
                    prev = None
    return out


class NoSearchableText(ValueError):
    """A filing has no searchable terms after extraction."""


class FieldBM25:
    """Precomputed merged-postings BM25 over body and anchored header fields with clause-bounded bigrams."""

    def __init__(self, texts, k1=1.2, b=0.75, header_weight=0.6, header_b=0.4,
                 use_bigrams=True, stem=True, bigram_weight=1.25):
        self.use_bigrams = use_bigrams
        self.stem = stem
        norm_texts = [normalize_text(t) for t in texts]
        body_c, body_len = self._count(norm_texts)
        if not sum(body_len):
            raise NoSearchableText("No searchable text")
        self.lengths = body_len
        n = len(body_len)
        body_avg = sum(body_len) / n
        body_norm = [k1 * (1 - b + b * s / body_avg) for s in body_len]

        head_c, head_len = self._count([extract_header(t) for t in norm_texts])
        head_total = sum(head_len)
        head_norm = [k1 * (1 - header_b + header_b * s / (head_total / n)) for s in head_len] if head_total else None

        merged = defaultdict(lambda: defaultdict(float))
        for word, hits in body_c.items():
            idf = math.log((n + 1) / (len(hits) + 0.5)) * (bigram_weight if "_" in word else 1.0)
            m = merged[word]
            for page, tf in hits:
                m[page] += idf * tf * (k1 + 1) / (tf + body_norm[page])
        if header_weight > 0 and head_norm is not None:
            for word, hits in head_c.items():
                idf = header_weight * math.log((n + 1) / (len(hits) + 0.5)) * (bigram_weight if "_" in word else 1.0)
                m = merged[word]
                for page, tf in hits:
                    m[page] += idf * tf * (k1 + 1) / (tf + head_norm[page])
        self.postings = {w: list(pmap.items()) for w, pmap in merged.items()}

    def _count(self, texts):
        postings = defaultdict(list)
        lengths = []
        for page, text in enumerate(texts):
            counts = Counter(tokens_with_bigrams(text, self.use_bigrams, self.stem))
            lengths.append(counts.total())
            for word, tf in counts.items():
                postings[word].append((page, tf))
        return postings, lengths

    def search(self, query, k=5):
        if k <= 0 or not query.strip():
            return []
        scores = defaultdict(float)
        postings = self.postings
        for word in dict.fromkeys(tokens_with_bigrams(query, self.use_bigrams, self.stem)):
            for page, w in postings.get(word, ()):
                scores[page] += w
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def search_dual(index, question, k=5, depth=20, constant=12, raw_weight=0.4):
    """Non-destructive dual-lexical fusion: focus BM25 + boilerplate-stripped raw BM25."""
    r_clean = index.search(clean_query(question), depth)
    foc = rewrite(question, "focus")
    if foc == question:
        return r_clean[:k]
    r_foc = index.search(foc, depth)
    return rrf(r_foc, r_clean, k=k, constant=constant, weights=(1.0, raw_weight))


def search_decomposed(index, question, k=5, depth=20, constant=12, raw_weight=0.45):
    """Fuse per-statement sub-queries with concept-enriched clean raw query using sharp weighted RRF."""
    _, enriched, stmts = decompose_query(question)
    r_e = index.search(enriched, depth)
    if not stmts:
        return r_e[:k]
    stmt_ranks = [index.search(sq, depth) for sq in stmts]
    return rrf(*stmt_ranks, r_e, k=k, constant=constant, weights=[1.0] * len(stmts) + [raw_weight])
