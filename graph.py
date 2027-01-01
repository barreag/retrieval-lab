"""Stdlib-only PageIndex cross-reference graph used alongside FieldBM25 slot ranking."""
from functools import lru_cache
import re

from queries import STOPWORDS, decompose_query
from retrieval import tokenize
from router import DEFAULT_T1_THRESHOLD, route_decision, search_slot_reserved
from structured import normalize_text, norm_token, rrf
from tree import navigate_tree_lexical

NOTE_REF_RE = re.compile(
    r"\b(?:see\s+)?(?:notes?)\s+(\d+[A-Za-z]?(?:\s*(?:,|and|&)\s*\d+[A-Za-z]?)*)\b",
    re.I,
)
NOTE_START_RE = re.compile(r"(?im)(?:^|\n)\s*note\s+(\d+[A-Za-z]?)\b")
NOTE_SECTION_RE = re.compile(
    r"(?i)notes to (?:the )?(?:condensed )?consolidated financial statements"
)
NUMBERED_NOTE_RE = re.compile(r"(?im)(?:^|\n)\s*([1-9]\d?[A-Za-z]?)\.\s*(?:\n\s*)?[A-Z]")
NOTE_KEY_RE = re.compile(r"^[1-9]\d?[A-Za-z]?$")
NOTE_NUM_RE = re.compile(r"\d+[A-Za-z]?")
NOTE_END_RE = re.compile(
    r"(?im)^(?:exhibit\s+\d|signatures?|item\s+[2-9]\b|part\s+ii\b)|certification pursuant"
)
NOTE_CACHE_SIZE = 16
GENERIC_TERMS = STOPWORDS | {
    "balance", "sheet", "sheets", "statement", "statements", "cash", "flow", "flows",
    "income", "asset", "assets", "fiscal", "year", "years", "period", "company",
    "total", "note", "notes", "page", "item",
}


def _is_toc_page(text):
    """True for contents listings; running 'Table of Contents' headers are ignored."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    lead = " ".join(lines[:10]).casefold()
    header = lines[0].casefold() in {"table of contents", "contents"} or "table of contents" in lead
    if not header:
        return False
    listings = sum(1 for line in lines[:30] if re.match(r"(?i)^(?:item|note|part)\s+\d+", line))
    return listings >= 2


def index_notes(pages):
    """Map normalized note IDs to page offsets for this ordered version of the text."""
    return {note: list(offsets) for note, offsets in _cached_note_index(tuple(pages)).items()}


@lru_cache(maxsize=NOTE_CACHE_SIZE)
def _cached_note_index(pages):
    """Key by an immutable snapshot so replacements and reordered pages invalidate the index."""
    found = {}
    in_notes = False
    for page, text in enumerate(pages):
        if _is_toc_page(text):
            continue
        lead = "\n".join(text.splitlines()[:10])
        if NOTE_END_RE.search(lead):
            in_notes = False
            continue
        if NOTE_SECTION_RE.search(text):
            in_notes = True
        keys = [match.group(1) for match in NOTE_START_RE.finditer(text)]
        if in_notes:
            keys.extend(match.group(1) for match in NUMBERED_NOTE_RE.finditer(text))
        for key in keys:
            if not NOTE_KEY_RE.fullmatch(key):
                continue
            offsets = found.setdefault(key.casefold(), [])
            if not offsets or offsets[-1] != page:
                offsets.append(page)
    return {key: tuple(offsets) for key, offsets in found.items()}


def referenced_notes(text):
    """Return note numbers cited on a page, preserving first-seen order."""
    seen = {}
    for match in NOTE_REF_RE.finditer(text):
        for key in NOTE_NUM_RE.findall(match.group(1)):
            seen[key.casefold()] = None
    return list(seen)


def expand_note_hops(pages, seed_pages, notes=None):
    """Follow Note N citations from seed pages to the pages that open those notes."""
    if notes is None:
        notes = _cached_note_index(tuple(pages))
    else:
        normalized = {}
        for key, offsets in notes.items():
            normalized.setdefault(key.casefold(), []).extend(offsets)
        notes = normalized
    hops = []
    visited = set(seed_pages)
    for page in seed_pages:
        if not (0 <= page < len(pages)):
            continue
        for key in referenced_notes(pages[page]):
            for dest in notes.get(key, ()):
                if dest not in visited:
                    visited.add(dest)
                    hops.append(dest)
    return hops


def distinctive_query_terms(question):
    clean, _, _ = decompose_query(question)
    return {
        norm_token(token)
        for token in tokenize(normalize_text(clean))
        if token not in GENERIC_TERMS and len(token) >= 3 and not token.isdigit()
    }


def page_lead_terms(text, lines=12):
    lead = "\n".join(text.splitlines()[:lines])
    return {norm_token(token) for token in tokenize(normalize_text(lead)) if len(token) >= 3}


def insert_matched_hops(base_pages, pages, question, hops, min_terms=2):
    """Replace the last ranked page with a query-matched note hop when the hop is a better lead match."""
    if not base_pages or not hops:
        return list(base_pages)
    terms = distinctive_query_terms(question)
    scored = []
    for page in hops:
        if not (0 <= page < len(pages)):
            continue
        overlap = page_lead_terms(pages[page]) & terms
        if overlap:
            scored.append((len(overlap), page, overlap))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return list(base_pages)
    best_n, best_page, _ = scored[0]
    ranking = list(base_pages)
    if best_n < min_terms or best_page in ranking:
        return ranking
    victim = ranking[-1]
    victim_n = len(page_lead_terms(pages[victim]) & terms)
    if best_n > victim_n:
        ranking[-1] = best_page
    return ranking


def graph_answer_fallback(pages, lexical_pages, question, *, risk, answer_usable,
                          threshold=DEFAULT_T1_THRESHOLD, min_terms=2):
    """Return a changed candidate list for a low-confidence lexical answer, when available."""
    decision = route_decision(risk, threshold, hard_rule=not answer_usable)
    if decision["action"] == "accept":
        return list(lexical_pages), decision["reason"], []
    hops = expand_note_hops(pages, lexical_pages)
    ranking = insert_matched_hops(lexical_pages, pages, question, hops, min_terms=min_terms)
    return ranking, decision["reason"], hops


def _tree_ranked_pages(index, nodes, question, limit=15):
    chosen = navigate_tree_lexical(nodes, question, max_nodes=4)
    allowed = set()
    for node in chosen:
        allowed.update(range(node["start_page"], node["end_page"] + 1))
    full = [page for page, _ in index.search(question, k=max(limit, len(index.lengths)))]
    return [page for page in full if page in allowed][:limit], chosen


def search_graph_with_meta(index, pages, question, k=5, nodes=None, tree_weight=0.0, min_terms=2):
    """Rank pages with slot retrieval, optional PageIndex fusion, and note-hop insertion."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    slot = search_slot_reserved(index, question, k=max(k, 15))
    slot_pages = [page for page, _ in slot]
    selected_nodes = []
    if nodes and tree_weight > 0:
        tree_pages, selected_nodes = _tree_ranked_pages(index, nodes, question)
        fused = rrf(
            slot,
            [(page, 1.0) for page in tree_pages],
            k=k,
            constant=12,
            weights=(1.0, tree_weight),
        )
        base = [page for page, _ in fused]
    else:
        base = slot_pages[:k]
    hops = expand_note_hops(pages, slot_pages[:k])
    ranked_pages = insert_matched_hops(base, pages, question, hops, min_terms=min_terms)
    ranking = [(page, 1.0 / (rank + 1)) for rank, page in enumerate(ranked_pages[:k])]
    meta = {
        "slot_pages": slot_pages[:k],
        "hops": hops,
        "selected_nodes": selected_nodes,
        "tree_weight": tree_weight,
        "ranking_pages": ranked_pages[:k],
    }
    return ranking, meta


def search_graph(index, pages, question, k=5, nodes=None, tree_weight=0.0, min_terms=2):
    """Return graph-augmented `(page, score)` pairs; see `search_graph_with_meta` for diagnostics."""
    ranking, _ = search_graph_with_meta(
        index, pages, question, k=k, nodes=nodes, tree_weight=tree_weight, min_terms=min_terms
    )
    return ranking
