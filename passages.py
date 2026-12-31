"""Page-local financial report passages and maximum-score page pooling."""
import re
from tokenizers import Tokenizer
from dense import Dense


def split_page(text, tokenizer, limit=254):
    """Prefer sections and paragraphs, then sentences and extracted lines."""
    if not text.strip():
        return []
    if limit < 2:
        raise ValueError("Passage limit too small")
    # Prioritize section starts, then paragraph and line boundaries.
    cuts = {}
    for m in re.finditer(r"(?m)^\s*([^\n]+?)\s*$", text):
        line = m[1].strip()
        if len(line) <= 110 and (re.match(r"(?i)^(item|note|part)\s+\w+", line)
                                 or (line.isupper() and len(re.findall('[A-Z]', line)) >= 6)):
            cuts[m.start(1)] = 4
    for m in re.finditer(r"\n(?:[ \t]*\n)*|(?<=[.!?]) +", text):
        cuts[m.end()] = max(cuts.get(m.end(), 0), 3 if m[0].count("\n") > 1
                            else 2 if text[m.start()-1:m.start()] in (".", "?", "!") else 1)
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    if not offsets:
        return [text]
    start = pos = 0
    pieces = []
    while len(offsets)-pos > limit:
        stop = pos+limit
        options = range(pos+limit//2, stop+1)
        chosen = max(options, key=lambda i: (cuts.get(offsets[i][0], 0), i))
        end = offsets[chosen][0]
        if end <= start:
            raise ValueError("Cannot split tokenizer offsets")
        pieces.append(text[start:end])
        start, pos = end, chosen
    pieces.append(text[start:])
    # WordPiece continuation tokens may tokenize differently after a hard cut.
    out = []
    for part in pieces:
        if len(tokenizer.encode(part, add_special_tokens=False).ids) > limit:
            mid = len(part)//2
            out.extend(split_page(part[:mid], tokenizer, limit))
            out.extend(split_page(part[mid:], tokenizer, limit))
        else:
            out.append(part)
    return out


def pool(ranking, parents):
    best = {}
    for i, score in ranking:
        page = parents[i]
        if page not in best or score > best[page][1]:
            best[page] = (i, score)
    pages = sorted(((p, v[1]) for p, v in best.items()), key=lambda pair: (-pair[1], pair[0]))
    return pages, {p: v[0] for p, v in best.items()}


class Passages:
    def __init__(self, texts, encoder):
        tokenizer = Tokenizer.from_str(encoder.tokenizer.to_str())
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.parts, self.parents = [], []
        for page, text in enumerate(texts):
            for part in split_page(text, tokenizer):
                self.parts.append(part)
                self.parents.append(page)
        self.dense = Dense(self.parts, encoder)

    def search(self, query):
        return pool(self.dense.search(query, len(self.parts)), self.parents)


def candidates(ranking, best, parts, limit=10):
    """Resolve the highest-scoring passage for each fused page."""
    return [(page, parts[best[page]]) for page, _ in ranking if page in best][:limit]


def _boundary_cuts(text):
    cuts = {}
    for m in re.finditer(r"(?m)^\s*([^\n]+?)\s*$", text):
        line = m[1].strip()
        if len(line) <= 110 and (re.match(r"(?i)^(item|note|part)\s+\w+", line)
                                 or (line.isupper() and len(re.findall('[A-Z]', line)) >= 6)):
            cuts[m.start(1)] = 4
    for m in re.finditer(r"\n(?:[ \t]*\n)*|(?<=[.!?]) +", text):
        cuts[m.end()] = max(cuts.get(m.end(), 0), 3 if m[0].count("\n") > 1
                            else 2 if text[m.start()-1:m.start()] in (".", "?", "!") else 1)
    return cuts


def _fit_piece(prefix, body, tokenizer, limit):
    piece = prefix + body
    if len(tokenizer.encode(piece, add_special_tokens=False).ids) <= limit:
        return [piece]
    if len(body) <= 1:
        ids = tokenizer.encode(piece, add_special_tokens=False).offsets
        if not ids:
            return [piece[:limit]]
        return [piece[:ids[limit - 1][1]]]
    mid = len(body) // 2
    return _fit_piece(prefix, body[:mid], tokenizer, limit) + _fit_piece(prefix, body[mid:], tokenizer, limit)


def split_page_contextual(text, tokenizer, limit=510, overlap=48, header_limit=64):
    """Split a normalized page with structural boundary preference, overlap, and inherited header."""
    from structured import extract_header, normalize_text

    if limit < 16 or overlap < 0 or overlap >= limit // 2:
        raise ValueError("Invalid passage limit or overlap")
    text = normalize_text(text)
    if not text.strip():
        return []
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    if not offsets or len(offsets) <= limit:
        return [text]

    hdr = extract_header(text)
    hdr_toks = 0
    if hdr:
        hdr_offsets = tokenizer.encode(hdr, add_special_tokens=False).offsets
        if len(hdr_offsets) > header_limit:
            hdr = hdr[:hdr_offsets[header_limit - 1][1]].strip()
            hdr_offsets = tokenizer.encode(hdr, add_special_tokens=False).offsets
        hdr_toks = len(hdr_offsets)
    prefix = (hdr + "\n") if hdr and hdr_toks <= limit // 3 else ""
    prefix_budget = hdr_toks + 2 if prefix else 0

    cuts = _boundary_cuts(text)
    out = []
    pos = 0
    idx = 0
    n = len(offsets)
    while pos < n:
        cur_prefix = prefix if idx > 0 else ""
        budget = limit - (prefix_budget if idx > 0 else 0)
        start_char = offsets[pos][0]
        if n - pos <= budget:
            out.extend(_fit_piece(cur_prefix, text[start_char:], tokenizer, limit))
            break
        stop = pos + budget
        options = range(pos + budget // 2, stop + 1)
        chosen = max(options, key=lambda i: (cuts.get(offsets[i][0], 0), i))
        end_char = offsets[chosen][0]
        if end_char <= start_char:
            raise ValueError("Cannot split tokenizer offsets")
        out.extend(_fit_piece(cur_prefix, text[start_char:end_char], tokenizer, limit))
        if overlap > 0:
            target = max(pos + 1, chosen - overlap)
            if target < chosen:
                snap_end = min(chosen - 1, target + overlap // 2)
                snap = [i for i in range(target, snap_end + 1) if cuts.get(offsets[i][0], 0) > 0]
                next_pos = snap[0] if snap else target
            else:
                next_pos = chosen
        else:
            next_pos = chosen
        pos = max(pos + 1, min(next_pos, chosen))
        idx += 1
    return out


class ContextualPassages:
    """Page-local contextual overlapping passages indexed with an arbitrary local Encoder."""

    def __init__(self, texts, encoder, overlap=48):
        tokenizer = Tokenizer.from_str(encoder.tokenizer.to_str())
        tokenizer.no_padding()
        tokenizer.no_truncation()
        limit = encoder.max_length - 2
        self.parts, self.parents = [], []
        for page, text in enumerate(texts):
            for part in split_page_contextual(text, tokenizer, limit=limit, overlap=overlap):
                self.parts.append(part)
                self.parents.append(page)
        self.dense = Dense(self.parts, encoder)

    def search(self, query):
        return pool(self.dense.search(query, len(self.parts)), self.parents)


def score_candidate_pages(texts, page_ids, query, encoder, overlap=48):
    """Score contextual overlapping passages for selected physical page IDs only."""
    if not page_ids or not query.strip():
        return [], {}
    tokenizer = Tokenizer.from_str(encoder.tokenizer.to_str())
    tokenizer.no_padding()
    tokenizer.no_truncation()
    limit = encoder.max_length - 2
    parts, parents = [], []
    seen = set()
    for page in page_ids:
        if page in seen or not (0 <= page < len(texts)):
            continue
        seen.add(page)
        for part in split_page_contextual(texts[page], tokenizer, limit=limit, overlap=overlap):
            parts.append(part)
            parents.append(page)
    if not parts:
        return [], {}
    index = Dense(parts, encoder)
    return pool(index.search(query, len(parts)), parents)
