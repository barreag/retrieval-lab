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
