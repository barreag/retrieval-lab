"""Build evidence packets from ranked filing pages without using labels or answers."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
import re

from queries import CONCEPT_EXPANSIONS, STOPWORDS, STMT_RULES, decompose_query
from retrieval import tokenize
from structured import HEADING_RE, norm_token, normalize_text

VALUE_LINE = re.compile(r"^[\s\d,.()%$€£+−–—-]+$")
VALUE = re.compile(r"(?<!\w)[-−]?\(?\d[\d,.]*\)?%?")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
STANDALONE_YEAR = re.compile(r"(?i)(?:FY\s*)?((?:19|20)\d{2})")
UNITS = re.compile(r"(?i)^\(?\$?\s*(?:amounts?\s+|dollars?\s+)?in\s+(?:thousands|millions|billions)\b")
DATE_LINE = re.compile(r"(?i)^(?:for the (?:fiscal |years? |months? )?end|as of |at (?:december|september|june|march)|(?:december|september|june|march) \d)")
YEAR_END = re.compile(r"(?i)^(?:fiscal\s+)?years?\s+ended\b")
PART_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
METRIC_PHRASES = [
    (r"repurchas|buyback", "share repurchase; stock repurchase; repurchased; common stock at a cost"),
    (r"net revenue|net sales|total revenue", "total net revenues; total revenue; net sales"),
    (r"total spend|total cost", "total spend; total cost; cost"),
]
GENERIC = STOPWORDS | {"total", "fiscal", "year", "quarter", "financial", "statement", "inc",
                       "corporation", "reported", "report", "change", "difference", "ratio"}


@dataclass(frozen=True)
class Block:
    text: str
    header: str = ""


@dataclass(frozen=True)
class Excerpt:
    page: int
    offset: int
    stop: int
    text: str
    terms: frozenset[str]
    score: float


def _word(term):
    if term.startswith("repurchas"):
        return "repurchase"
    if term.startswith("revenue"):
        return "revenue"
    return norm_token(term)


def _words(text, *, specific=False):
    stop = GENERIC if specific else STOPWORDS
    return [_word(token) for token in tokenize(normalize_text(text))
            if token not in stop and not token.isdigit()]


def _heading(line):
    return len(line) <= 105 and (
        HEADING_RE.match(line.lstrip("# ")) or line.startswith("#")
        or (len(line.split()) >= 2 and line.isupper() and line[0].isalpha())
    )


def stacked_year_starts(lines):
    """Find single-year tables with the same opening labels repeated in different years."""
    groups = defaultdict(list)
    for offset, line in enumerate(lines):
        match = STANDALONE_YEAR.fullmatch(line)
        if not match or (offset and STANDALONE_YEAR.fullmatch(lines[offset - 1])):
            continue
        labels = []
        for label in lines[offset + 1:offset + 7]:
            if (VALUE_LINE.fullmatch(label) or STANDALONE_YEAR.fullmatch(label)
                    or DATE_LINE.match(label) or YEAR_END.match(label)):
                break
            labels.append(" ".join(tokenize(label)))
        if len(labels) >= 2:
            groups[tuple(labels)].append((offset, int(match[1])))
    return {
        offset: year for tables in groups.values() if len({year for _, year in tables}) > 1
        for offset, year in tables
    }


def blocks(text):
    """Preserve rows and inherit local column labels, statement titles and units."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    stacked_years = stacked_year_starts(lines)
    result = []
    section = ""
    details = []
    columns = ""
    stacked_table = False
    paragraph = []

    def header():
        return " | ".join(dict.fromkeys(part for part in [section, *details, columns] if part))

    def flush():
        if paragraph:
            for sentence in PART_END.split(" ".join(paragraph)):
                if sentence:
                    result.append(Block(sentence, header()))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.casefold() == "table of contents":
            i += 1
            continue
        if i in stacked_years:
            flush()
            columns = line
            stacked_table = True
        elif _heading(line):
            flush()
            section = line.lstrip("# ")
            details, columns = [], ""
            stacked_table = False
        elif stacked_table and re.fullmatch(r"_{3,}", line):
            flush()
            columns = ""
            stacked_table = False
        elif UNITS.match(line) or (len(line) <= 90 and DATE_LINE.match(line)):
            flush()
            if len(details) < 4:
                details.append(line)
        elif line.startswith("|") and line.endswith("|"):
            flush()
            if i + 1 < len(lines) and re.fullmatch(r"[ |:\-]+", lines[i+1]):
                columns = line
                i += 1
            else:
                result.append(Block(line, header()))
        elif i + 1 in stacked_years and not VALUE_LINE.fullmatch(line):
            flush()
            if len(details) < 4:
                details.append(line)
            else:
                paragraph.append(line)
        elif i + 1 < len(lines) and not VALUE_LINE.fullmatch(line) and VALUE_LINE.fullmatch(lines[i+1]):
            flush()
            nums = []
            while (i + 1 < len(lines) and i + 1 not in stacked_years
                   and VALUE_LINE.fullmatch(lines[i+1])):
                i += 1
                nums.append(lines[i])
            # A line ending in a date followed by standalone years is a column header.
            years = all(YEAR.fullmatch(n) for n in nums)
            if years:
                columns = line + " | " + " | ".join(nums)
            else:
                # PDF extraction often emits a standalone currency symbol.
                values = re.sub(r"([$€£]) \| ", r"\1", " | ".join(nums))
                result.append(Block(line + " | " + values, header()))
        elif VALUE_LINE.fullmatch(line) and YEAR.fullmatch(line):
            flush()
            columns = " | ".join(filter(None, (columns, line)))
        elif VALUE_LINE.fullmatch(line):
            flush()
            result.append(Block(line, header()))
        else:
            paragraph.append(line)
            if line.endswith((".", ";", "?", "!")) or sum(len(s) for s in paragraph) > 420:
                flush()
        i += 1
    flush()
    return result or ([Block(text.strip())] if text.strip() else [])


def _query(question):
    clean, enriched, _ = decompose_query(question)
    terms = Counter(_words(enriched, specific=True))
    terms.update(set(_words(clean, specific=True)))
    phrases = set()
    for pattern, specs in STMT_RULES:
        if re.search(pattern, question, re.I):
            phrases.update(t for text, _ in specs for t in text.split("; "))
    for pattern, spec in [*CONCEPT_EXPANSIONS, *METRIC_PHRASES]:
        if re.search(pattern, question, re.I):
            phrases.update(spec.split("; "))
    for phrase in sorted(phrases):
        terms.update(set(_words(phrase, specific=True)))
    return terms, tuple(sorted(set(tuple(_words(p)) for p in phrases if _words(p))))


def _contains(words, phrase):
    return any(words[i:i+len(phrase)] == list(phrase) for i in range(len(words)-len(phrase)+1))


def excerpt_candidates(question, units, ranking):
    """Score rows and nearby source text against question concepts once per ranking."""
    terms, phrases = _query(question)
    years = set(YEAR.findall(question))
    raw = []
    for rank, page in enumerate(ranking):
        parsed = blocks(units[page])
        for i, block in enumerate(parsed):
            words = _words(block.text)
            matched = terms.keys() & set(words)
            phrase_count = sum(_contains(words, phrase) for phrase in phrases)
            if not matched and not phrase_count:
                continue
            # Keep adjacent short rows or sentences together when both address the query.
            stop = i+1
            if stop < len(parsed) and parsed[stop].header == block.header:
                neighbor = parsed[stop]
                adjacent_terms = terms.keys() & set(_words(neighbor.text))
                if adjacent_terms and len(block.text.split()) + len(neighbor.text.split()) <= 90:
                    stop += 1
                    matched |= adjacent_terms
            text = "\n".join(p.text for p in parsed[i:stop])
            if block.header:
                text = f"{block.header}\n{text}"
            digits = VALUE.findall(block.text)
            local_year = bool(years.intersection(YEAR.findall(text)))
            raw.append((page, rank, i, stop, text, frozenset(matched), phrase_count,
                        min(2, len(digits)), local_year))
    doc_freq = Counter(word for piece in raw for word in piece[5])
    n = len(raw)
    choices = []
    for page, rank, offset, stop, text, matched, phrases, digits, year_match in raw:
        lexical = sum((1+log(1+terms[t]))*(1+log((n+1)/(1+doc_freq[t]))) for t in matched)
        score = (lexical + min(phrases, 3)*2.0 + digits*0.7 + year_match*1.2
                 + 2.0/(1+rank)) / (1+max(0, len(text.split())-48)/110)
        choices.append(Excerpt(page, offset, stop, text, matched, score))
    return sorted(choices, key=lambda x: (-x.score, ranking.index(x.page), x.offset))


def render_packet(excerpts):
    return "\n\n".join(f"[{item['id']}, page {item['page']}] {item['text']}" for item in excerpts)


def pack_excerpts(candidates, allowed_pages, core_pages, token_count, budget=768):
    """Keep a shared top-five core, then fill with diverse non-overlapping evidence."""
    allowed = set(allowed_pages)
    core = allowed.intersection(core_pages)
    population = [c for c in candidates if c.page in allowed]
    chosen = []
    packet = []
    covered = set()
    seen_pages = defaultdict(int)
    seen_text = set()
    sizes = {}

    def rank(c):
        novelty = len(c.terms - covered)
        return c.score + 1.45*novelty - 4.0*seen_pages[c.page]

    def add(limit, eligible):
        while True:
            remaining = [c for c in population if c.page in eligible and c not in chosen
                         and seen_pages[c.page] < 3 and c.text not in seen_text
                         and all(c.page != other.page or c.stop <= other.offset or c.offset >= other.stop
                                 for other in chosen)]
            if not remaining:
                return
            for candidate in sorted(remaining, key=rank, reverse=True):
                item = dict(id=len(packet)+1, page=candidate.page, text=candidate.text)
                # Budget checks use the full serialized prompt so IDs and delimiters count.
                blob = render_packet([*packet, item])
                if blob not in sizes:
                    sizes[blob] = token_count(blob)
                if sizes[blob] <= limit:
                    chosen.append(candidate)
                    packet.append(item)
                    seen_pages[candidate.page] += 1
                    seen_text.add(candidate.text)
                    covered.update(candidate.terms)
                    break
            else:
                return

    add(budget // 2, core)
    add(budget, allowed)
    text = render_packet(packet)
    return packet, text, sizes.get(text, 0)
