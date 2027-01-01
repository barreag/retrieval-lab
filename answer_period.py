"""Check the reporting year of a direct numeric answer against its cited table rows."""
from decimal import Decimal
import re

from excerpts import DATE_LINE, STANDALONE_YEAR, YEAR_END, stacked_year_starts

QUESTION_YEAR = re.compile(r"(?i)(?<![\w])(?:FY\s*)?((?:19|20)\d{2})(?![\w])")
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
NUMBER_IN_TEXT = re.compile(rf"(?<![\w.,])(?:\({NUMBER.pattern}\)|{NUMBER.pattern})(?![\w]|[.,]\d)")
CURRENCIES = "$£€"
BLANK_CELL = {"–", "—", "-"}
NOTE_HEADING = re.compile(r"(?i)^note\s+\d+[a-z]?\s*[.\-–—:]")
WORD = re.compile(r"\w+")


def _decimal(text):
    text = text.strip().lstrip(CURRENCIES).strip().replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()
    if not NUMBER.fullmatch(text):
        return None
    return Decimal(text.rstrip("%").replace(",", ""))


def _label(text):
    return " ".join(WORD.findall(text.casefold()))


def _is_cell(text):
    return text.lstrip(CURRENCIES).strip() in BLANK_CELL or text in CURRENCIES or _decimal(text) is not None


def _is_date_header(text):
    return DATE_LINE.match(text) or YEAR_END.match(text)


def _years_by_line(lines):
    """Recognize dated column runs and repeated stacks with the same opening headers."""
    markers = {}
    i = 0
    while i < len(lines):
        match = STANDALONE_YEAR.fullmatch(lines[i])
        if not match:
            i += 1
            continue
        start = i
        years = []
        while i < len(lines) and (match := STANDALONE_YEAR.fullmatch(lines[i])):
            years.append(int(match[1]))
            i += 1
        date = any(_is_date_header(line) for line in lines[max(0, start-4):start])
        if date and len(set(years)) == len(years):
            markers[start] = (i, tuple(years), False)
    for start, year in stacked_year_starts(lines).items():
        markers[start] = (start + 1, (year,), True)
    return markers


def _source_years(text, labels, value):
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    markers = _years_by_line(lines)
    found = set()
    years, stack = (), False
    i = 0
    while i < len(lines):
        if i in markers:
            i, years, stack = markers[i]
            continue
        line = lines[i]
        i += 1
        if NOTE_HEADING.match(line) or _is_date_header(line):
            years, stack = (), False
        if _label(line) not in labels:
            continue
        cells = []
        while i < len(lines) and i not in markers and _is_cell(lines[i]):
            if lines[i] not in CURRENCIES:
                cells.append(_decimal(lines[i]))
            i += 1
        if value not in cells:
            continue
        if stack:
            found.add(years[0])
        elif len(years) == len(cells):
            found.update(year for year, cell in zip(years, cells) if cell == value)
        else:
            found.add(None)
    return found


def check_answer_year(question, answer, excerpts, pages):
    """Return a decisive year status only for an exact, source-resolvable lookup.

    Excerpts locate the cited row and value. Original page order determines the
    year, since a packed excerpt can inherit a header from another table.
    """
    question_years = {int(y) for y in QUESTION_YEAR.findall(question)}
    if len(question_years) != 1 or not isinstance(answer, dict):
        return {"status": "unchecked", "requested_year": None, "source_years": []}
    target, = question_years
    result = {"status": "unresolved", "requested_year": target, "source_years": []}
    raw_value, work = answer.get("a"), answer.get("w")
    if not isinstance(raw_value, str) or not isinstance(work, str):
        return result
    value = _decimal(raw_value)
    if value is None or _decimal(work) != value:
        return result
    citations = answer.get("c", [])
    if not isinstance(citations, list) or any(type(i) is not int for i in citations):
        return result

    observed = set()
    for excerpt in excerpts:
        if excerpt["id"] not in citations:
            continue
        labels = set()
        for line in excerpt["text"].splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) > 1 and parts[0] and all(_is_cell(p) for p in parts[1:]):
                if any(_decimal(p) == value for p in parts[1:]):
                    labels.add(_label(parts[0]))
            elif any(_decimal(token) == value for token in NUMBER_IN_TEXT.findall(line.replace("−", "-"))):
                observed.add(None)
        if not labels:
            continue
        observed.update(_source_years(pages[excerpt["page"]], labels, value) or {None})
    result["source_years"] = sorted(year for year in observed if year is not None)
    if target in observed:
        result["status"] = "matches"
    elif observed and None not in observed:
        result["status"] = "mismatch"
    return result
