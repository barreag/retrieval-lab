"""Optional structured PDF parsing backends with exact physical page provenance.

Stdlib-safe at import time. Third-party PDF libraries (`pymupdf`, `docling`) are
imported lazily inside their backend functions so core tests run offline.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from structured import HEADING_RE

VALUE_CELL_RE = re.compile(r"^[$€£]?\s*[-−+]?\(?\d[\d,.]*\)?%?$|^[-–—]+$|^[$€£]$")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
PAGE_NUM_RE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?$", re.I)


@dataclass(frozen=True)
class Heading:
    page: int
    text: str
    level: int
    font_size: float = 0.0
    bold: bool = False


@dataclass(frozen=True)
class ParsedFiling:
    pages: list[str]
    headings: list[Heading]
    toc: list[tuple[int, str, int]]  # (level, title, 0-based physical page)
    parser: str
    build_ms: float


def parse_filing_from_pages(pages, toc=(), headings=(), parser="cached", build_ms=0.0):
    """Wrap already-extracted pages into a ParsedFiling without PDF dependencies."""
    clean_toc = [(int(lvl), str(title).strip(), int(pg)) for lvl, title, pg in toc
                 if 0 <= int(pg) < len(pages) and str(title).strip()]
    clean_heads = [h if isinstance(h, Heading) else Heading(**h) for h in headings]
    return ParsedFiling(pages=list(pages), headings=clean_heads, toc=clean_toc,
                        parser=parser, build_ms=float(build_ms))


def save_parsed(parsed, path):
    payload = {
        "parser": parsed.parser,
        "build_ms": parsed.build_ms,
        "pages": parsed.pages,
        "toc": [list(entry) for entry in parsed.toc],
        "headings": [asdict(h) for h in parsed.headings],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload))


def load_parsed(path):
    data = json.loads(Path(path).read_text())
    return parse_filing_from_pages(
        data["pages"],
        toc=[tuple(x) for x in data.get("toc", ())],
        headings=[Heading(**h) for h in data.get("headings", ())],
        parser=data.get("parser", "cached"),
        build_ms=data.get("build_ms", 0.0),
    )


def _is_bold_span(span):
    flags = span.get("flags", 0)
    font = span.get("font", "")
    return bool(flags & 16) or any(tok in font.lower() for tok in ("bold", "black", "heavy", "semibold"))


def _cluster_spans_into_rows(spans, y_tol=3.5):
    """Group dict-mode spans into reading-order visual rows sorted left-to-right."""
    ordered = sorted(spans, key=lambda s: ((s[1] + s[3]) / 2.0, s[0]))
    rows = []
    for sp in ordered:
        y_mid = (sp[1] + sp[3]) / 2.0
        if rows and abs(y_mid - rows[-1][0]) <= y_tol:
            row = rows[-1]
            row[1].append(sp)
            # Running mean keeps multi-span rows anchored tightly.
            n = len(row[1])
            row[0] = (row[0] * (n - 1) + y_mid) / n
        else:
            rows.append([y_mid, [sp]])
    return [sorted(r[1], key=lambda s: s[0]) for r in rows]


def _merge_row_cells(row_spans, median_size):
    """Merge tightly spaced spans into cells while preserving wider column gaps."""
    gap_limit = max(8.0, median_size * 0.9)
    cells = []
    max_gap = 0.0
    for x0, y0, x1, y1, text, size, bold in row_spans:
        if not text:
            continue
        if cells:
            prev_x1 = cells[-1][1]
            gap = x0 - prev_x1
            prev_text = cells[-1][2].strip()
            # Keep standalone currency symbols attached to the adjacent number.
            attach_currency = prev_text in ("$", "€", "£") and gap <= gap_limit * 4.5
            if gap <= gap_limit or attach_currency:
                sep = "" if (attach_currency or gap <= 0.4) else " "
                cells[-1][1] = max(prev_x1, x1)
                cells[-1][2] = f"{cells[-1][2]}{sep}{text}"
                cells[-1][3] = max(cells[-1][3], size)
                cells[-1][4] = cells[-1][4] and bold
                continue
            max_gap = max(max_gap, gap)
        cells.append([x0, x1, text, size, bold])
    cleaned = [(c[0], c[1], " ".join(c[2].split()), c[3], c[4]) for c in cells if c[2].strip()]
    return cleaned, max_gap


def _is_table_row(cells, max_gap, median_size):
    if len(cells) >= 3 and max_gap >= max(10.0, median_size * 1.1):
        return True
    if len(cells) >= 2 and max_gap >= max(14.0, median_size * 1.5):
        non_empty = [c[2] for c in cells if c[2].strip()]
        if len(non_empty) >= 2 and VALUE_CELL_RE.fullmatch(non_empty[-1]):
            return True
        if len(non_empty) >= 2 and all(YEAR_RE.fullmatch(t) for t in non_empty[-2:]):
            return True
    return False


def _format_markdown_table(table_rows):
    width = max(len(r) for r in table_rows)
    padded = [r + [""] * (width - len(r)) for r in table_rows]
    # Escape literal pipes inside cells so row structure stays clean.
    esc = lambda cell: cell.replace("|", "\\|").strip()
    lines = ["| " + " | ".join(esc(c) for c in padded[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return lines


def _heading_level(text, size, median_size):
    if re.match(r"(?i)^part\s+[ivx0-9]+\b", text):
        return 1
    if re.match(r"(?i)^item\s+\d+[a-z]?\.?\b", text):
        return 2
    if size >= median_size * 1.25:
        return 1
    if size >= median_size * 1.12:
        return 2
    return 3


def format_structured_page(raw_spans, page_idx, median_size):
    """Convert raw visual spans `(x0, y0, x1, y1, text, size, bold)` into structured text + headings."""
    if not raw_spans:
        return "", []
    rows = _cluster_spans_into_rows(raw_spans)
    out_lines = []
    headings = []
    table_buf = []

    def flush_table():
        if not table_buf:
            return
        if len(table_buf) >= 2:
            out_lines.extend(_format_markdown_table(table_buf))
        else:
            out_lines.append(" | ".join(table_buf[0]))
        table_buf.clear()

    for row_spans in rows:
        cells, max_gap = _merge_row_cells(row_spans, median_size)
        if not cells:
            continue
        if _is_table_row(cells, max_gap, median_size):
            table_buf.append([c[2] for c in cells])
            continue
        flush_table()
        line_text = " ".join(c[2] for c in cells).strip()
        if not line_text:
            continue
        avg_size = sum(c[3] * len(c[2]) for c in cells) / max(1, sum(len(c[2]) for c in cells))
        all_bold = all(c[4] for c in cells)
        alpha_count = sum(ch.isalpha() for ch in line_text)
        short_bold = (
            all_bold
            and len(line_text) <= 65
            and len(line_text.split()) <= 9
            and line_text[0].isupper()
            and not line_text.endswith((",", ".", ";", ":"))
        )
        looks_heading = (
            alpha_count >= 4
            and len(line_text) <= 105
            and line_text.casefold() != "table of contents"
            and not PAGE_NUM_RE.fullmatch(line_text)
            and not VALUE_CELL_RE.fullmatch(line_text)
            and not line_text.startswith(('"', "“", "'", "‘"))
            and (
                short_bold
                or avg_size >= median_size * 1.12
                or bool(HEADING_RE.match(line_text))
                or (line_text.isupper() and alpha_count >= 6 and len(line_text) <= 85)
            )
        )
        if looks_heading:
            level = _heading_level(line_text, avg_size, median_size)
            headings.append(Heading(page=page_idx, text=line_text, level=level,
                                    font_size=round(avg_size, 2), bold=all_bold))
        out_lines.append(line_text)

    flush_table()
    return "\n".join(out_lines), headings


def _parse_pymupdf(pdf_path):
    import pymupdf

    t0 = perf_counter()
    with pymupdf.open(str(pdf_path)) as doc:
        pages = [page.get_text() for page in doc]
        toc = [(lvl, title.strip(), pg - 1) for lvl, title, pg in doc.get_toc()
               if 1 <= pg <= len(pages) and title.strip()]
    return ParsedFiling(pages=pages, headings=[], toc=toc, parser="pymupdf",
                        build_ms=1000 * (perf_counter() - t0))


def _parse_pymupdf_structured(pdf_path):
    import pymupdf

    t0 = perf_counter()
    all_page_spans = []
    size_samples = []
    with pymupdf.open(str(pdf_path)) as doc:
        n_pages = len(doc)
        toc = [(lvl, title.strip(), pg - 1) for lvl, title, pg in doc.get_toc()
               if 1 <= pg <= n_pages and title.strip()]
        for page in doc:
            d = page.get_text("dict")
            spans = []
            for block in d.get("blocks", ()):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", ()):
                    for sp in line.get("spans", ()):
                        text = sp.get("text", "").strip()
                        if not text:
                            continue
                        x0, y0, x1, y1 = sp["bbox"]
                        size = float(sp.get("size", 10.0))
                        bold = _is_bold_span(sp)
                        spans.append((x0, y0, x1, y1, text, size, bold))
                        if len(text) >= 4 and not VALUE_CELL_RE.fullmatch(text):
                            size_samples.append(size)
            all_page_spans.append(spans)
    med = float(median(size_samples)) if size_samples else 10.0
    pages = []
    headings = []
    for p_idx, spans in enumerate(all_page_spans):
        text, page_heads = format_structured_page(spans, p_idx, med)
        pages.append(text)
        headings.extend(page_heads)
    return ParsedFiling(pages=pages, headings=headings, toc=toc,
                        parser="pymupdf-structured", build_ms=1000 * (perf_counter() - t0))


def _parse_docling(pdf_path):
    import pymupdf
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    t0 = perf_counter()
    with pymupdf.open(str(pdf_path)) as doc:
        n_pages = len(doc)
        toc = [(lvl, title.strip(), pg - 1) for lvl, title, pg in doc.get_toc()
               if 1 <= pg <= n_pages and title.strip()]

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    opts.table_structure_options.mode = TableFormerMode.FAST
    opts.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    result = converter.convert(str(pdf_path))
    document = result.document

    page_chunks = [[] for _ in range(n_pages)]
    headings = []
    for item, level in document.iterate_items():
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        page_idx = int(prov[0].page_no) - 1
        if not (0 <= page_idx < n_pages):
            continue
        label = str(getattr(item, "label", "")).lower()
        if "table" in label and hasattr(item, "export_to_markdown"):
            try:
                md = item.export_to_markdown(doc=document).strip()
            except TypeError:
                md = item.export_to_markdown().strip()
            if md:
                page_chunks[page_idx].append(md)
        elif hasattr(item, "text") and item.text:
            text = " ".join(str(item.text).split())
            if not text:
                continue
            if "header" in label or "title" in label:
                h_level = 1 if ("title" in label or level <= 1) else min(4, int(level))
                headings.append(Heading(page=page_idx, text=text, level=h_level, bold=True))
            page_chunks[page_idx].append(text)
    pages = ["\n\n".join(chunks) for chunks in page_chunks]
    return ParsedFiling(pages=pages, headings=headings, toc=toc, parser="docling",
                        build_ms=1000 * (perf_counter() - t0))


def overlay_page_text(pages, replacements):
    """Return a copy of `pages` with selected physical pages replaced by higher-resolution text."""
    out = list(pages)
    for page, text in replacements.items():
        idx = int(page)
        if not 0 <= idx < len(out):
            raise ValueError(f"Replacement page {idx} is outside 0..{len(out) - 1}")
        out[idx] = text
    return out


def extract_selected_pdf_pages(pdf_path, page_ids, dest):
    """Write a subset PDF containing `page_ids` in order; return the source page IDs kept."""
    import pymupdf

    kept = []
    seen = set()
    with pymupdf.open(str(pdf_path)) as src:
        n_pages = len(src)
        for page in page_ids:
            if type(page) is not int or not 0 <= page < n_pages:
                raise ValueError(f"Invalid page id {page!r} for {n_pages}-page PDF")
            if page not in seen:
                seen.add(page)
                kept.append(page)
        subset = pymupdf.open()
        for page in kept:
            subset.insert_pdf(src, from_page=page, to_page=page)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        subset.save(str(dest))
        subset.close()
    return kept


def parse_selected_pages(pdf_path, page_ids, parser="docling"):
    """Parse only the requested physical pages and map subset output back to source IDs."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "subset.pdf"
        mapping = extract_selected_pdf_pages(pdf_path, page_ids, dest)
        parsed = parse_filing(dest, parser=parser)
        if len(parsed.pages) != len(mapping):
            raise ValueError(
                f"Subset parse produced {len(parsed.pages)} pages for {len(mapping)} source IDs"
            )
        replacements = {src: parsed.pages[i] for i, src in enumerate(mapping)}
        return replacements, parsed.build_ms


def refine_ranked_pages(pdf_path, pages, page_ids, parser="docling"):
    """Overlay higher-resolution text onto already-ranked physical pages only."""
    replacements, build_ms = parse_selected_pages(pdf_path, page_ids, parser=parser)
    return overlay_page_text(pages, replacements), replacements, build_ms


def parse_filing(pdf_path, parser="pymupdf"):
    """Parse a PDF filing into exact 0-based physical pages with optional layout metadata."""
    if parser == "pymupdf":
        return _parse_pymupdf(pdf_path)
    if parser == "pymupdf-structured":
        return _parse_pymupdf_structured(pdf_path)
    if parser == "docling":
        return _parse_docling(pdf_path)
    raise ValueError(f"Unknown parser: {parser}")
