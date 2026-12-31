"""Stdlib-only PageIndex hierarchical tree construction and top-layer navigation."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
import re

from queries import CONCEPT_EXPANSIONS, STMT_RULES, decompose_query
from retrieval import tokenize
from router import JUDGMENT_RE, search_slot_reserved
from structured import HEADING_RE, norm_token, normalize_text, rrf

TOC_LINE_RE = re.compile(
    r"^\s*(?P<title>(?:PART\s+[IVX0-9]+|ITEM\s+\d+[A-Z]?\.?|Note\s+\d+[\.\-]|\w.*?))(?:\.{2,}|\s{2,}|\s+)(?P<page>\d{1,3})\s*$",
    re.I,
)
TOC_START_RE = re.compile(
    r"^(?:PART\s+[IVX0-9]+|ITEM\s+\d+[A-Z]?\.?\b|Note\s+\d+[\.\s\-]|Consolidated\s+(?:Statements?|Balance)|"
    r"Statements?\s+of\s+(?:Operations|Income|Earnings|Cash\s+Flows|Financial\s+Position|Changes)|"
    r"Management[’']?s\s+Discussion|Overview\b|Results\s+of\s+Operations|Performance\s+by|"
    r"Financial\s+Condition\s+and\s+Liquidity|Critical\s+Accounting|Risk\s+Factors|Business\b)",
    re.I,
)
PART_RE = re.compile(r"^part\s+[ivx0-9]+\b", re.I)
ITEM_RE = re.compile(r"^item\s+\d+[a-z]?\.?\b", re.I)
NOTE_RE = re.compile(r"^note\s+\d+[\.\s\-]", re.I)
NUMERIC_ONLY_RE = re.compile(r"^[\s\d,.()%$€£+−–—-]+$")

STMT_NODE_TERMS = {
    "IS": ("income", "operation", "earning", "revenue", "sale"),
    "BS": ("balance", "sheet", "financial position", "asset", "liabilit"),
    "CF": ("cash flow", "investing", "financing"),
}
NARRATIVE_NODE_TERMS = (
    "md&a", "management", "discussion", "overview", "results of operations",
    "performance", "liquidity", "highlight", "press release", "summary",
    "business", "executive", "segment", "geographic", "acquisition",
    "capital", "debt", "risk",
)


@dataclass
class TreeNode:
    node_id: str
    title: str
    level: int
    start_page: int
    end_page: int
    summary: str = ""
    children: list["TreeNode"] = field(default_factory=list)

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "title": self.title,
            "level": self.level,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "summary": self.summary,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            node_id=data["node_id"],
            title=data["title"],
            level=int(data["level"]),
            start_page=int(data["start_page"]),
            end_page=int(data["end_page"]),
            summary=data.get("summary", ""),
            children=[cls.from_dict(c) for c in data.get("children", ())],
        )


def flatten(nodes, ancestors=()):
    """Yield `(node, ancestor_titles)` in pre-order."""
    out = []
    for node in nodes:
        out.append((node, ancestors))
        if node.children:
            out.extend(flatten(node.children, (*ancestors, node.title)))
    return out


def _clean_title(title):
    cleaned = re.sub(r"\.{2,}", " ", str(title))
    cleaned = " ".join(cleaned.split()).strip(" |:-.")
    return cleaned[:100]


def _page_summary(pages, start_page, end_page, title):
    title_low = title.casefold()
    bits = []
    seen = set()
    for p in range(start_page, min(end_page + 1, start_page + 2)):
        for raw in pages[p].splitlines():
            ln = " ".join(raw.split()).strip()
            if not ln or len(ln) < 6 or len(ln) > 95:
                continue
            low = ln.casefold()
            if low == "table of contents" or low == title_low or low in seen:
                continue
            if NUMERIC_ONLY_RE.fullmatch(ln) or ln.startswith("|---"):
                continue
            if ln.startswith("|"):
                first = ln.split("|")[1].strip() if len(ln.split("|")) > 2 else ""
                if len(first) < 4 or NUMERIC_ONLY_RE.fullmatch(first) or first.casefold() in seen:
                    continue
                seen.add(first.casefold())
                bits.append(first)
            elif HEADING_RE.match(ln) or (ln.isupper() and sum(c.isalpha() for c in ln) >= 5):
                seen.add(low)
                bits.append(ln)
            elif not bits:
                seen.add(low)
                bits.append(ln)
            if sum(len(b) for b in bits) >= 110 or len(bits) >= 3:
                break
        if sum(len(b) for b in bits) >= 110 or len(bits) >= 3:
            break
    summary = "; ".join(bits)
    return summary[:120]


def _assign_ids_and_ranges(entries, n_pages, max_nodes):
    """Turn flat `(level, title, start_page)` entries into a bounded hierarchy covering all pages."""
    # Deduplicate exact (title, start_page) and sort by physical page then level.
    seen = set()
    clean = []
    for level, title, pg in entries:
        t = _clean_title(title)
        if not t or not (0 <= pg < n_pages):
            continue
        key = (t.casefold(), pg)
        if key in seen:
            continue
        seen.add(key)
        clean.append((max(1, int(level)), t, int(pg)))
    clean.sort(key=lambda x: (x[2], x[0]))
    if not clean:
        return []

    # Collapse if too many entries (e.g. 340+ PDF bookmarks) while keeping major levels & distinct pages.
    if len(clean) > max_nodes:
        kept = []
        # Always keep level <= 2 first, then fill evenly across remaining pages.
        majors = [e for e in clean if e[0] <= 2]
        if len(majors) >= max_nodes:
            # Keep distinct pages prioritizing level 1, then evenly stride.
            lvl1 = [e for e in majors if e[0] == 1]
            if lvl1 and len(lvl1) <= max_nodes:
                rem = [e for e in majors if e[0] == 2]
                step = max(1, math.ceil(len(rem) / max(1, max_nodes - len(lvl1))))
                kept = sorted(lvl1 + rem[::step], key=lambda x: (x[2], x[0]))[:max_nodes]
            else:
                step = max(1, math.ceil(len(majors) / max_nodes))
                kept = majors[::step][:max_nodes]
        else:
            minors = [e for e in clean if e[0] > 2]
            slots = max_nodes - len(majors)
            step = max(1, math.ceil(len(minors) / max(1, slots)))
            kept = sorted(majors + minors[::step], key=lambda x: (x[2], x[0]))[:max_nodes]
        clean = kept

    # Compute inclusive end_page for each node (nested stack based on level).
    nodes = [
        TreeNode(node_id="", title=t, level=lvl, start_page=pg, end_page=n_pages - 1)
        for lvl, t, pg in clean
    ]
    for i, node in enumerate(nodes):
        end = n_pages - 1
        for j in range(i + 1, len(nodes)):
            if nodes[j].level <= node.level and nodes[j].start_page > node.start_page:
                end = nodes[j].start_page - 1
                break
            if nodes[j].level <= node.level and nodes[j].start_page == node.start_page:
                end = node.start_page
                break
        node.end_page = max(node.start_page, min(n_pages - 1, end))

    # Build nested children list.
    roots = []
    stack = []
    for node in nodes:
        while stack and stack[-1].level >= node.level:
            stack.pop()
        if stack:
            stack[-1].children.append(node)
        else:
            roots.append(node)
        stack.append(node)

    # Guarantee coverage of leading and trailing pages.
    if roots and roots[0].start_page > 0:
        roots.insert(0, TreeNode(node_id="", title="Cover / Front Matter", level=1,
                                 start_page=0, end_page=roots[0].start_page - 1))
    max_end = max(n.end_page for n in roots)
    if max_end < n_pages - 1:
        roots.append(TreeNode(node_id="", title="Appendix / Remaining Pages", level=1,
                              start_page=max_end + 1, end_page=n_pages - 1))

    # Assign stable pre-order node IDs.
    counter = 0

    def assign(lst):
        nonlocal counter
        for node in lst:
            counter += 1
            node.node_id = f"n{counter}"
            assign(node.children)

    assign(roots)
    return roots


def _level_for_title(title):
    if PART_RE.match(title):
        return 1
    if ITEM_RE.match(title):
        return 1
    if NOTE_RE.match(title):
        return 2
    if re.match(r"(?i)^(?:consolidated|statements?\s+of|management|report\s+of\s+independent)", title):
        return 2
    return 3


def extract_printed_toc(pages):
    """Parse printed SEC Table of Contents on pages 0..6 and calibrate printed->physical offset."""
    n_pages = len(pages)
    raw_entries = []
    toc_pages = min(7, n_pages)
    for p in range(toc_pages):
        lines = [" ".join(ln.split()).strip() for ln in pages[p].splitlines() if ln.strip()]
        if not lines:
            continue
        first_chunk = " ".join(lines).casefold()
        if "table of contents" not in first_chunk and "index" not in first_chunk and "part i" not in first_chunk:
            continue
        i = 0
        while i < len(lines):
            ln = lines[i]
            # Handle markdown pipe rows from structured parsers.
            if ln.startswith("|") and ln.endswith("|"):
                parts = [c.strip() for c in ln.strip("|").split("|") if c.strip()]
                if len(parts) >= 2 and parts[-1].isdigit():
                    pg = int(parts[-1])
                    title = " ".join(parts[:-1])
                    if 1 <= pg <= n_pages and len(title) >= 3 and re.search(r"[A-Za-z]", title):
                        raw_entries.append((_level_for_title(title), title, pg))
                i += 1
                continue

            m = TOC_LINE_RE.match(ln)
            if m:
                title, pg = m.group("title").strip(), int(m.group("page"))
                if 1 <= pg <= n_pages and len(title) >= 3 and not title.isdigit():
                    if TOC_START_RE.match(title) or "page" not in title.casefold():
                        raw_entries.append((_level_for_title(title), title, pg))
                i += 1
                continue

            # Split-line TOC (common in PyMuPDF): label on line i (and maybe i+1), page number on next line.
            if TOC_START_RE.match(ln) and not ln.isdigit():
                label = ln
                j = i + 1
                if j < len(lines) and not lines[j].isdigit() and len(lines[j]) <= 70 and not TOC_START_RE.match(lines[j]):
                    label = f"{label} {lines[j]}"
                    j += 1
                if j < len(lines) and re.fullmatch(r"\d{1,3}", lines[j]):
                    pg = int(lines[j])
                    if 1 <= pg <= n_pages:
                        raw_entries.append((_level_for_title(label), label, pg))
                        i = j + 1
                        continue
            i += 1

    # Deduplicate by (title_key, printed_page).
    seen = set()
    entries = []
    for lvl, title, pg in raw_entries:
        t = _clean_title(title)
        if not t or t.casefold() in ("table of contents", "beginning page", "page"):
            continue
        key = (t.casefold(), pg)
        if key not in seen:
            seen.add(key)
            entries.append((lvl, t, pg))

    if len({pg for _, _, pg in entries}) < 5:
        return []

    # Calibrate printed_page -> physical_page offset by checking anchor titles in the body.
    offsets = []
    norm_pages = [" ".join(normalize_text(p).casefold().split()) for p in pages]
    check = sorted(entries, key=lambda x: (-len(x[1]), x[2]))[:24]
    for _, title, printed_pg in check:
        needle = re.sub(r"[^a-z0-9 ]+", " ", title.casefold())
        needle = " ".join(w for w in needle.split() if len(w) >= 3)
        if len(needle) < 8:
            continue
        # Search around printed_pg - 1 (offsets typically in [-6, +6]).
        hits = []
        lo = max(2, printed_pg - 7)
        hi = min(n_pages, printed_pg + 7)
        for phys in range(lo, hi):
            if needle[:24] in norm_pages[phys]:
                hits.append(phys - printed_pg)
        if len(hits) == 1:
            offsets.append(hits[0])
    if offsets:
        best_offset, count = Counter(offsets).most_common(1)[0]
        offset = best_offset if count >= 2 else -1
    else:
        offset = -1

    mapped = [(lvl, t, pg + offset) for lvl, t, pg in entries if 0 <= pg + offset < n_pages]
    if len({pg for _, _, pg in mapped}) < 5:
        return []
    return mapped


def extract_heading_tree(parsed):
    """Fallback tree builder from layout headings (or regex scan) plus opening narrative split."""
    n_pages = len(parsed.pages)
    raw = []
    if parsed.headings:
        freq = Counter(_clean_title(h.text).casefold() for h in parsed.headings)
        for h in parsed.headings:
            t = _clean_title(h.text)
            if not t or freq[t.casefold()] >= 3:
                continue
            raw.append((min(3, h.level), t, h.page))
    else:
        line_freq = Counter()
        per_page = []
        for p, text in enumerate(parsed.pages):
            cands = []
            for ln in text.splitlines():
                s = " ".join(ln.split()).strip()
                if not s or len(s) > 95 or s.casefold() == "table of contents" or NUMERIC_ONLY_RE.fullmatch(s):
                    continue
                if HEADING_RE.match(s) or (s.isupper() and sum(c.isalpha() for c in s) >= 6):
                    cands.append(s)
                    line_freq[s.casefold()] += 1
            per_page.append(cands)
        for p, cands in enumerate(per_page):
            for s in cands:
                if line_freq[s.casefold()] < 3:
                    raw.append((_level_for_title(s), s, p))

    # Ensure opening narrative/highlights pages form an explicit section distinct from financial tables.
    first_table_page = next(
        (p for p, text in enumerate(parsed.pages)
         if text.count("|") >= 10 or re.search(r"(?i)consolidated\s+(?:statements?|balance)", text)),
        None,
    )
    has_opening = any(pg == 0 for _, _, pg in raw)
    if not has_opening and n_pages > 0:
        opening_level = 1
        raw.insert(0, (opening_level, "Highlights / Opening Narrative", 0))
    if first_table_page is not None and first_table_page > 0:
        idx_tbl = next((i for i, (_, _, pg) in enumerate(raw) if pg == first_table_page), None)
        if idx_tbl is None:
            raw.append((1, "Financial Statements / Tables", first_table_page))
        else:
            _, t_tbl, pg_tbl = raw[idx_tbl]
            raw[idx_tbl] = (1, t_tbl, pg_tbl)
    return raw


def build_tree_with_meta(parsed, max_nodes=75):
    """Build PageIndex outline tree with automatic 3-tier hierarchy; returns `(nodes, source)`."""
    n_pages = len(parsed.pages)
    if n_pages == 0:
        return [], "empty"

    # Tier 1: embedded PDF bookmarks.
    toc_pages = {pg for _, _, pg in parsed.toc if 0 <= pg < n_pages}
    if len(toc_pages) >= 5:
        nodes = _assign_ids_and_ranges(parsed.toc, n_pages, max_nodes)
        source = "bookmarks"
    else:
        # Tier 2: printed SEC Table of Contents.
        printed = extract_printed_toc(parsed.pages)
        if printed:
            nodes = _assign_ids_and_ranges(printed, n_pages, max_nodes)
            source = "printed_toc"
        else:
            # Tier 3: visual/structural headings fallback.
            fallback = extract_heading_tree(parsed)
            if fallback:
                nodes = _assign_ids_and_ranges(fallback, n_pages, max_nodes)
                source = "headings"
            else:
                nodes = []
                source = "chunks"

    if not nodes:
        step = max(1, math.ceil(n_pages / min(10, max(1, max_nodes))))
        chunks = [(1, f"Section {i // step + 1}", i) for i in range(0, n_pages, step)]
        nodes = _assign_ids_and_ranges(chunks, n_pages, max_nodes)
        source = "chunks"

    for node, _ in flatten(nodes):
        if node.title == "Appendix / Remaining Pages":
            window = "\n".join(parsed.pages[node.start_page:min(n_pages, node.start_page + 10)]).casefold()
            if "consolidated balance sheet" in window or "consolidated statements of operations" in window or "consolidated statement of income" in window:
                node.title = "Consolidated Financial Statements (Appendix / F-pages)"
        if not node.summary:
            node.summary = _page_summary(parsed.pages, node.start_page, node.end_page, node.title)
    return nodes, source


def build_tree(parsed, max_nodes=75):
    """Build PageIndex outline tree; see `build_tree_with_meta` to also retrieve the hierarchy source."""
    nodes, _ = build_tree_with_meta(parsed, max_nodes=max_nodes)
    return nodes


def render_tree(nodes, max_chars=12000, summary_chars=55):
    """Render compact indented outline text for LLM PageIndex navigation."""
    lines = []
    total = 0

    def walk(lst, depth):
        nonlocal total
        for node in lst:
            indent = "  " * depth
            pages_str = (f"p.{node.start_page}" if node.start_page == node.end_page
                         else f"pp.{node.start_page}-{node.end_page}")
            summ_text = node.summary[:summary_chars].rstrip(" ;") if (node.summary and summary_chars > 0) else ""
            summ = f": {summ_text}" if summ_text else ""
            line = f"{indent}[{node.node_id}] {node.title} ({pages_str}){summ}"
            if total + len(line) + 1 > max_chars:
                return False
            lines.append(line)
            total += len(line) + 1
            if not walk(node.children, depth + 1):
                return False
        return True

    walk(nodes, 0)
    return "\n".join(lines)


def _node_tokens(text):
    return {norm_token(t) for t in tokenize(normalize_text(text)) if len(t) >= 2}


def navigate_tree_lexical(nodes, question, max_nodes=4):
    """Zero-LLM top-layer navigator scoring tree nodes using decomposed query terms and statement hints."""
    flat = flatten(nodes)
    if not flat:
        return []
    total_pages = max(n.end_page for n, _ in flat) + 1
    clean, enriched, stmts = decompose_query(question)
    q_low = question.casefold()
    q_toks = _node_tokens(clean) | _node_tokens(enriched)
    for pat, extra in CONCEPT_EXPANSIONS:
        if re.search(pat, question, re.I):
            q_toks |= _node_tokens(extra)

    # Detect which financial statement branches apply.
    target_stmts = set()
    for pat, specs in STMT_RULES:
        if re.search(pat, question, re.I):
            for _, st in specs:
                target_stmts.add(st)
    if re.search(r"cash flow", q_low):
        target_stmts.add("CF")
    if re.search(r"balance sheet|financial position", q_low):
        target_stmts.add("BS")
    if re.search(r"income statement|statement of income|statement of operations", q_low):
        target_stmts.add("IS")
    is_narrative = bool(JUDGMENT_RE.search(question)) or bool(
        re.search(r"\b(acquisitions?|ceo|chief executive|region|segment|growth|margin|drove|driver|retiree|pension|debt)\b", q_low)
    )

    doc_texts = [f"{n.title} {' '.join(anc)} {n.summary}" for n, anc in flat]
    doc_tok_sets = [_node_tokens(t) for t in doc_texts]
    df = Counter(tok for s in doc_tok_sets for tok in s)
    n_docs = len(flat)

    scored = []
    for idx, (node, anc) in enumerate(flat):
        title_toks = _node_tokens(node.title)
        anc_toks = _node_tokens(" ".join(anc))
        summ_toks = _node_tokens(node.summary)
        full_toks = doc_tok_sets[idx]
        t_low = f"{node.title} {' '.join(anc)}".casefold()

        # Strongly prefer title/ancestor hits; keep summary weight small to avoid footer noise.
        lex = 0.0
        for tok in q_toks & full_toks:
            idf = math.log((n_docs + 1) / (df[tok] + 0.5))
            if tok in title_toks:
                boost = 2.5
            elif tok in anc_toks:
                boost = 1.2
            elif tok in summ_toks:
                boost = 0.25
            else:
                boost = 0.5
            lex += idf * boost

        stmt_boost = 0.0
        for st in target_stmts:
            if any(phrase in t_low for phrase in STMT_NODE_TERMS[st]):
                stmt_boost += 3.0
        if target_stmts and ("financial statement" in t_low or "item 8" in t_low):
            stmt_boost += 2.2

        narr_boost = 0.0
        if is_narrative and any(term in t_low for term in NARRATIVE_NODE_TERMS):
            narr_boost += 2.0

        # Penalize administrative sections unless explicitly queried.
        admin_pen = 0.0
        if any(w in t_low for w in ("signature", "forward-looking", "risk factor", "unresolved staff", "mine safety", "exhibit")):
            if not any(w in q_low for w in ("risk", "exhibit", "sign", "mine", "staff")):
                admin_pen = -3.0

        span = node.end_page - node.start_page + 1
        span_frac = span / max(1, total_pages)
        # Prefer focused child sections over sweeping containers when scores are close.
        specificity = 1.0 / (1.0 + 0.8 * span_frac)
        raw_score = max(0.0, lex + stmt_boost + narr_boost + admin_pen)
        score = raw_score * specificity + (0.20 if not node.children else 0.0) * (raw_score > 0)
        scored.append((score, raw_score, span, node))

    scored.sort(key=lambda x: (-x[0], x[2], x[3].start_page))
    chosen = []
    covered_ranges = []
    for score, raw_score, span, node in scored:
        if raw_score <= 0 and chosen:
            break
        # Skip huge parent if a child already covers part of it cleanly.
        if any(s >= node.start_page and e <= node.end_page for s, e in covered_ranges) and span > 15:
            continue
        chosen.append({
            "node_id": node.node_id,
            "title": node.title,
            "start_page": node.start_page,
            "end_page": node.end_page,
            "score": round(score, 4),
        })
        covered_ranges.append((node.start_page, node.end_page))
        if len(chosen) >= max_nodes:
            break
    if not chosen and flat:
        first = flat[0][0]
        chosen.append({"node_id": first.node_id, "title": first.title,
                       "start_page": first.start_page, "end_page": first.end_page, "score": 0.0})
    return chosen


def pageindex_prompt(nodes, question, max_nodes=4):
    """Build strict-JSON prompt messages and schema for LLM PageIndex top-layer navigation."""
    outline = render_tree(nodes)
    system = (
        "You are navigating a financial filing's Table of Contents tree (PageIndex top layer). "
        f"Pick up to {max_nodes} node IDs most likely to contain the exact evidence needed to "
        "answer the question. Prefer specific leaf sections (statements, notes, MD&A subsections, "
        "or earnings highlights) over giant parent items unless multiple children are needed. "
        "Return JSON matching the schema with only valid node IDs from the tree."
    )
    user = f"Question: {question}\n\nDocument Tree:\n{outline}"
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["nodes", "reason"],
        "properties": {
            "nodes": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": max_nodes,
            },
            "reason": {"type": "string", "maxLength": 400},
        },
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], schema


def parse_llm_selection(raw_json, nodes, max_nodes=4):
    """Validate LLM-selected node IDs strictly against the filing tree."""
    by_id = {n.node_id: n for n, _ in flatten(nodes)}
    try:
        parsed = json.loads(raw_json)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("nodes"), list):
        return []
    chosen = []
    seen = set()
    for nid in parsed["nodes"]:
        if isinstance(nid, str) and nid in by_id and nid not in seen:
            seen.add(nid)
            node = by_id[nid]
            chosen.append({
                "node_id": node.node_id,
                "title": node.title,
                "start_page": node.start_page,
                "end_page": node.end_page,
            })
            if len(chosen) >= max_nodes:
                break
    return chosen


def search_pageindex(index, nodes, question, *, selected_nodes=None, k=5, max_nodes=4,
                     mode="hybrid", tree_weight=1.0, safety_weight=0.7):
    """Run PageIndex top-layer branch selection followed by FieldBM25 + slot ranking."""
    if mode not in ("strict", "hybrid"):
        raise ValueError(f"Unknown PageIndex mode: {mode}")
    chosen = (navigate_tree_lexical(nodes, question, max_nodes=max_nodes)
              if selected_nodes is None else list(selected_nodes)[:max_nodes])

    # Expand selected nodes into candidate pages with best node rank preserved.
    node_rank = {}
    tree_pages = []
    seen = set()
    for i, sel in enumerate(chosen):
        for p in range(sel["start_page"], sel["end_page"] + 1):
            if p not in seen:
                seen.add(p)
                tree_pages.append(p)
                node_rank[p] = i + 1

    # Score full filing once so in-branch ranking can rescue pages ranked outside global top-25.
    n_total = len(index.lengths)
    full_all = search_slot_reserved(index, question, k=max(k, n_total))
    full_top = full_all[:max(k, 25)]

    branch_only = [(p, s) for p, s in full_all if p in seen]
    # Combine in-branch FieldBM25+slot rank with top-layer node priority rank.
    node_prior = [(p, 1.0 / r) for p, r in sorted(node_rank.items(), key=lambda kv: (kv[1], kv[0]))]
    tree_ranking = rrf(branch_only, node_prior, k=max(k, 25), constant=12, weights=(1.0, 0.25))

    if mode == "strict":
        ranking = tree_ranking[:k] if tree_ranking else full_top[:k]
    else:
        ranking = rrf(tree_ranking, full_top, k=k, constant=12, weights=(tree_weight, safety_weight))

    return {
        "ranking": ranking,
        "selected_nodes": chosen,
        "candidate_pages": sorted(seen),
    }
