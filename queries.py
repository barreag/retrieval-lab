"""Experimental query policies. Inputs are limited to the user's question."""
import re

RULES = [
    (r'capex|capital expenditure', 'purchases property plant equipment'),
    (r'quick ratio|working capital|current ratio', 'current assets liabilities cash receivables'),
    (r'segment', 'sales operating income by business segment'),
    (r'fixed asset turnover', 'net sales property plant equipment'),
    (r'cash conversion|dso|dio|dpo', 'accounts receivable inventories payable cost sales'),
    (r'gross margin', 'net sales cost revenue gross profit'),
    (r'operating margin', 'net sales operating income'),
    (r'free cash flow', 'cash provided operating activities purchases property equipment'),
    (r'ppne|pp&e', 'property plant equipment net'),
    (r'dividend', 'cash dividends paid'),
    (r'inventor', 'inventories current assets'),
    (r'total assets', 'assets liabilities equity'),
]
STATEMENTS = [
    (r'cash flow|capex|capital expenditure|dividend', 'consolidated statements cash flows operating investing financing activities'),
    (r'balance sheet|financial position|quick ratio|working capital|current ratio', 'consolidated balance sheets assets liabilities equity'),
    (r'income statement|statement of income|statement of operations', 'consolidated statements operations net income earnings shares'),
]


def rewrite(question, policy):
    if policy == "raw":
        return question
    terms = " ".join(value for pattern, value in RULES + STATEMENTS
                     if re.search(pattern, question, re.I))
    if policy == "expand":
        return question + " " + terms
    if policy == "focus":
        return terms or question
    if policy == "strip":
        return re.split(r'\?\s', question, maxsplit=1)[0]
    raise ValueError(policy)


STOPWORDS = frozenset("""
a an the and or of to in for on with at by from as is are was were be been being
this that these those it its they their them we our us you your he she his her
has have had do does did will would can could should may might must
what which who whom whose where when why how if then than so but not no nor
any all some each every both either neither between among through during into
about over under per based using following give state explain answer question
response details shown outlined information please calculate compute round
decimal place places units percent percents usd million millions billion billions
thousand thousands company companies firm business data figure figures number
numbers value amount roughly approximately primarily referencing agreement
""".split())

BOILERPLATE = [
    re.compile(r"\bif\s+[^.?!]*\bnot\s+a\s+(?:useful|relevant|meaningful|applicable)\s+metric[^.?!]*\.?", re.I),
    re.compile(r"\b(?:give\s+a\s+response|address\s+the\s+question|answer\s+in\s+units|round\s+(?:your\s+)?answer|please\s+(?:state|explain|note|help\s+us\s+compute))[^.?!]*\.?", re.I),
    re.compile(r"\bwe\s+want\s+to\s+calculate\s+a\s+financial\s+metric\.?", re.I),
    re.compile(r"\bhere'?s\s+the\s+question\s*:", re.I),
    re.compile(r"\bin\s+agreement\s+with\s+the\s+information\s+outlined\s+in\s+the\b", re.I),
    re.compile(r"\bwhen\s+primarily\s+referencing\b", re.I),
    re.compile(r"\bby\s+basing\s+your\s+answers?\s+off\s+of\b", re.I),
]

CLAUSE_RE = re.compile(r"[.;?!\n]+")

STMT_TERMS = {
    "IS": "consolidated statements of operations; consolidated statements of income; consolidated statements of earnings; net revenues; net sales; operating income; net income; shares",
    "BS": "consolidated balance sheets; financial position; current assets; current liabilities; total assets; liabilities; equity",
    "CF": "consolidated statements of cash flows; operating activities; investing activities; financing activities",
}

STMT_RULES = [
    (r"capex|capital expenditure", [("purchases of property plant and equipment; capital expenditures", "CF")]),
    (r"quick ratio|working capital|current ratio", [("current assets; current liabilities; cash and cash equivalents; accounts receivable", "BS")]),
    (r"inventory turnover", [("cost of sales; cost of goods sold; net sales", "IS"), ("inventories; current assets", "BS")]),
    (r"cash conversion|\bdso\b|\bdio\b|\bdpo\b", [("cost of sales; net sales; revenue", "IS"), ("accounts receivable; inventories; accounts payable", "BS")]),
    (r"fixed asset turnover", [("net sales; net revenues", "IS"), ("property and equipment; property plant and equipment; total assets", "BS")]),
    (r"capital[\s-]+intensive", [("purchases of property plant and equipment; capital expenditures", "CF"), ("property and equipment; total assets", "BS"), ("net sales; net revenues", "IS")]),
    (r"retention ratio", [("net income; net earnings", "IS"), ("cash dividends paid; dividends paid", "CF")]),
    (r"gross margin", [("net sales; cost of sales; cost of revenue; gross profit", "IS")]),
    (r"operating margin", [("net sales; net revenues; operating income", "IS")]),
    (r"net\s+(?:profit\s+)?margin", [("net sales; net revenues; net income; net earnings", "IS")]),
    (r"free cash flow", [("cash provided by operating activities; purchases of property plant and equipment", "CF")]),
    (r"ppne|pp&e", [("property and equipment; property plant and equipment net", "BS")]),
    (r"inventor", [("inventories; current assets", "BS")]),
    (r"total assets", [("total assets; liabilities; equity", "BS")]),
]

CONCEPT_EXPANSIONS = [
    (r"dividend", "cash dividends paid; common stock dividends"),
    (r"segment", "sales; operating income; business segment"),
    (r"\bdebt\b|borrowing", "long term debt; notes payable; borrowings; credit facilities"),
    (r"retiree|pension|postretirement", "postretirement; pension; benefit obligations; expected benefit payments"),
    (r"top[\s-]?line", "net revenues; net sales"),
]

EXPLICIT_STMTS = [
    (r"cash flow", "CF"),
    (r"balance sheet|financial position", "BS"),
    (r"income statement|statement of income|statement of operations", "IS"),
]


def strip_boilerplate(question):
    text = question
    for pat in BOILERPLATE:
        text = pat.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:!?")
    return cleaned or question


def clean_query(question):
    text = strip_boilerplate(question)
    parts = []
    for clause in CLAUSE_RE.split(text):
        toks = [t for t in re.findall(r"[^\W_]+", clause.casefold()) if t not in STOPWORDS]
        if toks:
            parts.append(" ".join(toks))
    return "; ".join(parts) if parts else question


def decompose_query(question):
    cleaned = clean_query(question)
    by_stmt = {}
    for pat, specs in STMT_RULES:
        if re.search(pat, question, re.I):
            for terms, stmt in specs:
                by_stmt.setdefault(stmt, []).append(terms)
    for pat, stmt in EXPLICIT_STMTS:
        if re.search(pat, question, re.I) and stmt not in by_stmt:
            by_stmt[stmt] = [""]
    extra = [terms for pat, terms in CONCEPT_EXPANSIONS if re.search(pat, question, re.I)]
    stmt_queries = []
    for stmt, parts in by_stmt.items():
        combined = "; ".join(p for p in parts if p)
        stmt_queries.append(f"{combined}; {STMT_TERMS[stmt]}" if combined else STMT_TERMS[stmt])
    enriched_raw = f"{cleaned}; {'; '.join(extra)}" if extra else cleaned
    return cleaned, enriched_raw, stmt_queries
