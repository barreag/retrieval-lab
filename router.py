"""Stdlib-only multi-statement slot reservation and runtime routing signals."""
import math
import re

from queries import decompose_query, strip_boilerplate
from structured import FieldBM25, NoSearchableText, rrf, search_decomposed

JUDGMENT_RE = re.compile(
    r"\b(drove|driver|why|explain|consistent|high growth|capital[\s-]+intensive|"
    r"expect(?:ed)? to|compare|previous|experience|major acquisitions|worst|best|"
    r"stable trend|useful metric|relevant metric|has\s+\w+\s+increased)\b",
    re.I,
)

T1_WEIGHTS = {"judgment": 0.40, "flat_margin": 0.40, "no_stmt": 0.20}
AGNOSTIC_T1_WEIGHTS = {"flat_margin": 0.50, "low_top1": 0.50}
T2_DEV_WEIGHTS = {"judgment": 0.45, "flat_margin": 0.25, "low_overlap": 0.30}
T2_AGNOSTIC_WEIGHTS = {"flat_margin": 0.35, "low_overlap": 0.65}

DEFAULT_T1_THRESHOLD = 0.716
DEFAULT_T2_THRESHOLD = 0.769
_DEFAULT_THRESHOLD = object()


def search_slot_reserved(index, question, k=5, depth=20, constant=12, raw_weight=0.25):
    """Allocate top-k slots round-robin across per-statement sub-queries when >=2 statements apply."""
    _, enriched, stmts = decompose_query(question)
    if len(stmts) < 2:
        return search_decomposed(index, question, k=k, depth=depth, constant=constant)
    r_e = index.search(enriched, depth)
    pool_k = max(10, k)
    per_stmt = [
        rrf(index.search(sq, depth), r_e, k=pool_k, constant=constant, weights=(1.0, raw_weight))
        for sq in stmts
    ]
    chosen, seen = [], set()
    for rank_i in range(pool_k):
        for lst in per_stmt:
            if rank_i < len(lst):
                page, _ = lst[rank_i]
                if page not in seen:
                    seen.add(page)
                    chosen.append((page, 1.0 / (len(chosen) + 1)))
                    if len(chosen) == k:
                        return chosen
    return chosen


def extract_signals(question, index, lex_pages, sem_pages=None):
    """Extract normalized [0, 1] runtime signals without consulting offline labels."""
    _, enriched, stmts = decompose_query(question)
    r_e = index.search(enriched, 5)
    top1 = r_e[0][1] if r_e else 0.0
    top5 = r_e[4][1] if len(r_e) >= 5 else 0.0
    flat_margin = min(1.0, top5 / top1) if top1 > 0 else 1.0
    low_top1 = 1.0 / (1.0 + top1 / 5.0)
    signals = {
        "judgment": 1.0 if JUDGMENT_RE.search(question) else 0.0,
        "flat_margin": flat_margin,
        "low_top1": low_top1,
        "no_stmt": 1.0 if not stmts else 0.0,
        "multi_stmt": 1.0 if len(stmts) >= 2 else 0.0,
    }
    if sem_pages is not None:
        p_lex = set(lex_pages[:5])
        p_sem = set(sem_pages[:5])
        union = len(p_lex | p_sem)
        signals["low_overlap"] = 1.0 - (len(p_lex & p_sem) / union if union else 0.0)
    return signals


def compute_risk(signals, weights):
    """Weighted average of configured [0, 1] runtime signals; missing signals fail safe to 1.0."""
    if not weights:
        raise ValueError("weights are required")
    total = 0.0
    weight_sum = 0.0
    for key, w in weights.items():
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"Invalid weight for {key!r}: {w}")
        val = 1.0 if key not in signals else signals[key]
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(f"Signal {key!r} must be in [0, 1], got {val}")
        total += w * val
        weight_sum += w
    if weight_sum <= 0:
        raise ValueError("signal weights must sum to > 0")
    return total / weight_sum


def route_decision(risk, threshold, hard_rule=False,
                   policy_version="router-v1", fitted_policy_version="router-v1"):
    """Fail-safe routing decision mirroring evaldesign.hitl.decide semantics."""
    if policy_version != fitted_policy_version:
        return {"action": "escalate", "reason": "stale_threshold_refit_required"}
    if hard_rule:
        return {"action": "escalate", "reason": "hard_rule"}
    if threshold is None:
        return {"action": "escalate", "reason": "no_feasible_threshold"}
    if not math.isfinite(threshold) or not 0 <= threshold <= math.nextafter(1.0, math.inf):
        return {"action": "escalate", "reason": "invalid_threshold"}
    if risk is None or not math.isfinite(risk) or not 0 <= risk <= 1:
        return {"action": "escalate", "reason": "missing_risk_score"}
    if risk >= threshold:
        return {"action": "escalate", "reason": "risk_threshold"}
    return {"action": "accept", "reason": "below_threshold"}


def route_query(index, question, *, k=5, semantic_search=None, threshold=_DEFAULT_THRESHOLD):
    """Run the same retrieval and routing policy for the CLI and offline evaluation.

    The optional semantic search receives candidate page IDs and the cleaned question.
    The decision concerns the ranking returned here. Escalation is left to the caller.
    """
    lexical = search_slot_reserved(index, question, k=max(k, 15))
    lex_pages = [page for page, _ in lexical]
    ranking = lexical[:k]
    weights = T1_WEIGHTS if semantic_search is None else T2_DEV_WEIGHTS
    if threshold is _DEFAULT_THRESHOLD:
        threshold = DEFAULT_T1_THRESHOLD if semantic_search is None else DEFAULT_T2_THRESHOLD

    semantic = None
    if semantic_search is not None and lexical:
        semantic = semantic_search(lex_pages, strip_boilerplate(question))
        ranking = rrf(lexical, semantic, k=k, constant=12, weights=(1.0, 0.45))

    sem_pages = [page for page, _ in semantic] if semantic is not None else None
    signals = extract_signals(question, index, lex_pages, sem_pages=sem_pages)
    if not ranking:
        return dict(ranking=ranking, risk=None, signals=signals,
                    decision={"action": "escalate", "reason": "no_candidates"})
    if semantic_search is not None and not semantic:
        return dict(ranking=ranking, risk=None, signals=signals,
                    decision={"action": "escalate", "reason": "no_semantic_candidates"})
    risk = compute_risk(signals, weights)
    return dict(ranking=ranking, risk=risk, signals=signals,
                decision=route_decision(risk, threshold))


def route_filing(texts, question, **options):
    """Build a filing index or return an escalation when extraction is empty."""
    try:
        index = FieldBM25(texts)
    except NoSearchableText:
        return dict(ranking=[], risk=None, signals={},
                    decision={"action": "escalate", "reason": "no_searchable_text"})
    return route_query(index, question, **options)
