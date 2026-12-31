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
