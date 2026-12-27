"""Task 5.1w - unsupported-calculation intent (product contract Q04: "Needs a calculation this tool does not run").

The legacy route answers one reported fact or one bounded narrative topic; it never computes ratios, margins,
returns, growth rates or other arithmetic over filing values. A question that ASKS FOR such a computed value is
refused before either route, instead of being silently reduced to a narrative search.

Deliberately narrow: an explicit compute verb in request position, explicit arithmetic, or a derived-metric name
inside a value-asking question. Narrative framings ("how does X describe / explain / say about its margin",
covenant/target/limit/requirement wording) and ratios that filings themselves report (Tier 1 capital, efficiency,
combined, loss, loan-to-deposit ratios, gross margin) are not flagged. Pure function, no I/O.
"""

from __future__ import annotations

import re

_COMPUTE_VERB = re.compile(r"(?:^|[.?!;:]\s*|\b(?:please|can\s+you|could\s+you|help\s+me|i\s+need\s+you\s+to|now)\s+)"
                           r"(?:calculate|compute|derive|work\s+out|figure\s+out)\b")
_ARITHMETIC = re.compile(r"\b(?:divide|divided\s+by|multiply|multiplied\s+by|subtract|minus)\b"
                         r"|\bas\s+a\s+(?:percent(?:age)?|share|proportion|fraction)\s+of\b"
                         r"|\bratio\s+of\s+[\w\s-]{1,40}?\s+to\s+")
_DERIVED_METRIC = re.compile(
    r"\b(?:debt[- ]to[- ](?:equity|capital|assets)|current|quick|acid[- ]test|cash|payout|price[- ]to[- ](?:earnings|book|sales)|"
    r"interest\s+coverage|(?:fixed\s+)?asset\s+turnover|inventory\s+turnover|receivables?\s+turnover|leverage|debt\s+service\s+coverage)\s+ratio\b"
    r"|\bp/?e\s+ratio\b"
    r"|\b(?:net\s+profit|profit|net|operating|ebitda|ebit|pre-?tax|after-?tax)\s+margins?(?:\s+percentage)?\b"
    r"|\breturn\s+on\s+(?:average\s+)?(?:equity|assets|invested\s+capital|capital\s+employed|capital|investment)\b"
    r"|\b(?:roe|roa|roic|cagr)\b"
    r"|\b(?:revenue|sales|income|earnings|profit)\s+per\s+(?:employee|square\s+foot|store|head)\b"
    r"|\b(?:growth\s+rate|percentage\s+change|percent\s+change|%\s+change)\b"
    r"|\byear[- ]over[- ]year\s+(?:growth|change|increase|decrease)\b"
    r"|\bdays\s+(?:payable|sales|inventory)\s+outstanding\b|\bcash\s+conversion\s+cycle\b")
_REPORTED_RATIO = re.compile(r"\bratios?\s+of\s+earnings\s+to\s+(?:combined\s+)?fixed\s+charges\b")  # filings print this one themselves
_VALUE_ASK = re.compile(r"^\W*(?:what|how\s+(?:much|high|low|big)|give|tell\s+me|provide|state|show|list|report|find)\b")
_NARRATIVE_FRAME = re.compile(
    r"\b(?:describe[sd]?|discuss(?:es|ed)?|explain(?:s|ed)?|say|says|said|comment(?:s|ed)?|characteri[sz]e[sd]?|drove|driv(?:e|ers?|ing)|"
    r"why|target(?:s|ed)?|goal|covenants?|requirements?|require[sd]?|limits?|polic(?:y|ies)|minimum|maximum|threshold|(?:under)?capitali[sz]ed|disclos(?:e|es|ed))\b")


def calculation_request(question: str) -> bool:
    """True when the question asks this service to compute a derived value (see module docstring)."""
    if not isinstance(question, str):
        return False
    low = _REPORTED_RATIO.sub(" ", question.casefold())
    if _COMPUTE_VERB.search(low) or _ARITHMETIC.search(low) and not _NARRATIVE_FRAME.search(low):
        return True
    return bool(_DERIVED_METRIC.search(low) and _VALUE_ASK.search(low) and not _NARRATIVE_FRAME.search(low))


__all__ = ["calculation_request"]
