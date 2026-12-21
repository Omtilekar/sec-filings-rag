"""Task 5.1w - scope-aware query cleanup for FILTERED dense/lexical retrieval.

When the scope policy has already constrained retrieval to one CIK (and one
fiscal year), the company name, the form label ("Form 10-K", "annual report")
and the fiscal-year phrase in the user's question carry no information inside
that slice, but they dominate the query embedding and pull boilerplate chunks
(audit opinions, signature blocks, statement headers) that repeat them.

`scope_cleaned_query()` removes ONLY those scope tokens, and only when the
caller says the matching filter is applied. It never widens or changes a
filter, never rewrites the topic words, and falls back to the original text
when too little would remain. The original question is still what the
generator, guards and cache see; this only changes the retrieval query text.
Pure function: no I/O, no model.
"""

from __future__ import annotations

import re
from typing import Iterable

from src.router.understanding import mask_company_names, normalize_query

QUERY_CLEANUP_VERSION = "scope_clean_v1"

_FORM_RE = re.compile(r"\b(?:form\s+)?10-?k(?:405|/a)?\b|\bannual\s+(?:report|filing)s?\b", re.IGNORECASE)
_FY_RE = re.compile(
    r"\b(?:(?:in|for|from|during)\s+)?(?:(?:its|the|their)\s+)?"
    r"(?:fiscal(?:\s+years?)?|fy)\s*'?\s*(?:19|20)\d{2}\b(?:\s+fiscal\s+year)?", re.IGNORECASE)
_LEAD_FRAME_RE = re.compile(r"^\W*(?:according\s+to|per|based\s+on|in|from)\b[\s,]*", re.IGNORECASE)
_ORPHAN_RE = re.compile(r"(?<![\w])'s\b|\b(?:its|the)\s+(?=[,?.]|$)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_PUNCT_RUN_RE = re.compile(r"\s*([,;:])(?:\s*[,;:])+")
_STRAY_PUNCT_RE = re.compile(r"(?:(?<=\s)|^)[.'/&-]+(?=\s|[,;:]|$)")
_LEADING_NONWORD_RE = re.compile(r"^[\W_]+")
_CONTENT_RE = re.compile(r"[^\W\d_]{3,}")
_NAME_TOKEN_RE = re.compile(r"[^\W_]+")
MIN_CONTENT_WORDS = 2
# Trailing legal-form / corporate-structure tokens dropped to form a shorter name variant ("KIMBERLY CLARK CORP" -> "kimberly clark").
_LEGAL_SUFFIX = frozenset(
    "inc incorporated corp corporation co company companies ltd limited plc lp llc l p n v sa ag nv bv se "
    "holdings holding group of the and de md nv /de/ trust reit".split())
# A one-token variant is used only when that token is distinctive; generic words would delete topic text ("first nine months").
_GENERIC_SINGLE = frozenset(
    "american general national federal first united global international western eastern southern northern central pacific "
    "atlantic capital energy financial bancorp bank banks home group holdings resources industries partners properties "
    "technologies technology systems services solutions health healthcare medical realty royalty trust income growth "
    "investors investment investments community security securities insurance products brands foods entertainment".split())
_MIN_SINGLE_TOKEN_LEN = 6


def company_name_variants(names: Iterable[str]) -> list[str]:
    """Normalized name keys for ONE registrant: each full name, plus the name with trailing legal-form tokens
    removed. A single-token variant is kept only if it is long and not a generic word. Longest first."""
    out: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            continue
        toks = [t.casefold() for t in _NAME_TOKEN_RE.findall(normalize_query(name))]
        if not toks:
            continue
        out.add(" ".join(toks))
        core = list(toks)
        while core and core[0] == "the":
            core.pop(0)
        while core:
            if len(core) >= 2:
                out.add(" ".join(core))
            if core[-1] not in _LEGAL_SUFFIX:
                break
            core.pop()
        first = core[0] if core else None
        if first and len(first) >= _MIN_SINGLE_TOKEN_LEN and first not in _GENERIC_SINGLE and first not in _LEGAL_SUFFIX:
            out.add(first)
    return sorted(out, key=lambda k: (-len(k.split()), k))


_PERIOD_DATE_RE = re.compile(
    r"\b(?:(?:as\s+of|at|for|on)\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b"
    r"|\b(?:(?:as\s+of|at|for)\s+)?year[- ]end\s+(?:19|20)\d{2}\b", re.IGNORECASE)


def scope_cleaned_query(question: str, *, company_name_keys: Iterable[str] = (),
                        cik_filtered: bool, fiscal_year_filtered: bool, strip_period_dates: bool = False) -> str:
    """Return the retrieval query with filter-redundant scope tokens removed.

    `company_name_keys` are normalized (casefolded, punctuation-squashed) names
    of the ONE filtered registrant; nothing is removed for a name that is not
    the filtered company. Form tokens are removed only under a CIK filter (the
    corpus is 10-K-only), the fiscal-year phrase only under a fiscal-year filter."""
    if not isinstance(question, str):
        raise TypeError("question must be a str")
    original = question
    text = normalize_query(question)
    if cik_filtered:
        keys = [k for k in company_name_keys if isinstance(k, str) and k.strip()]
        if keys:
            text = mask_company_names(text, keys)
        text = _FORM_RE.sub(" ", text)
    if fiscal_year_filtered:
        text = _FY_RE.sub(" ", text)
        if strip_period_dates:          # experiment option: period-end dates are scope-like but also appear in answer sentences
            text = _PERIOD_DATE_RE.sub(" ", text)
    if not (cik_filtered or fiscal_year_filtered):
        return original
    text = _ORPHAN_RE.sub(" ", text)
    for _ in range(2):
        text = _STRAY_PUNCT_RE.sub(" ", text)
        text = _LEADING_NONWORD_RE.sub("", _WS_RE.sub(" ", text))
        text = _LEAD_FRAME_RE.sub("", text)
    text = _PUNCT_RUN_RE.sub(r"\1", text)
    text = _WS_RE.sub(" ", text).strip(" ,;:")
    text = _LEADING_NONWORD_RE.sub("", text)
    if len(_CONTENT_RE.findall(text)) < MIN_CONTENT_WORDS:
        return original
    return text


__all__ = ["QUERY_CLEANUP_VERSION", "MIN_CONTENT_WORDS", "company_name_variants", "scope_cleaned_query"]
