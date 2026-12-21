"""The common annual-period contract for structured and dense retrieval.

Only an explicit fiscal year, or the absence of a period request, is supported.
Period syntax is checked outside authoritative company names. Supported annual
spans use the extractor's grammar; leftover dates, year ranges, relative periods,
granularity markers and malformed numeric markers cannot become company-only
searches. This is an English query contract, not unrestricted date inference.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.router.understanding import (
    _BARE_YEAR_RE, _FISCAL_RE, _FY2_RE, _FY4_RE, mask_company_names, normalize_query,
)

SUPPORTED_KINDS = frozenset({"fiscal_annual", "none"})
_B = r"(?<![a-z0-9])"
_SEP = r"[\s.\-_'/:]*"
_ORDINAL = r"(?:\d+(?:st|nd|rd|th)?|[iv]+|first|second|third|fourth|last|prior|latest|current)"
_SUBANNUAL = tuple(re.compile(rx) for rx in (
    # Parse marker + operand, so punctuation, ordinals, attached years and
    # invalid quarter/half numbers all remain unsupported.
    _B + r"(?:q(?:tr)?" + _SEP + r"(?:\d+|[iv]+)|h" + _SEP + r"\d+)(?![a-z])",
    r"(?<=\d)(?:q|h)" + _SEP + r"\d+(?![a-z])",
    _B + _ORDINAL + _SEP + r"(?:q(?:tr)?|h)(?![a-z])",
    r"\b" + _ORDINAL + r"[\s-]+(?:fiscal[\s-]+)?(?:quarter|qtr|half)\b",
    r"(?<![$€£\d.,a-z0-9])(?:[1-9]|1[0-2])[\s-]*m(?:o|os|th|ths)?(?![a-z0-9])",
    r"\b(?:quarters?|quarterly|qtrs?|half|halves|half[\s-]*years?|semi[\s-]*annual\w*|bi[\s-]*annual\w*|"
    r"interim|year[\s-]*to[\s-]*date|ytd|ttm|ltm|trailing|months?|monthly|weeks?|weekly|daily|stub[\s-]+period)\b",
    r"\b(?:early|mid|late|beginning|start)[\s-]*(?:of[\s-]+)?(?:fy\s*\d|fiscal\b|year\b)",
    r"\b(?:last|previous|prior|current|next|latest|recent|newest|this)[\s-]+(?:fiscal[\s-]+)?(?:years?|annual[\s-]+report|filings?|reports?|10[\s-]*k)\b",
    r"\b(?:for|over|during|within|past|last|first)[\s-]+(?:the[\s-]+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|thirty|ninety)[\s-]+days?\b",
    r"\b(?:today|yesterday|tomorrow|recently)\b",
))
_CALENDAR = re.compile(_B + r"cy" + _SEP + r"\d+|\bcalendar(?:[\s-]+(?:years?|yrs?))?\b")
_YEAR_RANGE = re.compile(
    _B + r"(?:fy\s*'?\s*\d{2,4}|(?:19|20)\d{2})\s*(?:/|-|to\b|through\b|thru\b)\s*"
    r"(?:fy\s*'?\s*)?(?:\d{2,4})(?![0-9])")
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = re.compile(
    r"\b" + _MONTH + r"\.?\s+(?:\d|fy(?=\d|\b)|fiscal\b)|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH + r"\b|"
    r"\b(?:as[\s-]+of|through|during|ending|ended|since|until|before|after|on|by|in|at|for)\s+(?:the\s+)?" + _MONTH + r"\b|"
    r"\b(?:january|february|april|june|july|august|september|october|november|december)\b|"
    r"\b(?:march|may)\s+(?:sales|revenues?|earnings|results|income|assets|liabilities)\b|"
    r"(?<![\d$€£])\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|"
    r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_UNQUALIFIED_TIME = re.compile(
    r"\bas[\s-]+of\s+(?!fy\s*'?\d|fiscal\b)(?:\d|the\s+(?:year|period)|reporting\s+date)|"
    r"\b(?:since|until|through|before|after)\s+(?:fy\s*'?\d|fiscal\b|\d|the\s+(?:year|period))|"
    r"\b(?:period|year)[\s-]+(?:ended|ending|to[\s-]+date)\b|"
    r"\b(?:filing[\s-]+year|filed[\s-]+(?:in|during))\b")

# SEC identifiers have a code grammar, not a finite allow-list of bad forms.
# Explicit Form clauses also fail closed for unknown/future form codes.
_FORM_CODES = re.compile(
    _B + r"(?:\d{1,3}\s*[-.]\s*(?:\d+[a-z]{1,3}|[a-z]{1,3}\d*)(?:-[a-z0-9]+)*|"
    r"\d{1,3}\s*/\s*[a-z]{1,3}|"
    r"(?:10|8|6|11|20|40)\s*(?:q|k|f)[a-z0-9]*|\d{2,3}[a-z]\d+[a-z0-9]*|"
    r"(?!(?:q|h|fy|cy)\s*-)[a-z]{1,3}\s*-\s*\d+[a-z0-9]*(?:-[a-z0-9]+)*|"
    r"(?:n|abs)\s*[-.]\s*[a-z]+(?:-[a-z0-9]+)*|"
    r"(?:sc|def[a-z]*|pre[a-z]*|pos|nt)\s*(?:\d+[\s-]*[a-z]+|am|ef|ex))"
    r"(?:\s*/\s*[a-z0-9]+)?(?![a-z0-9])")
_EXPLICIT_FORM = re.compile(r"\bforms?\s+(?!of\b|a\b|an\b|the\b|and\b|or\b)([a-z0-9]+(?:\s*[-/]\s*[a-z0-9]+)*)")
_AMENDED = re.compile(r"\b(?:amended|amendment|restated)\b.{0,20}\b(?:10[\s-]*k|annual\s+report)\b|"
                      r"\b(?:10[\s-]*k|annual\s+report)\b.{0,20}\b(?:amended|amendment|restated)\b")


# 5.1x: relative-period REQUESTS for the company-only (no fiscal year) path of ScopePolicy.decide (contract Q05: ask for an
# explicit fiscal year; never run an any-year search). Time-anchored forms only, so documentary uses ("current assets",
# "currently pending", "costs incurred to date", "recent accounting pronouncements", "subsequent year") are not refused;
# number words are covered ("last three years"). Revised after two adversarial review rounds (reported misses remain).
_NUM = r"(?:\d+|a\s+couple\s+of|couple\s+of|a\s+few|few|several|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_RELATIVE_REQUEST = tuple(re.compile(p) for p in (
    r"\b(?:current|latest|most\s+recent|newest|freshest|recent|last|previous|prior|this|past|upcoming|next|coming|present)\s+"
    r"(?:fiscal\s+)?(?:years?|quarters?|periods?|10-?ks?|filings?|annual\s+(?:reports?|filings?)|reports?|results|figures|numbers|financials)\b",
    r"\b(?:lately|nowadays|these\s+days|right\s+now|at\s+present|at\s+the\s+moment|at\s+the\s+current\s+time|as\s+things\s+stand|currently\s+reported|"
    r"as\s+of\s+(?:now|today|this\s+(?:minute|moment|second|week|month))|up[- ]to[- ]date|up[- ]to[- ]the[- ](?:minute|moment|second))\b",
    r"\b(?:over|during|in|for|within|across)\s+(?:the\s+)?(?:last|past|prior|previous|recent|trailing)\s+(?:" + _NUM + r"\s+)?(?:years?|quarters?|months?)\b",
    r"\b(?:last|past|previous|prior|trailing)\s+" + _NUM + r"\s+(?:years?|quarters?|months?)\b",
    r"\b" + _NUM + r"\s+years?\s+(?:ago|back)\b|\ba\s+year\s+ago\b",
    r"\bthe\s+year\s+(?:prior|before)\b|\b(?:year|period)\s+just\s+(?:ended|finished|closed|completed)\b|\bjust[- ](?:released|filed|issued|published)\b"
    r"|\bnewly[- ](?:filed|released|issued)\b|\bthis\s+past\s+year\b|\bback\s+in\s+the\s+day\b",
))


def relative_period_request(lowered_masked_text: str) -> bool:
    """True when casefolded, company-name-masked text asks for a relative period."""
    return any(p.search(lowered_masked_text) for p in _RELATIVE_REQUEST)


def strip_invisible(text: str) -> str:
    """Remove invisible token splitters, retaining ordinary whitespace controls."""
    return "".join(ch for ch in text if ch in "\t\n\r" or unicodedata.category(ch) not in ("Cf", "Cc", "Cs"))


def unsupported_form_shorthand(question: str, *, name_keys=()) -> bool:
    keys = (" ".join(re.findall(r"[^\W_]+", normalize_query(name).casefold())) for name in name_keys)
    text = mask_company_names(normalize_query(question).casefold(), keys)
    for match in _FORM_CODES.finditer(text):
        if re.sub(r"[\s-]", "", match.group()) != "10k":
            return True
    for match in _EXPLICIT_FORM.finditer(text):
        code = re.sub(r"[\s-]", "", match.group(1))
        # The generic explicit-clause lexer stops at spaces in "Form 10 K".
        if code == "10" and re.match(r"\s+k(?![a-z0-9])", text[match.end():]):
            continue
        if code != "10k":
            return True
    return bool(_AMENDED.search(text))


@dataclass(frozen=True)
class PeriodIntent:
    kind: str
    reasons: tuple[str, ...] = ()

    @property
    def supported(self) -> bool:
        return self.kind in SUPPORTED_KINDS


def classify_period(question: str, understanding, *, name_covered_years: frozenset = frozenset()) -> PeriodIntent:
    u = understanding
    text = mask_company_names(normalize_query(question).casefold(), (m.name for m in u.company_mentions))
    # NFKC-compatible spelling is accepted. Remaining mixed-script markers are
    # refused, never transliterated into a trusted fiscal year or company name.
    for token in re.findall(r"[^\W_]+", text):
        if any(ord(ch) > 127 for ch in token) and (any(ch.isdigit() for ch in token) or
                (any("a" <= ch <= "z" for ch in token) and any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in token))):
            return PeriodIntent("bare", ("unrecognized_unicode_marker",))
    if re.search(r"[^\W\d_a-z]\s*[.\-]?\s*\d", text):
        return PeriodIntent("bare", ("unrecognized_unicode_marker",))
    for rx in _SUBANNUAL:
        if rx.search(text):
            return PeriodIntent("subannual", ("subannual_marker",))
    if _CALENDAR.search(text):
        return PeriodIntent("calendar_annual", ("calendar_marker",))
    if _YEAR_RANGE.search(text) or any(a.code == "unusable_year_range" for a in u.ambiguities):
        return PeriodIntent("multi_period", ("year_range",))
    filing = set(u.filing_years) - name_covered_years
    bare = set(u.unqualified_years) - name_covered_years
    all_years = set(u.fiscal_years) | filing | bare
    if len(u.fiscal_years) > 1 or len(all_years) > 1:
        return PeriodIntent("multi_period", ("multiple_years",))
    if filing:
        return PeriodIntent("filing_date", ("filing_year",))
    if _DATE.search(text) or _UNQUALIFIED_TIME.search(text):
        return PeriodIntent("bare", ("date_or_relative_period",))
    # Consume the extractor's supported annual syntax. An additional bare year
    # stays ambiguous even when its numeric value equals the explicit FY.
    residual = text
    for rx in (_FISCAL_RE, _FY4_RE, _FY2_RE):
        residual = rx.sub(" ", residual)
    if (bare or _BARE_YEAR_RE.search(residual) or re.search(r"\bfy(?:\b|\d)", residual) or
            any(a.code in ("calendar_date_not_fiscal_year", "unresolvable_two_digit_year") for a in u.ambiguities)):
        return PeriodIntent("bare", ("unconsumed_year_or_date",))
    if len(u.fiscal_years) == 1:
        return PeriodIntent("fiscal_annual")
    return PeriodIntent("none")


__all__ = ["PeriodIntent", "classify_period", "SUPPORTED_KINDS", "unsupported_form_shorthand", "strip_invisible"]
