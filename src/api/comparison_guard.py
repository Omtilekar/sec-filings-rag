"""Group 3 Task 4.B6 - conservative comparison / multi-entity / multi-period
guard. Pure and deterministic (no I/O, no model).

It runs after the input guard and BEFORE either route. It checks explicit
comparisons, entity-reference grammar and residual company-shaped tokens,
including one recognised company plus an unrecognised one. Ordinary-word
names remain ambiguous; this parser is not an unrestricted English oracle.

Bias: when in doubt, REFUSE (the caller maps a hit to the existing
`scope_multi_value_unsupported` code). No fan-out is implemented.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Collection

from src.api.identity_boundary import DENY, SAFE, word_is_safe
from src.router.understanding import normalize_query

# 5.1x: a month name inside a strict calendar date ("December 31, 2015", "March 2019", "31 March 2019") is a date, not a
# company-shaped word; only the month token is blanked (numbers are never entity-like). Dates themselves are still refused or
# accepted by the period rules (src.api.period_intent), which now report the date instead of a false "second company".
_MONTHS = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
           r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)")
_MONTH_FIRST = re.compile(r"\b" + _MONTHS + r"(?=\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b|\.?\s+(?:19|20)\d{2}\b)", re.IGNORECASE)
_DAY_FIRST = re.compile(r"(\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?)(" + _MONTHS + r")(?=\s+(?:19|20)\d{2}\b)", re.IGNORECASE)
# 5.1x: a hyphen joins a compound word (not a separator) ONLY for these explicit lowercase compounds with no whitespace around the
# hyphen, outside any recognised name. "and-samsung", "competitor-samsung" and every spaced dash keep the separator rule.
_COMPOUND_WORDS = frozenset(pair for w in (
    "full-time part-time year-end fiscal-year-end long-term short-term mid-term near-term non-cash pre-tax after-tax "
    "year-over-year end-of-year one-time non-recurring self-insurance cross-border in-house off-balance on-balance "
    "health-care co-op non-gaap first-quarter second-quarter third-quarter fourth-quarter").split()
    for parts in [w.split("-")] for pair in zip(parts, parts[1:]))


def _mask_date_months(question: str) -> str:
    question = _MONTH_FIRST.sub(lambda m: " " * len(m.group()), question)
    return _DAY_FIRST.sub(lambda m: m.group(1) + " " * len(m.group(2)), question)

_CUES: tuple[tuple[str, re.Pattern], ...] = tuple((name, re.compile(rx, re.IGNORECASE)) for name, rx in (
    ("compare", r"\bcompar(?:e|es|ed|ing|ison|isons|ative|atively)\b"),
    ("versus", r"\b(?:versus|vs)\b\.?"),
    ("against", r"\bagainst\b"),
    ("between_and", r"\bbetween\b[^.?!]{0,80}\band\b"),
    ("relative_to", r"\brelative\s+to\b"),
    ("difference", r"\bdifferences?\b"),
    ("side_by_side", r"\bside[\s-]*by[\s-]*side\b"),
    ("across", r"\bacross\b[^.?!]{0,30}\b(?:compan\w*|firms?|issuers?|registrants?|years?|periods?|filings?|both|two|several|multiple|all)\b"),
    ("both_of", r"\b(?:both|each\s+of|all\s+of)\b[^.?!]{0,40}\bcompan"),
    ("which_company", r"\bwhich\s+(?:company|companies|firm|one)\b"),
    ("than", r"\b(?:higher|lower|greater|less|more|fewer|better|worse|larger|smaller)\s+than\b"),
    ("year_over_year", r"\b(?:year[\s-]*over[\s-]*year|yoy)\b"),
))
_COORDINATORS = frozenset({"and", "&", "or", "vs", "vs.", "versus", "with", "against", "plus", ",", "/"})
# capitalised words that are NOT company-like when they sit next to a coordinator
_NOT_ENTITY = frozenset(w.casefold() for w in (
    "The", "A", "An", "Its", "Their", "Item", "Items", "Risk", "Risks", "Factors", "Management", "Form", "Annual", "Report",
    "Fiscal", "Year", "FY", "Business", "Legal", "Proceedings", "Properties", "Financial", "Statements", "Revenue", "Net",
    "Total", "Operating", "Cash", "What", "How", "Why", "Which", "When", "Where", "Who", "Please", "Describe", "Explain",
    "Summarize", "Summary", "Discussion", "Analysis", "Results", "Operations", "Competition", "Cybersecurity", "Liquidity",
    "Capital", "Resources", "Income", "Assets", "Liabilities", "Equity", "Earnings", "Basic", "Diluted", "EPS", "Section",
    "Part", "Notes", "Note", "Exhibit", "Q", "Inc", "Corp", "Co", "Ltd", "LLC", "Plc", "SEC", "GAAP", "Chief", "Executive",
))
_WORD_RE = re.compile(r"[^\W_]+|[^\w\s]|\n")
_NON_ALNUM = re.compile(r"[\W_]+")
# B7e: multi-word coordinators ("along with", "as well as", ...) are detected at WORD level and only when none of their words
# belongs to a recognised company name (a registrant called "... PLUS LP" must not turn its own name into a coordinator).
_STRONG_PHRASES = (("along", "with"), ("together", "with"), ("as", "well", "as"), ("in", "addition", "to"), ("and", "also"), ("as", "opposed", "to"),
                   ("coupled", "with"), ("combined", "with"), ("alongside",), ("plus",), ("including",))


def _tokens(word: str) -> list[str]:
    return _NON_ALNUM.sub(" ", unicodedata.normalize("NFKC", word).casefold()).split()


def _covered_words(words: list[str], name_keys: Collection[str], max_tokens: int) -> set[int]:
    max_tokens = max(max_tokens, max((len(k.split()) for k in name_keys), default=1))
    flat, owner = [], []
    for wi, w in enumerate(words):
        for t in _tokens(w):
            flat.append(t)
            owner.append(wi)
    covered: set[int] = set()
    for n in range(1, min(max_tokens, len(flat)) + 1):
        for i in range(len(flat) - n + 1):
            if " ".join(flat[i:i + n]) in name_keys:
                covered.update(range(owner[i], owner[i + n - 1] + 1))
    return covered


_GENERAL_SEPARATORS = frozenset({"and", "or", "nor", "&", ";", ",", "/", "versus", "vs", "vs.", "against", "with", "plus",
                                "|", "-", "•", "+", "\n", ".", "?", "!", ":", "(", "["})
_DETERMINERS = frozenset({"also", "the", "a", "an", "its", "their", "both"})
_REFERENCE_WORDS = frozenset({"for", "of", "about", "on", "at", "to", "regarding", "concerning", "including", "include", "includes", "besides",
                              "did", "does", "do", "was", "were", "is", "are", "describe", "explain", "summarize", "summarise",
                              "discuss", "show", "review", "analyze", "analyse", "cover", "mention", "called", "named", "as"})
_GENERIC_REFERENTS = frozenset({"company", "companies", "corporation", "subsidiary", "subsidiaries", "affiliates", "division", "divisions"})
_LEGAL_ENTITY_SUFFIXES = frozenset({"inc", "incorporated", "corp", "ltd", "llc", "llp", "plc", "gmbh", "bancorp", "bancshares"})
_ENTITY_SUFFIXES = DENY | frozenset({"industries", "ventures", "systems", "technologies", "logistics", "labs", "services", "securities"})


def _unknown_entity_start(word: str) -> bool:
    """True when the word is not safe question/finance vocabulary and not a number: it may begin another entity's name."""
    toks = _tokens(word)
    if not toks:
        return False
    first = toks[0]
    if not any(c.isalpha() for c in first) or len(first) < 2:
        return False
    return not word_is_safe(first, SAFE)


def _entity_like(word: str) -> bool:
    core = word.strip(".,;:()'’\"")
    return (len(core) >= 2 and core[0].isupper() and core[0].isalpha() and not any(c.isdigit() for c in core)
            and core.casefold() not in _NOT_ENTITY and _unknown_entity_start(core))


def has_comparison_cue(question: str) -> bool:
    """A comparison word anywhere. The caller masks the names of the companies it resolved; comparison_reasons() masks every
    known name, which hides "higher" because some filer is called that. Only for choosing a route, never for refusing."""
    return any(rx.search(normalize_query(question)) for _, rx in _CUES)


def comparison_reasons(question: str, *, name_keys: Collection[str] = (), max_name_tokens: int = 1,
                       years: Collection[int] = (), explicit_fiscal_years: Collection[int] = ()) -> tuple[str, ...]:
    """Reasons (rule ids) why the question looks multi-entity / multi-period; empty = none found.
    `years` = every distinct year mentioned in any role (fiscal, filing, bare);
    `explicit_fiscal_years` = those marked as fiscal years."""
    question = _mask_date_months(normalize_query(question))
    matches = list(_WORD_RE.finditer(question))
    words = [m.group() for m in matches]
    covered = _covered_words(words, name_keys, max_name_tokens) if name_keys else set()
    cue_text = list(question)
    for i in covered:
        cue_text[matches[i].start():matches[i].end()] = " " * len(words[i])
    cue_text = "".join(cue_text)
    compound = {i for i in range(1, len(words) - 1)
                if words[i] == "-" and matches[i - 1].end() == matches[i].start() and matches[i].end() == matches[i + 1].start()
                and (words[i - 1], words[i + 1]) in _COMPOUND_WORDS and (i - 1) not in covered and (i + 1) not in covered}
    reasons: list[str] = []
    for name, rx in _CUES:
        if rx.search(cue_text):
            reasons.append(f"cue:{name}")
    if len(set(years)) > 1:
        reasons.append("multiple_distinct_years")
    # EDGAR state-of-incorporation suffixes ("CORP /DE/") are part of a registrant name, not coordinators
    if name_keys:
        for i, w in enumerate(words):
            strong = next((ph for ph in _STRONG_PHRASES if tuple(x.casefold().strip(".,;:()'’\"") for x in words[i:i + len(ph)]) == ph
                           and not any(j in covered for j in range(i, i + len(ph)))), None)
            if strong is not None:
                # whatever follows must be a recognised company or plain safe vocabulary
                nxt = next((j for j in range(i + len(strong), len(words))), None)
                if covered and nxt is not None and nxt not in covered:
                    cand = words[nxt]
                    toks = _tokens(cand)
                    if _entity_like(cand) or (toks and toks[0].isalpha() and len(toks[0]) >= 3 and toks[0] not in SAFE and toks[0] not in DENY):
                        reasons.append("unrecognized_coordinated_entity")
                        break
                continue
            if w.casefold() not in _COORDINATORS or i == 0 or i + 1 >= len(words):
                continue
            left, right = i - 1, i + 1
            if (left in covered) != (right in covered):
                other = words[right] if left in covered else words[left]
                other_idx = right if left in covered else left
                if other_idx not in covered and _entity_like(other):
                    reasons.append("unrecognized_coordinated_entity")
                    break
        # B7g: coordination is examined over the WHOLE question, not only beside the first recognised company ("N total assets FY2019
        # and Zzyzx Industries"). With a company recognised anywhere, a coordinator (and/or/&/;/,//plus/versus/with/...) outside every
        # recognised name must be followed (and, if capitalised, preceded) only by safe vocabulary, a number or another recognised
        # company; an unknown word signals an additional entity. Separators sitting BETWEEN two recognised-name words belong to a
        # name ("O'BRIEN & SONS", "TWO RIVERS / AB", "... PLUS LP") and are skipped.
        if covered and "unrecognized_coordinated_entity" not in reasons:
            lw = [x.casefold().strip(".,;:()'’\"") or x.casefold() for x in words]
            for i, w in enumerate(words):
                if i in covered or i in compound:
                    continue
                strong = next((ph for ph in _STRONG_PHRASES if tuple(lw[i:i + len(ph)]) == ph and not any(j in covered for j in range(i, i + len(ph)))), None)
                if strong is None and lw[i] not in _GENERAL_SEPARATORS:
                    continue
                if strong is None and (i - 1) in covered and (i + 1) in covered:
                    continue
                if lw[i] == "/" and strong is None and (re.fullmatch(r"(?:10|8|20|40)-?[a-z]{1,2}", lw[i - 1]) or (i + 1 < len(words) and len(lw[i + 1]) <= 2 and lw[i + 1] in ("a", "t", "ab"))):
                    continue                              # form suffix / short code ("10-K/A"), not a company separator
                j = i + (len(strong) if strong else 1)
                possessive = False
                while j < len(words) and lw[j] in _DETERMINERS:
                    possessive = possessive or lw[j] in ("its", "their")
                    j += 1
                if possessive:
                    continue                              # "N and its subsidiaries": refers back to the recognised company
                if j < len(words) and j not in covered and _unknown_entity_start(words[j]):
                    reasons.append("unrecognized_coordinated_entity")
                    break
                if strong is None and i > 1 and (i - 1) not in covered and _entity_like(words[i - 1]) and _tokens(words[i - 1])[:1] and _tokens(words[i - 1])[0] not in SAFE:
                    reasons.append("unrecognized_coordinated_entity")
                    break
    # Inspect references over the entire request, including later sentences and requests with no known name.
    # shortcut: noun phrases made entirely of ordinary vocabulary are linguistically ambiguous; require an explicit identity field to resolve them.
    low = [("<compound-hyphen>" if i in compound else w.casefold()) for i, w in enumerate(words)]
    for i, word in enumerate(words):
        if i in covered:
            continue
        if i >= 2 and low[i - 1] in {"called", "named"} and low[i - 2] in _GENERIC_REFERENTS:
            reasons.append("unrecognized_coordinated_entity")
            break
        if low[i] in _LEGAL_ENTITY_SUFFIXES or (low[i] in _ENTITY_SUFFIXES and i > 0 and i - 1 not in covered
                                               and _unknown_entity_start(words[i - 1])):
            reasons.append("unrecognized_coordinated_entity")
            break
        generic_referent = low[i] in _GENERIC_REFERENTS and i > 0 and low[i - 1] in {"the", "its", "their"}
        if _entity_like(word) and not generic_referent:
            reasons.append("unrecognized_coordinated_entity")
            break
        if i != 0 and low[i - 1] not in _GENERAL_SEPARATORS | _REFERENCE_WORDS:
            continue
        j = i
        while j < len(words) and low[j] in _DETERMINERS:
            j += 1
        if j >= len(words) or j in covered:
            continue
        if low[j] in _GENERIC_REFERENTS and j > i:
            continue
        if _unknown_entity_start(words[j]):
            reasons.append("unrecognized_coordinated_entity")
            break
    return tuple(dict.fromkeys(reasons))


__all__ = ["comparison_reasons"]
