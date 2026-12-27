"""Group 3 Task 3.1 (new workstream) - deterministic query understanding.

Turns plain question text into an immutable, typed `QueryUnderstanding`
(who / which fiscal years / which form / which Item / which XBRL concept,
plus explicit ambiguities and rule provenance) and converts that into a
`ProposedRetrievalFilter` for the production retriever's scalar
`(cik, fiscal_year)` pre-filter.

This is extraction only. It does not pick an intent (see
`src.router.rules.classify_intent`, whose frozen behavior is unchanged),
choose a route, or run retrieval, and nothing in `src/api` calls it yet
(Gate B). No I/O, no model, no confidence scores: a signal is either
resolved or recorded as an `Ambiguity`.

Reuses, never re-derives: the company/CIK mapping (`CompanyGazetteer`),
the form-type pattern, the canonical SEC Item set, the frozen tag registry
labels and the supported fiscal-year window.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.eval.truth_contract import SUPPORTED_FISCAL_YEAR_MAX, SUPPORTED_FISCAL_YEAR_MIN
from src.parse.primary_html import _CANONICAL_ITEMS
from src.router.rules import CompanyGazetteer, _FORM_TYPE_RE

MAX_QUERY_CHARS = 20_000
MAX_RANGE_YEARS = 10

# --- filter states ---------------------------------------------------------
SCOPED = "scoped"
UNSCOPED = "unscoped"
AMBIGUOUS = "ambiguous"
MULTI_VALUE = "multi_value"
UNSUPPORTED_YEAR = "unsupported_year"
FILTER_STATES: tuple[str, ...] = (SCOPED, UNSCOPED, AMBIGUOUS, MULTI_VALUE, UNSUPPORTED_YEAR)

_YEAR = r"(?:19|20)\d{2}"
_RANGE_RE = re.compile(
    rf"(?:\bfy|\bfiscal(?:\s+years?)?)\s*['’]?\s*({_YEAR})\s*(?:-|–|—|to|through|thru)\s*(?:fy\s*)?({_YEAR})\b")
_FY4_RE = re.compile(rf"\bfy\s*['’]?\s*({_YEAR})\b")
_FY2_RE = re.compile(r"\bfy\s*['’]?\s*(\d{2})\b")
_FISCAL_RE = re.compile(
    rf"\bfiscal(?:\s+years?(?:[\s-]+end)?)?\s+({_YEAR}(?:\s*(?:,|and|&)\s*(?:and\s+)?{_YEAR})*)\b")
_DATE_RES = (
    re.compile(rf"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+"
               rf"(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?({_YEAR})\b"),
    re.compile(rf"\b\d{{1,2}}/\d{{1,2}}/({_YEAR})\b"),
    re.compile(rf"\b({_YEAR})-\d{{2}}-\d{{2}}\b"),
)
_FILING_RES = (
    re.compile(rf"\b(?:filed|filing|filings|submitted)\b[^\d.?!]{{0,30}}?\b({_YEAR})\b"),
    re.compile(rf"\b({_YEAR})\s+(?:filings?|annual\s+report|form\s+10-k|10-k)\b"),
)
_BARE_YEAR_RE = re.compile(
    rf"(?<![\d$,.\-/])({_YEAR})(?!\d|,\d|\.\d|%|\s*(?:million|billion|thousand|shares|percent))")
_CIK_NUM_RE = re.compile(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*(\d{1,10})\b")
_ITEM_RE = re.compile(r"\bitem\s+(\d{1,2}[a-c]?)\b")
_ANY_FORM_RE = re.compile(r"\b(?:form\s+)?(\d{1,2}-[a-z]{1,2}\w*)\b", re.IGNORECASE)
_NON_ALNUM = re.compile(r"[\W_]+")
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")


@dataclass(frozen=True)
class CompanyMention:
    name: str                  # matched gazetteer name, normalized (casefold, punctuation squashed)
    ciks: tuple[int, ...]      # sorted; len > 1 means the name itself is ambiguous


@dataclass(frozen=True)
class Ambiguity:
    code: str
    detail: str


@dataclass(frozen=True)
class QueryUnderstanding:
    company_mentions: tuple[CompanyMention, ...] = ()
    resolved_ciks: tuple[int, ...] = ()       # unambiguous, in order of appearance, unique
    fiscal_years: tuple[int, ...] = ()        # explicit FY wording only, sorted, unique
    filing_years: tuple[int, ...] = ()        # "filed in 2019" wording; NOT mapped to fiscal years
    unqualified_years: tuple[int, ...] = ()   # bare years with no FY/filing marker; never used as a filter
    form_type: str | None = None
    section_items: tuple[str, ...] = ()       # canonical SEC Item ids in order of appearance
    xbrl_concepts: tuple[str, ...] = ()       # enabled tags from the frozen registry only
    ambiguities: tuple[Ambiguity, ...] = ()
    extraction_reasons: tuple[str, ...] = ()  # rule ids, in order of firing
    resolution_notes: tuple[str, ...] = ()

    def has_ambiguity(self, code: str) -> bool:
        return any(a.code == code for a in self.ambiguities)


@dataclass(frozen=True)
class ProposedRetrievalFilter:
    """Typed proposal only. `cik`/`fiscal_year` are non-None only when
    `status == SCOPED`, and are plain ints (never text), so they can be
    passed straight to `ProductionDenseRetriever.retrieve(cik=, fiscal_year=)`.
    `candidate_*` carry the competing values for MULTI_VALUE/AMBIGUOUS so Gate B
    can decide on fan-out or clarification - nothing is guessed here."""
    status: str
    cik: int | None = None
    fiscal_year: int | None = None
    candidate_ciks: tuple[int, ...] = ()
    candidate_years: tuple[int, ...] = ()
    reasons: tuple[str, ...] = ()

    def __post_init__(self):
        if self.status not in FILTER_STATES:
            raise ValueError(f"unknown filter status {self.status!r}")
        for name, value in (("cik", self.cik), ("fiscal_year", self.fiscal_year)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{name} must be an int or None, got {type(value).__name__}")
        if self.status != SCOPED and (self.cik is not None or self.fiscal_year is not None):
            raise ValueError("only a SCOPED filter may carry cik/fiscal_year")

    def retriever_kwargs(self) -> dict:
        """kwargs for `ProductionDenseRetriever.retrieve`; empty unless SCOPED."""
        if self.status != SCOPED:
            return {}
        return {k: v for k, v in (("cik", self.cik), ("fiscal_year", self.fiscal_year)) if v is not None}


def normalize_query(text: str) -> str:
    """One visible spelling for guards, identity, periods, routing and cache keys.

    Preserve script identity: a Cyrillic letter must never become a Latin company name.
    """
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        "-" if unicodedata.category(ch) == "Pd" or ch == "\u2212" else
        "'" if ch in "\u2018\u2019" else ch
        for ch in text if unicodedata.category(ch) not in ("Cf", "Cs")
    )


def _normalize(text: str) -> str:
    return normalize_query(text).casefold()


def _squash(text: str) -> str:
    return _NON_ALNUM.sub(" ", text).strip()


def mask_company_names(text: str, name_keys) -> str:
    """Keep offsets while excluding authoritative name tokens from period/form intent."""
    tokens = list(re.finditer(r"[^\W_]+", text))
    words = [m.group().casefold() for m in tokens]
    chars = list(text)
    for name in name_keys:
        parts = name.split()
        for i in range(len(words) - len(parts) + 1):
            if words[i:i + len(parts)] == parts:
                start, end = tokens[i].start(), tokens[i + len(parts) - 1].end()
                chars[start:end] = " " * (end - start)
    return "".join(chars)


def _find_all(hay: str, needle: str):
    start = 0
    while (idx := hay.find(needle, start)) != -1:
        yield idx, idx + len(needle)
        start = idx + 1


def _greedy_spans(candidates):
    """candidates: (start, end, payload). Longest first (then earliest, then
    payload) so the result is independent of input order. Returns
    (selected sorted by start, suppressed partial overlaps)."""
    chosen, partial = [], []
    for start, end, payload in sorted(candidates, key=lambda c: (-(c[1] - c[0]), c[0], repr(c[2]))):
        clash = [c for c in chosen if not (end <= c[0] or start >= c[1])]
        if not clash:
            chosen.append((start, end, payload))
        elif not any(c[0] <= start and end <= c[1] for c in clash):
            partial.append(payload)
    return sorted(chosen), partial


class QueryUnderstandingExtractor:
    """Holds the one-time name index built from the gazetteer/registry; call
    `extract(text)` per question."""

    def __init__(self, gazetteer: CompanyGazetteer, registry, *,
                 company_resolver=None,
                 fiscal_year_window: tuple[int, int] = (SUPPORTED_FISCAL_YEAR_MIN, SUPPORTED_FISCAL_YEAR_MAX)):
        # Default is the XBRL truth window; the dense corpus (FY1993-2020) passes its own.
        self._window = fiscal_year_window
        self.company_resolver = company_resolver
        by_name: dict[str, set[int]] = {}
        for name, cik in gazetteer.entries():
            squashed = _squash(_normalize(name))
            if squashed:
                by_name.setdefault(squashed, set()).add(cik)
        self._names = {n: tuple(sorted(c)) for n, c in by_name.items()}
        if company_resolver is not None:
            self._names = company_resolver.name_index | self._names  # short names plus full legal names
        self._known_ciks = gazetteer.known_ciks()

        labels: dict[str, set[str]] = {}
        self._disabled: dict[str, set[str]] = {}
        for tag, spec in registry.tags.items():
            if not spec.label:
                continue
            keys = {_squash(_normalize(spec.label)), _squash(_normalize(_PARENTHETICAL.sub("", spec.label)))}
            target = labels if getattr(spec, "enabled", True) else self._disabled
            for key in keys:
                if key:
                    target.setdefault(key, set()).add(tag)
        self._labels = {k: tuple(sorted(v)) for k, v in labels.items()}
        self._disabled = {k: tuple(sorted(v)) for k, v in self._disabled.items() if k not in self._labels}

    # ------------------------------------------------------------------ public

    @property
    def name_keys(self) -> frozenset:
        """Normalized company-name keys known to this extractor (read-only)."""
        return frozenset(self._names)

    @property
    def max_name_tokens(self) -> int:
        return max((len(k.split()) for k in self._names), default=1)

    def extract(self, text: str) -> QueryUnderstanding:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        reasons: list[str] = []
        ambiguities: list[Ambiguity] = []
        if len(text) > MAX_QUERY_CHARS:
            text = text[:MAX_QUERY_CHARS]
            ambiguities.append(Ambiguity("input_truncated", f"only the first {MAX_QUERY_CHARS} characters were analyzed"))
        norm = _normalize(text)
        if not norm.strip():
            return QueryUnderstanding(extraction_reasons=("empty_query",))

        notes: list[str] = []
        mentions, ciks = (self._companies(norm, reasons, ambiguities) if self.company_resolver is None else
                          self.company_resolver.companies(normalize_query(text), reasons, ambiguities, notes))
        scope_text = mask_company_names(norm, (m.name for m in mentions))
        if self.company_resolver is not None:
            scope_text, year_notes = self.company_resolver.year_text(scope_text, ciks)
            notes.extend(year_notes)
        fiscal, filing, unqualified = self._years(scope_text, reasons, ambiguities)
        form = self._form_type(scope_text, reasons, ambiguities)
        items = self._items(norm, reasons, ambiguities)
        concepts = self._concepts(norm, reasons, ambiguities)
        return QueryUnderstanding(
            company_mentions=mentions, resolved_ciks=ciks, fiscal_years=fiscal, filing_years=filing,
            unqualified_years=unqualified, form_type=form, section_items=items, xbrl_concepts=concepts,
            ambiguities=tuple(ambiguities), extraction_reasons=tuple(reasons),
            resolution_notes=tuple(notes),
        )

    # --------------------------------------------------------------- companies

    def _companies(self, norm, reasons, ambiguities):
        hay = f" {_squash(norm)} "
        candidates = [(s, e, name) for name in self._names for s, e in _find_all(hay, f" {name} ")]
        # The padding spaces are shared between neighbours; compare the inner spans.
        candidates = [(s + 1, e - 1, n) for s, e, n in candidates]
        chosen, partial = _greedy_spans(candidates)
        mentions = tuple(CompanyMention(name=n, ciks=self._names[n]) for _, _, n in chosen)
        ciks: list[int] = []
        for m in mentions:
            reasons.append("company_name_match")
            if len(m.ciks) > 1:
                ambiguities.append(Ambiguity("ambiguous_company_name", f"{m.name!r} -> CIKs {list(m.ciks)}"))
            elif m.ciks[0] not in ciks:
                ciks.append(m.ciks[0])
        for name in sorted(set(partial)):
            ambiguities.append(Ambiguity("overlapping_company_mentions", f"{name!r} partially overlaps a longer match"))
        for m in _CIK_NUM_RE.finditer(norm):
            cik = int(m.group(1))
            if cik in self._known_ciks:
                reasons.append("cik_number_match")
                if cik not in ciks:
                    ciks.append(cik)
            else:
                ambiguities.append(Ambiguity("unknown_cik", f"CIK {cik} is not in the company registry"))
        return mentions, tuple(ciks)

    # ------------------------------------------------------------------- years

    def _years(self, norm, reasons, ambiguities):
        fiscal: set[int] = set()
        filing: set[int] = set()
        work = norm

        def mask(m):
            nonlocal work
            work = work[:m.start()] + " " * (m.end() - m.start()) + work[m.end():]

        for m in list(_RANGE_RE.finditer(work)):
            a, b = int(m.group(1)), int(m.group(2))
            if a < b and b - a <= MAX_RANGE_YEARS:
                fiscal.update(range(a, b + 1))
                reasons.append("fiscal_year_range")
            else:
                ambiguities.append(Ambiguity("unusable_year_range", f"{a}-{b}"))
            mask(m)
        for m in list(_FISCAL_RE.finditer(work)):
            fiscal.update(int(y) for y in re.findall(_YEAR, m.group(1)))
            reasons.append("fiscal_year_phrase")
            mask(m)
        for m in list(_FY4_RE.finditer(work)):
            fiscal.add(int(m.group(1)))
            reasons.append("fy_prefix_four_digit")
            mask(m)
        for m in list(_FY2_RE.finditer(work)):
            n = int(m.group(1))
            if n >= 90 or n <= 30:
                fiscal.add(1900 + n if n >= 90 else 2000 + n)
                reasons.append("fy_prefix_two_digit")
            else:
                ambiguities.append(Ambiguity("unresolvable_two_digit_year", f"FY{m.group(1)}"))
            mask(m)
        for rx in _FILING_RES:
            for m in list(rx.finditer(work)):
                filing.add(int(m.group(1)))
                reasons.append("filing_year_phrase")
                mask(m)
        for rx in _DATE_RES:
            for m in list(rx.finditer(work)):
                ambiguities.append(Ambiguity("calendar_date_not_fiscal_year", f"year {m.group(1)} appears in a calendar date"))
                mask(m)
        unqualified = {int(m.group(1)) for m in _BARE_YEAR_RE.finditer(work)} - fiscal - filing

        if filing:
            ambiguities.append(Ambiguity("filing_year_not_mapped_to_fiscal_year", f"filing years {sorted(filing)}"))
        if unqualified:
            ambiguities.append(Ambiguity("unqualified_year_basis", f"years {sorted(unqualified)} not marked fiscal or filing"))
        lo, hi = self._window
        out = sorted(y for y in fiscal if y < lo or y > hi)
        if out:
            ambiguities.append(Ambiguity("fiscal_year_outside_supported_window",
                                         f"{out} outside {lo}-{hi}"))
        return tuple(sorted(fiscal)), tuple(sorted(filing)), tuple(sorted(unqualified))

    # ------------------------------------------------------------ form / items

    def _form_type(self, text, reasons, ambiguities):
        found: list[str] = []
        for m in _FORM_TYPE_RE.finditer(text):
            form = " ".join(m.group(0).upper().split())
            if form not in found:
                found.append(form)
        for m in _ANY_FORM_RE.finditer(text):
            token = m.group(1).upper()
            if not _FORM_TYPE_RE.fullmatch(token):
                ambiguities.append(Ambiguity("unrecognized_form_type", token))
        if len(found) > 1:
            ambiguities.append(Ambiguity("multiple_form_types", ", ".join(found)))
            return None
        if found:
            reasons.append("form_type_match")
            return found[0]
        return None

    def _items(self, norm, reasons, ambiguities):
        items: list[str] = []
        for m in _ITEM_RE.finditer(norm):
            item = m.group(1).upper()
            if item not in _CANONICAL_ITEMS:
                ambiguities.append(Ambiguity("non_canonical_item", f"Item {item}"))
            elif item not in items:
                items.append(item)
                reasons.append("sec_item_reference")
        return tuple(items)

    # ---------------------------------------------------------------- concepts

    def _concepts(self, norm, reasons, ambiguities):
        hay = f" {_squash(norm)} "
        candidates = [(s + 1, e - 1, k) for k in self._labels for s, e in _find_all(hay, f" {k} ")]
        chosen, _ = _greedy_spans(candidates)
        tags: list[str] = []
        for _, _, key in chosen:
            labelled = self._labels[key]
            if len(labelled) > 1:
                ambiguities.append(Ambiguity("ambiguous_concept_label", f"{key!r} -> {list(labelled)}"))
                continue
            if labelled[0] not in tags:
                tags.append(labelled[0])
                reasons.append("registry_label_match")
        if len(tags) > 1:
            ambiguities.append(Ambiguity("multiple_concepts", ", ".join(tags)))
        for key in sorted(self._disabled):
            if f" {key} " in hay:
                ambiguities.append(Ambiguity("concept_not_enabled", f"{key!r} is excluded in the tag registry"))
        return tuple(tags)


def propose_retrieval_filter(
        understanding: QueryUnderstanding, *,
        fiscal_year_window: tuple[int, int] = (SUPPORTED_FISCAL_YEAR_MIN, SUPPORTED_FISCAL_YEAR_MAX),
) -> ProposedRetrievalFilter:
    """Pure conversion of understood scope to a proposed pre-filter. Never
    narrows on a guess: any competing company/year value yields a non-SCOPED
    state with the candidates attached for Gate B to resolve."""
    u = understanding
    company_ambiguous = any(a.code in {"ambiguous_company_name", "overlapping_company_mentions", "unknown_cik"}
                            for a in u.ambiguities)
    if company_ambiguous:
        return ProposedRetrievalFilter(AMBIGUOUS, candidate_ciks=_candidate_ciks(u), candidate_years=u.fiscal_years,
                                       reasons=("company_scope_ambiguous",))
    if len(u.resolved_ciks) > 1 or len(u.fiscal_years) > 1:
        return ProposedRetrievalFilter(MULTI_VALUE, candidate_ciks=u.resolved_ciks, candidate_years=u.fiscal_years,
                                       reasons=("multiple_companies_or_years",))
    year = u.fiscal_years[0] if u.fiscal_years else None
    if year is not None and not fiscal_year_window[0] <= year <= fiscal_year_window[1]:
        return ProposedRetrievalFilter(UNSUPPORTED_YEAR, candidate_ciks=u.resolved_ciks, candidate_years=(year,),
                                       reasons=("fiscal_year_outside_supported_window",))
    cik = u.resolved_ciks[0] if u.resolved_ciks else None
    if cik is None and year is None:
        return ProposedRetrievalFilter(UNSCOPED, reasons=("no_reliable_scope",))
    reasons = tuple(r for r, v in (("single_cik", cik), ("single_explicit_fiscal_year", year)) if v is not None)
    return ProposedRetrievalFilter(SCOPED, cik=cik, fiscal_year=year, reasons=reasons)


def _candidate_ciks(u: QueryUnderstanding) -> tuple[int, ...]:
    out = list(u.resolved_ciks)
    for m in u.company_mentions:
        out.extend(c for c in m.ciks if c not in out)
    return tuple(out)


__all__ = [
    "SCOPED", "UNSCOPED", "AMBIGUOUS", "MULTI_VALUE", "UNSUPPORTED_YEAR", "FILTER_STATES",
    "CompanyMention", "Ambiguity", "QueryUnderstanding", "ProposedRetrievalFilter",
    "QueryUnderstandingExtractor", "propose_retrieval_filter", "normalize_query", "mask_company_names",
]
