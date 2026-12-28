"""Group 3 Task 3.2 (Gate B) - live scope policy for the dense route.

Thin adapter over `src.router.understanding`: runs the deterministic
extractor on the (already input-guarded) question and decides whether the
production retriever gets a `cik`/`fiscal_year` pre-filter, or whether the
request is refused with a stable reason code. It never rewrites the
question, never retries unfiltered, and never builds a predicate string -
only validated ints leave this module.

Policy (corpus is 10-K only; only `cik` and `fiscal_year` are indexed):
  single CIK (+ explicit in-window FY)  -> filter
  no CIK / year-only                    -> refuse `scope_company_required`
                                           (unless ALLOW_UNSCOPED_DENSE_SEARCH)
  ambiguous company / unknown CIK       -> refuse `scope_company_ambiguous`
  >=2 companies or >=2 fiscal years     -> refuse `scope_multi_value_unsupported`
  FY outside 1993-2020                  -> refuse `scope_fiscal_year_unsupported`
  form other than 10-K / unrecognized   -> refuse `scope_form_type_unsupported`
Dev mode (BGE dev index, no scalar indexes, small): pass-through, unfiltered.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import logging
import re
import unicodedata
from functools import lru_cache

from src.api.calculation_intent import calculation_request
from src.api.comparison_guard import comparison_reasons, has_comparison_cue
from src.api.identity_boundary import boundary_violation, safe_vocabulary
from src.api.period_intent import classify_period, relative_period_request, unsupported_form_shorthand
from src.logging_utils import get_logger, log_event
from src.router.company_resolver import named_report_years
from src.router.understanding import (
    AMBIGUOUS, MULTI_VALUE, SCOPED, UNSUPPORTED_YEAR,
    QueryUnderstandingExtractor, propose_retrieval_filter,
    mask_company_names, normalize_query,
)

_log = get_logger(__name__)

# EDGAR-CORPUS span of the production index (internal note PHASE4_FULL_CORPUS_NORMALIZATION).
# Distinct from the 2016-2020 XBRL window, which only governs structured facts.
DENSE_CORPUS_FISCAL_YEAR_WINDOW = (1993, 2020)
SUPPORTED_FORM_TYPES = frozenset({"10-K"})
_FORM_AMBIGUITIES = {"unrecognized_form_type", "multiple_form_types"}
_COMPANY_AMBIGUITIES = {"ambiguous_company_name", "overlapping_company_mentions", "unknown_cik"}

_NON_FISCAL_YEAR_AMBIGUITIES = {"calendar_date_not_fiscal_year", "unresolvable_two_digit_year"}

_REPORT_DETAIL = re.compile(r"\b(?:first\s+)?(?:(?:\d+|two|three|six|nine|ten|twelve)[\s-]+)?months?\b|\b(?:quarterly|monthly|weekly|daily)\b|\b(?:which|what|each)\s+(?:fiscal\s+)?quarter\b")
_ACCESSION_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")

# "10-1/4% Notes" is a rate and "prior year development" an insurance term, not dates or periods.
_NOT_A_PERIOD = re.compile(r"\b\d{1,2}[\s-]+\d{1,2}/\d{1,2}\s*%|\bprior[\s-]+years?(?=\s+(?:(?:net|claims?|loss|reserve)\s+)*development\b)")

REASON_COMPANY_REQUIRED = "scope_company_required"
REASON_COMPANY_AMBIGUOUS = "scope_company_ambiguous"
REASON_MULTI_VALUE = "scope_multi_value_unsupported"
REASON_YEAR_UNSUPPORTED = "scope_fiscal_year_unsupported"
REASON_FORM_UNSUPPORTED = "scope_form_type_unsupported"
# 5.1w: a derived calculation (ratio / margin / return / growth / arithmetic) is not a supported task (product contract Q04).
REASON_CALCULATION_UNSUPPORTED = "scope_calculation_unsupported"
# 5.1w: an XBRL-fact question with no period at all must ask for one (contract I6: no default period), never run a CIK-only search.
REASON_PERIOD_REQUIRED = "scope_period_required"
SCOPE_REASON_CODES = (REASON_COMPANY_REQUIRED, REASON_COMPANY_AMBIGUOUS, REASON_MULTI_VALUE,
                      REASON_YEAR_UNSUPPORTED, REASON_FORM_UNSUPPORTED, REASON_CALCULATION_UNSUPPORTED,
                      REASON_PERIOD_REQUIRED)

ACTION_FILTER = "filter"
ACTION_REFUSE = "refuse"
ACTION_PASSTHROUGH = "passthrough"


@dataclass(frozen=True)
class ScopeDecision:
    action: str
    filters: dict = field(default_factory=dict)
    reason_code: str | None = None
    label: str = ""  # low-cardinality, safe to log: no company/user text


def _refuse(code: str) -> ScopeDecision:
    return ScopeDecision(ACTION_REFUSE, reason_code=code, label=f"refused_{code}")


class Coverage(frozenset):
    """(cik, fiscal_year) pairs with indexed text; `passages` holds how many passages each has."""
    passages: dict[tuple[int, int], int]


def load_coverage_pairs(path, *, index_identity_hash: str | None) -> frozenset[tuple[int, int]] | None:
    """(cik, fiscal_year) pairs with indexed text. The caller names the inventory file; this module never does.
    None (coverage check off, logged) when the file is missing or describes another index: a stale list would refuse good questions."""
    try:
        inventory = json.loads(path.read_text(encoding="utf-8"))
        if index_identity_hash is not None and inventory["index_identity_hash"] == index_identity_hash:
            passages = {(int(cik), int(fy)): count for cik, fy, count in inventory["pairs"]}
            coverage = Coverage(passages)
            coverage.passages = passages
            return coverage
        reason = "index_mismatch"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = type(exc).__name__
    log_event(_log, logging.WARNING, "coverage_inventory_unusable", reason=reason)
    return None


class ScopePolicy:
    def __init__(self, extractor: QueryUnderstandingExtractor | None, *, filtering_supported: bool,
                 allow_unscoped: bool = False, guards_disabled: frozenset[str] = frozenset(),
                 coverage_pairs: frozenset[tuple[int, int]] | None = None):
        if filtering_supported and extractor is None:
            raise ValueError("a filtering-capable retriever requires a query-understanding extractor")
        self._extractor = extractor
        self.filtering_supported = filtering_supported
        self.allow_unscoped = allow_unscoped
        self.guards_disabled = guards_disabled
        # one extraction per question even though service calls precheck() and decide()
        self._analyze = lru_cache(maxsize=256)(self._analyze_uncached)
        self.coverage_pairs = coverage_pairs
        self._safe = safe_vocabulary()
        if extractor is not None:
            label_tokens = {t for k in (*getattr(extractor, "_labels", {}), *getattr(extractor, "_disabled", {})) for t in k.split()}
            self._safe = safe_vocabulary(label_tokens)

    def _analyze_uncached(self, question: str):
        question = normalize_query(question)
        u = self._extractor.extract(question)
        years = set(u.fiscal_years) | set(u.filing_years) | set(u.unqualified_years)
        reasons = comparison_reasons(question, name_keys=self._extractor.name_keys,
                                     max_name_tokens=self._extractor.max_name_tokens,
                                     years=years, explicit_fiscal_years=u.fiscal_years)
        return u, reasons

    @property
    def coverage_pairs(self) -> frozenset[tuple[int, int]] | None:
        return self._coverage_pairs

    @coverage_pairs.setter
    def coverage_pairs(self, pairs) -> None:
        """Also tells the company resolver, which prefers the owner of a name that filed for the year asked about."""
        self._coverage_pairs = pairs
        if self.company_resolver is not None:
            self.company_resolver.coverage = pairs
            self._analyze.cache_clear()

    @property
    def company_resolver(self):
        """The v2 resolver, or None under RESOLVER=legacy."""
        return getattr(self._extractor, "company_resolver", None)

    def understanding(self, question: str):
        """The one authoritative, cached extraction for this question (None in dev pass-through mode)."""
        return self._analyze(question)[0] if self.filtering_supported else None

    def needs_several_facts(self, question: str) -> bool:
        """No single fact answers this question, whichever rules are on."""
        if not self.filtering_supported:
            return False
        names = (m.name for m in self._analyze(question)[0].company_mentions)
        return self._multi_value(question) or has_comparison_cue(mask_company_names(normalize_query(question).casefold(), names))

    def _multi_value(self, question: str) -> bool:
        """An explicit comparison, several companies or several years. A merely unrecognised capitalised word does not count; that signal also fires on ordinary single-company questions."""
        u, reasons = self._analyze(question)
        return len(u.resolved_ciks) > 1 or len(u.fiscal_years) > 1 or any(r != "unrecognized_coordinated_entity" for r in reasons)

    def _name_year_values(self, covered: set, question: str) -> frozenset:
        """Year values that sit inside a recognised company name (e.g. "... 2019-1 Trust") and are not periods."""
        import unicodedata
        norm = unicodedata.normalize("NFKC", question)
        out = set()
        for idx, m in enumerate(re.finditer(r"[^\W_]+", norm)):
            if idx in covered and re.fullmatch(r"(?:19|20)\d{2}", m.group()):
                out.add(int(m.group()))
        return frozenset(out)

    def nearest_report(self, question: str, cik: int, year: int) -> int | None:
        """The year of the filing to read when the filer has none for the year asked about. A 10-K repeats the figures and events of the
        one or two years before it, and tells what happened up to its filing early in the next year. None when the question names the
        missing report itself."""
        from src.router.company_resolver import named_report_years
        if year in named_report_years(normalize_query(question).casefold()):
            return None
        early = re.search(rf"\b(?:jan|feb|mar)[a-z]*\.?\s+(?:\d{{1,2}},?\s+)?{year}\b", normalize_query(question).casefold())
        around = ((-1,) if early else ()) + (1, 2)
        return next((year + step for step in around if (cik, year + step) in (self.coverage_pairs or ())), None)

    def rule_off(self, rule: str) -> bool:
        return "scope" in self.guards_disabled or f"scope.{rule}" in self.guards_disabled

    def precheck(self, question: str, *, ignore: frozenset[str] = frozenset()) -> ScopeDecision | None:
        """Refusals that must hold for EVERY route (structured XBRL and dense). None = no objection from a rule that is on
        (route-specific checks still apply). Dev pass-through mode never refuses."""
        return next((_refuse(code) for rule, code in self._route_objections(question)
                     if rule not in ignore and not self.rule_off(rule)), None)

    def shadow_verdict(self, question: str) -> dict[str, str]:
        """The first objection raised by a rule that is switched off."""
        code = next((code for rule, code in self._objections(question) if self.rule_off(rule)), None)
        return {"scope": f"refused:{code}"} if code else {}

    def decide(self, question: str) -> ScopeDecision:
        if not self.filtering_supported:
            label = "unscoped_guards_off" if "scope" in self.guards_disabled else "passthrough_unfiltered_retriever"
            return ScopeDecision(ACTION_PASSTHROUGH, label=label)
        overruled = False
        for rule, code in self._objections(question):
            if not self.rule_off(rule):
                return _refuse(code)
            overruled = True
        u, _ = self._analyze(question)
        if overruled:  # a rule that is off objected: keep whatever part of the scope is certain
            years = tuple(y for y in u.fiscal_years if DENSE_CORPUS_FISCAL_YEAR_WINDOW[0] <= y <= DENSE_CORPUS_FISCAL_YEAR_WINDOW[1])
            u = replace(u, fiscal_years=years if len(years) == 1 else ())
        proposal = propose_retrieval_filter(u, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW)
        if proposal.status == SCOPED and proposal.cik is not None:
            label = "filtered_cik_fy" if proposal.fiscal_year is not None else "filtered_cik"
            return ScopeDecision(ACTION_FILTER, filters=proposal.retriever_kwargs(), label=label)
        if overruled:
            return ScopeDecision(ACTION_PASSTHROUGH, label="unscoped_guards_off")
        # ALLOW_UNSCOPED_DENSE_SEARCH: unscoped, or year-only (still an unbounded multi-company scan)
        return ScopeDecision(ACTION_FILTER if proposal.status == SCOPED else ACTION_PASSTHROUGH,
                             filters=proposal.retriever_kwargs(), label="unscoped_opt_in")

    def _route_objections(self, question: str):
        """(rule, reason code) for each rule that objects on every route, in refusal order. Lazy: with all rules on, only the first is computed."""
        if not self.filtering_supported:
            return
        question = normalize_query(question)
        u, reasons = self._analyze(question)
        names = [m.name for m in u.company_mentions]
        if any(a.code in _COMPANY_AMBIGUITIES for a in u.ambiguities):
            yield "company_ambiguous", REASON_COMPANY_AMBIGUOUS
        if self._multi_value(question) and not calculation_request(question):
            yield "multi_value", REASON_MULTI_VALUE
        # Calculations are handled by the deterministic structured route. Do
        # not reject them here, including calculations spanning years or firms.
        # Both routes serve 10-K evidence only (XBRL facts are 10-K-eligible; the index is 10-K),
        # so a 10-Q/8-K/10-K/A/10-KT question must not be answered from a 10-K fact either.
        if (u.form_type is not None and u.form_type not in SUPPORTED_FORM_TYPES) or unsupported_form_shorthand(question, name_keys=names) \
                or any(a.code in _FORM_AMBIGUITIES for a in u.ambiguities):
            yield "form_type", REASON_FORM_UNSUPPORTED
        # B7c: an explicit calendar / filing / bare year is not a fiscal year. It must never fall through to
        # the structured route (as a fiscal year) or to a CIK-only dense search (mixed-year evidence).
        violation, covered = boundary_violation(question, names, self._safe)
        period = self._period(question, u, covered)
        accession_present = bool(_ACCESSION_RE.search(question))
        if not period.supported and not calculation_request(question) and not accession_present:
            # Several years are the multi-value rule's business; the reason code is unchanged.
            yield "multi_value" if period.kind == "multi_period" else "fiscal_year", REASON_YEAR_UNSUPPORTED
        if calculation_request(question):
            years = set(u.fiscal_years) | set(u.filing_years) | set(u.unqualified_years)
            if any(year < 2016 or year > 2020 for year in years):
                yield "fiscal_year", REASON_YEAR_UNSUPPORTED
        lexical_fact = bool(re.search(r"\b(?:revenue|revenues|sales|assets|liabilities|income|earnings|margin|ratio|xbrl|fact)\b", question, re.I))
        if not accession_present and (not u.company_mentions or not u.resolved_ciks) and (u.xbrl_concepts or lexical_fact or any(a.code == "ambiguous_concept_label" for a in u.ambiguities)):
            yield "company_required", REASON_COMPANY_REQUIRED
        if reasons and not calculation_request(question):
            yield "multi_value", REASON_MULTI_VALUE if u.resolved_ciks else REASON_COMPANY_REQUIRED
        if violation:
            yield "company_ambiguous", REASON_COMPANY_AMBIGUOUS

    def _period(self, question: str, u, covered: set):
        covered_years = self._name_year_values(covered, question)
        if self.company_resolver is None:
            return classify_period(question, u, name_covered_years=covered_years)
        text, _ = self.company_resolver.year_text(
            mask_company_names(question.casefold(), (m.name for m in u.company_mentions)), u.resolved_ciks)
        text = _NOT_A_PERIOD.sub(" ", text)
        period = classify_period(text, u, name_covered_years=covered_years)
        if period.kind == "subannual" and len(u.fiscal_years) == 1 and named_report_years(text) == set(u.fiscal_years):
            # "nine months" / "quarterly rate" inside a named annual report is a detail to find there.
            # A named quarter ("Q2", "third quarter") still counts as a period request.
            period = classify_period(_REPORT_DETAIL.sub(" ", text), u, name_covered_years=covered_years)
        return period

    def _objections(self, question: str):
        """Every rule's objections, in refusal order: the all-route ones, then those of the dense route only."""
        if not self.filtering_supported:
            return
        yield from self._route_objections(question)
        u, _reasons = self._analyze(question)
        proposal = propose_retrieval_filter(u, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW)
        if proposal.status == AMBIGUOUS:
            yield "company_ambiguous", REASON_COMPANY_AMBIGUOUS
        elif proposal.status == MULTI_VALUE:
            yield "multi_value", REASON_MULTI_VALUE
        elif proposal.status == UNSUPPORTED_YEAR:
            yield "fiscal_year", REASON_YEAR_UNSUPPORTED
        elif proposal.status == SCOPED and proposal.cik is not None:
            if proposal.fiscal_year is None:
                if u.xbrl_concepts and not (u.fiscal_years or u.filing_years or u.unqualified_years):
                    yield "period_required", REASON_PERIOD_REQUIRED
                # 5.1x (contract Q05): relative-time wording ("lately", "latest", "over the past couple of years") names a period
                # the service never infers, so it must not become a company-only, any-year search.
                masked = mask_company_names(normalize_query(question).casefold(), [m.name for m in u.company_mentions])
                if relative_period_request(masked):
                    yield "fiscal_year", REASON_YEAR_UNSUPPORTED
        elif not self.allow_unscoped:
            yield "company_required", REASON_COMPANY_REQUIRED


__all__ = [
    "ScopePolicy", "ScopeDecision", "DENSE_CORPUS_FISCAL_YEAR_WINDOW", "SCOPE_REASON_CODES", "SUPPORTED_FORM_TYPES",
    "ACTION_FILTER", "ACTION_REFUSE", "ACTION_PASSTHROUGH",
    "REASON_COMPANY_REQUIRED", "REASON_COMPANY_AMBIGUOUS", "REASON_MULTI_VALUE",
    "REASON_YEAR_UNSUPPORTED", "REASON_FORM_UNSUPPORTED", "REASON_CALCULATION_UNSUPPORTED", "REASON_PERIOD_REQUIRED",
]
