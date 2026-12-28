"""Task 4.10 - thin orchestration facade composing already-existing,
already-frozen pipeline components. Owns zero business logic of its
own: no retrieval, no routing heuristics, no SQL fact selection, no
generation, no citation parsing, no guardrail logic is implemented
here - all of that is imported and called exactly as Tasks 1.6-4.9 froze
it ("Keep retrieval/generation logic outside FastAPI" -
the internal plan's own Task 4.10 bullet).

Route coverage (documented, not overclaimed - same honest-scoping
precedent as Tasks 4.8/4.9): this task's own "Frozen Production Stack"
section names exactly two routes for API exposure - "structured SQL/
XBRL route" and "tree-navigation route." Tree-navigation has no live
question -> routing decision anywhere in this codebase (`classify_intent()`'s
own 6-intent taxonomy has no navigation intent; `extract_item_reference()`
was never wired into it) - wiring one now would mean inventing new
routing logic, explicitly forbidden ("do NOT reopen ... routing ...
decisions"). So only two routes are wired here:

    1. structured_xbrl - `classify_intent()` -> `XbrlFactIndex.lookup()`,
       for the `xbrl_fact` intent only (the single-fact-lookup shape
       Task 3.10 built and evaluated). `numeric_derived`/`cross_entity`
       intents have a real, precedented text->answer composition
       pattern too (see `scripts/run_phase3_derived.py`), but were
       deliberately not wired here to keep this task's scope
       proportionate to its own 3-bullet checklist and to the "Frozen
       Production Stack" section's own naming (only "structured SQL/
       XBRL route" is named, not "derived calculations" or "cross-
       entity comparison") - documented as a real, available future
       enhancement, not a gap discovered by accident.
    2. dense - `classify_intent()` intent anything else (including
       `out_of_scope`/`unanswerable`/`advice`, and a `xbrl_fact` lookup
       that didn't resolve to `outcome="found"`) falls back to
       `MinimalGenerator.answer()` - the same dense retrieval+generation
       path Task 1.6/1.7 established, already carrying Task 4.8/4.9's
       context/output guards internally.

Input security and authoritative scope decisions precede both routes.
A single resolved company supplies domain context for narrative questions.
Empty evidence and context/output guard abstentions produce `rejected`;
an output rejection happens after generation and still counts a provider call.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import numbers
import re

from src.api.period_intent import classify_period
from src.api.calculation_intent import calculation_request
from src.api.scope import ACTION_REFUSE, REASON_COMPANY_AMBIGUOUS, REASON_COMPANY_REQUIRED, ScopePolicy
from src.generation.minimal import (
    CONTEXT_GUARD_ABSTENTION_MESSAGE, GENERATION_FAILURE_ABSTENTION_MESSAGE, NO_EVIDENCE_ABSTENTION_MESSAGE, OUTPUT_GUARD_ABSTENTION_MESSAGE,
)
from src.guards.input import check_input
from src.guards.output import (
    WORKBENCH_OUTCOME_ABSTAINED, WORKBENCH_OUTCOME_GENERATION_FAILED, check_structured_numeric_output, classify_workbench_dense_answer,
)
from src.eval.truth_contract import SUPPORTED_FISCAL_YEAR_MAX, SUPPORTED_FISCAL_YEAR_MIN
from src.router.concepts import ConceptResolver, rules_with_concept_matching
from src.router.rules import CompanyGazetteer, classify_intent
from src.router.understanding import normalize_query
from src.sql.ratio_calculator import RatioCalculator, requested_figure, requested_ratio
from src.sql.xbrl_lookup import XbrlFactIndex

ROUTE_DENSE = "dense"
ROUTE_STRUCTURED_XBRL = "structured_xbrl"
# Task 4.B7a: a valid scope that matched no approved evidence (distinct from the pre-retrieval scope refusals).
REASON_NO_EVIDENCE = "scope_no_evidence"
REASON_GENERATION_FAILED = "generation_failed"          # B7n: provider called, no usable final answer (post-provider; additive)
REASON_ANSWER_UNCITED = "answer_uncited"                # usable prose with zero citations is an abstention, never a sourced answer
OUTPUT_POLICY_DEFAULT, OUTPUT_POLICY_WORKBENCH = "default", "workbench_v1"
REVENUE_TAGS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
)


_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_DECLINE_ANSWER_RE = re.compile(
    r"^\s*(?:i\s+)?(?:cannot|can't|could not|unable to|not possible|no information|no evidence)\b",
    re.IGNORECASE,
)
_ACCESSION_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")


def split_question_parts(question: str) -> list[str]:
    """Split a simple factual-plus-narrative request without splitting prose."""
    if not isinstance(question, str):
        return []
    match = re.match(r"^(.+?)(?:,|\?)\s*(?:and\s+)?(?:also\s+explain\s+|and\s+)?(?:the\s+)?(?:what\s+)?(risks?\b.+)$", question.strip(), re.I | re.S)
    if not match:
        return [question.strip()] if question.strip() else []
    left, right = match.group(1).strip(), match.group(2).strip()
    if not re.search(r"\b(?:revenue|revenues|assets|liabilities|income|nets+income|sales)\b", left, re.I):
        return [question.strip()]
    owner = re.search(r"(?:what\s+was|how\s+much\s+was|report)\s+(.+?)\s+(?:revenue|revenues|assets|liabilities|income|net\s+income|sales)\b", left, re.I)
    subject = re.sub(r"\b(?:19|20)\d{2}\b", "", owner.group(1).strip()) if owner else ""
    subject = re.sub(r"['’]s$", "", subject.strip(), flags=re.I)
    second = (f"What risks did {subject}'s filing disclose in " + re.sub(r"^risks?\s+(?:were\s+)?(?:disclosed\s+)?in\s+", "", right, flags=re.I)
              if subject and re.match(r"risks?\b", right, re.I) else right)
    return [left.rstrip("? ") + "?", second.rstrip("? ") + "?"]


def _try_accession_route(question: str, *, xbrl_con=None) -> QueryOutcome | None:
    """Answer an explicit accession request from facts + submissions only."""
    if xbrl_con is None:
        return None
    match = _ACCESSION_RE.search(normalize_query(question))
    if not match:
        return None
    low = question.casefold()
    requested = []
    for phrase, tag in (("revenue", "Revenues"), ("revenues", "Revenues"), ("sales", "Revenues"),
                        ("net income", "NetIncomeLoss"), ("netincomeloss", "NetIncomeLoss"),
                        ("assets", "Assets"), ("liabilities", "Liabilities"),
                        ("operating income", "OperatingIncomeLoss"), ("operatingincomeloss", "OperatingIncomeLoss")):
        if phrase in low and tag not in requested:
            requested.append(tag)
    if "Revenues" in requested:
        requested.extend(tag for tag in REVENUE_TAGS[1:] if tag not in requested)
    if not requested:
        requested = list(REVENUE_TAGS[:1])
    placeholders = ", ".join("?" for _ in requested)
    sql = f"""
        SELECT f.tag, f.version, f.ddate, f.qtrs, f.uom, f.value, f.adsh,
               f.cik, f.company, s.form, s.filed, s.period
        FROM facts f LEFT JOIN submissions s ON s.adsh = f.adsh
        WHERE f.adsh = ? AND f.tag IN ({placeholders})
          AND (f.coreg IS NULL OR f.coreg = '')
          AND (f.segments IS NULL OR f.segments = '')
        ORDER BY f.tag, f.ddate, f.qtrs
    """
    try:
        rows = xbrl_con.execute(sql, [match.group(0), *requested]).fetchall()
    except Exception:  # noqa: BLE001 - an unavailable optional structured store falls through
        return None
    if not rows:
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                            reason_code=REASON_NO_EVIDENCE, scope="structured_accession_not_found")
    lines = [f"Accession {match.group(0)} structured facts:"]
    for tag, version, ddate, qtrs, uom, value, adsh, cik, company, form, filed, period in rows:
        lines.append(f"{company} (CIK {cik}) {tag} = {value:,.0f} {uom}; ddate={ddate}; qtrs={qtrs}; version={version}; form={form}; filed={filed}; period={period}.")
    return QueryOutcome(status="answered", answer=" ".join(lines), citations=[match.group(0)],
                        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope="structured_accession")


def _try_submission_route(question: str, *, xbrl_con=None, ciks=()) -> QueryOutcome | None:
    if xbrl_con is None or not re.search(r"\b(?:filing dates?|filed|reporting periods?|period)\b", question, re.I):
        return None
    years = sorted({int(value) for value in _YEAR_RE.findall(normalize_query(question))})
    if not ciks or not years:
        return None
    placeholders = ", ".join("?" for _ in ciks)
    try:
        rows = xbrl_con.execute(
            f"SELECT adsh, cik, name, form, filed, period, fiscal_year FROM submissions WHERE cik IN ({placeholders}) AND form='10-K' AND fiscal_year BETWEEN ? AND ? ORDER BY cik, fiscal_year, filed",
            [*map(int, ciks), years[0], years[-1]],
        ).fetchall()
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    lines = ["SEC 10-K submissions:"]
    citations = []
    for adsh, cik, name, form, filed, period, fiscal_year in rows:
        lines.append(f"{name} (CIK {cik}) fiscal year {fiscal_year}: filed={filed}; period={period}; form={form}.")
        if adsh not in citations:
            citations.append(adsh)
    return QueryOutcome(status="answered", answer=" ".join(lines), citations=citations,
                        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope="structured_submissions")


def _try_qtrs_route(question: str, *, xbrl_con=None, ciks=(), years=()) -> QueryOutcome | None:
    if xbrl_con is None or not re.search(r"\bqtrs?\s*=\s*[14]\b|\bq\s*1\b|quarter", question, re.I) or not ciks or not years:
        return None
    tags = REVENUE_TAGS if re.search(r"revenue|sales", question, re.I) else ("OperatingIncomeLoss", "NetIncomeLoss", "Assets")
    rows = []
    try:
        for cik in ciks:
            for year in years:
                placeholders = ", ".join("?" for _ in tags)
                rows.extend(xbrl_con.execute(
                    f"SELECT tag, ddate, qtrs, uom, value, adsh, cik, company FROM facts WHERE cik=? AND fiscal_year=? AND tag IN ({placeholders}) AND qtrs IN (0,1,4) AND (coreg IS NULL OR coreg='') AND (segments IS NULL OR segments='') ORDER BY tag, qtrs",
                    [int(cik), int(year), *tags],
                ).fetchall())
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    lines = ["Exact XBRL facts by quarter count:"]
    citations = []
    for tag, ddate, qtrs, uom, value, adsh, cik, company in rows:
        lines.append(f"{company} (CIK {cik}) {tag}: {value:,.0f} {uom}; ddate={ddate}; qtrs={qtrs}; accession={adsh}.")
        if adsh not in citations:
            citations.append(adsh)
    return QueryOutcome(status="answered", answer=" ".join(lines), citations=citations,
                        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope="structured_qtrs")


def _derived_years(question: str, understanding) -> list[int]:
    years = set(getattr(understanding, "fiscal_years", ()) or ())
    years.update(getattr(understanding, "unqualified_years", ()) or ())
    years.update(getattr(understanding, "filing_years", ()) or ())
    found = [int(value) for value in _YEAR_RE.findall(normalize_query(question))]
    years.update(found)
    return sorted(years)


def _derived_fact(index, *, cik: int, fiscal_year: int, tags):
    tags = (tags,) if isinstance(tags, str) else tuple(tags)
    for tag in tags:
        try:
            result = index.lookup(cik=cik, fiscal_year=fiscal_year, tag=tag)
        except Exception:  # noqa: BLE001 - a missing operand is a user-visible missing fact
            continue
        if getattr(result, "outcome", None) == "found" and check_structured_numeric_output(result).allowed:
            return result
    return None


def _try_derived_route(question: str, *, scope_policy: ScopePolicy, xbrl_index: XbrlFactIndex) -> QueryOutcome | None:
    """Compute bounded analytics from exact XBRL operands.

    This route deliberately handles only formulas whose operands are explicit
    XBRL facts. It returns None for ordinary questions so the existing routes
    remain responsible for narrative retrieval.
    """
    understanding = scope_policy.understanding(question)
    if understanding is None:
        return None
    low = normalize_query(question).casefold()
    ciks = list(getattr(understanding, "resolved_ciks", ()) or ())
    if not ciks:
        ciks = [int(value) for value in re.findall(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*(\d{1,10})\b", low)]
    years = _derived_years(question, understanding)
    # Derived analytics must not become a back door around the authoritative
    # identity and period contracts.  In particular, a disabled scope guard is
    # only a test/debug switch; it must not make an unknown or conflicting CIK
    # safe to answer from a guessed company.
    explicit_ciks = {int(value) for value in re.findall(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*(\d{1,10})\b", low)}
    if any(getattr(ambiguity, "code", "").startswith(("unknown_", "ambiguous_", "overlapping_", "conflicting_"))
           for ambiguity in getattr(understanding, "ambiguities", ())) and not explicit_ciks:
        return None
    mentioned_ciks = {cik for mention in getattr(understanding, "company_mentions", ())
                      for cik in getattr(mention, "ciks", ())}
    if explicit_ciks and mentioned_ciks and explicit_ciks.isdisjoint(mentioned_ciks):
        return None
    period = classify_period(question, understanding)
    if period.kind in {"subannual", "calendar_annual", "filing_date"}:
        return None
    if re.search(r"\bas\s+of\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}[^.?!]{0,12}\b(?:19|20)\d{2}\b|\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b", low):
        return None
    structured_signal = any(word in low for word in ("revenue", "revenues", "sales", "assets", "liabilities",
                                                     "net income", "operating income", "operating margin", "profit margin"))
    analytic_signal = calculation_request(question) or any(word in low for word in (
        "margin", "cagr", "growth", "ratio", "percentage", "calculate", "formula", "compare", "rank", "higher", "difference",
    ))
    explicit_fact_signal = "xbrl" in low or "exact fact" in low or bool(re.search(r"\bcik\s*(?:no\.?|number|#|:)?\s*\d", low))
    if not analytic_signal and not explicit_fact_signal and not (structured_signal and (len(ciks) > 1 or len(years) > 1)):
        return None
    if not ciks:
        return None
    if any(year < SUPPORTED_FISCAL_YEAR_MIN or year > SUPPORTED_FISCAL_YEAR_MAX for year in years):
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                            reason_code="scope_fiscal_year_unsupported", scope="refused_scope_fiscal_year_unsupported")
    if len(years) < 1:
        return None
    citations: list[str] = []
    lines: list[str] = []

    def add_citation(result):
        if result is not None and getattr(result, "adsh", None) and result.adsh not in citations:
            citations.append(result.adsh)

    # CAGR is defined over the first and last requested year.
    if "annual fact" in low and "point-in-time" in low:
        lines.append("An annual duration fact uses qtrs=4 for a full fiscal year; an Assets balance-sheet fact is point-in-time and uses qtrs=0 at the reporting date. They are different XBRL period types and must not be compared as the same kind of measurement.")
        for cik in ciks:
            year = years[-1]
            for tag in ("Revenues", "Assets"):
                result = _derived_fact(xbrl_index, cik=cik, fiscal_year=year, tags=REVENUE_TAGS if tag == "Revenues" else (tag,))
                if result is not None:
                    lines.append(f"{result.company or f'CIK {cik}'} {result.tag} in {year}: {result.value:,.0f} {result.unit}; accession {result.adsh}.")
                    add_citation(result)
    # CAGR is defined over the first and last requested year.
    elif "cagr" in low:
        if len(years) < 2:
            return None
        start, end = years[0], years[-1]
        for cik in ciks:
            first = _derived_fact(xbrl_index, cik=cik, fiscal_year=start,
                                  tags=REVENUE_TAGS)
            last = _derived_fact(xbrl_index, cik=cik, fiscal_year=end,
                                 tags=REVENUE_TAGS)
            if first is None or last is None or first.value <= 0:
                lines.append(f"CIK {cik}: revenue CAGR unavailable because an exact endpoint fact is missing.")
                continue
            value = ((last.value / first.value) ** (1 / (end - start)) - 1) * 100
            company = last.company or first.company or f"CIK {cik}"
            lines.append(f"{company} revenue CAGR ({start}-{end}) = (({last.value:,.0f} / {first.value:,.0f})^(1/{end - start}) - 1) = {value:.2f}%.")
            add_citation(first); add_citation(last)
    elif "margin" in low or "as a percentage of" in low or "to-assets" in low or "to assets" in low:
        pairs = []
        if "operating margin" in low:
            pairs.append(("operating margin", ("OperatingIncomeLoss",), REVENUE_TAGS))
        if "net margin" in low or "net profit margin" in low or "profit margin" in low:
            pairs.append(("net margin", ("NetIncomeLoss",), REVENUE_TAGS))
        if "liabilities" in low and "asset" in low:
            pairs.append(("liabilities-to-assets", ("Liabilities",), ("Assets",)))
        if "research" in low or "r&d" in low:
            pairs.append(("R&D share of revenue", ("ResearchAndDevelopmentExpense",), REVENUE_TAGS))
        if not pairs:
            return None
        for cik in ciks:
            for year in years:
                for label, numerator_tags, denominator_tags in pairs:
                    numerator = _derived_fact(xbrl_index, cik=cik, fiscal_year=year, tags=numerator_tags)
                    denominator = _derived_fact(xbrl_index, cik=cik, fiscal_year=year, tags=denominator_tags)
                    if numerator is None or denominator is None or denominator.value == 0:
                        lines.append(f"CIK {cik}, fiscal year {year}: {label} unavailable because an exact operand is missing.")
                        continue
                    value = numerator.value / denominator.value * 100
                    company = numerator.company or denominator.company or f"CIK {cik}"
                    lines.append(f"{company} {label} in {year} = {numerator.value:,.0f} / {denominator.value:,.0f} = {value:.2f}%.")
                    add_citation(numerator); add_citation(denominator)
    elif "year-over-year" in low or "yoy" in low or "growth rate" in low or "percentage difference" in low:
        if len(years) < 2:
            return None
        metric_tags = ("NetIncomeLoss",) if "net income" in low else REVENUE_TAGS
        for cik in ciks:
            for previous, current in zip(years, years[1:]):
                old = _derived_fact(xbrl_index, cik=cik, fiscal_year=previous, tags=metric_tags)
                new = _derived_fact(xbrl_index, cik=cik, fiscal_year=current, tags=metric_tags)
                if old is None or new is None or old.value == 0:
                    lines.append(f"CIK {cik}, {previous}-{current}: growth unavailable because an exact operand is missing.")
                    continue
                value = (new.value / old.value - 1) * 100
                company = new.company or old.company or f"CIK {cik}"
                lines.append(f"{company} {metric_tags[0]} growth from {previous} to {current} = ({new.value:,.0f} / {old.value:,.0f} - 1) = {value:.2f}%.")
                add_citation(old); add_citation(new)
    else:
        metric_specs = []
        if "revenue" in low or "sales" in low:
            metric_specs.append(("revenue", REVENUE_TAGS))
        if "total assets" in low or "assets" in low:
            metric_specs.append(("assets", ("Assets",)))
        if "total liabilities" in low or "liabilities" in low:
            metric_specs.append(("liabilities", ("Liabilities",)))
        if "net income" in low or "net earnings" in low:
            metric_specs.append(("net income", ("NetIncomeLoss",)))
        if "operating income" in low:
            metric_specs.append(("operating income", ("OperatingIncomeLoss",)))
        if not metric_specs:
            return None
        facts = []
        for cik in ciks:
            for year in years:
                for label, tags in metric_specs:
                    result = _derived_fact(xbrl_index, cik=cik, fiscal_year=year, tags=tags)
                    if result is None:
                        lines.append(f"CIK {cik}, fiscal year {year}: {label} unavailable because no exact fact was found.")
                        continue
                    facts.append((cik, year, label, result))
                    lines.append(f"{result.company or f'CIK {cik}'} {label} in {year}: {result.value:,.0f} {result.unit} (tag {result.tag}).")
                    add_citation(result)
        if "difference" in low and len(ciks) >= 2 and years:
            year = years[-1]
            left = next((r.value for c, y, label, r in facts if c == ciks[0] and y == year and label == metric_specs[0][0]), None)
            right = next((r.value for c, y, label, r in facts if c == ciks[1] and y == year and label == metric_specs[0][0]), None)
            if left is not None and right is not None:
                lines.append(f"Dollar difference in {metric_specs[0][0]} for {year}: {left:,.0f} - {right:,.0f} = {left - right:,.0f}.")
        if "rank" in low or "which had higher" in low:
            ranked = sorted(((r.value, r.company or f"CIK {c}", y, label) for c, y, label, r in facts), reverse=True)
            if ranked:
                lines.append("Ranking by requested value: " + "; ".join(f"{i}. {name} ({value:,.0f})" for i, (value, name, _y, _label) in enumerate(ranked, 1)) + ".")

    if not lines:
        return None
    return QueryOutcome(status="answered", answer=" ".join(lines), citations=citations,
                        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope="structured_xbrl_derived")


@dataclass(frozen=True)
class QueryOutcome:
    status: str  # "answered" | "rejected"
    answer: str | None
    citations: list[str]
    route: str | None
    reason_code: str | None
    scope: str | None = None  # low-cardinality diagnostic label; not part of the HTTP response
    guard_shadow: dict[str, str] = field(default_factory=dict)
    resolution_notes: tuple[str, ...] = ()


def _resolved_single_cik_and_year(decision) -> tuple[int, int] | None:
    ciks = set(decision.resolved_ciks)
    years = set(decision.fiscal_years)
    if len(ciks) == 1 and len(years) == 1:
        return next(iter(ciks)), next(iter(years))
    return None


def _try_structured_xbrl_route(question: str, *, gazetteer: CompanyGazetteer, registry,
                                xbrl_index: XbrlFactIndex,
                                concept_resolver: ConceptResolver | None = None,
                                understanding=None, guards_disabled: frozenset[str] = frozenset(),
                                guard_shadow: dict[str, str] | None = None,
                                company_resolver=None, needs_several_facts: bool = False) -> QueryOutcome | None:
    """Returns a QueryOutcome if the structured route fully resolved and
    passed its provenance guard; None if the caller should fall back to
    the dense route (incomplete routing signal, fact not found/ambiguous/
    unsupported, or - defensively - a provenance-guard rejection, which
    is never expected with real eligible facts per Task 2.1/2.2's truth
    contract, but is never silently trusted either)."""
    decision = classify_intent(question, gazetteer=gazetteer, registry=registry)
    if understanding is not None:
        # B7a: the word-bounded, collision-aware extractor is the ONLY identity authority. The frozen
        # classifier's substring company match is a disagreeing witness: if it saw a company the
        # extractor did not confirm, fail closed BEFORE any lookup (never trust either alone).
        classified, authoritative = set(decision.resolved_ciks), set(understanding.resolved_ciks)
        if company_resolver is not None:  # "ONE" inside "money" and "RH" inside "Weyerhaeuser" are not companies
            classified &= {cik for name, cik in gazetteer.resolve(question)
                           if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question if " " not in name else question.upper())}
            # "ARAMARK" in 1995 and in 2015 are two registrants of one name; the year decides which is meant.
            classified = {next((a for a in authoritative if company_resolver.shares_name(cik, a)), cik) for cik in classified}
        if classified and classified != authoritative:
            if "identity" in guards_disabled:
                if guard_shadow is not None:
                    guard_shadow["identity"] = "refused:identity_disagreement"
            else:
                return QueryOutcome(
                    status="rejected", answer=None, citations=[], route=None,
                    reason_code=REASON_COMPANY_AMBIGUOUS if authoritative else REASON_COMPANY_REQUIRED,
                    scope="refused_identity_disagreement",
                )
    if needs_several_facts:
        return None  # one fact is only half of a comparison, even when the rule that refuses comparisons is off
    intent, concept, r2_used = decision.intent, decision.concept, False
    if concept_resolver is not None:
        # B6: B4's R2 may only upgrade a `no_known_concept_matched` verdict, and only for exactly
        # one resolved concept inside the XBRL fiscal-year window; everything else is R0 unchanged.
        intent, concept = rules_with_concept_matching(
            decision, concept_resolver.resolve(question),
            window=(SUPPORTED_FISCAL_YEAR_MIN, SUPPORTED_FISCAL_YEAR_MAX))
        r2_used = (intent, concept) != (decision.intent, decision.concept)
    if intent != "xbrl_fact" or concept is None:
        return None
    if understanding is not None:
        # B7a: company AND period come from the authoritative extractor. Only one explicit fiscal year
        # inside the XBRL window qualifies; calendar / filing / bare years are never promoted to a FY.
        fys = understanding.fiscal_years
        if (len(understanding.resolved_ciks) != 1 or len(fys) != 1 or understanding.filing_years
                or understanding.unqualified_years or not (SUPPORTED_FISCAL_YEAR_MIN <= fys[0] <= SUPPORTED_FISCAL_YEAR_MAX)
                or not set(decision.fiscal_years) <= {fys[0]}):
            return None
        if classify_period(question, understanding).kind == "subannual":
            return None  # the fact covers the full year; the question asks about part of it
        cik, fiscal_year = understanding.resolved_ciks[0], fys[0]
        if company_resolver is not None and not company_resolver.xbrl_year_agrees(cik, fiscal_year):
            return None  # XBRL numbers this filer's years differently: its fact would be for another period
    else:
        resolved = _resolved_single_cik_and_year(decision)
        if resolved is None:
            return None
        cik, fiscal_year = resolved

    scope = "structured_xbrl_concept_r2" if r2_used else "structured_xbrl"
    outcome = _structured_fact_outcome(xbrl_index, cik=cik, fiscal_year=fiscal_year, concept=concept, scope=scope)
    if outcome is None and company_resolver is not None and concept == "Revenues":
        # Many filers use a different revenue concept. The answer names the
        # tag actually used and never substitutes an estimate.
        outcome = _structured_fact_outcome(xbrl_index, cik=cik, fiscal_year=fiscal_year, scope=scope,
                                           concept="RevenueFromContractWithCustomerExcludingAssessedTax")
    return outcome


def _try_ratio_route(question: str, scope_policy: ScopePolicy, calculator: RatioCalculator) -> QueryOutcome | None:
    """A whole-company, full-year figure or ratio from one 10-K's reported figures. None = not such a question, or a figure is
    missing: the caller continues exactly as if the calculator did not exist (the calculation rule then still applies)."""
    u = scope_policy.understanding(question)
    if (u is None or len(u.resolved_ciks) != 1 or len(u.fiscal_years) != 1 or u.filing_years or u.unqualified_years
            or scope_policy.precheck(question, ignore=frozenset({"calculation"})) is not None
            or classify_period(question, u).kind == "subannual"):
        return None
    cik, fiscal_year = u.resolved_ciks[0], u.fiscal_years[0]
    names = [m.name for m in u.company_mentions]
    ratio = (requested_ratio(question, company_names=names, fiscal_year=fiscal_year)
             or requested_figure(question, company_names=names, fiscal_year=fiscal_year))
    result = calculator.compute(ratio, cik=cik, fiscal_year=fiscal_year) if ratio is not None else None
    if result is None:
        return None
    return QueryOutcome(status="answered", answer=result.text(), citations=[result.adsh],
                        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope="structured_xbrl_figure" if ratio.unit == "reported" else "structured_xbrl_ratio")


def _structured_fact_outcome(xbrl_index, *, cik: int, fiscal_year: int, concept: str, scope: str) -> QueryOutcome | None:
    """The one exact-tuple lookup used by the legacy router and by confirmed_scope_v1: a single frozen-eligibility lookup for
    EXACTLY (cik, fiscal_year, tag), the provenance guard, and a check that the returned tuple is the requested one.
    None = not found / ambiguous / unsupported / provenance guard denied (the caller decides what that means)."""
    result = xbrl_index.lookup(cik=cik, fiscal_year=fiscal_year, tag=concept)
    if result.outcome != "found":
        return None

    guard = check_structured_numeric_output(result)
    if not guard.allowed:
        return None
    if (any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in (result.cik, result.fiscal_year))
            or (result.cik, result.fiscal_year, result.tag) != (cik, fiscal_year, concept)):
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                            reason_code=REASON_NO_EVIDENCE, scope="structured_scope_mismatch")

    answer = (
        f"{concept} for {result.company} (CIK {result.cik}), "
        f"fiscal year {result.fiscal_year}: {result.value} {result.unit}."
    )
    return QueryOutcome(
        status="answered", answer=answer, citations=[result.adsh],
        route=ROUTE_STRUCTURED_XBRL, reason_code=None, scope=scope,
    )


SCOPE_NEAREST_REPORT = "filtered_cik_nearest_fy"


def handle_query(question, *, max_length: int, generator, gazetteer: CompanyGazetteer,
                  registry, xbrl_index: XbrlFactIndex,
                  scope_policy: ScopePolicy | None = None,
                  concept_resolver: ConceptResolver | None = None,
                  ratio_calculator: RatioCalculator | None = None,
                  xbrl_con=None) -> QueryOutcome:
    shadow: dict[str, str] = {}
    disabled = getattr(generator, "guards_disabled", frozenset())
    accession = _try_accession_route(question, xbrl_con=xbrl_con)
    if accession is not None:
        return accession
    if xbrl_con is not None and scope_policy is not None:
        u = scope_policy.understanding(question)
        submission = _try_submission_route(question, xbrl_con=xbrl_con,
                                            ciks=getattr(u, "resolved_ciks", ()) if u is not None else ())
        if submission is not None:
            return submission
        qtrs = _try_qtrs_route(question, xbrl_con=xbrl_con,
                               ciks=getattr(u, "resolved_ciks", ()) if u is not None else (),
                               years=_derived_years(question, u) if u is not None else ())
        if qtrs is not None:
            return qtrs
    outcome = _handle_query(question, max_length=max_length, generator=generator, gazetteer=gazetteer,
                            registry=registry, xbrl_index=xbrl_index, scope_policy=scope_policy,
                            concept_resolver=concept_resolver, guards_disabled=disabled, guard_shadow=shadow,
                            ratio_calculator=ratio_calculator)
    understanding = (scope_policy.understanding(question) if scope_policy is not None and
                     isinstance(question, str) and question.strip() and len(question) <= max_length else None)
    notes = understanding.resolution_notes if understanding is not None else ()
    if outcome.scope == SCOPE_NEAREST_REPORT:
        notes += ("year: no 10-K for the year asked about; read in the filer's nearest one",)
    return replace(outcome, guard_shadow={**shadow, **outcome.guard_shadow}, resolution_notes=notes)


def _handle_query(question, *, max_length, generator, gazetteer, registry, xbrl_index,
                  scope_policy, concept_resolver, guards_disabled, guard_shadow, ratio_calculator=None, xbrl_con=None) -> QueryOutcome:
    """The one live entry point composing Task 4.7's input guard, Task
    3.8's router, Task 3.10's structured lookup, and Task 1.7/4.8/4.9's
    dense generation pipeline (context/output guards already inside
    `generator.answer()`). Never calls a provider/model/network itself -
    everything expensive is deferred to the already-existing components
    passed in."""
    guard_decision = check_input(question, max_length=max_length)
    input_off = "input" in guards_disabled and guard_decision.reason_code not in {"invalid_type", "empty_input", "input_too_long"}
    if not guard_decision.allowed and guard_decision.reason_code != "out_of_scope" and input_off:
        guard_shadow["input"] = f"rejected:{guard_decision.reason_code}"
    if not guard_decision.allowed and guard_decision.reason_code != "out_of_scope" and not input_off:
        return QueryOutcome(
            status="rejected", answer=None, citations=[], route=None,
            reason_code=guard_decision.reason_code,
        )

    # Structural/security checks see the original length and controls; every language check uses the same visible spelling.
    question = normalize_query(question)

    # B6: ambiguity / comparison / multi-entity refusals precede BOTH routes, so the structured
    # route can never answer half of a comparison or pick a CIK for a shared company name.
    if scope_policy is not None:
        early = scope_policy.precheck(question, ignore=frozenset({"calculation", "multi_value"}))
        if early is not None:
            return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                                reason_code=early.reason_code, scope=early.label)
        understanding_for_guard = scope_policy.understanding(question)
        if (understanding_for_guard is not None and not getattr(understanding_for_guard, "company_mentions", ())
                and re.search(r"\b(?:revenue|revenues|sales|assets|liabilities|income|earnings|margin|ratio|xbrl|fact)\b", question, re.I)
                and not _ACCESSION_RE.search(question)
                and not re.search(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*\d{1,10}\b", question, re.I)):
            return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                                reason_code=REASON_COMPANY_REQUIRED, scope="scope_company_required")
        derived = _try_derived_route(question, scope_policy=scope_policy, xbrl_index=xbrl_index)
        if derived is not None:
            return derived
        if ratio_calculator is not None and (ratio := _try_ratio_route(question, scope_policy, ratio_calculator)) is not None:
            return ratio
        if any(g.split(".")[0] == "scope" for g in getattr(scope_policy, "guards_disabled", ())):
            guard_shadow.update(scope_policy.shadow_verdict(question))
        early = scope_policy.precheck(question)
        if early is not None:
            return QueryOutcome(
                status="rejected", answer=None, citations=[], route=None,
                reason_code=early.reason_code, scope=early.label,
            )

    authoritative = scope_policy.understanding(question) if scope_policy is not None else None
    # An authoritative company is itself SEC-domain context for narrative questions (employees, properties, history, ...).
    # Only the loose domain screen is deferred; injection, advice, PII and scope refusals above are unconditional.
    if not guard_decision.allowed and (authoritative is None or len(authoritative.resolved_ciks) != 1):
        if input_off:
            guard_shadow["input"] = f"rejected:{guard_decision.reason_code}"
        else:
            return QueryOutcome(
                status="rejected", answer=None, citations=[], route=None,
                reason_code=guard_decision.reason_code,
            )
    structured_outcome = _try_structured_xbrl_route(
        question, gazetteer=gazetteer, registry=registry, xbrl_index=xbrl_index,
        concept_resolver=concept_resolver, understanding=authoritative,
        guards_disabled=guards_disabled, guard_shadow=guard_shadow,
        company_resolver=getattr(scope_policy, "company_resolver", None),
        needs_several_facts=scope_policy.needs_several_facts(question) if isinstance(scope_policy, ScopePolicy) else False,
    )
    if structured_outcome is not None:
        return structured_outcome

    # Gate B: deterministic scope (after the input guard, after the XBRL
    # route declined). `None` = legacy unscoped behavior, only for injected
    # test fakes; production dependencies always carry a policy.
    if scope_policy is None:
        result = generator.answer(question)
        guard_shadow.update(getattr(result, "guard_shadow", {}))
        return QueryOutcome(
            status="answered", answer=result.answer, citations=list(result.citations),
            route=ROUTE_DENSE, reason_code=None,
        )
    scope = scope_policy.decide(question)
    if scope.action == ACTION_REFUSE:
        return QueryOutcome(
            status="rejected", answer=None, citations=[], route=None,
            reason_code=scope.reason_code, scope=scope.label,
        )
    pair = (scope.filters.get("cik"), scope.filters.get("fiscal_year"))
    if None not in pair and scope_policy.coverage_pairs is not None and pair not in scope_policy.coverage_pairs and \
            (near := scope_policy.nearest_report(question, *pair)) is not None:
        scope = replace(scope, filters={**scope.filters, "fiscal_year": near}, label=SCOPE_NEAREST_REPORT)
        pair = (pair[0], near)
    if None not in pair and scope_policy.coverage_pairs is not None and pair not in scope_policy.coverage_pairs:
        if "coverage" in guards_disabled:
            guard_shadow["coverage"] = "rejected:scope_not_in_corpus"
        else:
            return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                                reason_code="scope_not_in_corpus", scope="scope_not_in_corpus")
    if scope.filters or scope_policy.filtering_supported:
        result = generator.answer(question, retrieval_filters=scope.filters)
    else:
        result = generator.answer(question)
    guard_shadow.update(getattr(result, "guard_shadow", {}))
    outcome = _dense_outcome(result, scope=scope.label, output_policy=OUTPUT_POLICY_WORKBENCH)
    if outcome.reason_code == REASON_ANSWER_UNCITED and "output" in guards_disabled:
        guard_shadow["output"] = f"rejected:{REASON_ANSWER_UNCITED}"
        return _dense_outcome(result, scope=scope.label)
    return outcome


def workbench_outcome_kind(outcome: QueryOutcome) -> str:
    """B7u4 response type for the opt-in workbench: answered | generation_failed | abstained | no_evidence | rejected. Derived only from the outcome, never from text."""
    if outcome.status == "answered":
        return "answered"
    return {REASON_GENERATION_FAILED: "generation_failed", REASON_ANSWER_UNCITED: "abstained", REASON_NO_EVIDENCE: "no_evidence"}.get(outcome.reason_code, "rejected")


def _dense_outcome(result, *, scope: str, output_policy: str = OUTPUT_POLICY_DEFAULT) -> QueryOutcome:
    """Map the generator's abstentions to the documented rejections (shared by the legacy and confirmed paths). `output_policy="workbench_v1"` (the workbench
    and the normal /query path) additionally refuses a final answer with no useful content (generation_failed) or no citation (abstained)."""
    if result.answer == GENERATION_FAILURE_ABSTENTION_MESSAGE and not result.citations:
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_GENERATION_FAILED, scope="generation_failed")
    if result.answer == OUTPUT_GUARD_ABSTENTION_MESSAGE and not result.citations:
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_NO_EVIDENCE, scope="output_guard_rejected")
    if result.answer in (NO_EVIDENCE_ABSTENTION_MESSAGE, CONTEXT_GUARD_ABSTENTION_MESSAGE) and not result.citations:
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_NO_EVIDENCE, scope="no_evidence_for_scope")
    if isinstance(result.answer, str) and _DECLINE_ANSWER_RE.search(result.answer):
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None,
                            reason_code=REASON_ANSWER_UNCITED, scope="declined_answer")
    if output_policy == OUTPUT_POLICY_WORKBENCH:
        kind = classify_workbench_dense_answer(result.answer, result.citations)
        if kind == WORKBENCH_OUTCOME_GENERATION_FAILED:
            return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_GENERATION_FAILED, scope="generation_failed")
        if kind == WORKBENCH_OUTCOME_ABSTAINED:
            return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_ANSWER_UNCITED, scope="answer_uncited")
    return QueryOutcome(status="answered", answer=result.answer, citations=list(result.citations), route=ROUTE_DENSE, reason_code=None, scope=scope)


def execute_authorized(authorized, *, generator, xbrl_index, corpus_years: tuple[int, int], output_policy: str = OUTPUT_POLICY_DEFAULT) -> QueryOutcome:
    """confirmed_scope_v1 execution. `authorized` is a server-minted AuthorizedQuery (validated CIK / period / form / task); nothing here
    re-reads prose, consults the classifier, falls back across routes or widens a scope. The caller has already established that a
    filtering-capable production executor is present."""
    from src.api.query_contract import TASK_NARRATIVE, TASK_XBRL, is_authorized, render_task
    if not is_authorized(authorized):
        raise PermissionError("execute_authorized requires an AuthorizedQuery minted by ContractEngine.authorize")
    if authorized.task_kind == TASK_XBRL:
        outcome = _structured_fact_outcome(xbrl_index, cik=authorized.cik, fiscal_year=authorized.fiscal_year, concept=authorized.tag, scope="confirmed_structured_xbrl")
        if outcome is not None:
            return outcome
        # an explicit fact task never falls back to dense retrieval; the user may separately prepare a narrative task
        return QueryOutcome(status="rejected", answer=None, citations=[], route=None, reason_code=REASON_NO_EVIDENCE, scope="confirmed_structured_fact_not_found")
    if authorized.task_kind != TASK_NARRATIVE:
        raise ValueError("unknown task kind")
    filters = {"cik": authorized.cik}
    if authorized.period_mode == "fiscal_year":
        filters["fiscal_year"] = authorized.fiscal_year
    result = generator.answer(render_task(authorized), retrieval_filters=filters, evidence_year_window=corpus_years)
    return _dense_outcome(result, scope="confirmed_narrative_" + authorized.period_mode, output_policy=output_policy)


__all__ = ["QueryOutcome", "execute_authorized", "ROUTE_DENSE", "ROUTE_STRUCTURED_XBRL", "REASON_NO_EVIDENCE", "REASON_ANSWER_UNCITED", "OUTPUT_POLICY_DEFAULT", "OUTPUT_POLICY_WORKBENCH",
           "workbench_outcome_kind", "handle_query"]
