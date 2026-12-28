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

from src.api.analytics import FigureAnalytics
from src.api.period_intent import classify_period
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
        # Many filers (e.g. Costco) tag total revenue only under ASC 606; the answer names the tag actually used.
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
                  analytics: FigureAnalytics | None = None) -> QueryOutcome:
    shadow: dict[str, str] = {}
    disabled = getattr(generator, "guards_disabled", frozenset())
    outcome = _handle_query(question, max_length=max_length, generator=generator, gazetteer=gazetteer,
                            registry=registry, xbrl_index=xbrl_index, scope_policy=scope_policy,
                            concept_resolver=concept_resolver, guards_disabled=disabled, guard_shadow=shadow,
                            ratio_calculator=ratio_calculator, analytics=analytics)
    understanding = (scope_policy.understanding(question) if scope_policy is not None and
                     isinstance(question, str) and question.strip() and len(question) <= max_length else None)
    notes = understanding.resolution_notes if understanding is not None else ()
    if outcome.scope == SCOPE_NEAREST_REPORT:
        notes += ("year: no 10-K for the year asked about; read in the filer's nearest one",)
    return replace(outcome, guard_shadow={**shadow, **outcome.guard_shadow}, resolution_notes=notes)


def _handle_query(question, *, max_length, generator, gazetteer, registry, xbrl_index,
                  scope_policy, concept_resolver, guards_disabled, guard_shadow, ratio_calculator=None, analytics=None) -> QueryOutcome:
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
        if ratio_calculator is not None and (ratio := _try_ratio_route(question, scope_policy, ratio_calculator)) is not None:
            return ratio
        if analytics is not None:
            found = analytics.answer(question, scope_policy.understanding(question))
            if found is not None:
                return _analytics_outcome(found)
            if (parts := analytics.split(question, scope_policy.understanding)) is not None:
                first, rest = _analytics_outcome(parts[0]), parts[1]
                second = _handle_query(rest, max_length=max_length, generator=generator, gazetteer=gazetteer, registry=registry, xbrl_index=xbrl_index,
                                       scope_policy=scope_policy, concept_resolver=concept_resolver, guards_disabled=guards_disabled,
                                       guard_shadow=guard_shadow, ratio_calculator=ratio_calculator, analytics=analytics)
                return _two_part_outcome(first, second)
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


def _analytics_outcome(found) -> QueryOutcome:
    answered = found.status == "answered"
    return QueryOutcome(status=found.status, answer=found.answer, citations=list(found.citations), route=ROUTE_STRUCTURED_XBRL if answered else None,
                        reason_code=found.reason_code, scope=found.scope)


_PART_REFUSED = {
    "scope_not_in_corpus": "the text of that filing is not in the index",
    REASON_NO_EVIDENCE: "no supporting passage was found",
    REASON_ANSWER_UNCITED: "no answer with a citation could be produced",
    REASON_GENERATION_FAILED: "the answer could not be generated",
}


def _two_part_outcome(first: QueryOutcome, second: QueryOutcome) -> QueryOutcome:
    """Both halves of a two-part question, each with its own result. A refused half is named, never dropped."""
    def body(part):
        if part.status == "answered":
            return part.answer
        return "Not answered: " + (part.answer or _PART_REFUSED.get(part.reason_code, f"refused ({part.reason_code})") + ".")
    done = [p for p in (first, second) if p.status == "answered"]
    return QueryOutcome(status="answered" if done else "rejected", answer=f"Part 1\n{body(first)}\n\nPart 2\n{body(second)}",
                        citations=list(dict.fromkeys(c for p in done for c in p.citations)), route=done[0].route if done else None,
                        reason_code=None if done else first.reason_code, scope="two_part_complete" if len(done) == 2 else "two_part_partial")


# An answer that only says the passages do not cover the question is a refusal, whatever it cites.
_DECLINE = re.compile(r"^(?:based\s+(?:solely\s+|only\s+)?on\s+[^,.]{0,80},\s*)?(?:"
                      r"(?:it\s+is\s+not\s+possible|i\s+(?:cannot|can't|am\s+unable))\s+to\b"
                      r"|there\s+is\s+no\s+(?:information|evidence|mention|data)\b"
                      r"|the\s+(?:supplied|provided|given)\s+(?:context|passages?|excerpts?|text)\s+(?:does|do)\s+not\s+(?:contain|include|provide|mention|state|specify|disclose)\b)", re.I)
_TURN = re.compile(r"\b(?:however|but|although|though|nevertheless|instead)\b", re.I)


def is_decline(answer: str) -> bool:
    text = (answer or "").strip().lstrip("*# ")
    return bool(_DECLINE.match(text)) and not _TURN.search(text)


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
    if output_policy == OUTPUT_POLICY_WORKBENCH:
        if is_decline(result.answer):
            # the text stays: it says what is missing
            return QueryOutcome(status="rejected", answer=result.answer, citations=[], route=None, reason_code=REASON_NO_EVIDENCE, scope="answer_declined")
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
