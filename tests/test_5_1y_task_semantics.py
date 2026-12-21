"""Task 5.1y s2 - task semantics for single reported-value questions (F-014 / F-015), as SHIPPED.

Design A (a legacy value-question detector + task-choice clarification + advisory workbench flag + contract scoring v3) was
WITHDRAWN: it over- and under-fired on narrative / value phrasings, pointed legacy users at a workbench that is off in legacy mode,
and changed the default legacy route against B7u1 s7.6 / Group 5 I10 (legacy unchanged). What ships instead:

  * workbench (confirmed_scope_v1 / workbench_v1 ContractEngine): the user picks the task kind explicitly and it is never inferred;
    an xbrl_fact task needs exactly one ENABLED registry tag (exact spelling) and an explicit fiscal year inside 2016-2020 (the
    any-year mode is narrative-only); an explicit narrative_summary (FY 1993-2020 or any-year) of a value-phrased question is a
    separate task (stated as such) and never reaches XBRL; a digest presented with a different task kind is stale. Zero backend
    calls before Run.
  * legacy /query: unchanged. A single-value question with no structured lookup (F-014 / F-015 shapes) still makes one filtered
    dense call and no XBRL lookup (a value question silently run as a narrative search). Keeping legacy unchanged is the currently
    approved, frozen default (B7u1 s7.6 / Group 5 I10); changing it requires an owner decision
    (project_plan/GROUP5_5_1Y_WORKBENCH_RELIABILITY_AND_INDEPENDENT_EVALUATION.md section 9 item 2). Today's behaviour is pinned as
    a characterization; the outcome under the section 9 item 2 options that would change legacy ('approve a legacy clarification
    rule' / 'retire value questions from legacy in favour of the workbench', both needing B7u1 s7.6 / I10 amended) is a strict
    xfail. If the owner keeps the legacy route unchanged, that xfail must be REMOVED, not flipped. The D2 dense fallback after a
    structured-lookup miss (section 9 item 2, D2) is pinned the same way.

REAL orchestration (handle_query, ScopePolicy, extractor, ConceptResolver, ContractEngine, the app with the request boundary
ENFORCED); only the backends are spies. Company names / CIKs / tag values are fixture facts. Developer-authored, same lineage as the
code: passing this file is NOT generalisation or independent evidence."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import types
from pathlib import Path

import pytest

from src.api import query_contract as qc
from src.api.query_contract import ContractEngine
from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor
from tests.test_b7c_identity_boundaries import REG, Gen
from tests.test_b7u3_execution_request_boundary import Rig
from tests.test_confirmed_query_api import Provider

REPO = Path(__file__).resolve().parents[1]
RD = "ResearchAndDevelopmentExpense"
SEPARATE_TASK = "It is a separate task and does not answer the original question."
REPORT_5_1Y = "project_plan/GROUP5_5_1Y_WORKBENCH_RELIABILITY_AND_INDEPENDENT_EVALUATION.md"
OWNER_DECISION = (f"5.1y owner decision ({REPORT_5_1Y} section 9 item 2): legacy /query runs a single-value question with no structured "
                  "lookup as a narrative search. Keeping the legacy route unchanged is the currently approved, frozen default (B7u1 s7.6 / "
                  "Group 5 I10); changing it requires an owner decision. This strict xfail asserts the outcome only under the section 9 "
                  "item 2 options 'approve a legacy clarification rule' or 'retire value questions from legacy in favour of the workbench', "
                  "either of which would need B7u1 s7.6 / I10 amended. If the owner keeps legacy unchanged, REMOVE this xfail, do not flip it.")
D2_DECISION = (f"5.1y owner decision: {REPORT_5_1Y} section 9 item 2 (D2), the legacy dense fallback after a structured-lookup miss. "
               "B7u1 s3 / s7.4 ('no structured-to-dense fallback') cover the confirmed workbench; the legacy route is governed by B7u1 "
               "s7.6 / Group 5 I10 (legacy unchanged), which would need amending for this no-fallback outcome. This strict xfail is the "
               "outcome under the no-fallback option; if the owner keeps D2, REMOVE this xfail (do not flip it) and keep the D2 "
               "characterization pin as approved behaviour.")

# fixture registrants (names as EDGAR-style registrant names; CIKs as in the DEV rows)
PAIRS = [("HYSTER-YALE MATERIALS HANDLING, INC.", 1173514), ("PATHFINDER BANCORP, INC.", 1609065), ("ACME CORP", 111), ("ZEBRA INC", 600)]
F014 = "What was Hyster-Yale Materials Handling, Inc.'s goodwill impairment charge in fiscal 2018?"     # no enabled tag for the metric
F015 = "How much did Pathfinder Bancorp, Inc. spend on research and development in fiscal 2017?"       # paraphrase of an ENABLED tag
F014_LIKE = "What was ACME CORP's goodwill impairment charge in fiscal 2019?"
F015_LIKE = "How much did ACME CORP spend on research and development in fiscal 2019?"


# ================================================================== registry facts the semantics rely on

def test_registry_facts_rd_is_enabled_and_no_goodwill_impairment_tag_exists():
    enabled = {t for t, s in REG.tags.items() if s.enabled}
    assert len(REG.tags) == 15 and RD in enabled and "Assets" in enabled
    assert not [t for t, s in REG.tags.items() if "goodwill" in f"{t} {s.label}".lower() or "impair" in f"{t} {s.label}".lower()]


# ================================================================== workbench engine (pure; no backend)

def engine():
    return ContractEngine(gazetteer=CompanyGazetteer.from_pairs(PAIRS), registry=REG, concept_resolver=ConceptResolver(REG), max_source_length=2000)


def task(kind=None, fy=2019, cik=111, **kw):
    t = {"company": {"cik": cik}, "form": "10-K", "period": {"mode": "fiscal_year", "fiscal_year": fy}}
    if kind is not None or kw:
        t["task"] = {"kind": kind, **kw} if kind is not None else dict(kw)
    return t


def any_year(t):
    """The REAL any-year period choice (qc.MODE_ANY == 'any_available_year'), with no fiscal year."""
    t["period"] = {"mode": qc.MODE_ANY}
    return t


ENABLED_TAGS = sorted(t for t, s in REG.tags.items() if s.enabled)
NARRATIVE_RD = {"topics": ["research and development"]}


def test_mode_any_is_the_documented_any_year_spelling():
    assert qc.MODE_ANY == "any_available_year" and qc.MODE_FY == "fiscal_year"
    assert qc.XBRL_YEARS == (2016, 2020) and qc.NARRATIVE_YEARS == (1993, 2020)


def test_prepare_choices_list_exactly_the_enabled_registry_tags_once_each():
    tags = [c["tag"] for c in engine().prepare({})["choices"]["tags"]]
    assert sorted(tags) == ENABLED_TAGS and len(ENABLED_TAGS) == 15
    assert all(c["label"] == REG.tags[c["tag"]].label for c in engine().prepare({})["choices"]["tags"])


@pytest.mark.parametrize("src", [F015_LIKE, F014_LIKE, None])
@pytest.mark.parametrize("tag", ENABLED_TAGS)
@pytest.mark.parametrize("fy", [2016, 2019, 2020])
def test_every_enabled_tag_with_an_explicit_fiscal_year_in_window_is_ready(src, tag, fy):
    e = engine()
    t = task("xbrl_fact", fy=fy, tag=tag)
    r = e.prepare({"source_question": src, "task": t})
    assert r["status"] == "ready" and r["reasons"] == [] and r["confirmation_digest"]
    assert r["canonical_task"]["task"] == {"kind": "xbrl_fact", "tag": tag} and r["canonical_task"]["period"]["fiscal_year"] == fy
    assert r["plan"]["task"] == f"exact XBRL fact {tag}" and r["plan"]["original_question_executed"] is False
    aq, reasons = e.authorize({"source_question": src, "task": t, "confirmation_digest": r["confirmation_digest"]})
    assert reasons == [] and (aq.task_kind, aq.tag, aq.fiscal_year, aq.topics) == ("xbrl_fact", tag, fy, ())
    # contract s5 / H6: an exact fact run for a source question is DECLARED a separate task (it does not answer the original)
    statement = qc.scope_statement(aq, has_source=src is not None)
    assert f"exact XBRL fact {tag}" in statement and (SEPARATE_TASK in statement) is (src is not None), statement


MALFORMED_TAGS = ["GoodwillImpairmentLoss", "GoodwillImpairment", "goodwill impairment charge", "research and development",
                  "researchanddevelopmentexpense", "RESEARCHANDDEVELOPMENTEXPENSE", "assets", " Assets", "Assets ", "ASSETS",
                  "Research and development expense", "Total assets", "us-gaap:ResearchAndDevelopmentExpense", "",
                  # non-string tags (a different _parse branch) and invisible / lookalike characters
                  ["Assets"], ("Assets",), {"tag": "Assets"}, 1, 0, True, False,
                  "Assets​", "​Assets", "Assets ", "Assets﻿", "Ａssets", "Assеts"]


@pytest.mark.parametrize("tag", MALFORMED_TAGS)
@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE])
def test_unsupported_or_malformed_tags_are_task_invalid_with_no_plan(tag, src):
    r = engine().prepare({"source_question": src, "task": task("xbrl_fact", tag=tag)})
    assert r["status"] == "rejected" and r["reasons"] == ["task_invalid"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None


@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE])
def test_malformed_or_lookalike_tag_is_never_coerced_at_authorize_even_with_a_valid_digest(src):
    # Tag twin of the kind test below: the execute path (authorize) must not trim / case-fold / unwrap / strip invisible characters
    # from the tag. A digest prepared for the canonical 'Assets' does not authorize any other spelling of it.
    e = engine()
    good = e.prepare({"source_question": src, "task": task("xbrl_fact", tag="Assets")})
    assert good["status"] == "ready" and good["confirmation_digest"]
    aq, reasons = e.authorize({"source_question": src, "task": task("xbrl_fact", tag="Assets"), "confirmation_digest": good["confirmation_digest"]})
    assert reasons == [] and (aq.task_kind, aq.tag) == ("xbrl_fact", "Assets")       # control: the canonical tag is authorized with this digest
    for tag in MALFORMED_TAGS:
        assert e.authorize({"source_question": src, "task": task("xbrl_fact", tag=tag), "confirmation_digest": good["confirmation_digest"]}) == (None, ["task_invalid"]), repr(tag)


@pytest.mark.parametrize("fy", [1995, 2012, 2015, 2021, 2024])
def test_xbrl_fact_fiscal_year_outside_2016_2020_is_rejected(fy):
    r = engine().prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", fy=fy, tag=RD)})
    assert r["status"] == "rejected" and r["reasons"] == ["period_unsupported"] and r["confirmation_digest"] is None and r["plan"] is None
    assert qc.public_code("period_unsupported") == "scope_fiscal_year_unsupported"


def test_xbrl_fact_without_an_explicit_fiscal_year_needs_selection_and_is_never_authorized():
    e = engine()
    t = task("xbrl_fact", tag=RD)
    t["period"] = {"mode": "fiscal_year"}
    r = e.prepare({"source_question": F015_LIKE, "task": t})
    assert r["status"] == "needs_selection" and r["reasons"] == ["period_required"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None
    good = e.prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=RD)})["confirmation_digest"]
    assert good and e.authorize({"source_question": F015_LIKE, "task": t, "confirmation_digest": good}) == (None, ["period_required"])


@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE, None])
def test_xbrl_fact_with_the_real_any_year_mode_is_period_unsupported_and_never_authorized(src):
    # Group 5 contract s1 / B7u1 s7.4: an exact fact needs an explicit fiscal year; the any-year mode (qc.MODE_ANY) is narrative-only.
    # An unsupported choice for xbrl_fact, not a fixable missing field.
    e = engine()
    t = any_year(task("xbrl_fact", tag=RD))
    assert t["period"] == {"mode": "any_available_year"}
    r = e.prepare({"source_question": src, "task": t})
    assert r["status"] == "rejected" and r["reasons"] == ["period_unsupported"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None
    good = e.prepare({"source_question": src, "task": task("xbrl_fact", tag=RD)})["confirmation_digest"]
    assert good and e.authorize({"source_question": src, "task": t, "confirmation_digest": good}) == (None, ["period_unsupported"])
    # control: the SAME any-year period is READY for an explicit narrative_summary (so the rejection above is about the kind)
    nt = any_year(task("narrative_summary", **NARRATIVE_RD))
    n = e.prepare({"source_question": src, "task": nt})
    assert n["status"] == "ready" and n["reasons"] == [] and n["confirmation_digest"]
    assert n["canonical_task"]["period"] == {"mode": "any_available_year", "fiscal_year": None} and n["plan"]["period"] == "any available fiscal year"
    aq, reasons = e.authorize({"source_question": src, "task": nt, "confirmation_digest": n["confirmation_digest"]})
    assert reasons == [] and (aq.task_kind, aq.period_mode, aq.fiscal_year, aq.tag) == ("narrative_summary", "any_available_year", None, None)


@pytest.mark.parametrize("kind,extra", [("xbrl_fact", {"tag": RD}), ("narrative_summary", NARRATIVE_RD)])
@pytest.mark.parametrize("mode", ["any_available", "ANY_AVAILABLE_YEAR", " any_available_year", "bogus", "", "FISCAL_YEAR"])
def test_malformed_period_mode_is_period_unsupported_for_both_kinds(kind, extra, mode):
    # MALFORMED mode strings (not the real any-year mode): rejected for either kind, never coerced to a known mode.
    t = task(kind, **extra)
    t["period"] = {"mode": mode}
    r = engine().prepare({"source_question": F015_LIKE, "task": t})
    assert r["status"] == "rejected" and r["reasons"] == ["period_unsupported"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None


NO_KIND_TASKS = [task(None), task(None, tag=RD), task(None, topics=["research and development"]), task(None, tag=RD, topics=["x"]),
                 {**task(None), "task": {"kind": None, "tag": RD}}, {**task(None), "task": {}}]


@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE, None])
@pytest.mark.parametrize("t", NO_KIND_TASKS + [None])
def test_task_kind_is_never_inferred_from_a_tag_topics_or_the_source(src, t):
    # B7k rule: a missing (absent / null) kind is an incomplete draft -> needs_selection / exactly task_required, whatever tag or
    # topics are present. A None task additionally lacks company, form and period.
    r = engine().prepare({"source_question": src, "task": t})
    expected = ["company_required", "form_required", "task_required", "period_required"] if t is None else ["task_required"]
    assert r["status"] == "needs_selection" and r["reasons"] == expected, r["reasons"]
    assert r["canonical_task"] is None and r["confirmation_digest"] is None and r["plan"] is None


@pytest.mark.parametrize("src,topics", [(F014_LIKE, ["goodwill impairment charge"]), (F015_LIKE, ["research and development"])])
def test_explicit_narrative_for_a_value_source_is_ready_declared_separate_and_never_xbrl(src, topics):
    e = engine()
    t = task("narrative_summary", topics=topics)
    r = e.prepare({"source_question": src, "task": t})
    assert r["status"] == "ready" and r["canonical_task"]["task"] == {"kind": "narrative_summary", "topics": topics}
    assert r["plan"]["task"].startswith("narrative summary of") and r["plan"]["original_question_executed"] is False
    aq, reasons = e.authorize({"source_question": src, "task": t, "confirmation_digest": r["confirmation_digest"]})
    assert reasons == [] and aq.task_kind == "narrative_summary" and aq.tag is None
    assert SEPARATE_TASK in qc.scope_statement(aq, has_source=True)


@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE])
@pytest.mark.parametrize("fy", [1993, 1995, 2015, 2020, "any"])
def test_narrative_for_a_value_source_is_supported_fy_1993_2020_and_any_year(src, fy):
    # Group 5 contract s1 / B7u1 s7.4: narrative runs on the dense window (FY 1993-2020) or the explicit any-year mode, including
    # years the structured window (2016-2020) excludes. A separate task; never an XBRL fact.
    e = engine()
    t = any_year(task("narrative_summary", **NARRATIVE_RD)) if fy == "any" else task("narrative_summary", fy=fy, **NARRATIVE_RD)
    r = e.prepare({"source_question": src, "task": t})
    assert r["status"] == "ready" and r["reasons"] == [] and r["confirmation_digest"], r["reasons"]
    assert r["canonical_task"]["task"] == {"kind": "narrative_summary", "topics": ["research and development"]}
    assert r["canonical_task"]["period"] == ({"mode": "any_available_year", "fiscal_year": None} if fy == "any" else {"mode": "fiscal_year", "fiscal_year": fy})
    assert r["plan"]["task"] == "narrative summary of: research and development" and "XBRL" not in r["plan"]["task"]
    assert r["plan"]["period"] == ("any available fiscal year" if fy == "any" else f"fiscal year {fy}") and r["plan"]["original_question_executed"] is False
    aq, reasons = e.authorize({"source_question": src, "task": t, "confirmation_digest": r["confirmation_digest"]})
    assert reasons == [] and (aq.task_kind, aq.tag) == ("narrative_summary", None)
    statement = qc.scope_statement(aq, has_source=True)
    assert SEPARATE_TASK in statement and "XBRL" not in statement


@pytest.mark.parametrize("src", [F014_LIKE, F015_LIKE])
@pytest.mark.parametrize("fy", [1990, 1992, 2021, 2024])
def test_narrative_outside_fy_1993_2020_is_period_unsupported(src, fy):
    r = engine().prepare({"source_question": src, "task": task("narrative_summary", fy=fy, **NARRATIVE_RD)})
    assert r["status"] == "rejected" and r["reasons"] == ["period_unsupported"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None


@pytest.mark.parametrize("kind", ["XBRL", "xbrl", "Xbrl_Fact", "XBRL_FACT", "narrative", "Narrative_Summary", " xbrl_fact", "xbrl_fact ", "",
                                  "both", ["xbrl_fact"], ("xbrl_fact",), {"xbrl_fact": 1}, 1, 0, True, False,
                                  # NFKC-foldable (fullwidth) and invisible-character lookalikes: never folded to a canonical kind
                                  "ｘbrl_fact", "ｘbrl＿fact", "xbrl_fact​", "﻿xbrl_fact", "ｎarrative_summary", "narrative_summary​"])
@pytest.mark.parametrize("extra", [{"tag": RD}, {"topics": ["research and development"]}, {}])
def test_non_canonical_or_ambiguous_task_kind_is_task_invalid_with_no_digest_and_no_plan(kind, extra):
    # The kind is an exact, case-sensitive, untrimmed member of {narrative_summary, xbrl_fact}; anything else is malformed (never coerced).
    t = task(None)
    t["task"] = {"kind": kind, **extra}
    r = engine().prepare({"source_question": F015_LIKE, "task": t})
    assert r["status"] == "rejected" and r["reasons"] == ["task_invalid"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None


@pytest.mark.parametrize("canonical,extra,kinds", [
    ("xbrl_fact", {"tag": RD}, ["XBRL_FACT", "Xbrl_Fact", " xbrl_fact", "xbrl_fact ", "xbrl_fact​", "ｘbrl_fact", ["xbrl_fact"], ("xbrl_fact",), "xbrl", 1, True]),
    ("narrative_summary", {"topics": ["research and development"]}, ["NARRATIVE_SUMMARY", " narrative_summary", "narrative_summary ", "ｎarrative_summary",
                                                                      ["narrative_summary"], "narrative"]),
])
def test_non_canonical_task_kind_is_never_coerced_at_authorize_even_with_a_valid_digest(canonical, extra, kinds):
    # The execute path (authorize) must not trim / case-fold / NFKC-fold / unwrap the kind: a digest prepared for the canonical kind
    # does not authorize a non-canonical spelling of it.
    e = engine()
    good = e.prepare({"source_question": F015_LIKE, "task": task(canonical, **extra)})
    assert good["status"] == "ready" and good["confirmation_digest"]
    aq, reasons = e.authorize({"source_question": F015_LIKE, "task": task(canonical, **extra), "confirmation_digest": good["confirmation_digest"]})
    assert reasons == [] and aq.task_kind == canonical                      # control: the canonical kind is authorized with this digest
    for kind in kinds:
        t = task(None)
        t["task"] = {"kind": kind, **extra}
        assert e.authorize({"source_question": F015_LIKE, "task": t, "confirmation_digest": good["confirmation_digest"]}) == (None, ["task_invalid"]), kind


@pytest.mark.parametrize("extra", [{"tag": RD, "topics": ["research and development"]}, {"topics": ["x"]}, {"tag": RD, "topics": []}, {"topics": []}])
def test_xbrl_fact_task_carrying_topics_is_task_invalid_and_never_authorized(extra):
    # Mirror of the narrative+tag ambiguity: topics on an xbrl_fact task are never silently ignored.
    e = engine()
    r = e.prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", **extra)})
    assert r["status"] == "rejected" and r["reasons"] == ["task_invalid"], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None
    good = e.prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=RD)})["confirmation_digest"]
    assert good and e.authorize({"source_question": F015_LIKE, "task": task("xbrl_fact", **extra), "confirmation_digest": good}) == (None, ["task_invalid"])


@pytest.mark.parametrize("extra,status,reason", [({"topics": []}, "rejected", "task_invalid"), ({"topics": [""]}, "rejected", "task_invalid"),
                                                 ({"topics": ["   "]}, "rejected", "task_invalid"), ({"topics": ["\t \n"]}, "rejected", "task_invalid"),
                                                 ({"topics": ["research and development", ""]}, "rejected", "task_invalid"),
                                                 ({}, "needs_selection", "task_required"), ({"topics": None}, "needs_selection", "task_required")])
def test_narrative_summary_with_empty_blank_or_missing_topics_is_never_ready(extra, status, reason):
    e = engine()
    r = e.prepare({"source_question": F015_LIKE, "task": task("narrative_summary", **extra)})
    assert r["status"] == status and r["reasons"] == [reason], r["reasons"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None
    good = e.prepare({"source_question": F015_LIKE, "task": task("narrative_summary", topics=["research and development"])})["confirmation_digest"]
    assert good and e.authorize({"source_question": F015_LIKE, "task": task("narrative_summary", **extra), "confirmation_digest": good}) == (None, [reason])


@pytest.mark.parametrize("src,cik,fy", [(F014, 1173514, 2018), (F015, 1609065, 2017), (F014_LIKE, 111, 2019), (F015_LIKE, 111, 2019)])
def test_suggestions_for_f014_f015_shaped_questions_propose_no_kind_and_adopt_nothing(src, cik, fy):
    r = engine().prepare({"source_question": src, "task": None})
    # Invariant (I3 / I6): suggestions are never adopted - nothing is ready, canonical, digested or planned.
    assert r["status"] == "needs_selection" and r["reasons"] == ["company_required", "form_required", "task_required", "period_required"]
    assert r["canonical_task"] is None and r["confirmation_digest"] is None and r["plan"] is None
    assert [c["cik"] for c in r["suggestions"]["companies"]] == [cik] and r["suggestions"]["fiscal_year"] == fy
    # CHARACTERIZATION of the DOCUMENTED Group 5 contract s4 gap (project_plan/GROUP5_HYBRID_PRODUCT_CONTRACT.md s4, Q01: "task kind
    # not proposed"), NOT desired behaviour: no task kind is proposed. Update this line when that gap is closed.
    assert sorted(r["suggestions"]) == ["companies", "fiscal_year", "fiscal_year_candidates", "tags"]


@pytest.mark.parametrize("src", [F015, F015_LIKE])
def test_undocumented_gap_found_in_5_1y_no_tag_suggested_for_the_f015_rd_paraphrase(src):
    # CHARACTERIZATION of an UNDOCUMENTED gap found in 5.1y (NOT recorded in GROUP5_HYBRID_PRODUCT_CONTRACT.md s4 and NOT desired
    # behaviour): the contract s1 proposal should suggest the tag. s4 Q01 MEASURED a tag suggestion for an exact-label phrasing
    # (EarningsPerShareBasic, control below), so by analogy F-015 ('spend on research and development') should get
    # ResearchAndDevelopmentExpense; today it gets none. Tracked only here and in the 5.1y task report until the owner records it.
    # Closing the gap must flip this assertion deliberately.
    r = engine().prepare({"source_question": src, "task": None})
    assert r["suggestions"]["tags"] == []
    q01 = engine().prepare({"source_question": "What was ACME CORP's basic EPS for fiscal 2019?", "task": None})
    assert q01["suggestions"]["tags"] == ["EarningsPerShareBasic"]          # control: the documented Q01 measurement


@pytest.mark.parametrize("src", [F014, F014_LIKE])
@pytest.mark.parametrize("t", [None, task("xbrl_fact", tag="Assets")])
def test_gap_f014_unsupported_metric_is_not_surfaced_as_an_unresolved_operand(src, t):
    # CHARACTERIZATION of a contract gap (GROUP5_HYBRID_PRODUCT_CONTRACT.md s1 "every unresolved or unsupported operand" / s3 I5,
    # metric M5), NOT desired behaviour: the goodwill impairment charge has no enabled tag, yet the proposal shows no flag and has
    # no unresolved / unsupported list for it - even when the user picks an unrelated tag. Closing the gap must change this
    # deliberately.
    r = engine().prepare({"source_question": src, "task": t})
    assert r["flags"] == [] and r["suggestions"]["tags"] == []
    assert sorted(r) == ["canonical_task", "choices", "confirmation_digest", "contract_version", "flags", "notice", "plan", "reasons", "status", "suggestions"]
    assert sorted(r["suggestions"]) == ["companies", "fiscal_year", "fiscal_year_candidates", "tags"]


def _registry_with_disabled(tag):
    """A synthetic, in-memory copy of the real registry with ONE tag's enabled flag cleared (configs/ is never written)."""
    reg = dataclasses.replace(REG, tags={t: (dataclasses.replace(s, enabled=False) if t == tag else s) for t, s in REG.tags.items()})
    assert reg.tags is not REG.tags and REG.tags[tag].enabled and not reg.tags[tag].enabled
    return reg


@pytest.mark.parametrize("tag", [RD, "Assets"])
def test_a_registry_tag_that_is_present_but_disabled_is_task_invalid(tag):
    reg = _registry_with_disabled(tag)
    other = "Liabilities"
    e = ContractEngine(gazetteer=CompanyGazetteer.from_pairs(PAIRS), registry=reg, concept_resolver=ConceptResolver(reg), max_source_length=2000)
    assert tag in reg.tags and tag not in [c["tag"] for c in e.prepare({"task": task("xbrl_fact", tag=tag)})["choices"]["tags"]]
    r = e.prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=tag)})
    assert r["status"] == "rejected" and r["reasons"] == ["task_invalid"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None
    assert e.authorize({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=tag), "confirmation_digest": "0" * 64}) == (None, ["task_invalid"])
    # control: the same engine still accepts a different, enabled tag; the real registry still accepts this tag
    assert e.prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=other)})["status"] == "ready"
    assert engine().prepare({"source_question": F015_LIKE, "task": task("xbrl_fact", tag=tag)})["status"] == "ready"


def test_explicit_narrative_rejects_a_tag_on_the_same_task():
    r = engine().prepare({"source_question": F015_LIKE, "task": task("narrative_summary", topics=["research and development"], tag=RD)})
    assert r["status"] == "rejected" and r["reasons"] == ["task_invalid"]
    assert r["confirmation_digest"] is None and r["canonical_task"] is None and r["plan"] is None


def test_digest_swap_between_xbrl_and_narrative_is_stale_in_both_directions():
    e = engine()
    nar_t, xb_t = task("narrative_summary", topics=["research and development"]), task("xbrl_fact", tag=RD)
    nar, xb = e.prepare({"source_question": F015_LIKE, "task": nar_t}), e.prepare({"source_question": F015_LIKE, "task": xb_t})
    assert nar["confirmation_digest"] != xb["confirmation_digest"]
    assert e.authorize({"source_question": F015_LIKE, "task": xb_t, "confirmation_digest": nar["confirmation_digest"]}) == (None, ["confirmation_stale"])
    assert e.authorize({"source_question": F015_LIKE, "task": nar_t, "confirmation_digest": xb["confirmation_digest"]}) == (None, ["confirmation_stale"])
    aq, reasons = e.authorize({"source_question": F015_LIKE, "task": xb_t, "confirmation_digest": xb["confirmation_digest"]})
    assert reasons == [] and (aq.task_kind, aq.tag) == ("xbrl_fact", RD)


# ================================================================== API level (real app, boundary enforced, spies)

def wb_prepare(rig, src, t):
    r = rig.post("/query/prepare", {"source_question": src, "task": t})
    assert r.status_code == 200, r.text
    return r


def wb_run(rig, src, t):
    p = wb_prepare(rig, src, t)
    assert p.json()["status"] == "ready", p.json()
    before = dict(rig.counts())
    r = rig.post("/query/execute", {"source_question": src, "task": t, "confirmation_digest": p.json()["confirmation_digest"]}, plan=p.headers.get("x-plan-id"))
    assert r.status_code == 200, r.text
    return before, r.json()


@pytest.mark.parametrize("src,tag", [(F015_LIKE, RD), (F014_LIKE, "Assets")])
@pytest.mark.parametrize("mode", ["workbench_v1", "confirmed_scope_v1"])
def test_api_explicit_xbrl_run_makes_exactly_one_lookup_no_dense_call_and_declares_a_separate_task(mode, src, tag):
    rig = Rig(mode).login()
    before, body = wb_run(rig, src, task("xbrl_fact", tag=tag))
    assert before == {"dense": 0, "xbrl": 0, "provider": 0, "cache": 0}
    assert rig.xb.calls == [(111, 2019, tag)] and rig.retr.calls == [] and rig.prov.calls == 0
    assert body["reason_code"] == "scope_no_evidence"                     # the fixture has no such fact: no evidence, never a dense fallback
    assert body["accepted_task"]["task"] == {"kind": "xbrl_fact", "tag": tag}
    assert f"exact XBRL fact {tag}" in body["scope_statement"] and SEPARATE_TASK in body["scope_statement"]   # contract s5 / H6


def test_api_explicit_narrative_run_makes_one_retriever_call_at_the_chosen_scope_and_no_lookup():
    rig = Rig("workbench_v1", provider=Provider("The registrant discusses goodwill. [d1.htm::chunk1]")).login()
    before, body = wb_run(rig, F014_LIKE, task("narrative_summary", topics=["goodwill impairment charge"]))
    assert before == {"dense": 0, "xbrl": 0, "provider": 0, "cache": 0}
    assert [c[1] for c in rig.retr.calls] == [{"cik": 111, "fiscal_year": 2019}] and rig.xb.calls == []
    assert SEPARATE_TASK in body["scope_statement"]


@pytest.mark.parametrize("fy,filters", [(1995, {"cik": 111, "fiscal_year": 1995}), ("any", {"cik": 111})])
def test_api_narrative_outside_the_xbrl_window_or_any_year_runs_one_retriever_call_and_no_lookup(fy, filters):
    rig = Rig("workbench_v1", provider=Provider("The registrant discusses R&D. [d1.htm::chunk1]")).login()
    t = any_year(task("narrative_summary", **NARRATIVE_RD)) if fy == "any" else task("narrative_summary", fy=fy, **NARRATIVE_RD)
    before, body = wb_run(rig, F015_LIKE, t)
    assert before == {"dense": 0, "xbrl": 0, "provider": 0, "cache": 0}
    assert [c[1] for c in rig.retr.calls] == [filters] and rig.xb.calls == []
    assert body["accepted_task"]["task"] == {"kind": "narrative_summary", "topics": ["research and development"]} and SEPARATE_TASK in body["scope_statement"]


def test_api_unsupported_tag_missing_kind_out_of_window_any_year_xbrl_and_tamper_touch_no_backend():
    rig = Rig("workbench_v1").login()
    for t, status, reasons in ((task("xbrl_fact", tag="GoodwillImpairmentLoss"), "rejected", ["task_invalid"]),
                               (task("xbrl_fact", tag="goodwill impairment charge"), "rejected", ["task_invalid"]),
                               (task(None, tag=RD), "needs_selection", ["task_required"]),
                               (task("xbrl_fact", fy=2015, tag=RD), "rejected", ["period_unsupported"]),
                               (any_year(task("xbrl_fact", tag=RD)), "rejected", ["period_unsupported"])):
        r = wb_prepare(rig, F014_LIKE, t).json()
        assert (r["status"], r["reasons"]) == (status, reasons), (t, r)
        assert r["confirmation_digest"] is None and r["plan"] is None and r["canonical_task"] is None, (t, r)
    assert rig.untouched()
    nar = wb_prepare(rig, F015_LIKE, task("narrative_summary", topics=["research and development"]))
    r = rig.post("/query/execute", {"source_question": F015_LIKE, "task": task("xbrl_fact", tag=RD), "confirmation_digest": nar.json()["confirmation_digest"]},
                 plan=nar.headers.get("x-plan-id"))
    assert r.json()["reason_code"] == "scope_confirmation_stale" and rig.untouched()


# ================================================================== legacy /query characterization (handle_query, spies)

class LookupSpy:
    def __init__(self, outcome="found"):
        self.calls, self.outcome = [], outcome

    def lookup(self, *, cik, fiscal_year, tag):
        self.calls.append((cik, fiscal_year, tag))
        if self.outcome != "found":
            return types.SimpleNamespace(outcome=self.outcome)
        return types.SimpleNamespace(outcome="found", company="X", cik=cik, fiscal_year=fiscal_year, tag=tag, value=1.0, unit="USD", adsh="0000111-20-000001")


class QGen(Gen):
    """Gen that also records the question text sent to the dense call (gen.calls stays the list of retrieval filters)."""

    def __init__(self):
        super().__init__()
        self.questions = []

    def answer(self, question, *, retrieval_filters=None):
        self.questions.append(question)
        return super().answer(question, retrieval_filters=retrieval_filters)


def legacy(q, outcome="found"):
    """Run the real legacy handle_query with spies. No assertions here: an assertion inside this helper would be absorbed by the
    strict xfails (raises=AssertionError) below; the spy invariant is checked by the non-xfail tests instead."""
    g = CompanyGazetteer.from_pairs(PAIRS)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    x, gen = LookupSpy(outcome), QGen()
    out = handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=REG, xbrl_index=x, scope_policy=pol, concept_resolver=ConceptResolver(REG))
    return out, x, gen


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=OWNER_DECISION)
@pytest.mark.parametrize("q", [F014, F015, F014_LIKE, F015_LIKE])
def test_legacy_single_value_question_without_a_structured_lookup_is_not_silently_run_as_narrative(q):
    # Today: 1 filtered dense call, 0 XBRL lookups, status answered (route dense) - the approved 'legacy unchanged' default. Outcome
    # under the clarification-rule / retire-to-workbench options of the 5.1y report section 9 item 2 (would need B7u1 s7.6 / I10
    # amended): no backend call AND a refusal / clarification outcome (never 'answered', never an empty-evidence no_evidence).
    # Remove (do not flip) if the owner keeps legacy unchanged.
    out, x, gen = legacy(q)
    assert (x.calls, gen.calls, gen.questions) == ([], [], [])
    assert out.status == "rejected" and out.route is None and out.answer is None
    assert isinstance(out.reason_code, str) and out.reason_code not in ("", "scope_no_evidence")


@pytest.mark.parametrize("q,cik,fy", [(F014, 1173514, 2018), (F015, 1609065, 2017), (F014_LIKE, 111, 2019), (F015_LIKE, 111, 2019)])
def test_legacy_single_value_question_today_makes_one_filtered_dense_call_and_no_lookup(q, cik, fy):
    # Positive characterization of TODAY's legacy behaviour (the approved 'legacy unchanged' default; see the xfail above): no XBRL
    # lookup at all and exactly one dense call filtered to the gold {cik, fiscal_year}. Pinned so a silent drift (e.g. an unfiltered
    # or second call) cannot hide behind the strict xfail.
    out, x, gen = legacy(q)
    assert x.calls == []
    assert gen.calls == [{"cik": cik, "fiscal_year": fy}] and len(gen.questions) == len(gen.calls)
    assert gen.questions == [q]                                            # the user's question (ASCII input passes through unchanged)
    assert out.status == "answered" and out.route == "dense"


@pytest.mark.parametrize("q,sent,cik,fy", [
    # handle_query applies normalize_query (NFKC, Unicode dashes -> '-', curly single quotes -> "'", format characters dropped)
    # before the dense call; it does NOT collapse, trim or otherwise rewrite whitespace or wording.
    ("What was ACME CORP’s  goodwill impairment charge in fiscal 2019?  ", "What was ACME CORP's  goodwill impairment charge in fiscal 2019?  ", 111, 2019),
    ("What was Hyster-Yale Materials Handling, Inc.’s goodwill impairment charge in fiscal 2018?", F014, 1173514, 2018),
    ("What was Hyster–Yale Materials Handling, Inc.'s goodwill impairment charge in fiscal 2018?", F014, 1173514, 2018),
    ("  How much did ACME CORP spend on\tresearch and development in fiscal 2019?\n", "  How much did ACME CORP spend on\tresearch and development in fiscal 2019?\n", 111, 2019),
    ("How much did ACME CORP spend on research and development in fiscal 2019?", F015_LIKE, 111, 2019),
    ("How much did ACME​ CORP spend on research and development in fiscal 2019?", F015_LIKE, 111, 2019),
])
def test_legacy_question_text_sent_to_the_dense_call_is_normalize_query_only(q, sent, cik, fy):
    out, x, gen = legacy(q)
    assert x.calls == [] and gen.calls == [{"cik": cik, "fiscal_year": fy}]
    assert gen.questions == [sent], gen.questions
    assert out.status == "answered" and out.route == "dense"


@pytest.mark.parametrize("q,cik,fy", [("What was Pathfinder Bancorp, Inc.'s research and development expense in fiscal 2017?", 1609065, 2017),
                                      ("What was ACME CORP's research and development expense in fiscal 2019?", 111, 2019),
                                      ("What were ACME CORP's total assets in fiscal 2016?", 111, 2016)])
def test_legacy_exact_enabled_tag_phrasing_in_window_takes_the_structured_route(q, cik, fy):
    out, x, gen = legacy(q)
    tag = RD if "research" in q else "Assets"
    assert out.status == "answered" and out.route == "structured_xbrl" and x.calls == [(cik, fy, tag)] and gen.calls == [] and gen.questions == []


D2_Q = "What was ACME CORP's research and development expense in fiscal 2019?"


def test_legacy_d2_characterization_lookup_miss_falls_back_to_dense():
    # CHARACTERIZATION of today's legacy behaviour, which is the documented design of the legacy route (src/api/service.py module
    # docstring) under the approved 'legacy unchanged' default (B7u1 s7.6 / Group 5 I10); D2 is listed for an owner decision in
    # project_plan/GROUP5_5_1Y_WORKBENCH_RELIABILITY_AND_INDEPENDENT_EVALUATION.md section 9 item 2. Today a structured lookup that WAS
    # made and missed falls back to one filtered dense call. Pinned so silent drift is visible. The outcome under the no-fallback
    # option is the strict xfail below; if the owner keeps D2, remove the xfail and keep this pin as approved behaviour.
    out, x, gen = legacy(D2_Q, outcome="not_found")
    assert x.calls == [(111, 2019, RD)] and gen.calls == [{"cik": 111, "fiscal_year": 2019}] and gen.questions == [D2_Q]
    assert out.status == "answered" and out.route == "dense"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=D2_DECISION)
def test_legacy_d2_structured_lookup_miss_makes_no_dense_call():
    # Outcome under the no-fallback option (B7u1 s3 / s7.4 wording, which today covers the confirmed workbench; for legacy it would
    # need B7u1 s7.6 / I10 amended): after the single lookup misses, no dense call is made and the result is an honest no-evidence
    # refusal, never 'answered'.
    out, x, gen = legacy(D2_Q, outcome="not_found")
    assert x.calls == [(111, 2019, RD)]
    assert (gen.calls, gen.questions) == ([], [])
    assert out.status == "rejected" and out.route is None and out.answer is None and out.reason_code == "scope_no_evidence"


# ================================================================== dataset v4 (built once by scripts/build_5_1y_dataset.py; read-only here)

V4 = REPO / "eval_datasets/rag_quality_5_1y"
PARENT = REPO / "eval_datasets/rag_quality_5_1x/candidate_registry.json"
# question_id -> (old accession = the 5.1x parent row's, new accession = the corrected one)
ACCESSIONS = {"cand-B-017": ("0001564590-20-026572", "0001564590-19-020324"),
              "cand-B-028": ("0001654954-19-004479", "0001144204-18-020717"),
              "cand-B-030": ("0000864270-21-000006", "0000864270-20-000006"),
              "cand-B-037": ("0000910521-17-000008", "0000910521-16-000058"),
              "cand-B-049": ("0001564590-19-010585", "0001174947-18-000534")}
B_ROWS = set(ACCESSIONS)

PARENT_SHA256 = "e64cb1742c3924372884510279c5dc96498a2a06edb915cde6917e19681479d8"
CHANGED_NOTES_KEYS = {"label_changes", "label_changes_5_1x", "parent_5_1x", "parent_5_1x_sha256", "scoring"}
ATTRIBUTION = "same-lineage automated (developer/model-authored build step; no human review)"
V4_LEDGER = "eval_datasets/rag_quality_5_1y/label_change_ledger.json"
MANIFEST_KEYS = ["build_code_sha256", "changed_rows", "dataset_version", "ledger", "ledger_sha256", "not_relabelled_owner_decision", "parent",
                 "parent_dataset_version", "parent_registry_digest", "parent_sha256", "registry_digest", "registry_sha256", "scoring_rules", "status",
                 "unchanged_after_verification", "validate_registry"]
MANIFEST_STATUS = ("DEV silver labels; same authoring lineage; not independently reviewed; accession-only provenance revision of the 5.1x "
                   "registry")
ACCESSION_SOURCE = "FSDS 10-K filed in the corpus label year whose period matches the document's own 'year ended' date"
REVISION_KEYS = {"accession_source_5_1y", "attribution", "kind", "ledger", "new_accession", "old_accession"}
B_ENTRY_KEYS = ["attribution", "evidence", "kind", "new", "observation", "old", "question_id", "reason", "unchanged"]
B_UNCHANGED = ["source_provenance", "fiscal_year", "fiscal_period", "question_text", "gold_*", "source_evidence_sha256", "expected_behavior", "label_status"]
# any independence / review / approval wording must be explicitly negated ("not independently reviewed", "no human review")
_CLAIM = re.compile(r"(?i)\b(not |no )?(independen\w*|human[- _]review\w*|owner[- _]?approv\w*|approved)")


def canon(o):
    """Canonical JSON: type-exact (True != 1, 5042164.0 != 5042164), key-order independent."""
    return json.dumps(o, sort_keys=True, ensure_ascii=True)


def _strings(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)
    elif isinstance(o, str):
        yield o


@pytest.mark.skipif(not PARENT.exists(), reason="eval_datasets/ (untracked) is not present in this checkout")
def test_dataset_v4_is_accession_only_and_leaves_f014_f015_unresolved():
    from src.eval.heldout_registry import registry_digest
    # the parent is present, so v4 must be too: a missing v4 FAILS rather than skips
    assert (V4 / "dataset_manifest.json").exists(), "eval_datasets/rag_quality_5_1x exists but dataset v4 (rag_quality_5_1y) is missing"
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == PARENT_SHA256
    man = json.loads((V4 / "dataset_manifest.json").read_text(encoding="utf-8"))
    raw = (V4 / "candidate_registry.json").read_text(encoding="utf-8")
    reg = json.loads(raw)
    led = json.loads((V4 / "label_change_ledger.json").read_text(encoding="utf-8"))
    preg = json.loads(PARENT.read_text(encoding="utf-8"))
    assert man["dataset_version"] == reg["dataset_version"] == led["dataset_version"] == "heldout_candidate_v4_5_1y_accession"
    assert man["registry_sha256"] == hashlib.sha256((V4 / "candidate_registry.json").read_bytes()).hexdigest()
    assert man["ledger_sha256"] == hashlib.sha256((V4 / "label_change_ledger.json").read_bytes()).hexdigest()
    assert man["registry_digest"] == registry_digest(reg["rows"])
    assert man["parent"] == "eval_datasets/rag_quality_5_1x/candidate_registry.json" and man["parent_sha256"] == PARENT_SHA256
    assert man["parent_dataset_version"] == preg["dataset_version"] == reg["source_dataset_version"] == "heldout_candidate_v3_5_1x_label_revision"
    assert man["parent_registry_digest"] == registry_digest(preg["rows"])
    assert sorted(p.name for p in V4.iterdir()) == ["candidate_registry.json", "dataset_manifest.json", "label_change_ledger.json"]

    # manifest provenance: exact key set, exact status / ledger / scoring / validation (no added independence or approval claim)
    assert sorted(man) == MANIFEST_KEYS
    assert man["status"] == MANIFEST_STATUS
    assert man["ledger"] == V4_LEDGER
    assert man["scoring_rules"] == "eval_datasets/rag_quality_5_1w/scoring_rules_5_1w_v2.md (contract_scoring_5_1w_v2, src/eval/scoring_5_1w.py; unchanged)"
    assert man["validate_registry"] == {"new_errors": [], "parent_errors": 6, "v4_errors": 6}
    assert sorted(man["build_code_sha256"]) == ["scripts/build_5_1y_dataset.py", "src/eval/heldout_registry.py"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in man["build_code_sha256"].values())

    # top level: only rows / dataset_version / source_dataset_version / notes differ from the parent (approvals, classification,
    # schema and verification policy are byte-for-byte the parent's)
    assert {k for k in set(reg) | set(preg) if canon(reg.get(k)) != canon(preg.get(k))} == {"rows", "dataset_version", "source_dataset_version", "notes"}
    # notes: only the label-change pointers, the new 5.1x parent pointer + hash and the scoring pointer differ; everything else
    # (including notes['parent'], which still names the 5.1p registry) is inherited unchanged from the parent
    rn, pn = reg["notes"], preg["notes"]
    assert {k for k in set(rn) | set(pn) if canon(rn.get(k)) != canon(pn.get(k))} == CHANGED_NOTES_KEYS
    assert all(canon(rn[k]) == canon(pn[k]) for k in set(rn) - CHANGED_NOTES_KEYS) and set(pn) - set(rn) == set()
    assert rn["label_changes"] == V4_LEDGER
    assert rn["label_changes_5_1x"] == "eval_datasets/rag_quality_5_1x/label_change_ledger.json"
    assert rn["parent_5_1x"] == "eval_datasets/rag_quality_5_1x/candidate_registry.json" and rn["parent_5_1x_sha256"] == PARENT_SHA256
    assert rn["scoring"] == "eval_datasets/rag_quality_5_1w/scoring_rules_5_1w_v2.md (contract_scoring_5_1w_v2; unchanged)"
    assert rn["parent"] == "eval_datasets/rag_quality_5_1p/candidate_registry.json"

    # rows: exactly 200, unique ids, same ids in the same order as the parent; compared as canonical JSON (type-exact)
    assert len(reg["rows"]) == 200 == len(preg["rows"])
    assert [r["question_id"] for r in reg["rows"]] == [r["question_id"] for r in preg["rows"]]
    parent = {r["question_id"]: r for r in preg["rows"]}
    by = {r["question_id"]: r for r in reg["rows"]}
    assert len(by) == 200 and set(by) == set(parent)
    changed = sorted(q for q in by if canon(by[q]) != canon(parent[q]))
    assert changed == sorted(B_ROWS)
    assert sorted(man["changed_rows"]) == man["changed_rows"] == sorted(B_ROWS)     # exact list: no duplicate, no extra entry
    assert man["not_relabelled_owner_decision"] == ["cand-F-014", "cand-F-015"] and man["unchanged_after_verification"] == []

    # ledger: exact attribution everywhere, exact entry set and key sets
    assert sorted(led) == ["attribution", "dataset_version", "entries"] and led["attribution"] == ATTRIBUTION
    assert [e["question_id"] for e in led["entries"]] == ["cand-F-014", "cand-F-015", *sorted(B_ROWS)]
    assert sorted((e["question_id"], e["kind"]) for e in led["entries"]) == (
        [(q, "ACCESSION_PROVENANCE_CORRECTION") for q in sorted(B_ROWS)] + [("cand-F-014", "not_relabelled_owner_decision"), ("cand-F-015", "not_relabelled_owner_decision")])
    assert all(e["attribution"] == ATTRIBUTION for e in led["entries"])
    entry = {e["question_id"]: e for e in led["entries"]}

    for q in changed:
        old, new = ACCESSIONS[q]
        assert old != new, q
        assert set(by[q]) == set(parent[q]), q
        assert {k for k in by[q] if canon(by[q][k]) != canon(parent[q][k])} == {"accession", "notes"}, q
        assert set(by[q]["notes"]) == set(parent[q]["notes"]) | {"label_revision_5_1y"}, q
        assert canon({k: v for k, v in by[q]["notes"].items() if k != "label_revision_5_1y"}) == canon(parent[q]["notes"]), q
        rev, e = by[q]["notes"]["label_revision_5_1y"], entry[q]
        # the row's revision note: exact keys and provenance (B-049 alone carries an observation-only note)
        assert set(rev) == (REVISION_KEYS | {"observation"} if q == "cand-B-049" else REVISION_KEYS), q
        assert rev["kind"] == "ACCESSION_PROVENANCE_CORRECTION" and rev["attribution"] == ATTRIBUTION and rev["ledger"] == V4_LEDGER, q
        assert rev["accession_source_5_1y"] == ACCESSION_SOURCE, q
        # pinned old -> new values, cross-checked: parent row == note old == ledger old; v4 row == note new == ledger new == evidence
        assert parent[q]["accession"] == rev["old_accession"] == e["old"]["accession"] == old, q
        assert by[q]["accession"] == rev["new_accession"] == e["new"]["accession"] == new, q
        assert e["old"] == {"accession": old} and e["new"] == {"accession": new}, q
        assert sorted(e) == B_ENTRY_KEYS and e["kind"] == "ACCESSION_PROVENANCE_CORRECTION" and e["unchanged"] == B_UNCHANGED, q
        ev = e["evidence"]
        assert ev["verified"] is True and ev["problems"] == [], q
        assert ev["text_linked_accession"] == new and [f["adsh"] for f in ev["fsds_10k_filed_in_label_year"]] == [new], q
        assert [f["adsh"] for f in ev["registry_filing"]] == [old], q
        assert e["observation"] == rev.get("observation"), q
        assert (e["observation"] is None) is (q != "cand-B-049"), q
    for q in ("cand-F-014", "cand-F-015"):
        assert canon(by[q]) == canon(parent[q]), q
        assert by[q]["expected_behavior"] == "GUARD_REJECTION" and by[q]["label_status"] == "UNRESOLVED_OWNER_DECISION"
        e = entry[q]
        assert sorted(e) == sorted(["attribution", "decision_ref", "evidence", "kind", "question_id", "reason", "row_byte_identical_to_parent", "values"]
                                   + (["observation"] if q == "cand-F-015" else [])), q
        assert e["kind"] == "not_relabelled_owner_decision" and e["row_byte_identical_to_parent"] is True, q
        assert e["values"] == {"expected_behavior": "GUARD_REJECTION", "label_status": "UNRESOLVED_OWNER_DECISION"}, q
        assert e["decision_ref"] == f"{REPORT_5_1Y} s2", q
        ev = e["evidence"]
        assert ev["enabled_tag_count"] == len(ENABLED_TAGS) == 15 and ev["goodwill_or_impairment_tags"] == [] and ev["research_and_development_tag_enabled"] is True, q
    assert "implementing_code" not in raw and "scoring_5_1y" not in raw and "contract_scoring_5_1y_v3" not in raw
    # no positive independence / human-review / approval claim anywhere in the manifest, the ledger or the row revision notes
    claims = [m.group(0) for s in _strings([man, led, [by[q]["notes"]["label_revision_5_1y"] for q in changed]]) for m in _CLAIM.finditer(s)]
    assert claims and all(m.lower().startswith(("not ", "no ")) for m in claims), claims
