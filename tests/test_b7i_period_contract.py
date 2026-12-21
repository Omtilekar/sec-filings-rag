"""Implementer-authored temporal contract regressions; no holdout or live data."""

from __future__ import annotations

import pytest

from src.api.period_intent import classify_period, unsupported_form_shorthand
from src.eval.tag_registry import get_registry
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor
from tests.test_b7c_identity_boundaries import run


UNSUPPORTED_PERIODS = [
    "Q.1 FY2019", "Q:2 FY2019", "Q/4 FY2019", "Q5 FY2019", "3rd Q FY2019", "third-Q FY2019", "IV Q FY2019", "FY2019 IQ",
    "H.1 FY2019", "H:2 FY2019", "H3 FY2019", "first-half FY2019", "FY2019 second-half", "FY2019 half", "1st-H FY2019",
    "FY19-2020", "FY'19-FY'20", "FY2019/20", "FY2019 to 20", "FY2020-FY2015", "FY2019-FY2019",
    "mid-FY2019", "early fiscal year 2019", "late-FY2019", "beginning of FY2019", "start of fiscal year 2019",
    "as of June 30", "through September", "for the period ending Dec 31", "as of 6/30", "on 30 June", "during March", "by May",
    "FY2019 as of June 30", "FY2019 in 2019", "FY2019 through 2019", "FY2019 filed in 2019", "FY2019 CY2019",
    "FY2019 Ԛ3", "FY2019 Q٣", "FY2019 cу2019", "FY2019 ІQ", "FY2019 Q３", "FY2019 Ｑ．１",
    "latest fiscal year", "previous year", "current annual report", "as of today", "yesterday", "FY20999", "FY-2019",
    "since FY2019", "through fiscal year 2019", "FY2019 May FY2019",
    "for June", "May sales FY2019", "March results", "latest filing", "most recent annual report", "last 10-K", "for 90 days",
]


@pytest.mark.parametrize("period", UNSUPPORTED_PERIODS)
@pytest.mark.parametrize("topic", ["total assets", "risk factors"])
@pytest.mark.parametrize("opt_in", [False, True])
def test_unsupported_intent_has_no_backend_calls(period, topic, opt_in):
    question = f"ZEBRA INC {topic} {period}"
    out, xbrl, dense = run(question, allow_unscoped=opt_in)
    assert out.status == "rejected", question
    assert not xbrl.calls and not dense.calls, question


@pytest.mark.parametrize("period", UNSUPPORTED_PERIODS)
def test_period_parser_rejects_without_relying_on_identity_or_form_rejection(period):
    extractor = QueryUnderstandingExtractor(CompanyGazetteer({"ZEBRA INC": 600}), get_registry())
    question = f"ZEBRA INC total assets {period}"
    assert not classify_period(question, extractor.extract(question)).supported, question


FORMS = [
    "10-12G", "N-CSR", "424B2", "F-1", "S-4", "SC 13D", "N-CEN", "N-PORT", "ABS-EE", "X-17A-5", "POS AM", "NT 10-K",
    "N-CSR/A", "Form D", "Form SD", "Form ATS", "Form XYZ", "Form 999-ABC", "form n-csr", "１０－１２Ｇ", "Form 10 K/A",
    "amended 10-K", "annual report amendment", "restated 10-K", "10.Q", "N.CSR", "144/A",
]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("opt_in", [False, True])
def test_every_non_10k_form_clause_is_refused(form, opt_in):
    assert unsupported_form_shorthand(form), form
    out, xbrl, dense = run(f"ZEBRA INC total assets FY2019 {form}", allow_unscoped=opt_in)
    assert out.status == "rejected" and out.reason_code == "scope_form_type_unsupported", form
    assert not xbrl.calls and not dense.calls, form


@pytest.mark.parametrize("annual", ["FY2019", "fiscal year 2019", "fiscal year-end 2019", "fiscal year–end 2019", "ＦＹ２０１９", "FY\u200b2019"])
def test_annual_contract_preserves_exact_tuple(annual):
    out, xbrl, dense = run(f"ZEBRA INC total assets at {annual}")
    assert out.status == "answered"
    assert xbrl.calls == [(600, 2019, "Assets")] and not dense.calls


@pytest.mark.parametrize("question", [
    "ZEBRA INC risk factors FY2019", "ZEBRA INC risk factors", "ZEBRA INC total assets as of FY2019",
    "ZEBRA INC total assets FY2019 in Form 10-K", "ZEBRA INC total assets FY2019 in Form 10 K",
    "ZEBRA INC revenue of $9M is not a period, total assets FY2019",
    "ZEBRA INC business may incur losses FY2019", "ZEBRA INC debt in the form of bonds FY2019",
    "Hi, describe ZEBRA INC business FY2019", "ZEBRA INC current ratio is 1.2 FY2019", "ZEBRA INC café operations FY2019",
    "ZEBRA INC 5-year debt FY2019", "ZEBRA INC amended credit facility FY2019", "ZEBRA INC restated credit facility FY2019",
])
def test_period_parser_does_not_block_ordinary_annual_or_no_period_text(question):
    extractor = QueryUnderstandingExtractor(CompanyGazetteer({"ZEBRA INC": 600}), get_registry())
    assert classify_period(question, extractor.extract(question)).supported
    assert not unsupported_form_shorthand(question, name_keys=["ZEBRA INC"])


@pytest.mark.parametrize("name", ["FIRST QUARTER TRUST", "Q1 CAPITAL", "MARCH 2019 TRUST", "N-CSR HOLDINGS", "424B2 CAPITAL"])
def test_official_names_are_not_temporal_or_form_syntax(name):
    extractor = QueryUnderstandingExtractor(CompanyGazetteer({name: 600}), get_registry())
    question = f"{name} risk factors FY2019"
    assert classify_period(question, extractor.extract(question), name_covered_years=frozenset({2019})).supported
    assert not unsupported_form_shorthand(question, name_keys=[name])
