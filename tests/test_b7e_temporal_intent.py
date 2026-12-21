"""Task 4.B7e - one parsed period intent; unsupported granularities are refused before any
backend, with the unscoped opt-in on or off. Red-first against B7d (quarter wording answered
from the annual fact; fused CY2019 slipped to CIK-only dense)."""

from __future__ import annotations

import pytest

from tests.test_b7c_identity_boundaries import run

N = "ZEBRA INC"
UNSUPPORTED = [
    "{N} total assets Q3 FY2019", "{N} total assets for the first quarter of fiscal 2019", "{N} total assets H1 FY2019", "{N} total assets in the fiscal 2019 third quarter",
    "{N} total assets Q1 2019", "{N} total assets 3Q FY2019", "{N} total assets Q 2 fiscal year 2019", "{N} total assets FY2019 Q4", "{N} total assets FY2019Q3",
    "{N} total assets fiscal year 2019 second half", "{N} total assets 1H fiscal 2019", "{N} total assets for the second quarter of FY2019",
    "{N} quarterly total assets fiscal year 2019", "{N} total assets year-to-date fiscal 2019", "{N} total assets for the six months ended fiscal 2019",
    "{N} total assets interim fiscal year 2019", "{N} total assets fourth quarter fiscal year 2019", "{N} total assets nine months fiscal 2019",
    "{N} total assets CY2019", "{N} total assets CY 2019", "{N} total assets cy19", "{N} total assets in calendar year 2019", "{N} total assets calendar 2019",
    "{N} total assets in 2019", "{N} total assets 2019 fiscal year", "{N} total assets in the 10-K filed in 2019", "{N} total assets 10-K filed 2019",
    "{N} total assets filed during 2019", "{N} total assets as of December 31, 2019", "{N} total assets for the period ended June 30, 2019",
    "{N} total assets in its 2019 annual report", "{N} total assets since 2019", "{N} total assets FY2018 and calendar 2019", "{N} total assets TTM fiscal 2019",
]


@pytest.mark.parametrize("tpl", UNSUPPORTED)
@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("shape", ["total assets", "risk factors"])
def test_unsupported_period_granularity_never_reaches_a_backend(tpl, opt_in, shape):
    q = tpl.format(N=N).replace("total assets", shape)
    out, x, gen = run(q, allow_unscoped=opt_in)
    assert out.status == "rejected" and out.reason_code in ("scope_fiscal_year_unsupported", "scope_multi_value_unsupported"), q
    assert not x.calls and not gen.calls, q


@pytest.mark.parametrize("q,xbrl,dense", [
    ("ZEBRA INC total assets FY2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets fiscal year 2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets fiscal 2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC risk factors fiscal year 2019", [], [{"cik": 600, "fiscal_year": 2019}]),
    ("ZEBRA INC risk factors FY2005", [], [{"cik": 600, "fiscal_year": 2005}]),
    ("ZEBRA INC total assets fiscal year 2012", [], [{"cik": 600, "fiscal_year": 2012}]),   # outside XBRL window, inside dense window
    ("ZEBRA INC risk factors", [], [{"cik": 600}]),                                           # period legitimately unspecified
])
def test_explicit_annual_fiscal_year_and_unspecified_period_are_preserved(q, xbrl, dense):
    out, x, gen = run(q)
    assert x.calls == xbrl and gen.calls == dense, q


def test_fiscal_year_outside_dense_window_keeps_its_precise_code():
    for y in (1990, 2025):
        out, x, gen = run(f"ZEBRA INC risk factors fiscal year {y}")
        assert out.reason_code == "scope_fiscal_year_unsupported" and not x.calls and not gen.calls


def test_period_intent_is_a_single_parsed_record():
    from src.api.period_intent import classify_period
    from src.eval.tag_registry import get_registry
    from src.router.rules import CompanyGazetteer
    from src.router.understanding import QueryUnderstandingExtractor
    ex = QueryUnderstandingExtractor(CompanyGazetteer({}), get_registry())
    cases = {
        "ZEBRA INC total assets FY2019": "fiscal_annual", "ZEBRA INC risk factors": "none", "ZEBRA INC total assets Q3 FY2019": "subannual",
        "ZEBRA INC total assets CY2019": "calendar_annual", "ZEBRA INC total assets in the 10-K filed in 2019": "filing_date",
        "ZEBRA INC total assets in 2019": "bare", "ZEBRA INC total assets FY2018 and FY2019": "multi_period",
    }
    for q, kind in cases.items():
        assert classify_period(q, ex.extract(q)).kind == kind, q
