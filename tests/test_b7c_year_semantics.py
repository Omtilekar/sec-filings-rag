"""Task 4.B7c - explicit non-fiscal period references fail closed on BOTH routes
before any backend; explicit fiscal years keep their exact scoped behaviour."""

from __future__ import annotations

import pytest

from tests.test_b7c_identity_boundaries import run, untouched


@pytest.mark.parametrize("tpl", [
    "{N} total assets in 2019",
    "{N} total assets in calendar year 2019",
    "{N} total assets for the year ended December 31, 2019",
    "{N} total assets in the 10-K filed in 2019",
    "{N} total assets per its filing dated March 1, 2019",
    "{N} total assets as of 12/31/2019",
    "What does {N} say about competition in calendar year 2019?",
    "What does {N} say about competition in the 10-K filed in 2019?",
    "{N} risk factors in 2019",
    "{N} risk factors in its 2019 annual report",
    "{N} total assets 2019 fiscal year",
])
@pytest.mark.parametrize("opt_in", [False, True])
def test_non_fiscal_year_is_refused_before_any_backend(tpl, opt_in):
    out, x, gen = run(tpl.format(N="ZEBRA INC"), allow_unscoped=opt_in)
    assert out.status == "rejected" and out.reason_code == "scope_fiscal_year_unsupported", tpl
    assert not x.calls and not gen.calls


@pytest.mark.parametrize("q,xbrl,dense", [
    ("ZEBRA INC total assets fiscal year 2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets FY2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC risk factors fiscal year 2019", [], [{"cik": 600, "fiscal_year": 2019}]),
    ("ZEBRA INC risk factors FY2005", [], [{"cik": 600, "fiscal_year": 2005}]),       # dense window 1993-2020, outside XBRL window
    ("ZEBRA INC total assets fiscal year 2012", [], [{"cik": 600, "fiscal_year": 2012}]),
    ("ZEBRA INC risk factors", [], [{"cik": 600}]),                                    # year unspecified: documented CIK-only policy
])
def test_explicit_fiscal_year_and_year_unspecified_behaviour_is_preserved(q, xbrl, dense):
    out, x, gen = run(q)
    assert x.calls == xbrl and gen.calls == dense, q


@pytest.mark.parametrize("q", [
    "ZEBRA INC total assets fiscal years 2017 to 2019", "ZEBRA INC total assets FY2018 and FY2019",
    "ZEBRA INC total assets in 2018 and 2019",
])
def test_multi_year_keeps_multi_value_refusal(q):
    out, x, gen = run(q)
    assert out.reason_code == "scope_multi_value_unsupported" and not x.calls and not gen.calls


def test_unsupported_form_and_out_of_corpus_year_keep_precise_codes():
    out, *_ = run("ZEBRA INC total assets fiscal year 2019 10-Q")
    assert out.reason_code == "scope_form_type_unsupported"
    out, *_ = run("ZEBRA INC total assets fiscal year 2025")
    assert out.reason_code == "scope_fiscal_year_unsupported"
    assert untouched("ZEBRA INC total assets fiscal year 1990")
