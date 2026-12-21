"""Task 4.B7g - period shorthand, Unicode format characters, short ranges and form shorthand (the B7f Gate 2 classes:
`9M`/`6M`, `Q-1`, `2H19`, `FY2018/2019`, `FY2018-19`, zero-width characters, `10Q`, spaced `10 k/a`). Red-first.
Unsupported intent must be rejected before BOTH backends, with the unscoped opt-in on or off."""

from __future__ import annotations

import pytest

from tests.test_b7c_identity_boundaries import run

N = "ZEBRA INC"
UNSUPPORTED = [
    "{N} total assets 9M FY2019", "{N} total assets FY2019 6M", "{N} total assets FY2019 12M", "{N} total assets 3M FY2019", "{N} total assets nine-month FY2019",
    "{N} total assets FY2019 Q-1", "{N} total assets Q-3 FY2019", "{N} total assets FY2019 Q–3", "{N} total assets FY2019 Q−4",
    "{N} total assets 2H19", "{N} total assets FY2019 2H", "{N} total assets FY19 H-2", "{N} total assets 1H FY2019", "{N} total assets FY2019H1",
    "{N} total assets FY2018/2019", "{N} total assets FY2018-19", "{N} total assets FY2018–19", "{N} total assets fiscal 2018/19", "{N} total assets FY18/19", "{N} total assets FY2018 - FY2019",
    "{N} total assets Q​3 FY2019", "{N} total assets Q3​ FY2019", "{N} total assets F​Y2019 Q2", "{N} total assets C​Y2019", "{N} total assets 9​M FY2019",
    "{N} total assets ﻿Q3 FY2019", "{N} total assets Q­3 FY2019", "{N} total assets Q⁠ 3 FY2019",
]


@pytest.mark.parametrize("tpl", UNSUPPORTED)
@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("shape", ["total assets", "risk factors"])
def test_period_shorthand_and_hidden_characters_never_reach_a_backend(tpl, opt_in, shape):
    q = tpl.format(N=N).replace("total assets", shape)
    out, x, gen = run(q, allow_unscoped=opt_in)
    assert out.status == "rejected" and out.reason_code in ("scope_fiscal_year_unsupported", "scope_multi_value_unsupported"), q
    assert not x.calls and not gen.calls, q


FORMS = ["10Q", "10-Q", "10 Q", "10-Q/A", "10-K/A", "10 k/a", "form 10 k/a", "Form 10-K/A", "10-KT", "10 KT", "10-K405", "10K405", "8-K", "8K", "20-F", "20F", "DEF 14A", "S-1", "Form 10Q"]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("opt_in", [False, True])
def test_unsupported_form_shorthand_never_reaches_a_backend(form, opt_in):
    out, x, gen = run(f"{N} total assets fiscal year 2019 {form}", allow_unscoped=opt_in)
    assert out.status == "rejected" and out.reason_code == "scope_form_type_unsupported" and not x.calls and not gen.calls, form


@pytest.mark.parametrize("q,xbrl,dense", [
    ("ZEBRA INC total assets FY2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets fiscal year 2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets for fiscal 2019 per its 10-K", [(600, 2019, "Assets")], []),
    ("ZEBRA INC total assets FY 2019", [(600, 2019, "Assets")], []),
    ("ZEBRA INC risk factors FY2005", [], [{"cik": 600, "fiscal_year": 2005}]),
    ("ZEBRA INC total assets fiscal year 2012", [], [{"cik": 600, "fiscal_year": 2012}]),
    ("ZEBRA INC risk factors", [], [{"cik": 600}]),
    ("ZEBRA INC revenue of $9M is not a period, total assets FY2019", [(600, 2019, "Assets")], []),
])
def test_supported_annual_intents_and_money_amounts_still_work(q, xbrl, dense):
    out, x, gen = run(q)
    assert x.calls == xbrl and gen.calls == dense, q


def test_hidden_format_characters_do_not_change_a_supported_question():
    out, x, gen = run("ZEBRA​ INC total assets FY​2019")
    assert x.calls == [(600, 2019, "Assets")]


def test_hidden_characters_cannot_hide_a_lookalike_or_a_second_entity():
    for q in ("Former​ ZEBRA INC total assets FY2019", "ZEBRA INC total assets FY2019 and Zz​yzx Industries"):
        out, x, gen = run(q)
        assert out.status == "rejected" and not x.calls and not gen.calls, q


def test_period_intent_kinds_for_the_new_shapes():
    from src.api.period_intent import classify_period
    from src.router.rules import CompanyGazetteer
    from src.router.understanding import QueryUnderstandingExtractor
    ex = QueryUnderstandingExtractor(CompanyGazetteer({}), __import__("src.eval.tag_registry", fromlist=["x"]).get_registry())
    for q, kind in {"x total assets 9M FY2019": "subannual", "x total assets 2H19": "subannual", "x total assets Q-1 FY2019": "subannual", "x total assets FY2018/2019": "multi_period",
                    "x total assets FY2018-19": "multi_period", "x total assets FY2019": "fiscal_annual"}.items():
        assert classify_period(q, ex.extract(q)).kind == kind, q
