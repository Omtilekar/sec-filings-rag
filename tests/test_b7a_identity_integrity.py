"""Task 4.B7a - identity integrity (F1/F3) and fiscal-year semantics (F4) on the
structured-XBRL route. REAL orchestration (handle_query, real ScopePolicy,
extractor, ConceptResolver, frozen tag registry); only the XBRL index and the
generator are spies. Written red-first against B7's findings. No network/DB."""

from __future__ import annotations

import types

import pytest

from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.eval.tag_registry import get_registry
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

REG = get_registry()
BASIC = "EarningsPerShareBasic"
PAIRS = [("ACME CORP", 111), ("ACME CORP HOLDINGS LTD", 112), ("GLOBEX CORPORATION", 222), ("DISNEYLAND CO", 301),
         ("DISNEYLAND CO", 302), ("O'BRIEN & SONS INC", 500), ("ZEBRA INC", 600), ("QUUX CO.", 700)]


class Xbrl:
    def __init__(self):
        self.calls = []

    def lookup(self, *, cik, fiscal_year, tag):
        self.calls.append((cik, fiscal_year, tag))
        return types.SimpleNamespace(outcome="found", company="X", cik=cik, fiscal_year=fiscal_year, tag=tag, value=1.0,
                                     unit="USD", adsh="0000111-20-000001")


class Gen:
    def __init__(self):
        self.calls = []

    def answer(self, question, *, retrieval_filters=None):
        self.calls.append(retrieval_filters)
        return types.SimpleNamespace(answer="dense", citations=["d::chunk1"])


def run(q, pairs=PAIRS, r2=True):
    g = CompanyGazetteer.from_pairs(pairs)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    x, gen = Xbrl(), Gen()
    out = handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=REG, xbrl_index=x, scope_policy=pol,
                       concept_resolver=ConceptResolver(REG) if r2 else None)
    return out, x, gen


# ------------------------------------------------------------------ F1: wrong identity never reaches the index

@pytest.mark.parametrize("q", [
    "MACME CORP total assets fiscal year 2019",
    "SUPERACME CORP total assets fiscal year 2019",
    "MACME CORP basic earnings per share fiscal year 2019",
    "What was ACMEX CORP's total assets in fiscal year 2019?",
    "XACME CORP revenue from contracts with customers fiscal year 2019",
    "ACME CORPORATION total assets fiscal year 2019",
])
def test_lookalike_company_text_never_reaches_xbrl_or_dense(q):
    out, x, gen = run(q)
    assert x.calls == [], q
    assert gen.calls == [], q
    assert out.status == "rejected", q


def test_valid_concept_with_unresolved_entity_does_not_look_up():
    out, x, gen = run("Unknown Widgets basic earnings per share fiscal year 2018")
    assert x.calls == [] and out.status == "rejected"


@pytest.mark.parametrize("q,cik", [
    ("What was ACME CORP's total assets in fiscal year 2019?", 111),
    ("ACME CORP total assets fiscal year 2019", 111),
    ("acme corp total assets, fiscal year 2019", 111),
    ("ACME   CORP total assets fiscal year 2019", 111),
    ("What were ZEBRA INC's total assets for fiscal year 2019?", 600),
    ("O'BRIEN & SONS INC total assets fiscal year 2019", 500),
    ("(ACME CORP) total assets fiscal year 2019", 111),
    ("What was QUUX CO.'s total assets for fiscal year 2019?", 700),
    ("QUUX CO. total assets for fiscal year 2019", 700),
    ("What were QUUX CO.’s total assets for fiscal year 2019?", 700),
    ("What was ACME-CORP's total assets in fiscal year 2019?", 111),  # punctuation is normalised, B1 contract
])
def test_exact_registered_name_still_resolves_to_its_cik(q, cik):
    out, x, gen = run(q)
    assert out.route == "structured_xbrl" and x.calls == [(cik, 2019, "Assets")], q
    assert gen.calls == []


def test_registered_longer_entity_wins_over_contained_shorter_entity():
    out, x, _ = run("ACME CORP HOLDINGS LTD total assets fiscal year 2019")
    assert x.calls == [(112, 2019, "Assets")]


def test_shared_name_ambiguity_still_wins_on_both_routes():
    for q in ("DISNEYLAND CO total assets fiscal year 2019", "DISNEYLAND CO risk factors fiscal year 2019"):
        out, x, gen = run(q)
        assert out.reason_code == "scope_company_ambiguous" and not x.calls and not gen.calls


def test_explicit_cik_conflicting_with_name_refuses_before_lookup():
    out, x, gen = run("CIK 222 ACME CORP total assets fiscal year 2019")
    assert out.status == "rejected" and not x.calls and not gen.calls


def test_explicit_valid_cik_alone_is_honoured_for_structured_lookup():
    out, x, _ = run("CIK 111 total assets fiscal year 2019")
    assert x.calls == [(111, 2019, "Assets")]


def test_classifier_and_authoritative_identity_disagreement_fails_closed(monkeypatch):
    import src.api.service as service
    real = service.classify_intent

    def liar(question, *, gazetteer, registry):
        d = real(question, gazetteer=gazetteer, registry=registry)
        return types.SimpleNamespace(**{**d.__dict__, "resolved_ciks": (222,)})

    monkeypatch.setattr(service, "classify_intent", liar)
    out, x, gen = run("ACME CORP total assets fiscal year 2019")
    assert x.calls == [] and gen.calls == [] and out.status == "rejected"


# ------------------------------------------------------------------ F3: name extensions

@pytest.mark.parametrize("q", [
    "ZEBRA INC Holdings Ltd total assets fiscal year 2019",
    "ZEBRA INC International total assets fiscal year 2019",
    "ZEBRA INC Group risk factors fiscal year 2019",
    "ZEBRA INC Subsidiary LLC total assets fiscal year 2019",
    "GLOBEX CORPORATION Holdings total assets fiscal year 2019",
    "ZEBRA INC.ZZ's total assets fiscal year 2019",
    "ZEBRA INC-owned total assets fiscal year 2019",
    "ZEBRA INC/Holdings total assets fiscal year 2019",
])
def test_unregistered_name_extension_is_never_assigned_to_the_contained_registrant(q):
    out, x, gen = run(q)
    assert x.calls == [] and gen.calls == [] and out.status == "rejected", q


@pytest.mark.parametrize("q", [
    "What were ZEBRA INC's total assets for fiscal year 2019?",
    "ZEBRA INC reported total assets of what in fiscal year 2019?",
    "Total assets of ZEBRA INC in fiscal year 2019 per its 10-K",
    "For ZEBRA INC, what were total assets in fiscal year 2019?",
])
def test_ordinary_natural_language_around_an_exact_name_is_not_over_refused(q):
    out, x, _ = run(q)
    assert x.calls == [(600, 2019, "Assets")], q


# ------------------------------------------------------------------ F4: year semantics

@pytest.mark.parametrize("q", [
    "ACME CORP total assets in calendar year 2019",
    "ACME CORP total assets in the 10-K filed in 2019",
    "ACME CORP total assets filed during 2019",
    "ACME CORP total assets in 2019",
    "ACME CORP basic earnings per share in 2019",
])
def test_non_fiscal_year_is_never_passed_to_xbrl_as_a_fiscal_year(q):
    out, x, gen = run(q)
    assert x.calls == [], q
    assert not any((f or {}).get("fiscal_year") for f in gen.calls), q


@pytest.mark.parametrize("q", [
    "ACME CORP total assets FY2019", "ACME CORP total assets fiscal year 2019",
    "ACME CORP total assets FY 2019",
])
def test_explicit_fiscal_year_forms_use_the_same_validated_fy_on_xbrl(q):
    out, x, gen = run(q)
    assert x.calls == [(111, 2019, "Assets")], q


def test_explicit_fy_matches_between_structured_and_dense_extractor_year():
    out, x, gen = run("ACME CORP risk factors FY2019")
    assert gen.calls == [{"cik": 111, "fiscal_year": 2019}] and x.calls == []


@pytest.mark.parametrize("q", [
    "ACME CORP total assets fiscal year 2015", "ACME CORP total assets fiscal year 2021",
    "ACME CORP total assets fiscal years 2017 to 2019", "ACME CORP total assets FY2018 and FY2019",
])
def test_out_of_window_or_multi_year_never_reaches_xbrl(q):
    out, x, gen = run(q)
    assert x.calls == [], q


def test_r2_concepts_still_route_with_correct_tag_cik_fy():
    out, x, _ = run("ACME CORP basic earnings per share fiscal year 2018")
    assert x.calls == [(111, 2018, BASIC)]
    out, x, _ = run("ACME CORP basic earnings per share fiscal year 2018", r2=False)
    assert x.calls == []


def test_reversed_fiscal_year_wording_is_conservatively_not_structured():
    # "2019 fiscal year" is not recognised by the B1 extractor as an explicit FY (it reads as a bare
    # year), so it is never promoted to FY2019 on XBRL; documented coverage gap, not a safety gap.
    out, x, gen = run("ACME CORP total assets 2019 fiscal year")
    assert x.calls == []
