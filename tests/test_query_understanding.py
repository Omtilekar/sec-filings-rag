"""Group 3 Task 3.1 - portable tests for src.router.understanding. Pure
logic, tiny synthetic gazetteer/registry; no I/O, model, LanceDB or network."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.router.rules import CompanyGazetteer, classify_intent
from src.router.understanding import (
    AMBIGUOUS, MAX_QUERY_CHARS, MULTI_VALUE, SCOPED, UNSCOPED, UNSUPPORTED_YEAR,
    ProposedRetrievalFilter, QueryUnderstandingExtractor, propose_retrieval_filter,
)


@dataclass(frozen=True)
class _Spec:
    label: str | None
    enabled: bool = True


@dataclass(frozen=True)
class _Registry:
    tags: dict


REGISTRY = _Registry(tags={
    "Assets": _Spec("Total assets"),
    "Liabilities": _Spec("Total liabilities"),
    "NetIncomeLoss": _Spec("Net income (loss)"),
    "StockholdersEquity": _Spec("Total stockholders' equity"),
    "Revenues": _Spec("Total revenues"),
    "ContractRevenue": _Spec("Revenue from contracts with customers (ASC 606)", enabled=False),
})
GAZETTEER = CompanyGazetteer({
    "ACME CORP": 111, "ACME": 999, "GLOBEX CORPORATION": 222, "Initech Inc.": 333,
    "Initech Holdings": 334, "Twin Co": 400, "TWIN CO": 401, "Müller AG": 500, "AT&T INC": 600,
})
X = QueryUnderstandingExtractor(GAZETTEER, REGISTRY)


def u(text):
    return X.extract(text)


def codes(result):
    return {a.code for a in result.ambiguities}


# ------------------------------------------------------------------ companies

def test_company_name_resolves_to_canonical_cik():
    r = u("What was Acme Corp's total assets?")
    assert r.resolved_ciks == (111,)
    assert not r.ambiguities


def test_alias_entry_resolves_and_longer_name_wins():
    assert u("ACME reported strong sales").resolved_ciks == (999,)
    assert u("ACME CORP reported strong sales").resolved_ciks == (111,)


def test_cik_number_resolves_when_known_including_leading_zeros():
    assert u("Show CIK 0000000222 filings").resolved_ciks == (222,)
    assert u("cik: 111").resolved_ciks == (111,)


def test_unknown_cik_number_is_not_fabricated():
    r = u("Show CIK 123456 data")
    assert r.resolved_ciks == ()
    assert "unknown_cik" in codes(r)


def test_unknown_company_resolves_nothing():
    r = u("How is Umbrella Corporation doing?")
    assert r.company_mentions == () and r.resolved_ciks == ()


def test_word_boundaries_prevent_substring_matches():
    assert u("The ACMEX division grew").resolved_ciks == ()


def test_two_companies_both_retained_in_order_of_appearance():
    r = u("Compare Globex Corporation and Acme Corp")
    assert r.resolved_ciks == (222, 111)


def test_same_name_different_ciks_is_ambiguous_not_first_match():
    r = u("What did Twin Co earn?")
    assert r.resolved_ciks == ()
    assert "ambiguous_company_name" in codes(r)
    assert r.company_mentions[0].ciks == (400, 401)


def test_partial_overlap_is_flagged():
    g = CompanyGazetteer({"ALPHA BETA": 1, "BETA GAMMA": 2})
    r = QueryUnderstandingExtractor(g, REGISTRY).extract("alpha beta gamma results")
    assert "overlapping_company_mentions" in codes(r)
    assert len(r.resolved_ciks) == 1


def test_unicode_and_punctuation_insensitive():
    assert u("MÜLLER AG revenue").resolved_ciks == (500,)
    assert u("müller ag revenue").resolved_ciks == (500,)  # decomposed umlaut
    assert u("Initech, Inc. total assets").resolved_ciks == (333,)
    assert u("at&t inc total assets").resolved_ciks == (600,)


# ------------------------------------------------------------------ years

@pytest.mark.parametrize("text,expected", [
    ("revenue in FY2020", (2020,)),
    ("revenue in fy 2019", (2019,)),
    ("revenue in fiscal 2020", (2020,)),
    ("revenue in fiscal year 2018", (2018,)),
    ("revenue in FY20", (2020,)),
    ("revenue in fiscal years 2018 and 2019", (2018, 2019)),
    ("revenue FY2017-FY2019", (2017, 2018, 2019)),
    ("revenue fiscal 2016 to 2018", (2016, 2017, 2018)),
])
def test_explicit_fiscal_years(text, expected):
    assert u(text).fiscal_years == expected


def test_bare_year_is_not_inferred_as_fiscal_year():
    r = u("What were Acme Corp total assets in 2019?")
    assert r.fiscal_years == () and r.unqualified_years == (2019,)
    assert "unqualified_year_basis" in codes(r)


def test_filing_year_is_kept_apart_from_fiscal_year():
    r = u("Acme Corp 10-K filed in 2019")
    assert r.fiscal_years == () and r.filing_years == (2019,)
    assert "filing_year_not_mapped_to_fiscal_year" in codes(r)


def test_calendar_date_year_is_not_a_fiscal_year():
    r = u("fiscal year ended December 31, 2019")
    assert r.fiscal_years == () and r.unqualified_years == ()
    assert "calendar_date_not_fiscal_year" in codes(r)


def test_numbers_that_look_like_years_are_ignored():
    r = u("revenue of $2019 million and 2,019 shares and 2020.5 items")
    assert r.fiscal_years == () and r.unqualified_years == ()


def test_descending_or_huge_range_is_unusable():
    r = u("FY2020-FY2015")
    assert r.fiscal_years == () or "unusable_year_range" in codes(r)
    assert "unusable_year_range" in codes(u("fiscal 2001 to 2020"))


def test_out_of_window_year_flagged():
    r = u("FY2022 total assets")
    assert r.fiscal_years == (2022,)
    assert "fiscal_year_outside_supported_window" in codes(r)


# ------------------------------------------------------------------ form / section

def test_recognized_form_type():
    assert u("per the 10-K").form_type == "10-K"
    assert u("the 10-k/a amendment").form_type == "10-K/A"


def test_unknown_form_is_explicit():
    r = u("per the 10-KT filing")
    assert r.form_type is None and "unrecognized_form_type" in codes(r)


def test_conflicting_forms():
    r = u("compare the 10-K and 10-Q")
    assert r.form_type is None and "multiple_form_types" in codes(r)


def test_item_references():
    assert u("Summarize Item 1A risk factors").section_items == ("1A",)
    assert u("Item 7 and item 7A").section_items == ("7", "7A")
    assert u("no section mentioned").section_items == ()
    r = u("see Item 99")
    assert r.section_items == () and "non_canonical_item" in codes(r)


# ------------------------------------------------------------------ concepts

def test_registry_label_and_parenthetical_free_label():
    assert u("What were total assets?").xbrl_concepts == ("Assets",)
    assert u("What was net income last year?").xbrl_concepts == ("NetIncomeLoss",)
    assert u("Total stockholders’ equity in FY2019").xbrl_concepts == ("StockholdersEquity",)


def test_unmapped_metric_language_maps_to_nothing():
    assert u("What was depreciation expense?").xbrl_concepts == ()
    assert u("what are the assets?").xbrl_concepts == ()  # no arbitrary substring identity


def test_multiple_concepts_flagged():
    r = u("total assets and total liabilities")
    assert r.xbrl_concepts == ("Assets", "Liabilities")
    assert "multiple_concepts" in codes(r)


def test_disabled_registry_tag_not_mapped():
    r = u("revenue from contracts with customers")
    assert r.xbrl_concepts == () and "concept_not_enabled" in codes(r)


# ------------------------------------------------------------------ robustness

def test_empty_and_whitespace():
    assert u("").extraction_reasons == ("empty_query",)
    assert u("   \n").resolved_ciks == ()


def test_non_string_rejected():
    with pytest.raises(TypeError):
        X.extract(None)


def test_very_long_input_is_truncated_and_flagged():
    r = u("Acme Corp " + "x " * MAX_QUERY_CHARS)
    assert "input_truncated" in codes(r)
    assert r.resolved_ciks == (111,)


def test_extraction_is_deterministic():
    q = "Compare Globex Corporation and Acme Corp total assets FY2018-FY2019 per Item 7"
    assert u(q) == u(q) == QueryUnderstandingExtractor(GAZETTEER, REGISTRY).extract(q)


# ------------------------------------------------------------------ filter handoff

def test_filter_single_cik_single_year():
    f = propose_retrieval_filter(u("Acme Corp total assets FY2019"))
    assert (f.status, f.cik, f.fiscal_year) == (SCOPED, 111, 2019)
    assert f.retriever_kwargs() == {"cik": 111, "fiscal_year": 2019}


def test_filter_cik_only_and_year_only():
    assert propose_retrieval_filter(u("Acme Corp risk factors")).retriever_kwargs() == {"cik": 111}
    assert propose_retrieval_filter(u("risk factors in FY2018")).retriever_kwargs() == {"fiscal_year": 2018}


def test_filter_bare_year_not_used():
    f = propose_retrieval_filter(u("Acme Corp total assets in 2019"))
    assert f.retriever_kwargs() == {"cik": 111}


def test_filter_multi_company_not_collapsed():
    f = propose_retrieval_filter(u("Compare Acme Corp and Globex Corporation in FY2019"))
    assert f.status == MULTI_VALUE and f.retriever_kwargs() == {}
    assert f.candidate_ciks == (111, 222) and f.candidate_years == (2019,)


def test_filter_multi_year_not_collapsed():
    f = propose_retrieval_filter(u("Acme Corp FY2018 vs FY2019"))
    assert f.status == MULTI_VALUE and f.candidate_years == (2018, 2019)


def test_filter_ambiguous_company():
    f = propose_retrieval_filter(u("Twin Co FY2019"))
    assert f.status == AMBIGUOUS and f.candidate_ciks == (400, 401) and f.retriever_kwargs() == {}


def test_filter_unscoped_and_unsupported_year():
    assert propose_retrieval_filter(u("what is a 10-K?")).status == UNSCOPED
    f = propose_retrieval_filter(u("Acme Corp FY2023"))
    assert f.status == UNSUPPORTED_YEAR and f.retriever_kwargs() == {}


def test_filter_validation():
    with pytest.raises(TypeError):
        ProposedRetrievalFilter(SCOPED, cik="111")
    with pytest.raises(TypeError):
        ProposedRetrievalFilter(SCOPED, fiscal_year=True)
    with pytest.raises(ValueError):
        ProposedRetrievalFilter(AMBIGUOUS, cik=1)
    with pytest.raises(ValueError):
        ProposedRetrievalFilter("bogus")


def test_raw_query_text_never_reaches_filter_values():
    f = propose_retrieval_filter(u("Acme Corp'; DROP TABLE chunks; -- FY2019 OR 1=1"))
    assert f.cik == 111 and f.fiscal_year == 2019
    assert all(isinstance(v, int) for v in f.retriever_kwargs().values())
    bad = propose_retrieval_filter(u("CIK 1 OR 1=1; DROP TABLE x"))
    assert bad.retriever_kwargs() == {}


# ------------------------------------------------------------------ backward compat

def test_legacy_classify_intent_unchanged():
    d = classify_intent("What was ACME CORP's total assets in fiscal year 2019?",
                        gazetteer=GAZETTEER, registry=REGISTRY)
    assert (d.intent, d.resolved_ciks, d.fiscal_years, d.concept) == ("xbrl_fact", (111,), (2019,), "Assets")


def test_legacy_gazetteer_resolve_unchanged():
    assert GAZETTEER.resolve("ACME CORP reported") == [("ACME CORP", 111)]


def test_understanding_agrees_with_legacy_on_clean_query():
    q = "What was ACME CORP's total assets in fiscal year 2019?"
    d = classify_intent(q, gazetteer=GAZETTEER, registry=REGISTRY)
    r = u(q)
    assert r.resolved_ciks == d.resolved_ciks and r.fiscal_years == d.fiscal_years
    assert r.xbrl_concepts == (d.concept,)


# ------------------------------------------------------------------ Gate B regressions

def test_fiscal_year_window_is_configurable_for_the_dense_corpus():
    dense = QueryUnderstandingExtractor(GAZETTEER, REGISTRY, fiscal_year_window=(1993, 2020))
    r = dense.extract("Acme Corp risk factors FY1996")
    assert r.fiscal_years == (1996,) and "fiscal_year_outside_supported_window" not in codes(r)
    f = propose_retrieval_filter(r, fiscal_year_window=(1993, 2020))
    assert (f.status, f.cik, f.fiscal_year) == (SCOPED, 111, 1996)
    # default (XBRL) window behavior is unchanged
    assert propose_retrieval_filter(u("Acme Corp risk factors FY1996")).status == UNSUPPORTED_YEAR


@pytest.mark.parametrize("text,years", [("FY96", (1996,)), ("FY99", (1999,)), ("FY05", (2005,)), ("FY20", (2020,))])
def test_two_digit_fiscal_years_resolve_within_corpus_range(text, years):
    assert u(f"revenue {text}").fiscal_years == years


def test_unresolvable_two_digit_year_is_not_guessed():
    r = u("revenue FY45")
    assert r.fiscal_years == () and "unresolvable_two_digit_year" in codes(r)
