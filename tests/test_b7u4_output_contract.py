"""B7u4 - prospective output/answer contract for the opt-in `workbench_v1` mode (approved B7u1a decision 7.3).

Keep and reject cases were written BEFORE the policy code. Fakes + in-process TestClient with the real request boundary ENFORCED (this module is not in
BELOW_BOUNDARY_MODULES): every execution goes through a session and a server-minted plan. Valid citation ids prove membership in the supplied in-scope
evidence, NOT factual entailment; no test here claims semantic support. Developer-authored; not independent."""

from __future__ import annotations

import pytest

from tests.conftest import BELOW_BOUNDARY_MODULES
from tests.test_b7u3_execution_request_boundary import Rig
from tests.test_confirmed_query_api import BASIC, SIX_KEYS, Provider, narrative, xbrl

WB = "workbench_v1"
CITE = "[d1.htm::chunk1]"                      # the one in-scope chunk for CIK 111 / FY2019 in Rig's corpus


def run(task=None, *, text=None, mode=WB, facts=None, rig=None):
    rig = rig or Rig(mode, provider=Provider(text), facts=facts).login()
    digest, plan, prep = rig.prepare(task)
    assert prep.json()["status"] == "ready", prep.json()
    r = rig.execute(digest, plan, task)
    assert r.status_code == 200, r.text
    return rig, r.json()


def test_module_is_not_exempted_from_the_request_boundary():
    assert __name__.rsplit(".", 1)[-1] not in BELOW_BOUNDARY_MODULES


# ------------------------------------------------------------------ KEEP: these must stay `answered`
def test_cited_valid_prose_is_answered():
    rig, body = run(text="The registrant describes its workforce. " + CITE)
    assert body["status"] == "answered" and body["outcome_kind"] == "answered" and body["route"] == "dense"
    assert body["citations"] == ["d1.htm::chunk1"] and body["reason_code"] is None
    assert rig.counts()["provider"] == 1 and rig.retr.calls[0][1] == {"cik": 111, "fiscal_year": 2019}


def test_short_numeric_dense_answer_with_a_valid_citation_is_kept():
    _rig, body = run(text="42 " + CITE)
    assert body["status"] == "answered" and body["outcome_kind"] == "answered" and body["answer"].startswith("42")


def test_structured_exact_fact_keeps_accession_unit_and_never_touches_dense():
    rig, body = run(xbrl(), facts={(111, 2019, BASIC): 1.5})
    assert body["status"] == "answered" and body["outcome_kind"] == "answered" and body["route"] == "structured_xbrl"
    assert body["citations"] == ["0000111-20-000001"] and "1.5" in body["answer"] and "USD/shares" in body["answer"]
    assert rig.counts()["dense"] == 0 and rig.counts()["provider"] == 0 and rig.xb.calls == [(111, 2019, BASIC)]


def test_valid_no_evidence_is_an_abstention_without_a_provider_call():
    rig = Rig(WB, provider=Provider("never called")).login()
    rig.retr.corpus.clear()
    _rig, body = run(rig=rig)
    assert body["status"] == "rejected" and body["outcome_kind"] == "no_evidence" and body["reason_code"] == "scope_no_evidence" and body["answer"] is None
    assert rig.counts()["provider"] == 0


def test_structured_fact_not_found_stays_no_evidence_with_no_dense_fallback():
    rig, body = run(xbrl(), facts={})
    assert body["status"] == "rejected" and body["outcome_kind"] == "no_evidence" and body["reason_code"] == "scope_no_evidence"
    assert rig.counts()["dense"] == 0 and rig.counts()["provider"] == 0


# ------------------------------------------------------------------ REJECT: never `answered`
@pytest.mark.parametrize("text", ["[[ ]]", "...!?", "\U0001F600", "\U0001F600 \U0001F44D", "?!?!", "— —", "-----", "​﻿⁠", "   ", "[]", "(*)", "• •",
                                  "!!! " + CITE, CITE, CITE + " " + CITE, "\U0001F600 " + CITE])
def test_punctuation_emoji_invisible_or_marker_only_output_is_generation_failed(text):
    rig, body = run(text=text)
    assert body["status"] == "rejected" and body["outcome_kind"] == "generation_failed" and body["reason_code"] == "generation_failed", (text, body)
    assert body["answer"] is None and body["citations"] == [] and rig.counts()["provider"] == 1


@pytest.mark.parametrize("text", ["The registrant describes its workforce.", "42", "The provided filings do not contain enough information to answer.", "I cannot find this in the filing."])
def test_uncited_text_is_an_abstention_never_a_sourced_answer(text):
    rig, body = run(text=text)
    assert body["status"] == "rejected" and body["outcome_kind"] == "abstained" and body["reason_code"] == "answer_uncited"
    assert body["answer"] is None and body["citations"] == [] and rig.counts()["provider"] == 1


@pytest.mark.parametrize("cite,why", [("[d2.htm::chunk2]", "wrong fiscal year"), ("[d4.htm::chunk4]", "wrong company"), ("[nowhere.htm::chunk9]", "unknown id")])
def test_wrong_scope_or_unknown_citations_never_answer(cite, why):
    rig, body = run(text="The registrant describes its workforce. " + cite)
    assert body["status"] == "rejected" and body["answer"] is None and body["citations"] == [] and body["outcome_kind"] == "no_evidence", why
    assert all(f == {"cik": 111, "fiscal_year": 2019} for _q, f in rig.retr.calls)


def test_mixed_valid_and_foreign_citation_fails_the_whole_answer():
    _rig, body = run(text="Workforce. " + CITE + " [d4.htm::chunk4]")
    assert body["status"] == "rejected" and body["citations"] == []


def test_cache_hit_keeps_scope_and_the_contract():
    rig = Rig(WB, provider=Provider("Workforce summary. " + CITE)).login()
    _rig, first = run(rig=rig)
    _rig, second = run(rig=rig)                       # second plan, identical task: served from the retrieval cache
    assert first["status"] == second["status"] == "answered" and second["citations"] == ["d1.htm::chunk1"]
    st = rig.cache.stats()
    assert st["hits"] >= 1 and len(rig.retr.calls) == 1
    _rig, other = run(narrative(fy=2018), rig=rig)    # a different FY is a different scope: new retrieval, never the cached FY2019 rows
    assert rig.retr.calls[-1][1] == {"cik": 111, "fiscal_year": 2018} and other["status"] == "rejected" and other["citations"] == []


def test_any_available_year_stays_window_bounded_and_cited():
    task = narrative(mode="any_available_year", fy=None)
    task["period"] = {"mode": "any_available_year", "fiscal_year": None}
    rig, body = run(task, text="Workforce summary. " + CITE)
    assert body["status"] == "answered" and rig.retr.calls[0][1] == {"cik": 111}


# ------------------------------------------------------------------ COMPATIBILITY: existing modes are unchanged
@pytest.mark.parametrize("text", ["[[ ]]", "...!?", "😀", "Uncited prose.", "42"])
def test_existing_confirmed_mode_semantics_and_response_shape_are_unchanged(text):
    """Characterisation (pinned from the pre-B7u4 behaviour): confirmed_scope_v1 still releases these as `answered` with zero citations, and its response
    still has no `outcome_kind`. The workbench policy is opt-in and must not leak into this mode."""
    _rig, body = run(text=text, mode="confirmed_scope_v1")
    assert "outcome_kind" not in body and SIX_KEYS <= set(body) <= SIX_KEYS | {"accepted_task", "scope_statement"}
    assert body["status"] == "answered" and body["citations"] == [] and body["reason_code"] is None


def test_workbench_response_adds_only_outcome_kind():
    _rig, body = run(text="Workforce summary. " + CITE)
    assert set(body) == SIX_KEYS | {"accepted_task", "scope_statement", "outcome_kind"}
    assert "does not answer the original question" not in body["scope_statement"]       # no source supplied in this run


def test_unsupported_modes_still_rejected_by_the_factory():
    from src.api.app import create_app
    with pytest.raises(ValueError):
        create_app(dependencies=object(), query_contract="workbench_v2")
