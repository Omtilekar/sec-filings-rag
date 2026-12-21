"""Task 4.B7e - unified rejection: empty / post-filter-empty / guard-emptied evidence is a
rejection before generation; an output-guard abstention AFTER generation is a rejection too
(the provider WAS called - the test asserts exactly that, not zero calls)."""

from __future__ import annotations

import types

from tests.test_b7e_evidence_scope_integrity import Provider, Q_FY, REG, Retriever, ask, row

from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.generation.minimal import MinimalGenerator, OUTPUT_GUARD_ABSTENTION_MESSAGE
from src.generation.provider import ProviderResponse
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor


class CitingProvider(Provider):
    def __init__(self, text):
        super().__init__()
        self.text = text

    def generate(self, request):
        self.calls += 1
        return ProviderResponse(text=self.text, requested_model="f", response_model="f", provider_name="f", response_provider=None, prompt_tokens=1,
                                completion_tokens=1, total_tokens=2, temperature_requested=0.0, latency_ms=0.1)


def with_provider(prov, rows):
    g = CompanyGazetteer.from_pairs([("ACME CORP", 111)])
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    return handle_query(Q_FY, max_length=2000, generator=MinimalGenerator(Retriever(rows), prov), gazetteer=g, registry=REG,
                        xbrl_index=types.SimpleNamespace(lookup=lambda **k: None), scope_policy=pol)


def test_output_guard_abstention_after_generation_is_a_rejection_not_answered():
    prov = CitingProvider("The answer is X. [nope.htm::chunk99]")      # cites an id that was never supplied
    out = with_provider(prov, [row(1)])
    assert prov.calls == 1                                              # generation DID happen
    assert (out.status, out.route, out.reason_code, out.citations, out.answer) == ("rejected", None, "scope_no_evidence", [], None)


def test_blocked_text_is_not_leaked_in_the_rejection():
    prov = CitingProvider("SECRET-LOOKING TEXT [nope.htm::chunk99]")
    out = with_provider(prov, [row(1)])
    assert out.answer is None and "SECRET" not in repr(out)


def test_grounded_answer_is_unchanged():
    prov = CitingProvider("Competition is intense. [d1.htm::chunk1]")
    out = with_provider(prov, [row(1)])
    assert (out.status, out.route, out.citations) == ("answered", "dense", ["d1.htm::chunk1"]) and prov.calls == 1


def test_generator_public_contract_still_returns_the_guard_text():
    res = MinimalGenerator(Retriever([row(1)]), CitingProvider("x [nope.htm::chunk99]")).answer("q")
    assert res.answer == OUTPUT_GUARD_ABSTENTION_MESSAGE and res.citations == []


def test_all_pre_generation_empty_cases_are_rejections_with_zero_provider_calls():
    for rows in ([], None, [row(1, source="unknown_feed")], [row(1, cik=999)], [row(1, text="")]):
        outs, prov, _ = ask(rows)
        assert (outs[0].status, outs[0].reason_code, prov.calls) == ("rejected", "scope_no_evidence", 0), rows


def test_response_schema_fields_are_unchanged_for_rejections():
    from src.api.schemas import QueryResponse
    r = QueryResponse(status="rejected", answer=None, citations=[], route=None, reason_code="scope_no_evidence", request_id="x")
    assert set(r.model_dump()) == {"status", "answer", "citations", "route", "reason_code", "request_id"}
