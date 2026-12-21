"""Task 4.B7c - when retrieval returns candidates but the retrieval-security /
context guard approves NONE, the scoped dense route must reject with
scope_no_evidence: no provider call, no citation, fresh AND cached paths."""

from __future__ import annotations

import types

from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.eval.tag_registry import get_registry
from src.generation.minimal import MinimalGenerator
from src.generation.provider import ProviderResponse
from src.retrieval.baseline import RetrievalResult
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

REG = get_registry()
Q = "What does ACME CORP say about competition in fiscal year 2019?"


def row(i, *, source="edgar_corpus", text="Competition is intense."):
    return RetrievalResult(rank=i, score=0.9, distance=0.1, chunk_id=f"d{i}.htm::chunk{i}", document_id=f"d{i}.htm", text=text, cik=111, company="ACME",
                           form_type="10-K", fiscal_year=2019, source=source, source_filename="d.htm", source_split="dev", ordinal=i, token_count=4,
                           chunk_config_hash="h", normalizer_version="v", normalization_build_sha256="n", development_manifest_sha256="m")


class Retriever:
    def __init__(self, rows):
        self.rows, self.calls = rows, 0

    def retrieve(self, q, k=5, **f):
        self.calls += 1
        return list(self.rows)


class Provider:
    calls = 0

    def generate(self, request):
        self.calls += 1
        return ProviderResponse(text="Answer. [d2.htm::chunk2]", requested_model="f", response_model="f", provider_name="f", response_provider=None,
                                prompt_tokens=1, completion_tokens=1, total_tokens=2, temperature_requested=0.0, latency_ms=0.1)


def ask(rows, *, cached=False, repeat=1):
    g = CompanyGazetteer.from_pairs([("ACME CORP", 111)])
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    base, prov = Retriever(rows), Provider()
    retr = CachedRetriever(base, cache=ExactRetrievalCache(enabled=True, max_entries=4, ttl_seconds=60), static_identity={"i": 1}) if cached else base
    outs = [handle_query(Q, max_length=2000, generator=MinimalGenerator(retr, prov), gazetteer=g, registry=REG,
                         xbrl_index=types.SimpleNamespace(lookup=lambda **k: None), scope_policy=pol) for _ in range(repeat)]
    return outs, prov, base


def test_all_candidates_blocked_by_retrieval_guard_is_rejected_without_provider():
    outs, prov, base = ask([row(1, source="unknown_feed"), row(2, source="")])
    o = outs[0]
    assert (o.status, o.reason_code, o.answer, o.citations, o.route) == ("rejected", "scope_no_evidence", None, [], None)
    assert prov.calls == 0 and base.calls == 1


def test_cached_all_blocked_candidates_are_also_rejected_without_provider():
    outs, prov, base = ask([row(1, source="unknown_feed")], cached=True, repeat=2)
    assert [o.reason_code for o in outs] == ["scope_no_evidence"] * 2 and prov.calls == 0 and base.calls == 1


def test_context_guard_rejection_of_every_candidate_is_rejected_without_provider():
    bad = row(1, text="")
    outs, prov, _ = ask([bad])
    assert outs[0].status == "rejected" and prov.calls == 0


def test_partial_surviving_evidence_still_flows_through_the_guards_to_the_provider():
    outs, prov, _ = ask([row(1, source="unknown_feed"), row(2)])
    assert outs[0].status == "answered" and outs[0].route == "dense" and prov.calls == 1 and outs[0].citations == ["d2.htm::chunk2"]


def test_empty_retrieval_and_populated_retrieval_behaviour_unchanged():
    outs, prov, _ = ask([])
    assert outs[0].reason_code == "scope_no_evidence" and prov.calls == 0
    outs, prov, _ = ask([row(2)])
    assert outs[0].status == "answered" and prov.calls == 1


def test_retriever_exception_is_not_relabelled_as_missing_evidence():
    class Boom:
        def retrieve(self, *a, **k):
            raise RuntimeError("index unavailable")

    g = CompanyGazetteer.from_pairs([("ACME CORP", 111)])
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    prov = Provider()
    try:
        handle_query(Q, max_length=2000, generator=MinimalGenerator(Boom(), prov), gazetteer=g, registry=REG,
                     xbrl_index=types.SimpleNamespace(lookup=lambda **k: None), scope_policy=pol)
    except RuntimeError:
        pass
    else:
        raise AssertionError("exception swallowed")
    assert prov.calls == 0


def test_generator_level_public_contract_is_unchanged_for_security_blocked_context():
    from src.generation.minimal import CONTEXT_GUARD_ABSTENTION_MESSAGE
    res = MinimalGenerator(Retriever([row(1, source="unknown_feed")]), Provider()).answer("q")
    assert res.answer == CONTEXT_GUARD_ABSTENTION_MESSAGE and res.citations == []
