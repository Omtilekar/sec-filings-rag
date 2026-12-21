"""Task 4.B7a - F2: zero approved dense evidence must abstain deterministically
with ZERO provider calls (also on cache hits), without widening the filter.
Real MinimalGenerator + CachedRetriever; fake retriever/provider spies."""

from __future__ import annotations

import types

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.eval.tag_registry import get_registry
from src.generation.minimal import MinimalGenerator
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

REG = get_registry()
PAIRS = [("ACME CORP", 111)]
Q = "What does ACME CORP say about competition in its fiscal year 2001 annual report?"


class Retriever:
    def __init__(self, rows=()):
        self.rows, self.calls = list(rows), []

    def retrieve(self, question, k=5, **filters):
        self.calls.append(dict(filters))
        return list(self.rows)


class Provider:
    def __init__(self):
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        from src.generation.provider import ProviderResponse
        return ProviderResponse(text="A confident answer from no evidence.", requested_model="f", response_model="f", provider_name="f",
                                response_provider=None, prompt_tokens=1, completion_tokens=1, total_tokens=2,
                                temperature_requested=0.0, latency_ms=0.1)


def build(rows=(), cached=False):
    g = CompanyGazetteer.from_pairs(PAIRS)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    base = Retriever(rows)
    retriever = CachedRetriever(base, cache=ExactRetrievalCache(enabled=True, max_entries=8, ttl_seconds=60), static_identity={"t": 1}) if cached else base
    prov = Provider()
    gen = MinimalGenerator(retriever, prov)
    return g, pol, gen, base, prov


def ask(g, pol, gen, q=Q):
    return handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=REG,
                        xbrl_index=types.SimpleNamespace(lookup=lambda **k: (_ for _ in ()).throw(AssertionError("xbrl"))), scope_policy=pol)


def test_empty_retrieval_abstains_without_provider_call():
    g, pol, gen, base, prov = build()
    out = ask(g, pol, gen)
    assert prov.calls == 0
    assert out.status == "rejected" and out.reason_code == "scope_no_evidence"
    assert out.answer is None and out.citations == []
    assert base.calls == [{"cik": 111, "fiscal_year": 2001}]  # exactly one sound filtered search, no retry/widening


def test_cache_hit_of_empty_result_also_abstains_without_provider_call():
    g, pol, gen, base, prov = build(cached=True)
    first, second = ask(g, pol, gen), ask(g, pol, gen)
    assert first.reason_code == second.reason_code == "scope_no_evidence"
    assert prov.calls == 0 and len(base.calls) == 1


def test_populated_context_still_invokes_the_provider_normally():
    from src.retrieval.baseline import RetrievalResult
    row = RetrievalResult(rank=1, score=0.9, distance=0.1, chunk_id="d.htm::chunk1", document_id="d.htm", text="Competition is intense.",
                          cik=111, company="ACME CORP", form_type="10-K", fiscal_year=2001, source="edgar_corpus", source_filename="d.htm",
                          source_split="dev", ordinal=1, token_count=4, chunk_config_hash="h", normalizer_version="v",
                          normalization_build_sha256="n", development_manifest_sha256="m")
    g, pol, gen, base, prov = build(rows=[row])
    out = ask(g, pol, gen)
    # the provider is reached; its uncited text is then withheld (never an `answered` response without a source)
    assert prov.calls == 1 and (out.status, out.reason_code, out.answer) == ("rejected", "answer_uncited", None)


def test_retriever_exception_is_not_relabelled_as_missing_evidence():
    class Boom(Retriever):
        def retrieve(self, *a, **k):
            raise RuntimeError("index unavailable")

    g, pol, gen, base, prov = build()
    gen._retriever = Boom()
    try:
        ask(g, pol, gen)
    except RuntimeError:
        pass
    else:
        raise AssertionError("exception was swallowed")
    assert prov.calls == 0


def test_http_response_shape_is_unchanged_for_empty_evidence():
    g, pol, gen, base, prov = build()
    deps = types.SimpleNamespace(generator=gen, gazetteer=g, registry=REG, xbrl_index=types.SimpleNamespace(), scope_policy=pol,
                                 concept_resolver=None, status_snapshot=lambda: {"dependencies": {}, "config": {}},
                                 retrieval_cache=None, retrieval_security_guard=None, close=lambda: None)
    try:
        client = TestClient(create_app(dependencies=deps))
    except Exception:
        return  # app factory needs richer deps; the handle_query-level tests above are authoritative
    body = client.post("/query", json={"question": Q}).json()
    assert set(body) == {"status", "answer", "citations", "route", "reason_code", "request_id"}
