"""Group 3 Task 3.2 (Gate B) - live metadata-filter routing, fully portable.

Real stack under test: ScopePolicy -> handle_query -> MinimalGenerator ->
CachedRetriever -> ProductionDenseRetriever (+ real build_predicate), with
a fake encoder/search/provider. No Qwen/BGE load, LanceDB, network,
OpenRouter, AWS or protected TEST."""

from __future__ import annotations

import types
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.scope import (
    DENSE_CORPUS_FISCAL_YEAR_WINDOW, ACTION_FILTER, ACTION_PASSTHROUGH, ACTION_REFUSE, REASON_COMPANY_AMBIGUOUS, REASON_COMPANY_REQUIRED,
    REASON_FORM_UNSUPPORTED, REASON_MULTI_VALUE, REASON_YEAR_UNSUPPORTED, ScopePolicy,
)
from src.config import Settings
from src.embeddings.model_registry import QWEN3_EMBEDDING
from src.generation.minimal import MinimalGenerator
from src.generation.provider import GenerationRequest, ProviderResponse
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache, build_retrieval_cache_key
from src.retrieval.production import ProductionDenseRetriever, build_production_cache_identity, load_production_contract
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

CHUNK_HASH = "ba99e2f7861c48bc66b1c3078341fa2305f9d3888df9a4d0ce03b91b58e32b06"
APPLE, MSFT = 320193, 789019


@dataclass(frozen=True)
class _Spec:
    label: str
    enabled: bool = True


REGISTRY = types.SimpleNamespace(tags={"Assets": _Spec("Total assets")}, supported_tags=lambda: ["Assets"])
GAZETTEER = CompanyGazetteer({
    "APPLE INC.": APPLE, "MICROSOFT CORP": MSFT, "TWIN CO": 400, "Twin Co": 401,
})
EXTRACTOR = QueryUnderstandingExtractor(GAZETTEER, REGISTRY, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW)


def _policy(**kw):
    return ScopePolicy(EXTRACTOR, filtering_supported=True, **kw)


# ------------------------------------------------------------ policy table

@pytest.mark.parametrize("question,action,filters,reason", [
    ("Summarize risk factors for Apple Inc. in FY2020", ACTION_FILTER, {"cik": APPLE, "fiscal_year": 2020}, None),
    ("Summarize risk factors for Apple Inc.", ACTION_FILTER, {"cik": APPLE}, None),
    # bare / filing / calendar years are never promoted to a fiscal-year filter. B7b showed that the former
    # CIK-only fallback for them could return other fiscal years' evidence for a period-specific question, so
    # B7c refuses them (policy reversal, deliberate): scope_fiscal_year_unsupported, before any backend.
    ("What did Apple Inc. say about competition in 2019?", ACTION_REFUSE, {}, REASON_YEAR_UNSUPPORTED),
    ("Apple Inc. 10-K filed in 2020 competition", ACTION_REFUSE, {}, REASON_YEAR_UNSUPPORTED),
    ("Apple Inc. fiscal year ended September 26, 2020 liquidity", ACTION_REFUSE, {}, REASON_YEAR_UNSUPPORTED),
    ("Describe the business of Apple Inc. per its 10-K", ACTION_FILTER, {"cik": APPLE}, None),
    ("Compare Apple Inc. and Microsoft Corp risk factors", ACTION_REFUSE, {}, REASON_MULTI_VALUE),
    ("Apple Inc. risk factors FY2018 vs FY2019", ACTION_REFUSE, {}, REASON_MULTI_VALUE),
    ("Apple Inc. risk factors FY2017-FY2019", ACTION_REFUSE, {}, REASON_MULTI_VALUE),
    ("Twin Co risk factors FY2019", ACTION_REFUSE, {}, REASON_COMPANY_AMBIGUOUS),
    ("risk factors for CIK 99999999", ACTION_REFUSE, {}, REASON_COMPANY_AMBIGUOUS),
    ("Apple Inc. risk factors FY1996", ACTION_FILTER, {"cik": APPLE, "fiscal_year": 1996}, None),
    ("Apple Inc. risk factors FY1990", ACTION_REFUSE, {}, REASON_YEAR_UNSUPPORTED),
    ("Apple Inc. risk factors FY2023", ACTION_REFUSE, {}, REASON_YEAR_UNSUPPORTED),
    ("Apple Inc. quarterly results in its 10-Q", ACTION_REFUSE, {}, REASON_FORM_UNSUPPORTED),
    ("Apple Inc. 10-K/A amendment", ACTION_REFUSE, {}, REASON_FORM_UNSUPPORTED),
    ("Apple Inc. 10-KT transition report", ACTION_REFUSE, {}, REASON_FORM_UNSUPPORTED),
    ("What are common cybersecurity risk factors?", ACTION_REFUSE, {}, REASON_COMPANY_REQUIRED),
    ("Which risks were disclosed in FY2019?", ACTION_REFUSE, {}, REASON_COMPANY_REQUIRED),  # year-only
    ("Tell me about Umbrella Corporation", ACTION_REFUSE, {}, REASON_COMPANY_REQUIRED),  # unknown company
])
def test_scope_policy_table(question, action, filters, reason):
    d = _policy().decide(question)
    assert (d.action, d.filters, d.reason_code) == (action, filters, reason)


def test_opt_in_unscoped_allows_pass_through_but_never_for_ambiguity():
    p = _policy(allow_unscoped=True)
    assert p.decide("common cybersecurity risk factors").action == ACTION_PASSTHROUGH
    assert p.decide("risk factors FY2019").filters == {"fiscal_year": 2019}
    assert p.decide("Twin Co risk factors").action == ACTION_REFUSE
    assert p.decide("Compare Apple Inc. and Microsoft Corp").action == ACTION_REFUSE
    assert p.decide("Apple Inc. FY2023").action == ACTION_REFUSE


def test_dev_mode_policy_is_explicit_passthrough():
    d = ScopePolicy(None, filtering_supported=False).decide("anything at all")
    assert d.action == ACTION_PASSTHROUGH and d.filters == {}


def test_filtering_policy_requires_extractor():
    with pytest.raises(ValueError):
        ScopePolicy(None, filtering_supported=True)


def test_injection_text_cannot_become_predicate_fragment():
    d = _policy().decide("Apple Inc.'; DROP TABLE chunks; -- cik = 5 OR 1=1 FY2020")
    # B7g: the ';' now reads as a coordinator followed by an unknown word (DROP...), so the request is refused outright - stronger than
    # before; the invariant under test (no text ever becomes part of a predicate) is kept for any accepted decision.
    assert d.action == ACTION_REFUSE or d.filters == {"cik": APPLE, "fiscal_year": 2020}
    assert all(type(v) is int for v in d.filters.values())
    assert _policy().decide("CIK 1 OR 1=1; --").action == ACTION_REFUSE


# ------------------------------------------------------------ live stack

def _row(i, cik, fy):
    return {
        "chunk_schema_version": 2, "chunk_uid": f"{i:064x}", "chunk_local_id": f"chunk{i:06d}",
        "document_id": f"{cik}_{fy}.txt", "accession": None, "cik": cik, "company": None,
        "form_type": "10-K", "fiscal_year": fy, "section_id": None, "section_title": None,
        "ordinal": i, "char_start": 0, "char_end": 9, "content_type": "prose", "source": "edgar_corpus",
        "text": f"Risk text {i}.", "token_count": 8, "chunk_config_hash": CHUNK_HASH,
    }


class _Search:
    def __init__(self):
        self.calls = []
        self.empty = False

    def __call__(self, where):
        self.calls.append(where)
        if where is None:
            raise AssertionError("unscoped exact scan must not run")
        rows = [] if self.empty else [_row(1, APPLE, 2020)]
        if not rows:
            return pa.table({**{k: [] for k in _row(0, 0, 0)}, "_distance": []})
        data = {k: [r[k] for r in rows] for k in rows[0]}
        data["_distance"] = [0.1]
        return pa.table(data)


class _Provider:
    def __init__(self):
        self.calls = 0

    def generate(self, request: GenerationRequest) -> ProviderResponse:
        self.calls += 1
        return ProviderResponse(
            text="Risks exist. [320193_2020.txt::chunk000001]", requested_model="fake", response_model="fake",
            provider_name="fake", response_provider=None, prompt_tokens=1, completion_tokens=1, total_tokens=2,
            temperature_requested=request.temperature, latency_ms=1.0)


def _stack(*, cache=True, allow_unscoped=False, identity=None):
    search = _Search()
    base = ProductionDenseRetriever(
        QWEN3_EMBEDDING, model=object(), table=object(),
        encode_fn=lambda spec, model, texts, batch_size: np.stack([np.eye(1, 1024, 0, dtype=np.float32)[0]] * len(texts)),
        search_fn=lambda table, vec, limit, expected_dimension: search(None),
        filtered_search_fn=lambda table, vec, limit, where, expected_dimension: search(where),
    )
    store = ExactRetrievalCache(enabled=True, max_entries=16, ttl_seconds=60)
    identity = identity or build_production_cache_identity(load_production_contract(), schema_version="v1",
                                                           row_count=10_487_096)
    retriever = CachedRetriever(base, cache=store, static_identity=identity) if cache else base
    provider = _Provider()
    generator = MinimalGenerator(retriever, provider)
    deps = types.SimpleNamespace(
        generator=generator, gazetteer=GAZETTEER, registry=REGISTRY,
        xbrl_index=types.SimpleNamespace(lookup=lambda **kw: types.SimpleNamespace(outcome="not_found")),
        scope_policy=_policy(allow_unscoped=allow_unscoped),
        status_snapshot=lambda: {"dependencies": {}, "config": {"metadata_scope_routing": "enabled"}},
    )
    return deps, search, provider, store


def _settings():
    return Settings(
        app_env="test", repo_root=None, storage_root=None, embedding_model="x", device="cpu",
        generation_provider="fake", generation_model="fake", log_level="INFO", sec_user_agent=None,
        input_guard_max_length=2000, retrieval_cache_enabled=True, retrieval_cache_max_entries=16,
        retrieval_cache_ttl_seconds=60, retrieval_cache_schema_version="v1",
    )


def _post(deps, question):
    with TestClient(create_app(dependencies=deps, settings=_settings(), request_id_factory=lambda: "r")) as c:
        return c.post("/query", json={"question": question}).json()


def test_live_route_applies_exact_predicate_to_search():
    deps, search, provider, _ = _stack()
    body = _post(deps, "Summarize risk factors for Apple Inc. in FY2020")
    assert body["status"] == "answered" and body["route"] == "dense"
    assert search.calls == ["cik = 320193 AND fiscal_year = 2020"]
    assert body["citations"] == ["320193_2020.txt::chunk000001"]  # null company / provenance unchanged


def test_live_cik_only_predicate():
    deps, search, _, _ = _stack()
    _post(deps, "Summarize risk factors for Apple Inc.")
    assert search.calls == ["cik = 320193"]


@pytest.mark.parametrize("question,code", [
    ("Compare Apple Inc. and Microsoft Corp risk factors", REASON_MULTI_VALUE),
    ("Twin Co risk factors", REASON_COMPANY_AMBIGUOUS),
    ("Apple Inc. risk factors FY2025", REASON_YEAR_UNSUPPORTED),
    ("Apple Inc. 10-Q", REASON_FORM_UNSUPPORTED),
    ("What are typical risk factors?", REASON_COMPANY_REQUIRED),
])
def test_refusals_never_search_or_call_provider(question, code):
    deps, search, provider, _ = _stack()
    body = _post(deps, question)
    assert body["status"] == "rejected" and body["reason_code"] == code
    assert body["answer"] is None and body["citations"] == [] and body["route"] is None
    assert search.calls == [] and provider.calls == 0


def test_set_of_response_keys_unchanged():
    deps, *_ = _stack()
    assert set(_post(deps, "risks?")) == {"status", "answer", "citations", "route", "reason_code", "request_id"}


def test_xbrl_question_still_uses_structured_route_without_retrieval():
    deps, search, provider, _ = _stack()
    result = types.SimpleNamespace(
        outcome="found", company="APPLE INC.", cik=APPLE, fiscal_year=2020, value=1, unit="USD",
        adsh="0000320193-20-000096", tag="Assets", provenance_ok=True)
    deps.xbrl_index = types.SimpleNamespace(lookup=lambda **kw: result)
    import src.api.service as service
    orig = service.check_structured_numeric_output
    service.check_structured_numeric_output = lambda r: types.SimpleNamespace(allowed=True)
    try:
        body = _post(deps, "What was Apple Inc. total assets in fiscal year 2020?")
    finally:
        service.check_structured_numeric_output = orig
    assert body["route"] == "structured_xbrl" and search.calls == [] and provider.calls == 0


def test_no_results_after_sound_filter_does_not_retry_unfiltered():
    deps, search, provider, _ = _stack(cache=False)
    search.empty = True
    body = _post(deps, "risk factors for Apple Inc.")
    assert search.calls == ["cik = 320193"]  # exactly one scoped search, no unfiltered retry
    # B7a: empty evidence is a deterministic abstention - formerly "answered" with the provider called on empty context
    assert body["status"] == "rejected" and body["reason_code"] == "scope_no_evidence" and body["citations"] == []
    assert provider.calls == 0


def test_allow_unscoped_setting_defaults_to_refuse():
    assert _settings().allow_unscoped_dense_search is False


# ------------------------------------------------------------ cache safety

def test_cache_never_crosses_filters_and_guards_still_run_on_hit():
    deps, search, provider, store = _stack()
    q = "Summarize risk factors for Apple Inc."
    _post(deps, q)                       # cik only: miss
    _post(deps, q)                       # same: hit, no new search
    assert len(search.calls) == 1 and store.stats()["hits"] == 1
    assert provider.calls == 2           # generation (and guards around it) still ran on the hit
    _post(deps, "Summarize risk factors for Apple Inc. FY2020")  # same entity, extra year: new key
    _post(deps, "Summarize risk factors for Microsoft Corp")
    assert len(search.calls) == 3


def test_cache_keys_differ_by_filter_and_index_identity():
    ident = build_production_cache_identity(load_production_contract(), schema_version="v1", row_count=10_487_096)
    base = dict(static_identity=ident, canonical_query="q", k=5)
    keys = {
        build_retrieval_cache_key(**base, metadata_filters={}),
        build_retrieval_cache_key(**base, metadata_filters={"cik": 1}),
        build_retrieval_cache_key(**base, metadata_filters={"cik": 2}),
        build_retrieval_cache_key(**base, metadata_filters={"cik": 1, "fiscal_year": 2019}),
        build_retrieval_cache_key(**base, metadata_filters={"cik": 1, "fiscal_year": 2020}),
        build_retrieval_cache_key(**{**base, "static_identity": {**ident, "cache_schema_version": "v2"}},
                                  metadata_filters={"cik": 1}),
        build_retrieval_cache_key(**{**base, "static_identity": {**ident, "retriever_kind": "dev"}},
                                  metadata_filters={"cik": 1}),
    }
    assert len(keys) == 7


# ------------------------------------------------------------ dev / legacy

def test_dev_passthrough_never_passes_filters_to_unfilterable_retriever():
    calls = []

    class _DevRetriever:
        def retrieve(self, question, k=5):   # no cik/fiscal_year support, like BaselineRetriever
            calls.append(question)
            return []

    deps, *_ = _stack()
    deps.generator = MinimalGenerator(_DevRetriever(), _Provider())
    deps.scope_policy = ScopePolicy(None, filtering_supported=False)
    body = _post(deps, "Summarize risk factors for Apple Inc. in FY2020")
    # the unfiltered dev retriever was called (no filters passed); it returns nothing, so B7a abstains
    assert calls and body["reason_code"] == "scope_no_evidence"


def test_legacy_deps_without_policy_keep_old_behavior():
    deps, search, *_ = _stack()
    del deps.scope_policy
    deps.generator = types.SimpleNamespace(
        answer=lambda q: types.SimpleNamespace(answer="ok", citations=[]))
    assert _post(deps, "risk factors please")["status"] == "answered"


def test_status_snapshot_passthrough_and_health_unchanged():
    deps, *_ = _stack()
    with TestClient(create_app(dependencies=deps, settings=_settings())) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/status").json()["config"]["metadata_scope_routing"] == "enabled"
