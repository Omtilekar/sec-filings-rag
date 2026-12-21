"""Task 4.B7e - returned evidence must satisfy the approved metadata predicate (cik / fiscal_year)
BEFORE context assembly, generation, citations. Malicious / buggy retriever fakes; real
MinimalGenerator, guards and cache. The provider is a spy that records the context it sees."""

from __future__ import annotations

import re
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
Q_FY = "What does ACME CORP say about competition in fiscal year 2019?"
Q_C = "What does ACME CORP say about competition?"


def row(i, *, cik=111, fy=2019, **kw):
    base = dict(rank=i, score=0.9, distance=0.1, chunk_id=f"d{i}.htm::chunk{i}", document_id=f"d{i}.htm", text=f"Evidence number {i}.", cik=cik, company="ACME",
                form_type="10-K", fiscal_year=fy, source="edgar_corpus", source_filename="d.htm", source_split="dev", ordinal=i, token_count=4,
                chunk_config_hash="h", normalizer_version="v", normalization_build_sha256="n", development_manifest_sha256="m")
    base.update(kw)
    return RetrievalResult(**base)


class Retriever:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def retrieve(self, q, k=5, **f):
        self.calls.append(dict(f))
        return None if self.rows is None else list(self.rows)


class Provider:
    def __init__(self):
        self.calls, self.seen = 0, []

    def generate(self, request):
        self.calls += 1
        ids = re.findall(r"[\w.\-]+::chunk\d+", request.user_prompt)
        self.seen.append(ids)
        return ProviderResponse(text="Answer. " + (f"[{ids[0]}]" if ids else ""), requested_model="f", response_model="f", provider_name="f", response_provider=None,
                                prompt_tokens=1, completion_tokens=1, total_tokens=2, temperature_requested=0.0, latency_ms=0.1)


def ask(rows, *, q=Q_FY, cached=False, repeat=1):
    g = CompanyGazetteer.from_pairs([("ACME CORP", 111)])
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    base, prov = Retriever(rows), Provider()
    r = CachedRetriever(base, cache=ExactRetrievalCache(enabled=True, max_entries=4, ttl_seconds=60), static_identity={"i": 1}) if cached else base
    outs = [handle_query(q, max_length=2000, generator=MinimalGenerator(r, prov), gazetteer=g, registry=REG,
                         xbrl_index=types.SimpleNamespace(lookup=lambda **k: None), scope_policy=pol) for _ in range(repeat)]
    return outs, prov, base


def test_wrong_cik_rows_never_reach_the_provider_or_citations():
    outs, prov, _ = ask([row(1, cik=999), row(2, cik=999)])
    assert (outs[0].status, outs[0].reason_code, outs[0].citations) == ("rejected", "scope_no_evidence", []) and prov.calls == 0


def test_wrong_fiscal_year_rows_never_reach_the_provider_or_citations():
    outs, prov, _ = ask([row(1, fy=2005), row(2, fy=2005)])
    assert outs[0].status == "rejected" and prov.calls == 0 and outs[0].citations == []


def test_mixed_good_and_bad_rows_only_approved_rows_reach_the_provider():
    outs, prov, _ = ask([row(1, cik=999), row(2), row(3, fy=2001), row(4)])
    assert outs[0].status == "answered" and prov.calls == 1
    assert set(prov.seen[0]) == {"d2.htm::chunk2", "d4.htm::chunk4"}
    assert all(c in prov.seen[0] for c in outs[0].citations) and outs[0].citations == ["d2.htm::chunk2"]


def test_missing_or_malformed_scope_metadata_is_excluded_fail_closed():
    bad_rows = [row(1, cik=None), row(2, cik="111"), row(3, fy=None), row(4, fy="2019"), row(5, cik=True), row(6, fy=2019.0)]
    outs, prov, _ = ask(bad_rows)
    assert outs[0].status == "rejected" and prov.calls == 0


def test_cik_only_scope_does_not_require_a_fiscal_year_but_still_checks_cik():
    outs, prov, base = ask([row(1, fy=2001), row(2, fy=2005), row(3, cik=999)], q=Q_C)
    assert base.calls == [{"cik": 111}] and outs[0].status == "answered"
    assert set(prov.seen[0]) == {"d1.htm::chunk1", "d2.htm::chunk2"}


def test_cached_results_are_revalidated_on_every_hit():
    outs, prov, base = ask([row(1, cik=999), row(2)], cached=True, repeat=3)
    assert len(base.calls) == 1 and prov.calls == 3
    assert all(set(s) == {"d2.htm::chunk2"} for s in prov.seen) and all(o.status == "answered" for o in outs)


def test_cached_all_bad_rows_stay_rejected_without_provider():
    outs, prov, base = ask([row(1, cik=999)], cached=True, repeat=2)
    assert [o.reason_code for o in outs] == ["scope_no_evidence"] * 2 and prov.calls == 0 and len(base.calls) == 1


def test_no_unfiltered_retry_after_rejecting_all_rows():
    outs, prov, base = ask([row(1, cik=999)])
    assert len(base.calls) == 1 and base.calls[0] == {"cik": 111, "fiscal_year": 2019}


def test_unscoped_generator_calls_are_not_validated_against_a_predicate():
    prov = Provider()
    res = MinimalGenerator(Retriever([row(1, cik=999)]), prov).answer("anything")
    assert prov.calls == 1 and res.citations == ["d1.htm::chunk1"]
