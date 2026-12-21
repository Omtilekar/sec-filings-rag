"""Production metadata remains mandatory when a filter dimension is unspecified."""

import pytest
import types

from src.generation.minimal import MinimalGenerator, NO_EVIDENCE_ABSTENTION_MESSAGE
from tests.test_b7e_evidence_scope_integrity import Provider, Retriever, row
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache
from src.api.service import handle_query
from tests.test_b7e_evidence_scope_integrity import REG
from src.api.scope import ScopePolicy
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor


@pytest.mark.parametrize("filters", [{"cik": 111}, {"fiscal_year": 2019}, {}])
@pytest.mark.parametrize("bad", [
    row(1, fy=None), row(1, fy="2019"), row(1, fy=True), row(1, fy=2019.0),
    row(1, fy=0), row(1, fy=-1), row(1, cik=None), row(1, cik=0),
    row(1, cik="111"), row(1, cik=True), row(1, form_type="10-Q"),
    row(1, form_type="10-K/A"), row(1, form_type=None),
])
def test_invalid_metadata_rejected_on_cache_miss_and_hit(filters, bad):
    base, provider = Retriever([bad]), Provider()
    cached = CachedRetriever(base, cache=ExactRetrievalCache(), static_identity={"fixture": "b7i"})
    generator = MinimalGenerator(cached, provider)
    for _ in range(2):
        result = generator.answer("ACME CORP history", retrieval_filters=filters)
        assert result.answer == NO_EVIDENCE_ABSTENTION_MESSAGE and result.citations == []
    assert len(base.calls) == 1 and provider.calls == 0


def test_cik_only_scope_keeps_valid_evidence_from_multiple_years():
    provider = Provider()
    generator = MinimalGenerator(Retriever([row(1, fy=1999), row(2, fy=2020)]), provider)
    generator.answer("ACME CORP history", retrieval_filters={"cik": 111})
    assert set(provider.seen[0]) == {"d1.htm::chunk1", "d2.htm::chunk2"}


@pytest.mark.parametrize("field,bad", [("cik", 222), ("fiscal_year", 2018), ("tag", "Liabilities"), ("cik", 111.0)])
def test_structured_result_cannot_substitute_a_different_tuple(field, bad):
    from src.sql.xbrl_lookup import XbrlLookupResult
    gazetteer = CompanyGazetteer({"ACME CORP": 111})
    policy = ScopePolicy(QueryUnderstandingExtractor(gazetteer, REG), filtering_supported=True)
    base, provider = Retriever([row(1)]), Provider()
    fields = dict(outcome="found", cik=111, fiscal_year=2019, tag="Assets", value=1, unit="USD",
                  adsh="0000000111-20-000001", company="ACME CORP", candidate_count=1)
    fields[field] = bad
    index = types.SimpleNamespace(lookup=lambda **kw: XbrlLookupResult(**fields))
    outcome = handle_query("ACME CORP total assets FY2019", max_length=2000,
                           generator=MinimalGenerator(base, provider), gazetteer=gazetteer,
                           registry=REG, xbrl_index=index, scope_policy=policy)
    assert outcome.status == "rejected" and not outcome.citations
    assert not base.calls and provider.calls == 0
