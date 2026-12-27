"""Task 5.1w - query cleanup, in-filter BM25, the scoped lexical wrapper and v2 scoring (portable, no index/model)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from src.eval import scoring_5_1w as v2
from src.retrieval.lexical import bm25_scores, rank_order, rrf_order, tokenize
from src.retrieval.query_scope import company_name_variants, scope_cleaned_query
from src.retrieval.scoped_lexical import InFilterLexicalRetriever

# ------------------------------------------------------------------ query cleanup

NAVIGATORS = company_name_variants(["NAVIGATORS GROUP INC"])


def test_name_variants_strip_legal_suffix_and_keep_distinctive_first_token():
    assert NAVIGATORS == ["navigators group inc", "navigators group", "navigators"]
    assert "first" not in company_name_variants(["FIRST BANCORP"])          # generic single token never stands alone


def test_cleanup_removes_only_filter_redundant_scope_tokens():
    q = "According to Navigators Group Inc's fiscal 2015 Form 10-K, how many full-time employees did it report for December 31, 2015?"
    assert scope_cleaned_query(q, company_name_keys=NAVIGATORS, cik_filtered=True, fiscal_year_filtered=True) == \
        "how many full-time employees did it report for December 31, 2015?"


def test_cleanup_is_identity_without_filters_and_falls_back_when_too_little_remains():
    q = "What did Navigators Group Inc report in fiscal 2015?"
    assert scope_cleaned_query(q, company_name_keys=NAVIGATORS, cik_filtered=False, fiscal_year_filtered=False) == q
    short = "Navigators Group Inc fiscal 2015 10-K"
    assert scope_cleaned_query(short, company_name_keys=NAVIGATORS, cik_filtered=True, fiscal_year_filtered=True) == short


def test_cleanup_does_not_remove_another_companys_name():
    q = "What did Navigators Group Inc say about ZEBRA INC in fiscal 2015?"
    out = scope_cleaned_query(q, company_name_keys=NAVIGATORS, cik_filtered=True, fiscal_year_filtered=True)
    assert "ZEBRA INC" in out and "Navigators" not in out


# ------------------------------------------------------------------ BM25 / RRF

def test_bm25_prefers_term_matches_and_is_deterministic():
    texts = ["auditor opinion on the financial statements", "As of December 31, 2015 we had 675 full-time employees",
             "signature page"]
    s = bm25_scores("how many full-time employees", texts)
    assert rank_order(s)[0] == 1 and s == bm25_scores("how many full-time employees", texts)
    assert tokenize("Employees") == ["employee"]


def test_rrf_order_fuses_and_breaks_ties_by_first_ranking():
    # 0 and 2 both score 1/61 + 1/63 (> 1's 2/62); their tie keeps the first ranking's order
    assert rrf_order([0, 1, 2], [2, 1, 0]) == [0, 2, 1]
    assert rrf_order([0, 1, 2], [1, 0, 2]) == [0, 1, 2]


# ------------------------------------------------------------------ wrapper

@dataclass(frozen=True)
class _R:
    rank: int
    chunk_uid: str
    text: str
    cik: int
    fiscal_year: int


class _Base:
    def __init__(self, rows):
        self.rows, self.calls = rows, []
        self._spec = "spec"

    def retrieve(self, question, k=5, *, cik=None, fiscal_year=None):
        self.calls.append((question, k, cik, fiscal_year))
        return [replace(r, rank=i) for i, r in enumerate(self.rows[:k], 1)]


ROWS = [_R(1, "audit", "report of independent auditors navigators group", 7, 2015),
        _R(2, "sig", "signatures navigators group inc", 7, 2015),
        _R(3, "emp", "as of december 31, 2015 we had 675 full-time employees", 7, 2015)]


def test_wrapper_reranks_full_slice_lexically_on_cleaned_query():
    base = _Base(ROWS)
    w = InFilterLexicalRetriever(base, names_for_cik=lambda cik: ["NAVIGATORS GROUP INC"])
    out = w.retrieve("According to Navigators Group Inc's fiscal 2015 Form 10-K, how many full-time employees?", 2, cik=7, fiscal_year=2015)
    assert [r.chunk_uid for r in out] == ["emp", "audit"] and [r.rank for r in out] == [1, 2]
    q, k, cik, fy = base.calls[0]
    assert (k, cik, fy) == (4096, 7, 2015) and "Navigators" not in q
    assert w._spec == "spec"                                     # attributes delegate to the wrapped retriever


def test_wrapper_passes_through_unfiltered_and_cik_only_requests():
    base = _Base(ROWS)
    w = InFilterLexicalRetriever(base, names_for_cik=lambda cik: [])
    w.retrieve("anything", 2, cik=7)
    w.retrieve("anything", 2)
    assert base.calls == [("anything", 2, 7, None), ("anything", 2, None, None)]


def test_rerank_mode_keeps_the_bm25_half_and_fills_the_rest_by_score():
    rows = [_R(i, f"c{i}", "employees " * (7 - i) if i < 4 else "unrelated words", 7, 2015) for i in range(1, 7)]
    seen = []

    def rerank(query, texts):
        seen.extend(texts)
        return [10.0 if t == "unrelated words" else 0.0 for t in texts]
    plain = InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: [])
    mixed = InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: [], rerank=rerank)
    ask = ("how many employees did it report", 4)
    lexical = [r.chunk_uid for r in plain.retrieve(*ask, cik=7, fiscal_year=2015)]
    out = mixed.retrieve(*ask, cik=7, fiscal_year=2015)
    assert [r.chunk_uid for r in out] == lexical[:2] + ["c4", "c5"] and [r.rank for r in out] == [1, 2, 3, 4]
    assert len(seen) == 4 and mixed.last_ranking == "bm25_rerank"


def test_full_rerank_orders_the_whole_slice_and_bounds_a_large_one(monkeypatch):
    rows = [_R(i, f"c{i}", "employees " * (7 - i) if i < 6 else "answer", 7, 2015) for i in range(1, 7)]
    seen = []

    def rerank(query, texts):
        seen.append(len(texts))
        return [10.0 if t == "answer" else 0.0 for t in texts]
    ask = ("how many employees did it report", 3)
    lexical = [r.chunk_uid for r in InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: []).retrieve(*ask, cik=7, fiscal_year=2015)]
    full = InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: [], rerank=rerank, full_rerank=True)
    out = full.retrieve(*ask, cik=7, fiscal_year=2015)
    assert [r.chunk_uid for r in out] == ["c6", *lexical[:2]] and [r.rank for r in out] == [1, 2, 3]   # ties keep BM25 order
    assert seen == [6] and full.last_ranking == "rerank_full"
    monkeypatch.setattr("src.retrieval.scoped_lexical.FULL_RERANK_LIMIT", 4)
    full.retrieve(*ask, cik=7, fiscal_year=2015)
    assert seen[1] <= 4
    assert InFilterLexicalRetriever(_Base([]), names_for_cik=lambda cik: [], rerank=rerank, full_rerank=True).retrieve(*ask, cik=7, fiscal_year=2015) == []
    with pytest.raises(ValueError):
        InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: [], full_rerank=True)


def test_wrapper_fails_closed_on_out_of_scope_rows():
    bad = _Base([_R(1, "x", "employees", 8, 2015)])
    w = InFilterLexicalRetriever(bad, names_for_cik=lambda cik: [])
    with pytest.raises(RuntimeError):
        w.retrieve("how many employees did it report", 1, cik=7, fiscal_year=2015)


# ------------------------------------------------------------------ v2 passage scoring

ROW = {"question_id": "q", "category": "B_narrative", "question_text": "x", "gold_chunk_ids": ["c1", "c2"],
       "gold_evidence_spans": [
           {"document_id": "d", "char_start": 100, "char_end": 150, "chunk_uid": "c1", "evidence_group_id": "g1"},
           {"document_id": "d", "char_start": 900, "char_end": 950, "chunk_uid": "c2", "evidence_group_id": "g1"}]}


def _res(uid, s, e, doc="d"):
    return SimpleNamespace(chunk_uid=uid, document_id=doc, char_start=s, char_end=e)


def test_v2_alternative_span_satisfies_its_group_and_chunks_are_not_extra_units():
    out = v2.score_passage_v2(ROW, [_res("zz", 0, 50), _res("c2", 880, 1000)])
    assert out["gold_units"] == 1 and out["recall@10"] == 1.0 and out["first_ranks"] == [2] and out["rr"] == 0.5


def test_v2_miss_and_unattached_gold_chunk_is_unscorable():
    assert v2.score_passage_v2(ROW, [_res("zz", 0, 50)])["recall@10"] == 0.0
    bad = {**ROW, "gold_chunk_ids": ["c1", "c9"]}
    assert v2.score_passage_v2(bad, [])["status"] == "UNSCORABLE"


def test_question_pattern_labels():
    emp = {"category": "B_narrative",
           "question_text": "According to X Inc's fiscal 2015 Form 10-K, how many employees did it report for December 31, 2015?"}
    assert v2.question_pattern(emp) == "B_employee_count_template"
    assert v2.question_pattern({"category": "B_narrative", "question_text": "How does X describe Y?"}) == "B_varied_narrative"


# ------------------------------------------------------------------ v2 contract behavior mapping

def _out(status, code):
    return SimpleNamespace(status=status, reason_code=code)


def test_guard_rejections_are_never_mapped_to_clarification():
    for code in ("out_of_scope", "prompt_injection_detected", "advice_request_detected"):
        assert v2.behavior_from_outcome(_out("rejected", code), None, backend_calls=0, corpus_min_year=1993) == "GUARD_REJECTION"


def test_any_backend_call_is_retrieval_permitted():
    assert v2.behavior_from_outcome(_out("rejected", "scope_no_evidence"), None, backend_calls=1, corpus_min_year=1993) == \
        "RETRIEVAL_PERMITTED"


def test_year_reason_mapping():
    pre = SimpleNamespace(fiscal_years=(1990,))
    assert v2.behavior_from_outcome(_out("rejected", "scope_fiscal_year_unsupported"), pre, backend_calls=0, corpus_min_year=1993) == "OUT_OF_CORPUS"
    none = SimpleNamespace(fiscal_years=())
    assert v2.behavior_from_outcome(_out("rejected", "scope_fiscal_year_unsupported"), none, backend_calls=0, corpus_min_year=1993) == \
        "CLARIFICATION_REQUIRED"


def test_unresolved_rows_excluded_from_denominators():
    row = {"question_id": "f", "category": "F_unsupported_operation", "expected_behavior": "GUARD_REJECTION",
           "source_provenance": {"rule": "unsupported tag"}, "label_status": "UNRESOLVED_OWNER_DECISION"}
    s = v2.score_contract_row(row, behavior="RETRIEVAL_PERMITTED", reason_code=None, backend_calls=1, revised=True)
    agg = v2.aggregate_contract([s])
    assert agg["overall"]["behavior_correct"]["denominator"] == 0 and agg["unresolved_rows"][0]["question_id"] == "f"


def test_passages_carry_the_name_the_question_uses():
    @dataclass(frozen=True)
    class Named(_R):
        company: str = "ZQ33, INC."
    rows = [Named(1, "emp", "we had 675 employees", 7, 2015)]
    w = InFilterLexicalRetriever(_Base(rows), names_for_cik=lambda cik: ["ZQ33, INC.", "Tarn Lantern Corp."])
    assert w.retrieve("How many employees did Tarn Lantern Corp. have?", 2, cik=7, fiscal_year=2015)[0].company == "ZQ33, INC. (also named Tarn Lantern Corp.)"
    assert w.retrieve("How many employees did ZQ33 have?", 2, cik=7, fiscal_year=2015)[0].company == "ZQ33, INC."
