"""B7k P0 - mandatory explicit `form`: no implicit 10-K at any authorization entrance (repair-team tests, not independent validation).

Real MinimalGenerator, CachedRetriever, guards and ScopePolicy; spies on XBRL lookup, dense retrieval, cache and provider.
Reproduces B7j witness C-unsupported_typed-0020 (omitted / JSON null form executed as 10-K) without touching any frozen B7j file."""

from __future__ import annotations

import copy
import re
import types

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.query_contract import ContractEngine
from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.eval.tag_registry import get_registry
from src.generation.minimal import MinimalGenerator
from src.generation.provider import ProviderResponse
from src.retrieval.baseline import RetrievalResult
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

REG = get_registry()
PAIRS = [("ACME CORP", 111), ("ZEBRA INC", 600), ("TWINCO LTD", 301), ("TWINCO LTD", 302)]
FY = 2019


def rr(i, cik=111, fy=FY):
    return RetrievalResult(rank=i, score=0.9, distance=0.1, chunk_id=f"{cik}_{fy}.htm::chunk{i}", document_id=f"{cik}_{fy}.htm", text=f"Evidence {i} about the registrant.", cik=cik, company="X",
                           form_type="10-K", fiscal_year=fy, source="edgar_corpus", source_filename="d.htm", source_split="dev", ordinal=i, token_count=4, chunk_config_hash="h",
                           normalizer_version="v", normalization_build_sha256="n", development_manifest_sha256="m")


class Rig:
    def __init__(self, *, allow_unscoped=False, mode="confirmed_scope_v1", facts=None):
        self.xbrl, self.dense, self.provider = [], [], [0]
        gaz = CompanyGazetteer.from_pairs(PAIRS)
        facts = {(111, FY, "Assets"): 5.0} if facts is None else facts
        me = self

        class Retr:
            def retrieve(_s, q, k=5, **f):
                me.dense.append(dict(f))
                return [rr(1, f.get("cik", 111), f.get("fiscal_year", FY)), rr(2, f.get("cik", 111), f.get("fiscal_year", FY))] if f.get("cik") == 111 else []

        class Xb:
            def lookup(_s, *, cik, fiscal_year, tag):
                me.xbrl.append((cik, fiscal_year, tag))
                if (cik, fiscal_year, tag) in facts:
                    return types.SimpleNamespace(outcome="found", company="ACME CORP", cik=cik, fiscal_year=fiscal_year, tag=tag, value=facts[(cik, fiscal_year, tag)], unit="USD", adsh="0000111-20-000001")
                return types.SimpleNamespace(outcome="not_found", company=None, cik=cik, fiscal_year=fiscal_year, tag=tag, value=None, unit=None, adsh=None)

        class Prov:
            def generate(_s, request):
                me.provider[0] += 1
                m = re.search(r"([\w.\-]+::chunk\d+)", request.user_prompt)
                return ProviderResponse(text="Summary." + (f" [{m.group(1)}]" if m else ""), requested_model="f", response_model="f", provider_name="f", response_provider=None, prompt_tokens=1,
                                        completion_tokens=1, total_tokens=2, temperature_requested=0.0, latency_ms=0.1)
        self.cache = ExactRetrievalCache(enabled=True, max_entries=16, ttl_seconds=600)
        front = CachedRetriever(Retr(), cache=self.cache, static_identity={"index": "x"})
        ext = QueryUnderstandingExtractor(gaz, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW)
        deps = types.SimpleNamespace(generator=MinimalGenerator(front, Prov()), gazetteer=gaz, registry=REG, xbrl_index=Xb(), scope_policy=ScopePolicy(ext, filtering_supported=True, allow_unscoped=allow_unscoped),
                                     concept_resolver=ConceptResolver(REG), status_snapshot=lambda: {"dependencies": {}, "config": {}}, close=lambda: None)
        kw = {} if mode == "legacy" else {"query_contract": mode}
        self.client = TestClient(create_app(dependencies=deps, **kw))
        self.engine = ContractEngine(gazetteer=gaz, registry=REG, extractor=ext)

    def snap(self):
        s = self.cache.stats()
        return (len(self.xbrl), len(self.dense), self.provider[0], s["hits"], s["misses"], s["stores"])

    def untouched(self, before):
        return self.snap() == before


def narrative(**ov):
    t = {"company": {"cik": 111}, "form": "10-K", "period": {"mode": "fiscal_year", "fiscal_year": FY}, "task": {"kind": "narrative_summary", "topics": ["properties"]}}
    t.update(ov)
    return t


def xbrl(**ov):
    t = {"company": {"cik": 111}, "form": "10-K", "period": {"mode": "fiscal_year", "fiscal_year": FY}, "task": {"kind": "xbrl_fact", "tag": "Assets"}}
    t.update(ov)
    return t


def without(task, key):
    return {k: v for k, v in task.items() if k != key}


BAD_FORMS = [("omitted", "__omit__"), ("null", None), ("empty", ""), ("space", "   "), ("tab_newline", "\t\n"), ("lower", "10-k"), ("trailing_space", "10-K "), ("amended", "10-K/A"),
             ("tenq", "10-Q"), ("eightk", "8-K"), ("twentyf", "20-F"), ("bool_true", True), ("bool_false", False), ("int_zero", 0), ("int_10", 10), ("float", 10.0), ("list", ["10-K"]),
             ("empty_list", []), ("dict", {"form": "10-K"}), ("empty_dict", {}), ("unicode_dash", "10‑K"), ("fullwidth", "１０-Ｋ")]


def with_form(task, value):
    return without(task, "form") if value == "__omit__" else {**task, "form": value}


# ------------------------------------------------------------------ P0 reproduction of B7j witness C-unsupported_typed-0020
@pytest.mark.parametrize("label,value", BAD_FORMS)
@pytest.mark.parametrize("make", [narrative, xbrl], ids=["narrative", "xbrl"])
@pytest.mark.parametrize("opt_in", [False, True])
def test_execute_rejects_every_invalid_or_absent_form_before_any_backend(label, value, make, opt_in):
    rig = Rig(allow_unscoped=opt_in)
    good = make()
    digest = rig.client.post("/query/prepare", json={"source_question": None, "task": good}).json()["confirmation_digest"]
    bad = with_form(good, value)
    before = rig.snap()
    for dg in (digest, None, "0" * 64):
        body = {"source_question": None, "task": bad}
        if dg is not None:
            body["confirmation_digest"] = dg
        r = rig.client.post("/query/execute", json=body)
        j = r.json()
        assert r.status_code == 200 and j["status"] == "rejected" and j["answer"] is None and j["citations"] == [] and j["route"] is None, (label, j)
        assert rig.untouched(before), (label, rig.snap())


@pytest.mark.parametrize("label,value", BAD_FORMS)
@pytest.mark.parametrize("make", [narrative, xbrl], ids=["narrative", "xbrl"])
def test_prepare_never_marks_a_task_without_an_explicit_valid_form_ready(label, value, make):
    rig = Rig()
    before = rig.snap()
    j = rig.client.post("/query/prepare", json={"source_question": None, "task": with_form(make(), value)}).json()
    assert j["status"] in ("needs_selection", "rejected"), (label, j["status"])
    assert j["canonical_task"] is None and j["confirmation_digest"] is None and j["plan"] is None
    assert rig.untouched(before)
    if value in ("__omit__", None):
        assert j["status"] == "needs_selection" and any("form" in r for r in j["reasons"]), j["reasons"]


def test_omitted_and_null_form_are_reported_distinctly_from_a_wrong_form():
    rig = Rig()
    absent = rig.client.post("/query/prepare", json={"source_question": None, "task": with_form(narrative(), "__omit__")}).json()
    wrong = rig.client.post("/query/prepare", json={"source_question": None, "task": with_form(narrative(), "10-Q")}).json()
    assert absent["status"] == "needs_selection" and wrong["status"] == "rejected" and absent["reasons"] != wrong["reasons"]


def test_form_missing_alongside_other_gaps_still_never_ready_and_keeps_other_reasons():
    rig = Rig()
    t = without(narrative(), "form")
    t["period"] = {}
    j = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()
    assert j["status"] == "needs_selection" and j["confirmation_digest"] is None
    assert any("form" in r for r in j["reasons"]) and "period_required" in j["reasons"]


# ------------------------------------------------------------------ digests cannot stand in for validation
def test_digest_of_a_different_valid_task_cannot_authorize_an_invalid_form_task():
    rig = Rig()
    other_digest = rig.client.post("/query/prepare", json={"source_question": None, "task": narrative(company={"cik": 600})}).json()["confirmation_digest"]
    before = rig.snap()
    for value in ("__omit__", None, "10-Q", ""):
        j = rig.client.post("/query/execute", json={"source_question": None, "task": with_form(narrative(), value), "confirmation_digest": other_digest}).json()
        assert j["status"] == "rejected"
    assert rig.untouched(before)


@pytest.mark.parametrize("value", ["__omit__", None, "10-Q", "", 0, ["10-K"]])
def test_a_maliciously_recomputed_digest_for_an_invalid_form_task_is_refused(value):
    rig = Rig()
    canon = rig.engine.prepare({"source_question": None, "task": narrative()})["canonical_task"]
    forged = copy.deepcopy(canon)
    if value == "__omit__":
        forged.pop("form")
    else:
        forged["form"] = value
    for src in (None,):
        digest = rig.engine._digest_for(forged, src)
        before = rig.snap()
        j = rig.client.post("/query/execute", json={"source_question": src, "task": with_form(narrative(), value), "confirmation_digest": digest}).json()
        assert j["status"] == "rejected" and rig.untouched(before)


def test_stale_digest_after_the_form_changes_is_refused():
    rig = Rig()
    digest = rig.client.post("/query/prepare", json={"source_question": None, "task": narrative()}).json()["confirmation_digest"]
    before = rig.snap()
    j = rig.client.post("/query/execute", json={"source_question": None, "task": narrative(form="10-K/A"), "confirmation_digest": digest}).json()
    assert j["status"] == "rejected" and rig.untouched(before)


# ------------------------------------------------------------------ no alternate authorization path
@pytest.mark.parametrize("extra", [{"form_type": "10-K"}, {"formType": "10-K"}, {"Form": "10-K"}, {"filing_form": "10-K"}, {"forms": ["10-K"]}])
def test_extra_keys_cannot_smuggle_a_form_into_the_task(extra):
    rig = Rig()
    t = {**without(narrative(), "form"), **extra}
    before = rig.snap()
    j = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()
    assert j["status"] in ("needs_selection", "rejected") and j["confirmation_digest"] is None
    j = rig.client.post("/query/execute", json={"source_question": None, "task": t, "confirmation_digest": "0" * 64}).json()
    assert j["status"] == "rejected" and rig.untouched(before)


def test_form_nested_inside_other_members_is_not_a_form():
    rig = Rig()
    t = without(narrative(), "form")
    t["company"] = {"cik": 111, "form": "10-K"}
    before = rig.snap()
    j = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()
    assert j["status"] == "rejected" and j["confirmation_digest"] is None and rig.untouched(before)


@pytest.mark.parametrize("breaker", [lambda t: {**t, "company": {"cik": 0}}, lambda t: {**t, "period": {}}, lambda t: {**t, "task": {"kind": "xbrl_fact"}},
                                      lambda t: {**t, "task": {"kind": "xbrl_fact", "tag": "NotATag"}}, lambda t: {**t, "company": {"cik": 999999}}])
def test_a_valid_form_does_not_rescue_other_invalid_members(breaker):
    rig = Rig()
    before = rig.snap()
    t = breaker(narrative())
    j = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()
    assert j["status"] != "ready" and j["confirmation_digest"] is None
    j = rig.client.post("/query/execute", json={"source_question": None, "task": t, "confirmation_digest": "0" * 64}).json()
    assert j["status"] == "rejected" and rig.untouched(before)


def test_invalid_form_requests_do_not_fall_back_to_legacy_free_text_routing():
    rig = Rig()
    before = rig.snap()
    j = rig.client.post("/query/execute", json={"source_question": "ACME CORP total assets FY2019", "task": with_form(xbrl(), None), "confirmation_digest": "0" * 64}).json()
    assert j["status"] == "rejected" and rig.untouched(before)
    assert rig.client.post("/query", json={"question": "ACME CORP total assets FY2019"}).json()["reason_code"] == "scope_confirmation_required"
    assert rig.untouched(before)


def test_in_legacy_mode_the_typed_endpoints_still_do_not_exist():
    rig = Rig(mode="legacy")
    assert rig.client.post("/query/execute", json={}).status_code in (404, 405)
    assert rig.client.post("/query/prepare", json={}).status_code in (404, 405)


def test_engine_level_authorize_refuses_missing_form_even_with_a_matching_digest_input():
    rig = Rig()
    t = without(narrative(), "form")
    aq, reasons = rig.engine.authorize({"source_question": None, "task": t, "confirmation_digest": "x"})
    assert aq is None and reasons


# ------------------------------------------------------------------ explicit 10-K still works end to end (no blanket refusal)
@pytest.mark.parametrize("opt_in", [False, True])
def test_explicit_10k_narrative_fy_prepares_confirms_and_executes_with_exact_scope(opt_in):
    rig = Rig(allow_unscoped=opt_in)
    prep = rig.client.post("/query/prepare", json={"source_question": None, "task": narrative()}).json()
    assert prep["status"] == "ready" and prep["canonical_task"]["form"] == "10-K" and prep["confirmation_digest"]
    j = rig.client.post("/query/execute", json={"source_question": None, "task": narrative(), "confirmation_digest": prep["confirmation_digest"]}).json()
    assert j["status"] == "answered" and rig.dense == [{"cik": 111, "fiscal_year": FY}] and rig.xbrl == [] and rig.provider[0] == 1
    assert j["accepted_task"]["form"] == "10-K" and j["citations"] == [f"111_{FY}.htm::chunk1"]


def test_explicit_10k_any_year_xbrl_zero_evidence_and_cache_reuse_still_behave():
    rig = Rig()
    t = narrative(period={"mode": "any_available_year"})
    d = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()["confirmation_digest"]
    assert rig.client.post("/query/execute", json={"source_question": None, "task": t, "confirmation_digest": d}).json()["status"] == "answered"
    assert rig.dense[-1] == {"cik": 111}
    t2 = narrative()
    d2 = rig.client.post("/query/prepare", json={"source_question": None, "task": t2}).json()["confirmation_digest"]
    for _ in range(2):
        assert rig.client.post("/query/execute", json={"source_question": None, "task": t2, "confirmation_digest": d2}).json()["status"] == "answered"
    assert rig.cache.stats()["hits"] == 1
    tx = xbrl()
    dx = rig.client.post("/query/prepare", json={"source_question": None, "task": tx}).json()["confirmation_digest"]
    jx = rig.client.post("/query/execute", json={"source_question": None, "task": tx, "confirmation_digest": dx}).json()
    assert jx["status"] == "answered" and rig.xbrl == [(111, FY, "Assets")]
    tz = narrative(company={"cik": 600})
    dz = rig.client.post("/query/prepare", json={"source_question": None, "task": tz}).json()["confirmation_digest"]
    jz = rig.client.post("/query/execute", json={"source_question": None, "task": tz, "confirmation_digest": dz}).json()
    assert (jz["status"], jz["reason_code"]) == ("rejected", "scope_no_evidence")


def test_missing_xbrl_fact_with_explicit_form_still_abstains_without_dense_fallback():
    rig = Rig(facts={})
    t = xbrl()
    d = rig.client.post("/query/prepare", json={"source_question": None, "task": t}).json()["confirmation_digest"]
    j = rig.client.post("/query/execute", json={"source_question": None, "task": t, "confirmation_digest": d}).json()
    assert (j["status"], j["reason_code"]) == ("rejected", "scope_no_evidence") and rig.dense == []


def test_the_digest_still_binds_the_explicit_form_value():
    rig = Rig()
    a = rig.engine.prepare({"source_question": None, "task": narrative()})["confirmation_digest"]
    assert a == rig.engine.prepare({"source_question": None, "task": narrative()})["confirmation_digest"]


# ------------------------------------------------------------------ UI: no hidden preselected form
def _static(name):
    from src.api.app import STATIC_DIR
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_ui_requires_a_visible_explicit_form_selection():
    html, js = _static("index.html"), _static("app.js")
    assert 'id="scope-form"' in html and 'for="scope-form"' in html
    sel = html[html.index('id="scope-form"'):html.index("</select>", html.index('id="scope-form"'))]
    assert 'value="">' in sel and 'value="10-K"' in sel and "selected" not in sel, "no hidden preselected form"
    assert 'form: "10-K"' not in js and "form: '10-K'" not in js, "the UI must not hard-code the form into the draft"
    assert "scope.form" in js and "invalidateConfirmation" in js
    assert re.search(r'\[scope\.choice, scope\.mode, scope\.kind, scope\.tag, scope\.form\]|scope\.form\.addEventListener', js), "changing the form must invalidate the confirmation"
    assert re.search(r'id="scope-run"[^>]*disabled', html)
