"""B7u3 - loopback-only execution request boundary, shared by the legacy and confirmed modes.

Fake retriever / XBRL index / provider / company registry; real MinimalGenerator, guards, CachedRetriever, ScopePolicy and ContractEngine. In-process TestClient
only: this establishes SERVER acceptance/rejection and backend counters. It does NOT establish what a real browser can deliver or read, DNS rebinding in a real
network stack, proxy behaviour or public-deployment safety. Counters are per-test, from spies owned by the rig, never accumulated across cases.
Developer-authored; NOT independent validation."""

from __future__ import annotations

import json
import logging
import threading
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import request_boundary as rb
from src.api.app import _resolve_boundary, create_app
from src.api.local_server import main as local_main
from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.generation.minimal import MinimalGenerator
from src.generation.provider import GenerationError
from src.retrieval.cache import CachedRetriever, ExactRetrievalCache
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor
from tests.test_confirmed_query_api import PAIRS, REG, Provider, Retriever, Xbrl, narrative, row, xbrl

HOST = "127.0.0.1:8000"
LEGACY_Q = "What did ACME CORP disclose about employees and human capital in fiscal 2019?"
CONFIRMED = "confirmed_scope_v1"
ALL_TOUCH = ("dense", "xbrl", "provider", "cache")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class GatedProvider(Provider):
    """Blocks inside generate() when `gate` is set, so a test can hold one execution in flight deterministically (no sleeps)."""

    def __init__(self, text=None):
        super().__init__(text)
        self.gate, self.entered, self.release, self.boom, self.entries = False, threading.Event(), threading.Event(), False, 0

    def generate(self, request):
        self.entries += 1                                            # counts every entry, including one still parked at the gate
        if self.boom:
            self.calls += 1
            raise GenerationError("provider down")
        if self.gate:
            self.entered.set()
            assert self.release.wait(15)
        return super().generate(request)


class Rig:
    def __init__(self, mode=CONFIRMED, cfg=None, provider=None, facts=None, boundary="enforce", client_ip="127.0.0.1", host=HOST):
        self.mode, self.host = mode, host
        gaz = CompanyGazetteer.from_pairs(PAIRS)
        self.retr = Retriever([row(1), row(2, fy=2018), row(3, fy=2020), row(4, cik=600)])
        self.cache = ExactRetrievalCache(enabled=True, max_entries=16, ttl_seconds=600)
        self.prov, self.xb = provider or GatedProvider(), Xbrl(facts)
        ext = QueryUnderstandingExtractor(gaz, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW)
        deps = types.SimpleNamespace(generator=MinimalGenerator(CachedRetriever(self.retr, cache=self.cache, static_identity={"index": "x", "model": "m"}), self.prov),
                                     gazetteer=gaz, registry=REG, xbrl_index=self.xb, scope_policy=ScopePolicy(ext, filtering_supported=True), concept_resolver=ConceptResolver(REG),
                                     status_snapshot=lambda: {"dependencies": {"fake": True}, "config": {"generation_provider": "fake"}}, close=lambda: None)
        self.app = create_app(dependencies=deps, query_contract=mode, request_boundary=cfg if cfg is not None else boundary)
        self.client_ip = client_ip
        self.client = self.new_client()
        self.token = None

    def new_client(self, ip=None):
        return TestClient(self.app, base_url=f"http://{HOST}", client=(self.client_ip if ip is None else ip, 50000), raise_server_exceptions=False)

    @property
    def boundary(self):
        return self.app.state.request_boundary

    def session(self, client=None, **hdr):
        r = (client or self.client).post("/session", headers={"Host": self.host, **hdr})
        assert r.status_code == 200, r.text
        return r.json()["token"]

    def login(self):
        self.token = self.session()
        return self

    def h(self, token="default", ctype="application/json", origin=None, host=None, plan=None, extra=None):
        out = {"Host": host or self.host}
        if ctype is not None:
            out["Content-Type"] = ctype
        tok = self.token if token == "default" else token
        if tok is not None:
            out["X-Session-Token"] = tok
        if origin is not None:
            out["Origin"] = origin
        if plan:
            out["X-Plan-Id"] = plan
        out.update(extra or {})
        return out

    def post(self, path, body, client=None, **hdr):
        content = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
        return (client or self.client).post(path, content=content, headers=self.h(**hdr))

    def prepare(self, task=None, **hdr):
        r = self.post("/query/prepare", {"source_question": None, "task": task or narrative()}, **hdr)
        return r.json().get("confirmation_digest"), r.headers.get("x-plan-id"), r

    def execute(self, digest, plan, task=None, **hdr):
        return self.post("/query/execute", {"source_question": None, "task": task or narrative(), "confirmation_digest": digest}, plan=plan, **hdr)

    def counts(self):
        st = self.cache.stats()
        return {"dense": len(self.retr.calls), "xbrl": len(self.xb.calls), "provider": self.prov.calls, "cache": st["stores"] + st["hits"] + st["misses"]}

    def untouched(self):
        return not any(self.counts()[k] for k in ALL_TOUCH)


def legacy_body():
    return {"question": LEGACY_Q}


def both_modes():
    return pytest.mark.parametrize("mode", ["legacy", CONFIRMED])


# ======================================================================= G1 transport: media type, size, JSON hygiene

BAD_CTYPES = [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "application/jsonx", "application/json; foo=bar",
              "application/json; charset=latin-1", "text/json", "application/json, text/plain"]


@both_modes()
@pytest.mark.parametrize("ctype", BAD_CTYPES)
def test_non_json_media_types_are_rejected_before_any_backend_on_every_guarded_route(mode, ctype):
    rig = Rig(mode).login()
    routes = ["/query"] + (["/query/prepare", "/query/execute"] if mode == CONFIRMED else [])
    for route in routes:
        r = rig.post(route, legacy_body() if route == "/query" else {"task": narrative()}, ctype=ctype)
        assert r.status_code == 415 and r.json() == {"status": "error", "error": "unsupported_media_type"}, (route, ctype, r.status_code)
    assert rig.untouched()


@pytest.mark.parametrize("ctype", ["application/json", "application/json; charset=utf-8", "Application/JSON;Charset=UTF-8"])
def test_json_media_type_variants_that_are_allowed(ctype):
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body(), ctype=ctype)
    assert r.status_code == 200 and r.json()["status"] == "answered" and rig.counts()["provider"] == 1


@both_modes()
def test_oversized_bodies_are_cut_off_before_parsing_both_declared_and_streamed(mode):
    rig = Rig(mode).login()
    big = json.dumps({"question": "a" * 200_000}).encode()
    r = rig.post("/query", big)
    assert r.status_code == 413 and r.json()["error"] == "body_too_large"
    # no Content-Length (chunked): the streaming counter must still stop it
    def chunks():
        for i in range(0, len(big), 8192):
            yield big[i:i + 8192]
    r = rig.client.post("/query", content=chunks(), headers=rig.h())
    assert r.status_code == 413 and r.json()["error"] == "body_too_large"
    assert rig.untouched()


@both_modes()
@pytest.mark.parametrize("name,body,code", [
    ("malformed", b'{"question": ', "invalid_json"), ("empty", b"", "invalid_json"), ("invalid_utf8", b'{"question": "\xff\xfe"}', "invalid_encoding"),
    ("bom", b"\xef\xbb\xbf" + json.dumps(legacy_body()).encode(), "invalid_json"), ("nan", b'{"question": NaN}', "invalid_json"),
    ("infinity", b'{"question": -Infinity}', "invalid_json"), ("top_list", b"[1]", "json_not_object"), ("top_primitive", b"42", "json_not_object"),
    ("dup_top", b'{"question": "x", "question": "y"}', "duplicate_key"), ("dup_nested", b'{"question": "x", "k": {"a": 1, "a": 2}}', "duplicate_key"),
    ("dup_in_list", b'{"question": "x", "k": [{"a": 1, "a": 2}]}', "duplicate_key"), ("deep", b"[" * 5000 + b"]" * 5000, "json_too_deep"),
    ("deep_objects", b'{"a":' * 50 + b"1" + b"}" * 50, "json_too_deep"), ("trailing", b'{"question": "x"} {"y": 1}', "invalid_json"),
])
def test_json_hygiene_failures_are_typed_400s_with_zero_backend_work(mode, name, body, code):
    rig = Rig(mode).login()
    for route in (["/query"] + (["/query/prepare", "/query/execute"] if mode == CONFIRMED else [])):
        r = rig.post(route, body)
        assert r.status_code == 400 and r.json() == {"status": "error", "error": code}, (route, name, r.status_code, r.text)
    assert rig.untouched()


def test_transport_errors_never_echo_the_request_body_or_tokens():
    rig = Rig(CONFIRMED).login()
    secret = "SUPER-SECRET-CANARY-12345"
    r = rig.post("/query/execute", f'{{"x": "{secret}", "x": 1}}'.encode())
    assert secret not in r.text and rig.token not in r.text
    r = rig.post("/query", legacy_body(), token="WRONG-" + secret + "-" * 20)
    assert r.status_code == 401 and secret not in r.text


# ======================================================================= G1/G2 Host, Origin, peer, CORS-style requests

@both_modes()
@pytest.mark.parametrize("host,ok", [("127.0.0.1:8000", True), ("localhost:8000", True), ("[::1]:8000", True), ("LOCALHOST:9", True), ("127.0.0.1", True),
                                      ("evil.invalid", False), ("evil.invalid:8000", False), ("testserver", False), ("localhost.evil.invalid", False), ("127.0.0.1.evil.invalid", False),
                                      ("localhost.", False), ("127.0.0.1:8000@evil.invalid", False), ("[::1", False), ("", False), ("0.0.0.0:8000", False), ("192.168.1.5:8000", False)])
def test_host_allowlist_blocks_rebinding_style_hosts(mode, host, ok):
    rig = Rig(mode).login()
    r = rig.client.post("/query", content=json.dumps(legacy_body()).encode(), headers={**rig.h(), "Host": host})
    assert (r.status_code == 200) == ok, (host, r.status_code, r.text)
    if not ok:
        assert r.json() == {"status": "error", "error": "host_not_allowed"} and rig.untouched()


@both_modes()
@pytest.mark.parametrize("origin,ok", [(None, True), (f"http://{HOST}", True), ("null", False), ("https://untrusted.invalid", False), ("http://localhost:8000", False),
                                       (f"https://{HOST}", False), ("http://127.0.0.1:9999", False), ("http://evil.invalid", False)])
def test_origin_must_be_exactly_the_request_origin_when_present(mode, origin, ok):
    rig = Rig(mode).login()
    r = rig.post("/query", legacy_body(), origin=origin)
    assert (r.status_code == 200) == ok, (origin, r.status_code)
    if not ok:
        assert r.json() == {"status": "error", "error": "origin_not_allowed"} and rig.untouched()


def test_origin_alone_does_not_authorise_a_matching_origin_without_a_session_is_still_rejected():
    rig = Rig("legacy")
    r = rig.post("/query", legacy_body(), origin=f"http://{HOST}")
    assert r.status_code == 401 and rig.untouched()


@both_modes()
def test_hostile_simple_cross_site_form_post_cannot_reach_a_backend(mode):
    """What a malicious page can send without a preflight: a form/text POST with its own Origin and no custom header."""
    rig = Rig(mode).login()
    for ctype in ("application/x-www-form-urlencoded", "text/plain", "multipart/form-data; boundary=x"):
        r = rig.client.post("/query", content=json.dumps(legacy_body()).encode(),
                            headers={"Host": HOST, "Content-Type": ctype, "Origin": "https://evil.invalid", "Sec-Fetch-Site": "cross-site"})
        assert r.status_code == 403 and r.json()["error"] == "origin_not_allowed", ctype
    assert rig.untouched()


def test_sec_fetch_site_cross_site_is_refused_even_with_a_valid_session():
    rig = Rig("legacy").login()
    assert rig.post("/query", legacy_body(), extra={"Sec-Fetch-Site": "cross-site"}).json()["error"] == "cross_site_request"
    assert rig.post("/query", legacy_body(), extra={"Sec-Fetch-Site": "same-site"}).json()["error"] == "cross_site_request"
    assert rig.post("/query", legacy_body(), extra={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert rig.counts()["provider"] == 1


def test_preflight_from_an_untrusted_origin_is_refused_and_no_cors_headers_are_ever_sent():
    rig = Rig(CONFIRMED).login()
    r = rig.client.options("/query/execute", headers={"Host": HOST, "Origin": "https://evil.invalid", "Access-Control-Request-Method": "POST",
                                                      "Access-Control-Request-Headers": "x-session-token,content-type"})
    assert r.status_code == 403 and not any(k.lower().startswith("access-control-") for k in r.headers)
    ok = rig.post("/query/prepare", {"task": narrative()}, origin=f"http://{HOST}")
    assert ok.status_code == 200 and not any(k.lower().startswith("access-control-") for k in ok.headers)
    assert rig.untouched()


@pytest.mark.parametrize("ip,ok", [("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True), ("127.5.5.5", True), ("192.168.1.5", False), ("10.0.0.2", False),
                                    ("8.8.8.8", False), ("0.0.0.0", False), ("testclient", False), ("", False), ("fe80::1", False)])
def test_non_loopback_peers_are_refused_even_with_valid_host_and_token(ip, ok):
    rig = Rig("legacy").login()
    c = rig.new_client(ip)
    r = c.post("/query", content=json.dumps(legacy_body()).encode(), headers=rig.h())
    assert (r.status_code == 200) == ok, (ip, r.status_code, r.text)
    if not ok:
        assert r.json() == {"status": "error", "error": "client_not_loopback"}
        assert rig.counts()["provider"] == 0
        assert c.post("/session", headers={"Host": HOST}).status_code == 403          # a LAN caller cannot even mint a session
        assert c.get("/status", headers={"Host": HOST}).status_code == 403


# ======================================================================= G2 session capability

@both_modes()
def test_missing_invalid_empty_and_malformed_tokens_are_refused_with_zero_backend(mode):
    rig = Rig(mode).login()
    routes = ["/query"] + (["/query/prepare", "/query/execute"] if mode == CONFIRMED else [])
    for tok in (None, "", "nope", "x" * 200, rig.token + "x", rig.token[:-1], rig.token.upper(), " " + rig.token):
        for route in routes:
            r = rig.post(route, legacy_body() if route == "/query" else {"task": narrative()}, token=tok)
            assert r.status_code == 401 and r.json() == {"status": "error", "error": "session_invalid"}, (route, tok)
    assert rig.untouched()


def test_session_tokens_are_per_app_instance_and_do_not_survive_a_restart():
    a, b = Rig("legacy").login(), Rig("legacy").login()
    assert a.token != b.token
    assert b.post("/query", legacy_body(), token=a.token).status_code == 401           # a "restarted" or second worker rejects the old token
    assert b.untouched() and a.untouched()


def test_sessions_expire_and_are_bounded():
    clock = Clock()
    rig = Rig("legacy", cfg=rb.BoundaryConfig(clock=clock, session_ttl_s=100, max_sessions=3))
    old = rig.session()
    assert rig.post("/query", legacy_body(), token=old).status_code == 200
    clock.t += 101
    r = rig.post("/query", legacy_body(), token=old)
    assert r.status_code == 401 and rig.counts()["provider"] == 1
    toks = [rig.session() for _ in range(5)]
    assert len(rig.boundary.sessions._s) <= 3
    assert rig.post("/query", legacy_body(), token=toks[0]).status_code == 401            # evicted
    assert rig.post("/query", legacy_body(), token=toks[-1]).status_code == 200


def test_session_issuance_is_rate_limited_and_only_a_hash_is_stored():
    clock = Clock()
    rig = Rig("legacy", cfg=rb.BoundaryConfig(clock=clock, session_issue_per_min=3))
    toks = [rig.session() for _ in range(3)]
    r = rig.client.post("/session", headers={"Host": HOST})
    assert r.status_code == 429 and r.json()["error"] == "rate_limited"
    assert all(t not in rig.boundary.sessions._s for t in toks) and all(len(k) == 64 for k in rig.boundary.sessions._s)
    clock.t += 61
    assert rig.client.post("/session", headers={"Host": HOST}).status_code == 200


def test_session_endpoint_rejects_untrusted_origin_and_never_sets_cors_or_cookies():
    rig = Rig("legacy")
    r = rig.client.post("/session", headers={"Host": HOST, "Origin": "https://evil.invalid"})
    assert r.status_code == 403 and "token" not in r.text
    r = rig.client.post("/session", headers={"Host": HOST, "Origin": f"http://{HOST}"})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert not any(k.lower().startswith("access-control-") or k.lower() == "set-cookie" for k in r.headers)
    assert "/session" not in rig.client.get("/openapi.json", headers={"Host": HOST}).json()["paths"]


def test_cli_without_origin_still_needs_a_token():
    rig = Rig("legacy")
    assert rig.post("/query", legacy_body(), token=None).status_code == 401
    rig.login()
    r = rig.post("/query", legacy_body())                          # no Origin header at all
    assert r.status_code == 200 and rig.counts()["provider"] == 1


# ======================================================================= G3 confirmed plan

def test_happy_path_prepare_then_execute_runs_once_and_binds_the_plan():
    rig = Rig(CONFIRMED).login()
    d, plan, r = rig.prepare()
    assert r.status_code == 200 and d and plan and rig.untouched()
    ex = rig.execute(d, plan)
    assert ex.status_code == 200 and ex.json()["status"] == "answered" and ex.json()["route"] == "dense"
    assert ex.headers["x-execution-replay"] == "false" and ex.headers["x-execution-id"]
    assert rig.counts()["provider"] == 1 and rig.counts()["dense"] == 1 and rig.counts()["xbrl"] == 0


def test_structured_task_executes_exactly_one_xbrl_lookup_and_never_dense():
    rig = Rig(CONFIRMED, facts={(111, 2019, "EarningsPerShareBasic"): 1.5}).login()
    t = xbrl(tag="EarningsPerShareBasic")
    d, plan, _ = rig.prepare(t)
    ex = rig.execute(d, plan, t)
    assert ex.json()["status"] == "answered" and rig.counts() == {"dense": 0, "xbrl": 1, "provider": 0, "cache": 0}


@pytest.mark.parametrize("case", ["no_plan_header", "unknown_plan", "digest_only_forged", "plan_of_another_session", "plan_from_another_app", "edited_task", "empty_plan", "oversized_plan_id"])
def test_digest_alone_is_never_sufficient_and_invalid_plans_do_nothing(case):
    rig = Rig(CONFIRMED).login()
    other = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    task = narrative()
    plan_h, digest = plan, d
    if case == "no_plan_header":
        plan_h = None
    elif case == "unknown_plan":
        plan_h = "A" * 32
    elif case == "digest_only_forged":
        plan_h, digest = None, "0" * 64
    elif case == "plan_of_another_session":
        rig2_token = rig.session()
        r = rig.post("/query/execute", {"source_question": None, "task": task, "confirmation_digest": d}, plan=plan, token=rig2_token)
        assert r.json()["reason_code"] == "plan_invalid" and rig.untouched()
        return
    elif case == "plan_from_another_app":
        d2, plan2, _ = other.prepare()
        plan_h = plan2
    elif case == "edited_task":
        task = narrative(fy=2018)
    elif case == "empty_plan":
        plan_h = ""
    elif case == "oversized_plan_id":
        plan_h = "p" * 5000
    r = rig.post("/query/execute", {"source_question": None, "task": task, "confirmation_digest": digest}, plan=plan_h)
    assert r.status_code == 200 and r.json()["status"] == "rejected" and r.json()["answer"] is None
    assert r.json()["reason_code"] in ("plan_required", "plan_invalid", "scope_confirmation_stale", "scope_confirmation_required"), r.json()
    assert rig.untouched() and other.untouched()
    # the legitimate plan was not consumed by any of the above
    assert rig.execute(d, plan).json()["status"] == "answered"


def test_prepare_never_touches_a_backend_and_mints_plans_only_for_ready_previews():
    rig = Rig(CONFIRMED).login()
    _, plan, r = rig.prepare()
    assert plan and rig.untouched() and rig.boundary.plans.snapshot()["prepared"] == 1
    d, plan2, r2 = rig.prepare({"company": {}, "task": {}})
    assert r2.json()["status"] != "ready" and plan2 is None and rig.boundary.plans.snapshot()["prepared"] == 1 and rig.untouched()


def test_plans_expire_and_pending_plans_are_bounded_per_session():
    clock = Clock()
    rig = Rig(CONFIRMED, cfg=rb.BoundaryConfig(clock=clock, plan_ttl_s=60, max_pending_per_session=3, exec_per_min=1000, prepare_per_min=1000)).login()
    d, plan, _ = rig.prepare()
    clock.t += 61
    r = rig.execute(d, plan)
    assert r.json()["reason_code"] in ("plan_invalid", "plan_expired") and rig.untouched()
    plans = [rig.prepare()[1] for _ in range(6)]
    assert rig.boundary.plans.snapshot()["prepared"] == 3
    assert rig.execute(rig.prepare()[0], plans[0]).json()["reason_code"] == "plan_invalid"            # oldest were evicted
    assert rig.untouched()


# ======================================================================= G4 replay, concurrency, failure

def test_sequential_replay_returns_the_same_result_with_one_provider_call():
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    first = rig.execute(d, plan)
    again = [rig.execute(d, plan) for _ in range(4)]
    assert rig.counts()["provider"] == 1 and rig.counts()["dense"] == 1
    assert all(r.headers["x-execution-replay"] == "true" and r.headers["x-execution-id"] == first.headers["x-execution-id"] for r in again)
    assert all({k: v for k, v in r.json().items() if k != "request_id"} == {k: v for k, v in first.json().items() if k != "request_id"} for r in again)
    assert all(r.json()["request_id"] != first.json()["request_id"] for r in again)


def test_concurrent_duplicate_while_in_flight_gets_a_retryable_409_and_the_provider_runs_once():
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    rig.prov.gate = True
    out = {}

    def first():
        out["a"] = rig.execute(d, plan, client=rig.new_client())
    t = threading.Thread(target=first)
    t.start()
    assert rig.prov.entered.wait(15)                                  # the first execution is now parked inside the provider
    dup = rig.execute(d, plan, client=rig.new_client())
    assert dup.status_code == 409 and dup.json() == {"status": "error", "error": "execution_in_progress"} and dup.headers["retry-after"]
    assert rig.prov.entries == 1 and rig.boundary.plans.snapshot()["executing"] == 1
    rig.prov.release.set()
    t.join(15)
    assert rig.prov.entries == 1
    assert out["a"].status_code == 200 and out["a"].json()["status"] == "answered"
    late = rig.execute(d, plan)
    assert late.headers["x-execution-replay"] == "true" and rig.counts()["provider"] == 1


def test_plan_store_begin_is_atomic_across_many_threads():
    store = rb.PlanStore(rb.BoundaryConfig())
    pid = store.create("s", "d" * 64, "t" * 64)
    n, gate, results = 32, threading.Barrier(32), []

    def go():
        gate.wait(10)
        results.append(store.begin(pid, "s", "d" * 64)[0])
    ts = [threading.Thread(target=go) for _ in range(n)]
    [t.start() for t in ts]; [t.join(10) for t in ts]
    assert results.count("ok") == 1 and results.count("execution_in_progress") == n - 1


def test_provider_failure_consumes_the_plan_and_a_retry_needs_a_new_preview():
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    rig.prov.boom = True
    r = rig.execute(d, plan)
    assert r.status_code == 503 and "provider down" not in r.text and rig.counts()["provider"] == 1
    rig.prov.boom = False
    retry = rig.execute(d, plan)
    assert retry.json()["reason_code"] == "execution_failed" and rig.counts()["provider"] == 1       # no silent second provider call
    d2, plan2, _ = rig.prepare()
    assert rig.execute(d2, plan2).json()["status"] == "answered" and rig.counts()["provider"] == 2   # a deliberate new preview is a new execution


def test_stale_executing_plan_reports_unknown_outcome_instead_of_rerunning():
    clock = Clock()
    rig = Rig(CONFIRMED, cfg=rb.BoundaryConfig(clock=clock, execution_timeout_s=10)).login()
    d, plan, _ = rig.prepare()
    code, p = rig.boundary.plans.begin(plan, rig.boundary.sessions.validate(rig.token), d)        # simulate a crash after consumption, before finish()
    assert code == "ok"
    clock.t += 11
    r = rig.execute(d, plan)
    assert r.status_code == 409 and r.json()["error"] == "execution_outcome_unknown" and rig.untouched()


def test_a_restart_loses_all_plans_and_sessions_and_fails_closed():
    a = Rig(CONFIRMED).login()
    d, plan, _ = a.prepare()
    b = Rig(CONFIRMED).login()                                         # "restarted" process
    assert b.post("/query/execute", {"source_question": None, "task": narrative(), "confirmation_digest": d}, plan=plan, token=a.token).status_code == 401
    assert b.execute(d, plan).json()["reason_code"] == "plan_invalid" and b.untouched()


# ======================================================================= limits

def test_execution_routes_are_rate_limited_per_session_and_rejections_cost_nothing():
    clock = Clock()
    rig = Rig("legacy", cfg=rb.BoundaryConfig(clock=clock, exec_per_min=3)).login()
    codes = [rig.post("/query", legacy_body()).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429] and rig.counts()["provider"] >= 1
    n = rig.counts()["provider"]
    r = rig.post("/query", legacy_body())
    assert r.status_code == 429 and r.headers["retry-after"] and rig.counts()["provider"] == n
    clock.t += 61
    assert rig.post("/query", legacy_body()).status_code == 200


def test_concurrency_limit_rejects_overflow_without_backend_work():
    rig = Rig("legacy", cfg=rb.BoundaryConfig(max_inflight_exec=1)).login()
    rig.prov.gate = True
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("a", rig.post("/query", legacy_body(), client=rig.new_client())))
    t.start()
    assert rig.prov.entered.wait(15)
    before = rig.counts()
    r = rig.post("/query", legacy_body(), client=rig.new_client())
    assert r.status_code == 429 and r.json()["error"] == "busy" and rig.counts() == before
    rig.prov.release.set(); t.join(15)
    assert out["a"].status_code == 200


# ======================================================================= G5 legacy compatibility and G6 data safety

def test_authorised_legacy_query_keeps_its_scoped_dense_behaviour():
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body())
    j = r.json()
    assert r.status_code == 200 and j["status"] == "answered" and j["route"] == "dense" and set(j) == {"status", "answer", "citations", "route", "reason_code", "request_id"}
    assert rig.retr.calls and all(f.get("cik") == 111 and f.get("fiscal_year") == 2019 for _, f in rig.retr.calls)
    assert j["citations"] and all(c.startswith("d1.htm") for c in j["citations"])


def test_legacy_default_is_unchanged_and_the_boundary_is_on_by_default_even_with_injected_dependencies():
    import inspect
    assert inspect.signature(create_app).parameters["query_contract"].default == "legacy"
    assert inspect.signature(create_app).parameters["request_boundary"].default is None          # None -> DEFAULT_REQUEST_BOUNDARY == "enforce"
    rig = Rig("legacy", boundary=None)                                                           # ordinary factory call, fakes injected
    assert rig.app.state.request_boundary is not None
    r = rig.client.post("/query", content=json.dumps(legacy_body()).encode(), headers={"Host": "testserver", "Content-Type": "text/plain"})
    assert r.status_code == 403 and rig.untouched()
    off = Rig("legacy", boundary="off")                                                          # the explicit test-only opt-out
    assert off.app.state.request_boundary is None
    assert set(off.client.get("/openapi.json", headers={"Host": HOST}).json()["paths"]) == {"/health", "/status", "/query"}
    assert off.client.post("/session", headers={"Host": HOST}).status_code in (404, 405)


def test_off_is_explicit_only_and_refused_on_the_real_dependency_path():
    assert _resolve_boundary(None, object()) is not None and _resolve_boundary("enforce", None) is not None
    assert _resolve_boundary("off", object()) is None
    with pytest.raises(ValueError):
        _resolve_boundary("off", None)
    for bad in ("auto", "maybe", "", 0, True):
        with pytest.raises(ValueError):
            _resolve_boundary(bad, object())


def test_confirmed_mode_free_text_query_is_still_never_executed_when_authorised():
    rig = Rig(CONFIRMED).login()
    r = rig.post("/query", legacy_body())
    assert r.status_code == 200 and r.json()["status"] == "rejected" and r.json()["reason_code"] == "scope_confirmation_required" and rig.untouched()


def test_business_validation_is_unchanged_behind_the_boundary():
    rig = Rig(CONFIRMED).login()
    for t in (narrative(cik=True), narrative(fy=2021), narrative(fy=True)):
        d, plan, r = rig.prepare(t)
        assert r.json()["status"] == "rejected" and plan is None
    d, plan, _ = rig.prepare(xbrl(fy=2015, tag="EarningsPerShareBasic"))
    assert plan is None and rig.untouched()


# ======================================================================= logging, entrypoint, UI plumbing

def test_logs_never_contain_tokens_or_full_plan_ids(caplog):
    caplog.set_level(logging.DEBUG)
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    rig.execute(d, plan); rig.execute(d, plan)
    text = caplog.text
    assert plan not in text and rig.token not in text and d not in text
    assert "plan_ref=" in text and "execution_replayed" in text


@pytest.mark.parametrize("host,ok", [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("", False), ("192.168.1.2", False), ("::", False), ("example.com", False)])
def test_bind_validation_fails_closed(host, ok):
    if ok:
        assert rb.validate_bind_host(host) == host
    else:
        with pytest.raises(ValueError):
            rb.validate_bind_host(host)


def test_local_entrypoint_refuses_non_loopback_before_starting_anything(capsys):
    assert local_main(["--host", "0.0.0.0"]) == 2
    assert "refusing to bind" in capsys.readouterr().err


def test_documented_run_commands_no_longer_bind_all_interfaces():
    src = (Path(__file__).resolve().parents[1] / "src" / "api" / "app.py").read_text(encoding="utf-8")
    assert "--host 0.0.0.0 --port" not in src and "src.api.local_server" in src


def test_ui_sends_the_session_and_plan_headers_and_keeps_the_token_out_of_persistent_storage():
    js = (Path(__file__).resolve().parents[1] / "src" / "api" / "static" / "app.js").read_text(encoding="utf-8")
    assert "X-Session-Token" in js and "X-Plan-Id" in js and 'fetch("/session"' in js
    assert "safeSet(\"" not in js.split("let sessionToken")[1].split("async function fetchJSON(")[0]
    assert "sentPlanId = scope.planId" in js and "localStorage.setItem(sessionToken" not in js


# ======================================================================= mutation detectors: the suite must catch each removed control

def _d_session():
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body(), token=None)
    assert r.status_code == 401 and rig.untouched()


def _d_content_type():
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body(), ctype="text/plain")
    assert r.status_code == 415 and rig.untouched()


def _d_byte_limit():
    rig = Rig("legacy").login()
    r = rig.post("/query", json.dumps({"question": "a" * 200_000}).encode())
    assert r.status_code == 413 and rig.untouched()


def _d_plan_consumption():
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    rig.execute(d, plan); rig.execute(d, plan)
    assert rig.counts()["provider"] == 1


def _d_origin():
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body(), origin="https://evil.invalid")
    assert r.status_code == 403 and rig.untouched()


def _d_host():
    rig = Rig("legacy").login()
    r = rig.client.post("/query", content=json.dumps(legacy_body()).encode(), headers={**rig.h(), "Host": "evil.invalid"})
    assert r.status_code == 403 and rig.untouched()


def _d_peer():
    rig = Rig("legacy").login()
    r = rig.post("/query", legacy_body(), client=rig.new_client("192.168.1.9"))
    assert r.status_code == 403 and rig.untouched()


def _d_dup_keys():
    rig = Rig("legacy").login()
    r = rig.post("/query", b'{"question": "x", "k": {"a": 1, "a": 2}}')
    assert r.status_code == 400 and rig.untouched()


def _d_plan_required():
    rig = Rig(CONFIRMED).login()
    d, _, _ = rig.prepare()
    r = rig.execute(d, None)
    assert r.json()["reason_code"] == "plan_required" and rig.untouched()


def _d_duplicate_provider_invocation():
    rig = Rig(CONFIRMED).login()
    d, plan, _ = rig.prepare()
    assert rig.execute(d, plan).status_code == 200
    assert rig.counts()["provider"] == 1


def _m_session(mp):
    mp.setattr(rb.RequestBoundaryMiddleware, "check_session", lambda self, h: "forged-session")


def _m_content_type(mp):
    mp.setattr(rb.RequestBoundaryMiddleware, "check_content_type", lambda self, h: None)


def _m_byte_limit(mp):
    async def unlimited(self, receive):
        chunks = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body"):
                return b"".join(chunks), None
    mp.setattr(rb.RequestBoundaryMiddleware, "check_declared_length", lambda self, h: None)
    mp.setattr(rb.RequestBoundaryMiddleware, "read_body", unlimited)


def _m_plan_consumption(mp):
    def begin(self, plan_id, session, digest):
        p = self._p.get(plan_id)
        return ("ok", p) if p else ("plan_invalid", None)          # never leaves 'prepared': the plan is not consumed
    mp.setattr(rb.PlanStore, "begin", begin)


def _m_origin(mp):
    real = rb.RequestBoundaryMiddleware.check_peer

    def weakened(self, scope, h):
        h = {k: v for k, v in h.items() if k != "origin"}
        return real(self, scope, h)
    mp.setattr(rb.RequestBoundaryMiddleware, "check_peer", weakened)


def _m_host(mp):
    mp.setattr(rb, "parse_host", lambda v: "127.0.0.1")


def _m_peer(mp):
    mp.setattr(rb, "is_loopback_ip", lambda a: True)


def _m_dup_keys(mp):
    mp.setattr(rb, "_no_dups", lambda pairs: dict(pairs))


def _m_plan_required(mp):
    real = rb.PlanStore.begin
    mp.setattr(rb.PlanStore, "begin", lambda self, plan_id, session, digest: ("ok", types.SimpleNamespace(plan_id="x", execution_id="e", task_hash="t" * 64, state="executing", result=None)))
    mp.setattr(rb.PlanStore, "finish", lambda self, plan, result: None)
    mp.setattr(rb.PlanStore, "fail", lambda self, plan: None)
    assert real


def _m_duplicate_provider(mp):
    import src.api.app as app_mod
    real = app_mod.execute_authorized

    def twice(*a, **k):
        real(*a, **k)
        return real(*a, **k)
    mp.setattr(app_mod, "execute_authorized", twice)


MUTANTS = [("removed_session_check", _d_session, _m_session), ("removed_content_type_check", _d_content_type, _m_content_type),
           ("removed_byte_limit", _d_byte_limit, _m_byte_limit), ("removed_plan_consumption", _d_plan_consumption, _m_plan_consumption),
           ("removed_origin_check", _d_origin, _m_origin), ("removed_host_check", _d_host, _m_host), ("removed_loopback_peer_check", _d_peer, _m_peer),
           ("removed_duplicate_key_check", _d_dup_keys, _m_dup_keys), ("removed_plan_requirement", _d_plan_required, _m_plan_required),
           ("duplicated_provider_invocation", _d_duplicate_provider_invocation, _m_duplicate_provider)]


@pytest.mark.parametrize("name,detector,mutate", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_each_security_control_mutant_is_detected_and_the_control_passes_unmutated(name, detector, mutate, monkeypatch):
    detector()                                                          # the real implementation satisfies the detector
    mutate(monkeypatch)
    with pytest.raises(AssertionError):
        detector()                                                      # ... and the detector fails once the control is removed
