"""B7u3a - the request boundary is ON by default, including when dependencies are injected; the only opt-out is explicit and test-only.

This module is deliberately NOT in tests/conftest.py's BELOW_BOUNDARY_MODULES, so every app here uses the real default. Fakes + in-process TestClient only:
server-side acceptance/rejection and per-test spy counters. No browser claim is made here (see the B7u3a browser report). Developer-authored; not independent."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import src.api.app as app_module
from src.api import request_boundary as rb
from src.api.app import create_app
from src.api.local_server import main as local_main
from tests.conftest import BELOW_BOUNDARY_MODULES
from tests.test_b7u3_execution_request_boundary import CONFIRMED, HOST, LEGACY_Q, Rig, legacy_body
from tests.test_confirmed_query_api import narrative

ROOT = Path(__file__).resolve().parents[1]


def plain(rig, **kw):
    """What a caller with no session / a naive TestClient sends."""
    return rig.client.post("/query", content=json.dumps(legacy_body()).encode(), headers={"Host": HOST, "Content-Type": "application/json", **kw})


# ======================================================================= default enforcement (the B7u3 condition 1)

def test_module_default_constant_is_enforce_and_this_module_is_not_exempted():
    assert app_module.DEFAULT_REQUEST_BOUNDARY == "enforce"
    assert Path(__file__).stem not in BELOW_BOUNDARY_MODULES


def test_ordinary_factory_with_injected_dependencies_rejects_an_unauthenticated_legacy_query_with_zero_backend_work():
    rig = Rig("legacy", boundary=None)                              # create_app(dependencies=fakes) exactly as an ordinary caller writes it
    r = plain(rig)
    assert r.status_code == 401 and r.json() == {"status": "error", "error": "session_invalid"}
    assert rig.counts() == {"dense": 0, "xbrl": 0, "provider": 0, "cache": 0}


def test_ordinary_factory_confirmed_mode_rejects_a_valid_but_unprepared_digest_with_zero_backend_work():
    minted = Rig(CONFIRMED, boundary=None).login()                  # a legitimately prepared digest from ANOTHER app instance / session
    digest, plan, _ = minted.prepare()
    victim = Rig(CONFIRMED, boundary=None)
    body = json.dumps({"source_question": None, "task": narrative(), "confirmation_digest": digest}).encode()
    for headers in ({"Content-Type": "text/plain", "Origin": "null"}, {"Content-Type": "application/json"}, {"Content-Type": "application/json", "X-Plan-Id": plan}):
        r = victim.client.post("/query/execute", content=body, headers={"Host": HOST, **headers})
        assert r.status_code in (401, 403, 415), (headers, r.status_code)
    victim.login()
    r = victim.execute(digest, plan)                                # session present, digest valid, but this instance never prepared it
    assert r.json()["status"] == "rejected" and r.json()["reason_code"] == "plan_invalid"
    assert victim.untouched()


@pytest.mark.parametrize("mode", ["legacy", CONFIRMED])
def test_default_apps_work_normally_for_an_authorised_local_client(mode):
    rig = Rig(mode, boundary=None).login()
    if mode == "legacy":
        assert rig.post("/query", legacy_body()).json()["status"] == "answered" and rig.counts()["provider"] == 1
    else:
        d, plan, _ = rig.prepare()
        assert rig.execute(d, plan).json()["status"] == "answered" and rig.counts()["provider"] == 1


def test_explicit_off_is_the_only_opt_out_and_it_warns(caplog):
    caplog.set_level(logging.WARNING)
    off = Rig("legacy", boundary="off")
    assert off.app.state.request_boundary is None
    assert "request boundary DISABLED" in caplog.text
    r = off.client.post("/query", json=legacy_body())               # no session, odd Host: accepted ONLY because "off" was spelled out
    assert r.status_code == 200 and off.counts()["provider"] == 1


def test_off_cannot_be_used_when_real_dependencies_would_be_built():
    with pytest.raises(ValueError, match="test-only"):
        create_app(request_boundary="off")
    with pytest.raises(ValueError):
        create_app(settings=None, dependencies=None, request_boundary="off", query_contract=CONFIRMED)
    assert create_app().state.request_boundary is not None          # the real-dependency default (lifespan not started, so nothing is built)


def test_local_server_always_enforces_binds_loopback_and_offers_no_opt_out(monkeypatch):
    seen = {}
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    assert local_main(["--port", "8123"]) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8123 and seen["workers"] == 1 and seen["proxy_headers"] is False
    assert seen["app"].state.request_boundary is not None
    with pytest.raises(SystemExit):
        local_main(["--request-boundary", "off"])                    # no such flag exists
    for host in ("0.0.0.0", "::", "192.168.0.4", "example.com"):
        seen.clear()
        assert local_main(["--host", host]) == 2 and not seen


def test_conftest_exemption_table_is_small_explicit_and_excludes_the_boundary_modules():
    assert len(BELOW_BOUNDARY_MODULES) == 15 and all(BELOW_BOUNDARY_MODULES.values())
    for name in BELOW_BOUNDARY_MODULES:
        assert (ROOT / "tests" / f"{name}.py").is_file(), name
        assert not name.startswith(("test_b7u3", "test_b7u3a")) and name != "test_api_retrieval_cache_integration"


# ======================================================================= injected-dependency cache integration (boundary ON)

def test_boundary_on_cache_integration_with_injected_dependencies_is_scoped_and_bad_requests_cost_nothing():
    rig = Rig("legacy", boundary=None).login()
    fy19, fy18 = LEGACY_Q, LEGACY_Q.replace("fiscal 2019", "fiscal 2018")
    a = rig.post("/query", {"question": fy19}).json()
    b = rig.post("/query", {"question": fy19}).json()
    assert a["status"] == b["status"] == "answered"
    assert len(rig.retr.calls) == 1 and rig.prov.calls == 2                       # second identical query: dense skipped (cache hit), generation NOT skipped
    c = rig.post("/query", {"question": fy18}).json()
    assert c["status"] == "answered" and len(rig.retr.calls) == 2                   # a different fiscal year is a different cache identity
    assert all(f.get("cik") == 111 for _, f in rig.retr.calls) and [f.get("fiscal_year") for _, f in rig.retr.calls] == [2019, 2018]
    assert all(x.startswith("d1.htm") for x in a["citations"]) and all(x.startswith("d2.htm") for x in c["citations"])     # no cross-FY contamination
    assert rig.cache.stats()["hits"] == 1 and rig.cache.stats()["stores"] == 2
    before, plans = rig.counts(), rig.boundary.plans.snapshot()
    bad = [
        rig.client.post("/query", content=json.dumps({"question": fy19}).encode(), headers=rig.h(token=None)),
        rig.client.post("/query", content=json.dumps({"question": fy19}).encode(), headers=rig.h(ctype="text/plain")),
        rig.client.post("/query", content=json.dumps({"question": fy19}).encode(), headers=rig.h(origin="https://evil.invalid")),
        rig.client.post("/query", content=json.dumps({"question": fy19}).encode(), headers={**rig.h(), "Host": "evil.invalid"}),
        rig.post("/query", b'{"question": "x", "question": "y"}'),
    ]
    assert [r.status_code for r in bad] == [401, 415, 403, 403, 400]
    assert rig.counts() == before and rig.boundary.plans.snapshot() == plans


# ======================================================================= exact limit edges (configured defaults)

def test_configured_defaults_are_the_approved_values():
    c = rb.BoundaryConfig()
    assert (c.max_body_bytes, c.exec_per_min, c.max_inflight_exec) == (64 * 1024, 30, 4)
    assert c.require_loopback_client is True and c.allowed_hostnames == rb.LOOPBACK_HOSTNAMES


def _body_of_size(n):
    pad = n - len(b'{"question": ""}')
    body = b'{"question": "' + b"a" * pad + b'"}'
    assert len(body) == n
    return body


def test_exactly_64_kib_passes_transport_and_one_byte_more_is_413_with_zero_backend():
    rig = Rig("legacy", boundary=None).login()
    ok = rig.post("/query", _body_of_size(64 * 1024))
    assert ok.status_code == 200 and ok.json()["status"] == "rejected" and ok.json()["reason_code"] == "input_too_long"      # passed transport; the input guard refused it
    assert rig.untouched()
    over = rig.post("/query", _body_of_size(64 * 1024 + 1))
    assert over.status_code == 413 and over.json()["error"] == "body_too_large" and rig.untouched()
    def chunks(n):
        b = _body_of_size(n)
        for i in range(0, len(b), 4096):
            yield b[i:i + 4096]
    assert rig.client.post("/query", content=chunks(64 * 1024), headers=rig.h()).status_code == 200
    assert rig.client.post("/query", content=chunks(64 * 1024 + 1), headers=rig.h()).status_code == 413
    assert rig.untouched()


def test_exec_rate_limit_edge_is_exactly_the_configured_count_and_prepare_is_not_counted_against_it():
    clock = type("C", (), {"t": 1000.0, "__call__": lambda self: self.t})()
    rig = Rig(CONFIRMED, cfg=rb.BoundaryConfig(clock=clock, exec_per_min=2, prepare_per_min=50)).login()
    plans = [rig.prepare() for _ in range(5)]                       # 5 prepares do not consume the 2 execution slots
    assert all(p[2].status_code == 200 for p in plans)
    assert rig.execute(plans[0][0], plans[0][1]).status_code == 200
    assert rig.execute(plans[1][0], plans[1][1]).status_code == 200
    third = rig.execute(plans[2][0], plans[2][1])
    assert third.status_code == 429 and third.json()["error"] == "rate_limited" and rig.counts()["provider"] == 2


# ======================================================================= mutant for the new control

def _d_default():
    rig = Rig("legacy", boundary=None)
    r = plain(rig)
    assert r.status_code == 401 and rig.untouched()


def test_removing_default_enforcement_is_detected(monkeypatch):
    _d_default()
    monkeypatch.setattr(app_module, "DEFAULT_REQUEST_BOUNDARY", "off")      # the old "injection means trusted" behaviour
    with pytest.raises(AssertionError):
        _d_default()


def test_allowing_off_on_the_real_dependency_path_is_detected(monkeypatch):
    def d():
        try:
            create_app(request_boundary="off")
        except ValueError:
            return
        raise AssertionError("request_boundary='off' was accepted on the real-dependency path")
    d()
    monkeypatch.setattr(app_module, "_resolve_boundary", lambda rbd, deps: None if rbd == "off" else rb.RequestBoundary())
    with pytest.raises(AssertionError):
        d()


# ======================================================================= found by the real-browser run: cross-site top-level NAVIGATION to the static shell

@pytest.mark.parametrize("sfs", ["cross-site", "same-site", "none", "same-origin"])
def test_safe_get_navigation_to_the_static_shell_is_not_blocked_by_sec_fetch_site(sfs):
    """A link or bookmark opening the UI sends Sec-Fetch-Site: cross-site on a GET. That must load (the page cannot be read cross-site and runs nothing); the
    same header on a state-changing request must still be refused."""
    rig = Rig("legacy", boundary=None)
    r = rig.client.get("/", headers={"Host": HOST, "Sec-Fetch-Site": sfs})
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert rig.client.get("/health", headers={"Host": HOST, "Sec-Fetch-Site": sfs}).status_code == 200
    rig.login()
    post = rig.post("/query", legacy_body(), extra={"Sec-Fetch-Site": sfs})
    assert (post.status_code == 200) == (sfs in ("same-origin", "none")), (sfs, post.status_code)
    if sfs in ("cross-site", "same-site"):
        assert post.json()["error"] == "cross_site_request"
    # Host / Origin / peer still apply to GETs
    assert rig.client.get("/", headers={"Host": "evil.invalid"}).status_code == 403
    assert rig.client.get("/status", headers={"Host": HOST, "Origin": "https://evil.invalid"}).status_code == 403
