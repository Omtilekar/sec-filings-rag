"""Regression tests for the evidence and product-workbench endpoints."""

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.sql.xbrl_lookup import XbrlLookupResult


class _Security:
    def status_snapshot(self):
        return {
            "enabled": True,
            "mode": "observe",
            "telemetry": {"scans": 7, "blocked_candidates": 2, "suspicious_candidates": 3, "poison_signal_count": 1},
        }


class _Deps:
    retrieval_security_guard = _Security()

    def status_snapshot(self):
        return {"dependencies": {"fake": True}, "config": {"generation_provider": "local"}}

    def close(self):
        pass


class _ChartPolicy:
    class _Understanding:
        resolved_ciks = (320193, 1318605)
        fiscal_years = (2016, 2020)

    def understanding(self, question):
        return self._Understanding()


class _ChartIndex:
    def lookup(self, *, cik, fiscal_year, tag):
        if tag != "Revenues":
            return XbrlLookupResult(outcome="not_found", cik=cik, fiscal_year=fiscal_year, tag=tag)
        return XbrlLookupResult(
            outcome="found", cik=cik, fiscal_year=fiscal_year, tag=tag,
            value=float(cik + fiscal_year), unit="USD", adsh=f"adsh-{cik}-{fiscal_year}",
            company="APPLE INC" if cik == 320193 else "TESLA, INC.",
        )


class _ChartDeps(_Deps):
    scope_policy = _ChartPolicy()
    xbrl_index = _ChartIndex()


def _client():
    return TestClient(create_app(dependencies=_Deps(), request_boundary="off"))


def test_dashboard_endpoints_are_read_only_and_have_aggregate_payloads():
    with _client() as client:
        overview = client.get("/dashboard/overview")
        evaluation = client.get("/dashboard/evaluation")
        coverage = client.get("/dashboard/coverage")
    assert overview.status_code == 200
    assert overview.json()["security"]["telemetry"]["blocked_candidates"] == 2
    assert evaluation.status_code == 200 and evaluation.json()["models"]
    assert coverage.status_code == 200 and coverage.json()["inventory"]["observed_pairs"] > 0
    assert coverage.json()["freshness"]["state"] == "unverified"


def test_claim_verifier_reports_structure_without_claiming_entailment():
    with _client() as client:
        response = client.post(
            "/verify/claims",
            json={"answer": "Revenue increased. [320193_2020.htm::chunk1]", "citations": ["320193_2020.htm::chunk1"]},
        )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "verified_structure"
    assert body["mechanical_only"] is True
    assert "entailment" in body["note"]


def test_evidence_endpoint_explains_dense_and_structured_citation_shapes():
    with _client() as client:
        dense = client.get("/evidence", params={"citation": "320193_2020.htm::chunk1"}).json()
        structured = client.get("/evidence", params={"citation": "0000320193-20-000001"}).json()
    assert dense["kind"] == "dense_filing_chunk"
    assert structured["kind"] == "structured_filing_fact"


def test_chart_request_uses_exact_xbrl_points_without_generation():
    with TestClient(create_app(dependencies=_ChartDeps(), request_boundary="off")) as client:
        response = client.post("/query", json={"question": "Prepare a bar chart for Apple's vs Tesla revenue from 2016 to 2020"})
        checked = client.post("/verify/claims", json=response.json())
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    assert body["route"] == "structured_xbrl_chart"
    assert body["chart"]["type"] == "bar"
    assert len(body["chart"]["series"]) == 2
    assert len(body["citations"]) == 10
    assert checked.json()["status"] == "verified_structure"
    assert all(row["status"] == "verified_exact_fact" for row in checked.json()["claims"])
