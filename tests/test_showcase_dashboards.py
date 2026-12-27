"""Regression tests for the evidence and product-workbench endpoints."""

from fastapi.testclient import TestClient

from src.api.app import create_app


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
