"""Read-only product insights for the evidence and evaluation workbench.

These helpers deliberately consume committed result artifacts and already-open
runtime objects. They never start a model, open a new database, or make a paid
provider call.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from src.generation.citations import parse_citations
from src.eval.citation_integrity import detect_citation_attempts

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"


@lru_cache(maxsize=32)
def _read_json(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _artifact(name: str) -> dict:
    return _read_json(str(RESULTS / name))


def _cost_settings() -> dict:
    def number(name: str) -> float | None:
        raw = os.getenv(name, "").strip()
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            return None
        return value if value >= 0 else None

    input_rate = number("LLM_INPUT_USD_PER_1M_TOKENS")
    output_rate = number("LLM_OUTPUT_USD_PER_1M_TOKENS")
    sample_input, sample_output = 900, 250
    per_query = None
    if input_rate is not None and output_rate is not None:
        per_query = (sample_input * input_rate + sample_output * output_rate) / 1_000_000
    return {
        "provider": os.getenv("GENERATION_PROVIDER") or "local",
        "model": os.getenv("GENERATION_MODEL") or "not configured",
        "currency": "USD",
        "pricing_configured": per_query is not None,
        "input_usd_per_1m_tokens": input_rate,
        "output_usd_per_1m_tokens": output_rate,
        "sample_tokens": {"input": sample_input, "output": sample_output},
        "estimated_usd_per_query": per_query,
        "note": "Local inference excludes electricity and hardware depreciation. Set LLM_INPUT_USD_PER_1M_TOKENS and LLM_OUTPUT_USD_PER_1M_TOKENS for provider pricing.",
    }


def _security_snapshot(deps) -> dict:
    guard = getattr(deps, "retrieval_security_guard", None) if deps is not None else None
    if guard is not None:
        try:
            return guard.status_snapshot()
        except Exception:  # noqa: BLE001 - dashboard must never break the API
            pass
    return {"enabled": False, "mode": "unavailable", "telemetry": {}}


def dashboard_overview(deps=None) -> dict:
    deployment = _artifact("phase_4_11_deployment_summary.json")
    rust = _artifact("rust_python_comparison_2026-12-27.json")
    runtime = deps.status_snapshot() if deps is not None and hasattr(deps, "status_snapshot") else {}
    return {
        "generated_from": "committed artifacts + current runtime snapshot",
        "runtime": runtime,
        "cost": _cost_settings(),
        "security": _security_snapshot(deps),
        "deployment": {
            "status": deployment.get("status"),
            "target": deployment.get("target"),
            "cloud_resources_created": deployment.get("cloud_resources_created", False),
            "container_image": deployment.get("container_image", {}),
        },
        "rust_port": {
            "parity": rust.get("parity", {}),
            "footprint": rust.get("footprint", {}),
            "feature_coverage": rust.get("feature_coverage", {}),
        },
    }


def evaluation_dashboard() -> dict:
    models = _artifact("model_comparison_2026-12-27.json")
    engines = _artifact("engine_comparison_2026-12-27.json")
    deployment = _artifact("phase_4_11_deployment_summary.json")
    rust = _artifact("rust_python_comparison_2026-12-27.json")
    return {
        "models": models.get("models", []),
        "engines": engines.get("native_format_comparison", []),
        "question_set": models.get("question_set", {}),
        "selection_rule": models.get("selection_rule"),
        "test_gates": deployment.get("regression_gates", {}),
        "rust_parity": rust.get("parity", {}),
        "note": "Selecting a row here is a reproducible comparison preview. It does not start a paid generation run.",
    }


@lru_cache(maxsize=1)
def coverage_dashboard(deps=None) -> dict:
    inventory = _read_json(str(CONFIGS / "group3_dense_coverage_inventory_v1.json"))
    pairs = inventory.get("pairs", [])
    ciks = {row[0] for row in pairs if isinstance(row, list) and len(row) >= 3}
    years = {row[1] for row in pairs if isinstance(row, list) and len(row) >= 3}
    chunks = sum(int(row[2]) for row in pairs if isinstance(row, list) and len(row) >= 3 and isinstance(row[2], int | float))
    summary = _artifact("phase_4_4_full_corpus_vector_index_summary.json")
    deployment = _artifact("phase_4_11_deployment_summary.json")
    runtime = deps.status_snapshot() if deps is not None and hasattr(deps, "status_snapshot") else {}
    running_identity = runtime.get("config", {}).get("dense_index_identity_hash")
    artifact_identity = inventory.get("index_identity_hash")
    freshness_state = "unverified" if not running_identity else ("fresh" if running_identity == artifact_identity else "stale")
    return {
        "inventory": {
            "format": inventory.get("format"),
            "complete": inventory.get("complete", False),
            "index_identity_hash": inventory.get("index_identity_hash"),
            "observed_pairs": len(pairs),
            "companies": len(ciks),
            "fiscal_years": len(years),
            "min_fiscal_year": min(years) if years else None,
            "max_fiscal_year": max(years) if years else None,
            "observed_chunks": chunks,
            "note": inventory.get("note"),
        },
        "production_artifact": {
            "vector_count": summary.get("vector_count"),
            "database_size_bytes": summary.get("database_size_bytes"),
            "embedding_model": summary.get("embedding_model"),
            "search_mode": summary.get("search_mode"),
            "p95_search_ms": summary.get("search_diagnostic", {}).get("p95_ms"),
        },
        "serving_snapshot": deployment.get("dense_index_identity", {}),
        "freshness": {
            "artifact_created_at_utc": summary.get("created_at_utc"),
            "deployment_status": deployment.get("status"),
            "state": freshness_state,
            "artifact_index_identity": artifact_identity,
            "running_index_identity": running_identity,
            "stale_definition": "A snapshot is stale when its index identity differs from the running status identity or its refresh SLA expires.",
        },
    }


def evidence_detail(citation: str) -> dict:
    value = citation.strip()
    match = re.fullmatch(r"(.+?)::(chunk\d+)", value)
    if match:
        return {
            "citation": value,
            "kind": "dense_filing_chunk",
            "document_id": match.group(1),
            "chunk": match.group(2),
            "verification": "syntactically valid citation identity; excerpt lookup requires the active index",
        }
    return {
        "citation": value,
        "kind": "structured_filing_fact",
        "verification": "accession-style citation; structured provenance is checked by the XBRL route",
    }


def verify_claims(body: dict | None) -> dict:
    body = body if isinstance(body, dict) else {}
    answer = body.get("answer") if isinstance(body.get("answer"), str) else ""
    supplied = {str(value) for value in body.get("citations", []) if isinstance(value, str)}
    parsed = parse_citations(answer)
    attempts = detect_citation_attempts(answer)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    rows = []
    for sentence in sentences:
        sentence_citations = parse_citations(sentence)
        citation_only = bool(sentence_citations) and not re.sub(r"\[[^\[\]]+\]", "", sentence).strip()
        if citation_only and rows:
            rows[-1]["citations"] = list(dict.fromkeys(rows[-1]["citations"] + sentence_citations))
            rows[-1]["status"] = "citation_present"
            continue
        rows.append({
            "claim": sentence,
            "citations": sentence_citations,
            "status": "citation_present" if sentence_citations else "uncited_claim",
        })
    unknown = sorted(set(parsed) - supplied) if supplied else parsed
    malformed = [attempt.raw for attempt in attempts if not attempt.strict_valid]
    status = "verified_structure" if not unknown and not malformed and all(row["citations"] for row in rows) else "needs_review"
    return {
        "status": status,
        "claims": rows,
        "parsed_citations": parsed,
        "unknown_citations": unknown,
        "malformed_attempts": malformed,
        "mechanical_only": True,
        "note": "This verifies citation structure and supplied citation identity. It does not prove factual entailment between a claim and an excerpt.",
    }


def compare_xbrl(body: dict | None, deps=None) -> dict:
    body = body if isinstance(body, dict) else {}
    try:
        ciks = [int(value) for value in body.get("ciks", [])][:4]
        years = [int(value) for value in body.get("years", [])][:8]
    except (TypeError, ValueError):
        return {"status": "invalid", "error": "CIKs and years must be integers"}
    concept = str(body.get("concept", "Revenues"))[:120]
    if not ciks or not years:
        return {"status": "invalid", "error": "Choose at least one CIK and one fiscal year"}
    index = getattr(deps, "xbrl_index", None) if deps is not None else None
    if index is None:
        return {"status": "unavailable", "error": "The XBRL index is not ready in this process", "concept": concept}
    points = []
    for cik in ciks:
        for year in years:
            try:
                result = index.lookup(cik=cik, fiscal_year=year, tag=concept)
            except Exception:  # noqa: BLE001 - user-facing dashboard result
                continue
            if getattr(result, "outcome", None) == "found":
                points.append({"cik": cik, "fiscal_year": year, "company": result.company, "value": result.value, "unit": result.unit, "citation": result.adsh})
    return {
        "status": "ok",
        "concept": concept,
        "points": points,
        "requested": {"ciks": ciks, "years": years},
        "note": "Values come from the structured XBRL index. Missing points mean no approved exact tuple was found; no interpolation was performed.",
    }
