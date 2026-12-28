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
from src.guards.output import check_structured_numeric_output
from src.api.service import REVENUE_TAGS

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


def verify_claims(body: dict | None, deps=None) -> dict:
    body = body if isinstance(body, dict) else {}
    chart = body.get("chart")
    if isinstance(chart, dict):
        index = getattr(deps, "xbrl_index", None) if deps is not None else None
        rows = []
        mismatches = 0
        missing = 0
        for series in chart.get("series", []):
            company = series.get("name") or f"CIK {series.get('cik')}"
            for point in series.get("values", []):
                year = point.get("year")
                value = point.get("value")
                citation = point.get("citation")
                if value is None:
                    missing += 1
                    rows.append({"claim": f"{company}, fiscal year {year}: no exact fact displayed", "citations": [], "status": "missing_exact_fact"})
                    continue
                status = "citation_present" if citation else "uncited_fact"
                if index is not None and citation:
                    tag = point.get("tag") or chart.get("metric", "Revenues")
                    try:
                        result = index.lookup(cik=int(series["cik"]), fiscal_year=int(year), tag=tag)
                        if getattr(result, "outcome", None) != "found" and tag == "Revenues":
                            result = index.lookup(cik=int(series["cik"]), fiscal_year=int(year), tag="RevenueFromContractWithCustomerExcludingAssessedTax")
                        status = "verified_exact_fact" if getattr(result, "outcome", None) == "found" and getattr(result, "value", None) == value and getattr(result, "adsh", None) == citation else "fact_mismatch"
                    except (TypeError, ValueError, AttributeError):
                        status = "fact_unavailable"
                if status not in {"verified_exact_fact", "citation_present"}:
                    mismatches += 1
                rows.append({"claim": f"{company}, fiscal year {year}: {value} {point.get('unit') or ''}".strip(),
                             "citations": [citation] if citation else [], "status": status})
        return {
            "status": "verified_structure" if mismatches == 0 else "needs_review",
            "claims": rows,
            "parsed_citations": [value for value in body.get("citations", []) if isinstance(value, str)],
            "unknown_citations": [],
            "malformed_attempts": [],
            "mechanical_only": True,
            "note": f"Verified exact XBRL value and accession pairs for displayed bars where the active index was available. {missing} requested point(s) were unavailable and were not treated as zero. This is mechanical provenance verification, not investment advice.",
        }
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


_CHART_INTENT_RE = re.compile(r"\b(?:bar\s+chart|chart|plot|graph|visuali[sz]e)\b", re.I)
_CHART_COMPARISON_RE = re.compile(r"\b(?:vs\.?|versus|compare|between|against)\b", re.I)
_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*(?:to|through|until|-)\s*((?:19|20)\d{2})\b", re.I)
_CHART_TAGS = (
    (re.compile(r"\b(?:revenue|revenues|sales)\b", re.I), "Revenues"),
    (re.compile(r"\boperating\s+(?:income|profit)\b", re.I), "OperatingIncomeLoss"),
    (re.compile(r"\b(?:net income|net earnings)\b", re.I), "NetIncomeLoss"),
    (re.compile(r"\b(?:total\s+)?assets\b", re.I), "Assets"),
    (re.compile(r"\b(?:total\s+)?liabilities\b", re.I), "Liabilities"),
    (re.compile(r"\b(?:cash|cash and cash equivalents)\b", re.I), "CashAndCashEquivalentsAtCarryingValue"),
)


def _chart_years(question: str, understanding) -> list[int]:
    match = _YEAR_RANGE_RE.search(question)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        step = 1 if end >= start else -1
        return list(range(start, end + step, step))
    values = getattr(understanding, "fiscal_years", ()) if understanding is not None else ()
    return sorted({int(value) for value in values})


def _chart_metrics(question: str) -> list[str]:
    return list(dict.fromkeys(tag for pattern, tag in _CHART_TAGS if pattern.search(question)))


def _chart_companies(question: str, understanding, gazetteer=None) -> list[int]:
    """Keep only registrants explicitly mentioned by the user.

    The authoritative understanding can contain resolver candidates from
    neighboring names. For a chart, those candidates must never become extra
    plotted series.
    """
    out: list[int] = []
    words = set(re.findall(r"[a-z0-9]+", question.casefold()))
    if gazetteer is not None and hasattr(gazetteer, "entries"):
        ignored = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "the", "and"}
        for name, cik in gazetteer.entries():
            name_words = [word for word in re.findall(r"[a-z0-9]+", str(name).casefold()) if word not in ignored]
            if name_words and any(word in words for word in name_words):
                if int(cik) not in out:
                    out.append(int(cik))
        if out:
            return out
    for mention in getattr(understanding, "company_mentions", ()) or ():
        mention_words = [word for word in re.findall(r"[a-z0-9]+", str(getattr(mention, "name", "")).casefold())
                         if word not in {"inc", "corp", "corporation", "co", "company", "ltd", "limited"}]
        if mention_words and not any(word in words for word in mention_words):
            continue
        for cik in getattr(mention, "ciks", ()) or ():
            if int(cik) not in out:
                out.append(int(cik))
    if out:
        return out
    return list(dict.fromkeys(int(value) for value in getattr(understanding, "resolved_ciks", ()) or ()))


def _chart_lookup(index, *, cik: int, year: int, tag: str):
    tags = REVENUE_TAGS if tag == "Revenues" else (tag,)
    for candidate in tags:
        try:
            result = index.lookup(cik=cik, fiscal_year=year, tag=candidate)
        except Exception:  # noqa: BLE001 - preserve an unavailable point
            continue
        if getattr(result, "outcome", None) == "found" and check_structured_numeric_output(result).allowed:
            return result, candidate
    return None, tag


def chart_xbrl(question: str, deps=None) -> dict | None:
    """Turn an explicit chart request into exact XBRL points.

    Returns None for ordinary questions so the legacy query path remains
    unchanged. Chart requests never call retrieval or a generation provider.
    Missing company/year tuples are returned as null values, never zero-filled
    or interpolated.
    """
    if not isinstance(question, str) or not _CHART_INTENT_RE.search(question):
        return None
    policy = getattr(deps, "scope_policy", None) if deps is not None else None
    understanding = policy.understanding(question) if policy is not None and hasattr(policy, "understanding") else None
    ciks = _chart_companies(question, understanding, getattr(deps, "gazetteer", None))
    years = _chart_years(question, understanding)
    metrics = _chart_metrics(question)
    if not ciks or not years or not metrics:
        return {
            "status": "rejected",
            "reason_code": "chart_scope_incomplete",
            "answer": "A chart needs recognized SEC companies, one metric, and at least one fiscal year.",
            "citations": [],
            "chart": None,
        }
    if _CHART_COMPARISON_RE.search(question) and len(ciks) < 2:
        return {
            "status": "rejected",
            "reason_code": "chart_company_required",
            "answer": "I could not resolve two SEC companies for that comparison. Use company names or CIKs from the SEC corpus.",
            "citations": [],
            "chart": None,
        }
    if len(ciks) > 6 or len(years) > 12:
        return {
            "status": "rejected",
            "reason_code": "chart_scope_too_large",
            "answer": "The chart is limited to 6 companies and 12 fiscal years per request.",
            "citations": [],
            "chart": None,
        }
    index = getattr(deps, "xbrl_index", None) if deps is not None else None
    if index is None:
        return {
            "status": "rejected",
            "reason_code": "chart_data_unavailable",
            "answer": "The structured SEC facts index is not available in this deployment.",
            "citations": [],
            "chart": None,
        }
    if len(metrics) > 4:
        return {
            "status": "rejected", "reason_code": "chart_metric_limit",
            "answer": "A chart can contain at most four requested metrics.", "citations": [], "chart": None,
        }
    points = []
    citations = []
    series = []
    for cik in ciks:
        for tag in metrics:
            rows = []
            company = f"CIK {cik}"
            for year in years:
                result, used_tag = _chart_lookup(index, cik=cik, year=year, tag=tag)
                if result is not None:
                    company = result.company or company
                    citation = result.adsh
                    if citation and citation not in citations:
                        citations.append(citation)
                    point = {"year": year, "value": result.value, "unit": result.unit,
                             "citation": citation, "tag": used_tag}
                else:
                    point = {"year": year, "value": None, "unit": None, "citation": None, "tag": used_tag}
                rows.append(point)
            series_name = company if len(metrics) == 1 else f"{company} — {tag}"
            series.append({"name": series_name, "company": company, "cik": cik, "metric": tag, "values": rows})
            points.extend({**point, "cik": cik, "company": company, "metric": tag} for point in rows)
    found = [point for point in points if point["value"] is not None]
    if not found:
        return {
            "status": "rejected",
            "reason_code": "chart_data_unavailable",
            "answer": f"No exact facts were found for the requested metrics and years.",
            "citations": [],
            "chart": None,
        }
    missing = sum(point["value"] is None for point in points)
    note = "Exact XBRL facts only; missing points are not estimated."
    if missing:
        note += f" {missing} requested point(s) were unavailable in the current index."
    metric_label = ", ".join(metrics)
    return {
        "status": "answered",
        "reason_code": None,
        "answer": f"Prepared an exact SEC XBRL bar chart for {metric_label} across {len(ciks)} compan{'y' if len(ciks) == 1 else 'ies'} and {len(years)} fiscal years. {note}",
        "citations": citations,
        "chart": {"type": "bar", "title": f"{metric_label} by company and fiscal year", "metric": metrics[0], "metrics": metrics, "years": years,
                  "series": series, "note": note},
    }
