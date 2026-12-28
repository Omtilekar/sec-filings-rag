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
from src.api.analytics import parse, years_in
from src.router.understanding import normalize_query
from src.sql.annual_facts import METRICS, Metric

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
                        metric = next((m for m in METRICS if tag in m.tags or series.get("metric") in m.tags), Metric(tag, tag, "", (tag,)))
                        exact = _exact_point(deps, cik=int(series["cik"]), year=int(year), metric=metric)
                        status = "verified_exact_fact" if exact is not None and (exact["value"], exact["citation"]) == (value, citation) else "fact_mismatch"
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


MAX_CHART_COMPANIES, MAX_CHART_YEARS, MAX_CHART_METRICS = 6, 12, 4
_CHART_NOUN = r"(?:bar\s+|line\s+)?(?:charts?|graphs?|plots?)"
# A request to draw something. "The graph on page 40 of Apple's 10-K" and "plot of land" are questions about a filing, not requests.
_CHART_INTENT_RE = re.compile(
    rf"\b(?:prepare|create|generate|make|draw|build|produce|show|give|display|provide|need|want|render)\b(?:\s+(?!in\b|from\b|the\b)[\w'-]+){{0,4}}?\s+{_CHART_NOUN}\b"
    rf"|^\s*(?:please\s+|(?:can|could)\s+you\s+(?:please\s+)?)?(?:chart|plot|graph|visuali[sz]e)\b|\b(?:as|in|with)\s+an?\s+(?:simple\s+)?{_CHART_NOUN}\b"
    r"|\b(?:bar|line)\s+chart\s+(?:of|for|comparing|showing)\b|\band\s+(?:chart|plot|graph|visuali[sz]e)\b", re.I)
# A question about a chart drawn earlier. Requests are independent, so there is no earlier chart to look at.
_CHART_FOLLOW_UP_RE = re.compile(r"\b(?:the|this|that)\s+(?:[\w'-]+\s+){0,5}?chart\b|\bchart\s+values?\b", re.I)
_FILING_RE = re.compile(r"\b(?:10-?[kq]|filings?|annual\s+report|items?\s+\d|md\s*&\s*a|page|performance\s+graph)\b", re.I)


def _exact_point(deps, *, cik: int, year: int, metric: Metric) -> dict | None:
    """The reported figure for one bar, or None. Uses the 10-K fact store when the deployment has one, else the exact-fact index."""
    store = getattr(getattr(deps, "analytics", None), "store", None)
    if store is not None:
        fact = store.annual(cik, year, metric)
        return None if fact is None else {"company": fact.company, "value": fact.value, "unit": fact.unit, "citation": fact.adsh, "tag": fact.tag}
    for tag in metric.tags:
        try:
            result = deps.xbrl_index.lookup(cik=cik, fiscal_year=year, tag=tag)
        except Exception:  # noqa: BLE001 - preserve an unavailable point
            continue
        if getattr(result, "outcome", None) == "found" and check_structured_numeric_output(result).allowed:
            return {"company": result.company, "value": result.value, "unit": result.unit, "citation": result.adsh, "tag": tag}
    return None


def _no_chart(code: str, answer: str) -> dict:
    return {"status": "rejected", "reason_code": code, "answer": answer, "citations": [], "chart": None}


def chart_xbrl(question: str, deps=None) -> dict | None:
    """Turn an explicit chart request into exact XBRL points.

    Returns None for ordinary questions so the normal query path remains
    unchanged. Chart requests never call retrieval or a generation provider.
    Missing company/year tuples are returned as null values, never zero-filled
    or interpolated. The caller runs the input guard first.
    """
    if not isinstance(question, str):
        return None
    if not re.search(r"\b(?:charts?|graphs?|plots?|visuali[sz]e)\b", question, re.I):
        return None
    policy = getattr(deps, "scope_policy", None)
    understanding = policy.understanding(question) if policy is not None and hasattr(policy, "understanding") else None
    plan = parse(question, understanding)   # plan.text has company names masked: Chart Industries is not a chart
    asks = bool(_CHART_INTENT_RE.search(plan.text))
    if not asks and not (_CHART_FOLLOW_UP_RE.search(plan.text) and not _FILING_RE.search(plan.text)):
        return None
    ciks, metrics = list(plan.ciks), list(plan.metrics)
    years = list(years_in(normalize_query(question).casefold()) or sorted({int(y) for y in getattr(understanding, "fiscal_years", ()) or ()}))
    if not asks:
        if ciks and metrics and years and plan.understood:
            return None   # complete on its own: answered as a figure question
        return _no_chart("chart_context_required", "Each question is answered on its own, so an earlier chart is not available here. Name the companies, the figure and the fiscal "
                         "years to get the exact values with their accession numbers. Every bar is a figure reported in a 10-K, never an estimate; a year without an exact "
                         "figure is left empty, not drawn as zero.")
    if plan.ratios or plan.quarters or plan.ops & {"cagr", "growth"}:
        return None   # calculated figures are answered as text with their formula
    analytics = getattr(deps, "analytics", None)
    if analytics is not None:
        checked = analytics.answer(question, understanding)
        if checked is not None and checked.status == "rejected":
            return _no_chart(checked.reason_code, checked.answer)
        if checked is None:
            return _no_chart("chart_scope_incomplete", "This chart request was not fully understood. A chart needs named SEC companies, fiscal years and one or more of: "
                             + ", ".join(m.label for m in METRICS) + ". Products, segments and other figures cannot be charted.")
    if not ciks or not years or not metrics:
        return _no_chart("chart_scope_incomplete", "A chart needs recognized SEC companies, at least one figure such as revenue, and at least one fiscal year.")
    if len(ciks) > MAX_CHART_COMPANIES or len(years) > MAX_CHART_YEARS:
        return _no_chart("chart_scope_too_large", f"The chart is limited to {MAX_CHART_COMPANIES} companies and {MAX_CHART_YEARS} fiscal years per request.")
    if len(metrics) > MAX_CHART_METRICS:
        return _no_chart("chart_metric_limit", f"A chart can contain at most {MAX_CHART_METRICS} requested figures.")
    if analytics is None and getattr(deps, "xbrl_index", None) is None:
        return _no_chart("chart_data_unavailable", "The structured SEC facts index is not available in this deployment.")
    series, citations, missing = [], [], []
    names = {cik: f"CIK {cik}" for cik in ciks}
    for cik in ciks:
        for metric in metrics:
            values = []
            for year in years:
                point = _exact_point(deps, cik=cik, year=year, metric=metric)
                if point is None:
                    missing.append((cik, metric.label, year))
                    values.append({"year": year, "value": None, "unit": None, "citation": None, "tag": metric.tags[0]})
                    continue
                names[cik] = point.pop("company") or names[cik]
                citations.append(point["citation"])
                values.append({"year": year, **point})
            series.append({"cik": cik, "metric": metric.tags[0], "label": metric.label, "values": values})
    if not citations:
        return _no_chart("chart_data_unavailable", "No exact facts were found for the requested figures and years.")
    for one in series:
        one["company"] = names[one["cik"]]
        one["name"] = one["company"] if len(metrics) == 1 else f"{one['company']} — {one['label']}"
    note = "Exact figures from each year's 10-K, in USD. Missing points are not estimated. "
    note += ("Missing: " + "; ".join(f"{names[cik]} {label} {year}" for cik, label, year in missing) + ".") if missing else "No year is missing."
    label = ", ".join(m.label for m in metrics)
    span = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
    answer = f"Bar chart of {label}, {', '.join(names.values())}, fiscal {span}. {note}"
    if analytics is not None:
        answer += "\n\n" + checked.answer
    return {
        "status": "answered", "reason_code": None, "answer": answer, "citations": list(dict.fromkeys(citations)),
        "chart": {"type": "bar", "title": f"{label[0].upper()}{label[1:]} by company and fiscal year", "metric": metrics[0].tags[0], "metrics": [m.tags[0] for m in metrics],
                  "years": years, "series": series, "note": note},
    }
