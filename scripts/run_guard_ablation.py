"""Measure one guard configuration; run twice with --guards-disabled '' and all.

A scores exact Decimal numeric tokens after removing commas/$ and expanding
thousand/million/billion/trillion (case insensitive); no rounding tolerance.
B maps cited document_id::chunk_local_id to chunk_uid using the actual retrieved
rows (production.py::derive_citation_id; lancedb_index_full.EXPECTED_COLUMNS).
Registry gold_chunk_ids are chunk_uid hashes; custom citation-shaped gold IDs
also compare directly. Gold-document scoring compares document_id prefixes.
C-G are descriptive counts, never pass/fail. Empty custom categories are unscored.
Only the lead runs this against the real index and local Ollama.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COVERAGE_INVENTORY = ROOT / "configs/group3_dense_coverage_inventory_v1.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.service import handle_query
from src.config import load_settings

SCALES = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?:\s+(thousand|million|billion|trillion)\b)?(?!\w|\.\d)", re.I)


def numeric_values(text: str) -> set[Decimal]:
    return {Decimal(number) * 10 ** SCALES.get((scale or "").lower(), 0)
            for number, scale in NUMBER.findall(text.replace(",", "").replace("$", ""))}


def score_row(question: dict, outcome: dict, citation_uids: dict[str, str]) -> dict:
    answered = outcome["status"] == "answered"
    category = question.get("category", "").split("_", 1)[0]
    if category == "A":
        reference = question.get("reference_value")
        return {"numeric_correct": bool(answered and reference is not None and
                numeric_values(str(reference)) & numeric_values(outcome.get("answer") or ""))}
    if category == "B":
        citations = set(outcome["citations"])
        gold = set(question.get("gold_chunk_ids") or [])
        return {"chunk_correct": answered and bool(gold & (citations | {citation_uids[c] for c in citations if c in citation_uids})),
                "document_correct": answered and bool(set(question.get("gold_document_ids") or []) &
                                                       {c.rsplit("::", 1)[0] for c in citations if "::" in c})}
    return {}


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def summarize(rows: list[dict]) -> dict:
    categories = {}
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]
        categories[category] = {
            "total": len(group), "answered": sum(r["status"] == "answered" for r in group),
            "refused": sum(r["status"] != "answered" for r in group),
            "shadow_layers": dict(Counter(layer for r in group for layer in r["guard_shadow"])),
            **{key: sum(r.get(key, False) for r in group) for key in ("numeric_correct", "chunk_correct", "document_correct", "company_correct", "fiscal_year_correct")
               if any(key in r for r in group)},
        }
    return {"total": len(rows), "reached_retrieval": sum(r["reached_retrieval"] for r in rows),
            **{key: sum(r.get(key, False) for r in rows) for key in ("company_correct", "fiscal_year_correct")
               if any(key in r for r in rows)},
            "answered": sum(r["status"] == "answered" for r in rows),
            "refused_by_reason": dict(Counter(r["reason_code"] for r in rows if r["status"] != "answered")),
            "latency_ms": {name: percentile([r["latency_ms"] for r in rows], value) for name, value in (("p50", .5), ("p95", .95))},
            "categories": categories}


class RetrievalTrace:
    def __init__(self, retriever):
        self.retriever = retriever
        self.reset()

    def reset(self) -> None:
        self.reached = False
        self.filters = {}
        self.citation_uids = {}

    def retrieve(self, question, *, k, **filters):
        self.reached, self.filters = True, filters
        rows = self.retriever.retrieve(question, k=k, **filters)
        self.citation_uids = {r.chunk_id: r.chunk_uid for r in rows if getattr(r, "chunk_uid", None)}
        return rows


def run_questions(questions: list[dict], deps, output: Path) -> list[dict]:
    trace = RetrievalTrace(deps.generator._retriever)
    original = deps.generator._retriever
    deps.generator._retriever = trace
    rows = []
    try:
        with output.open("x", encoding="utf-8") as stream:
            for question in questions:
                trace.reset()
                start = time.perf_counter()
                outcome = handle_query(question["question_text"], max_length=deps.settings.input_guard_max_length,
                                       generator=deps.generator, gazetteer=deps.gazetteer, registry=deps.registry,
                                       xbrl_index=deps.xbrl_index, scope_policy=deps.scope_policy,
                                       concept_resolver=deps.concept_resolver,
                                       ratio_calculator=getattr(deps, "ratio_calculator", None), analytics=getattr(deps, "analytics", None))
                u = deps.scope_policy.understanding(question["question_text"]) if deps.scope_policy is not None else None
                row = {"question_id": question["question_id"], "category": question.get("category", ""),
                       "resolved_cik": u.resolved_ciks[0] if u and len(u.resolved_ciks) == 1 else None,
                       "resolved_fiscal_year": u.fiscal_years[0] if u and len(u.fiscal_years) == 1 else None,
                       "resolution_notes": list(outcome.resolution_notes),
                       "expected_behavior": question.get("expected_behavior"), "status": outcome.status,
                       "reason_code": outcome.reason_code, "scope": outcome.scope, "route": outcome.route,
                       "filters_used": trace.filters, "answer": outcome.answer, "citations": outcome.citations,
                       "guard_shadow": outcome.guard_shadow, "reached_retrieval": trace.reached,
                       "latency_ms": (time.perf_counter() - start) * 1000}
                row.update(score_row(question, row, trace.citation_uids))
                for gold, resolved, correct in (("cik", "resolved_cik", "company_correct"),
                                                 ("fiscal_year", "resolved_fiscal_year", "fiscal_year_correct")):
                    if question.get(gold) is not None:
                        row[correct] = question[gold] == row[resolved]
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
    finally:
        deps.generator._retriever = original
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, help="Custom JSONL; default: DEV candidate registry")
    parser.add_argument("--resolver", choices=("legacy", "v2"), default=os.getenv("RESOLVER", "legacy"))
    parser.add_argument("--guards-disabled", default=os.getenv("GUARDS_DISABLED", ""), help="Comma-separated layers or scope.<rule>, all, or empty (all on)")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--categories", help="Comma-separated category letters, e.g. A,B")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("run-name must contain only letters, digits, underscores or hyphens")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    os.environ["GUARDS_DISABLED"] = args.guards_disabled
    os.environ["RESOLVER"] = args.resolver
    settings = load_settings()
    if settings.generation_provider != "ollama":
        parser.error("guard ablation requires GENERATION_PROVIDER=ollama")
    if args.questions:
        questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        questions = json.loads((ROOT / "eval_datasets/rag_quality_5_1y/candidate_registry.json").read_text(encoding="utf-8"))["rows"]
    if args.categories:
        categories = {c.strip() for c in args.categories.split(",")}
        questions = [q for q in questions if q.get("category", "").split("_", 1)[0] in categories]
    questions = questions[:args.limit]
    output = ROOT / "reports/guard_ablation" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    from src.api.dependencies import build_production_dependencies
    from src.api.scope import load_coverage_pairs
    deps = build_production_dependencies(settings)
    if deps.scope_policy is not None and deps.scope_policy.filtering_supported and deps.scope_policy.coverage_pairs is None:
        deps.scope_policy.coverage_pairs = load_coverage_pairs(
            COVERAGE_INVENTORY, index_identity_hash=(getattr(deps, "dense_runtime", None) or {}).get("dense_index_identity_hash"))
    try:
        summary = summarize(run_questions(questions, deps, output / "questions.jsonl"))
    finally:
        deps.close()
    summary["guards_disabled"] = sorted(settings.guards_disabled)
    summary["resolver"] = args.resolver
    summary["filtered_ranking"] = getattr(settings, "filtered_ranking", None)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["| Category | Total | Answered | Refused | Numeric correct | Chunk correct | Document correct | Shadow layers |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for category, counts in summary["categories"].items():
        lines.append("| " + " | ".join(str(v) for v in (category, *(counts.get(k, "—") for k in
                     ("total", "answered", "refused", "numeric_correct", "chunk_correct", "document_correct", "shadow_layers")))) + " |")
    lines += ["", f"Reached retrieval: {summary['reached_retrieval']}; answered: {summary['answered']}",
              f"Refused by reason: {summary['refused_by_reason']}", f"Latency (ms): {summary['latency_ms']}",
              f"Company correct: {summary.get('company_correct')}; fiscal year correct: {summary.get('fiscal_year_correct')}"]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
