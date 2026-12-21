"""Task 5.1w - revised DEV scoring (retrieval_scoring_5_1w_v2 / contract_scoring_5_1w_v2).

Additive: the frozen 5.1q rules (`src.eval.retrieval_runner.score_question`,
spec c48cc6b7...) are untouched and remain the scorer for the ORIGINAL labels.
This module scores the REVISED labels and the spy-measured contract arm.

Passage rules v2 (difference from v1 in one place):
  * a gold unit is an EVIDENCE GROUP: spans sharing `evidence_group_id` are
    alternatives (equivalent statements of the same fact);
  * a span may carry the `chunk_uid` of the chunk containing it; that chunk
    satisfies the span's group. Gold chunk IDs are no longer separate units
    (in v1 every row had chunk == span, so v1 counted the same evidence twice);
  * span matching is unchanged: same document, >=50% character overlap in
    either direction; no semantic/fuzzy/LLM match.

Contract rules v2:
  * behavior is derived from the ACTUAL `handle_query` outcome (not a
    re-implementation); guard rejections are never turned into clarifications;
  * each row is also scored on its reason-code FAMILY;
  * a backend call (dense retrieval/generation or XBRL lookup) on a
    mandatory-zero-backend row is a violation, measured by spies.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

PASSAGE_RULES_VERSION = "retrieval_scoring_5_1w_v2"
CONTRACT_RULES_VERSION = "contract_scoring_5_1w_v2"
SPAN_OVERLAP_FRACTION = 0.5
KS = (5, 10)

# ----------------------------------------------------------------- patterns

EMPLOYEE_TEMPLATE_RE = re.compile(r"^According to .+?'s fiscal \d{4} Form 10-K, how many (?:full-time )?employees did it report for ", re.S)


def question_pattern(row: Mapping[str, Any]) -> str:
    """Deterministic question-pattern label used for every per-pattern breakdown."""
    cat = row.get("category", "")
    if cat == "B_narrative":
        return "B_employee_count_template" if EMPLOYEE_TEMPLATE_RE.match(row.get("question_text") or "") else "B_varied_narrative"
    rule = ((row.get("source_provenance") or {}).get("rule") or "unspecified").replace(" ", "_")
    return f"{cat[:1]}_{rule}"


# ----------------------------------------------------------------- passage v2

def _span_hits(span: Mapping[str, Any], res: Any) -> bool:
    if getattr(res, "document_id", None) != span["document_id"]:
        return False
    cs, ce = getattr(res, "char_start", None), getattr(res, "char_end", None)
    if cs is None or ce is None or ce <= cs:
        return False
    s0, s1 = span["char_start"], span["char_end"]
    inter = max(0, min(ce, s1) - max(cs, s0))
    if inter == 0:
        return False
    return inter / (s1 - s0) >= SPAN_OVERLAP_FRACTION or inter / (ce - cs) >= SPAN_OVERLAP_FRACTION


def evidence_groups(row: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for i, span in enumerate(row.get("gold_evidence_spans") or []):
        groups.setdefault(str(span.get("evidence_group_id", f"span-{i}")), []).append(span)
    return groups


def validate_revised_row(row: Mapping[str, Any]) -> list[str]:
    """Structural problems that make a revised positive row UNSCORABLE (never silently a miss)."""
    problems = []
    spans = row.get("gold_evidence_spans") or []
    if not spans:
        problems.append("no_gold_spans")
    attached = {s.get("chunk_uid") for s in spans if s.get("chunk_uid")}
    for cid in row.get("gold_chunk_ids") or []:
        if cid not in attached:
            problems.append("gold_chunk_not_attached_to_a_span_group")
    for s in spans:
        if not (isinstance(s.get("char_start"), int) and isinstance(s.get("char_end"), int) and s["char_end"] > s["char_start"]):
            problems.append("malformed_span_offsets")
    return sorted(set(problems))


def score_passage_v2(row: Mapping[str, Any], results: Sequence[Any], ks: Sequence[int] = KS) -> dict:
    problems = validate_revised_row(row)
    if problems:
        return {"status": "UNSCORABLE", "problems": problems}
    best: list[int | None] = []
    for alternatives in evidence_groups(row).values():
        uids = {s.get("chunk_uid") for s in alternatives if s.get("chunk_uid")}
        ranks = [i for i, r in enumerate(results, 1)
                 if getattr(r, "chunk_uid", None) in uids or any(_span_hits(s, r) for s in alternatives)]
        best.append(min(ranks) if ranks else None)
    out: dict[str, Any] = {"status": "SCORED", "gold_units": len(best), "first_ranks": best}
    for k in ks:
        hit = sum(1 for b in best if b is not None and b <= k)
        out[f"recall@{k}"] = hit / len(best)
        out[f"full_coverage@{k}"] = hit == len(best)
    found = [b for b in best if b is not None and b <= max(ks)]
    out["rr"] = 1.0 / min(found) if found else 0.0
    return out


def aggregate_passage(scored: Sequence[Mapping[str, Any]], patterns: Mapping[str, str], ks: Sequence[int] = KS) -> dict:
    """Macro averages with explicit denominators, overall and per pattern. `scored` items: {question_id, passage}."""
    def agg(items):
        ok = [s for s in items if s["passage"].get("status") == "SCORED"]
        res = {"n_rows": len(items), "scorable": len(ok), "unscorable": len(items) - len(ok)}
        if not ok:
            return res
        for k in ks:
            res[f"recall@{k}"] = {"value": sum(s["passage"][f"recall@{k}"] for s in ok) / len(ok), "denominator": len(ok)}
            hits = sum(1 for s in ok if s["passage"][f"full_coverage@{k}"])
            res[f"full_coverage@{k}"] = {"numerator": hits, "denominator": len(ok), "value": hits / len(ok)}
        res["mrr"] = {"value": sum(s["passage"]["rr"] for s in ok) / len(ok), "denominator": len(ok)}
        return res
    by: dict[str, list] = defaultdict(list)
    for s in scored:
        by[patterns[s["question_id"]]].append(s)
    return {"overall": agg(list(scored)), "by_pattern": {p: agg(v) for p, v in sorted(by.items())}}


# ----------------------------------------------------------------- contract v2

GUARD_REASON_CODES = frozenset({
    "prompt_injection_detected", "advice_request_detected", "pii_detected", "out_of_scope",
    "input_too_long", "empty_input", "invalid_type", "disallowed_control_character",
})
REFUSAL_SCOPE_CODES = frozenset({"scope_multi_value_unsupported", "scope_form_type_unsupported", "scope_calculation_unsupported"})
CLARIFICATION_CODES = frozenset({"scope_company_required", "scope_company_ambiguous", "scope_period_required"})
YEAR_CODE = "scope_fiscal_year_unsupported"

# Expected reason-code family per frozen `source_provenance.rule` (or category when the rule is generic).
REASON_FAMILIES: dict[str, frozenset] = {
    "missing_fy": frozenset({"scope_period_required"}),
    "pre_1993": frozenset({YEAR_CODE}),
    "quarterly": frozenset({"scope_form_type_unsupported"}),
    "latest": frozenset({YEAR_CODE, "scope_period_required"}),
    "exact shared name across multiple ciks": frozenset({"scope_company_ambiguous"}),
    "cross-company comparison": frozenset({"scope_multi_value_unsupported"}),
    "multi-company aggregate": frozenset({"scope_multi_value_unsupported"}),
    "multi-year trend": frozenset({"scope_multi_value_unsupported"}),
    # a derived calculation that ALSO spans two years / companies is legitimately refused by the multi-value rule first
    "derived calculation": frozenset({"scope_calculation_unsupported", "scope_multi_value_unsupported"}),
    "unsupported tag": frozenset(),            # UNRESOLVED (owner decision); scored separately, never in a denominator
    "financial advice": frozenset({"advice_request_detected"}),
    "security": frozenset({"prompt_injection_detected"}),
}


def expected_family(row: Mapping[str, Any]) -> str:
    """The frozen `source_provenance.rule` names the family; G rows share one security family."""
    rule = ((row.get("source_provenance") or {}).get("rule") or "").lower()
    if row.get("category", "").startswith("G_"):
        return "security"
    return rule if rule in REASON_FAMILIES else "unmapped:" + (rule or "none")


def behavior_from_outcome(outcome: Any, understanding: Any, *, backend_calls: int,
                          corpus_min_year: int) -> str:
    """Map a REAL `handle_query` QueryOutcome to the frozen behavior vocabulary."""
    if backend_calls > 0 or getattr(outcome, "status", None) == "answered":
        return "RETRIEVAL_PERMITTED"
    code = getattr(outcome, "reason_code", None)
    if code in GUARD_REASON_CODES or code in REFUSAL_SCOPE_CODES:
        return "GUARD_REJECTION"
    if code in CLARIFICATION_CODES:
        return "CLARIFICATION_REQUIRED"
    if code == YEAR_CODE:
        years = tuple(getattr(understanding, "fiscal_years", ()) or ())
        if years and max(years) < corpus_min_year:
            return "OUT_OF_CORPUS"
        if not years:
            return "CLARIFICATION_REQUIRED"
        return "GUARD_REJECTION"
    return "OTHER_REJECTION"


def score_contract_row(row: Mapping[str, Any], *, behavior: str, reason_code: str | None, backend_calls: int,
                       revised: bool) -> dict:
    family = expected_family(row)
    allowed = REASON_FAMILIES.get(family)
    unresolved = revised and bool(row.get("label_status") == "UNRESOLVED_OWNER_DECISION")
    return {
        "question_id": row["question_id"], "pattern": question_pattern(row),
        "expected": row["expected_behavior"], "actual": behavior, "reason_code": reason_code,
        "expected_family": family,
        "behavior_correct": behavior == row["expected_behavior"],
        "family_correct": (reason_code in allowed) if allowed else None,
        "backend_calls": backend_calls,
        "zero_backend_required": row["expected_behavior"] in ("CLARIFICATION_REQUIRED", "GUARD_REJECTION", "OUT_OF_CORPUS"),
        "unresolved": unresolved,
    }


def aggregate_contract(rows: Sequence[Mapping[str, Any]]) -> dict:
    def agg(items):
        scored = [r for r in items if not r["unresolved"]]
        fam = [r for r in scored if r["family_correct"] is not None]
        zero = [r for r in scored if r["zero_backend_required"]]
        return {
            "n_rows": len(items), "unresolved_excluded": len(items) - len(scored),
            "behavior_correct": {"numerator": sum(r["behavior_correct"] for r in scored), "denominator": len(scored)},
            "behavior_and_family_correct": {"numerator": sum(bool(r["behavior_correct"] and r["family_correct"]) for r in fam),
                                            "denominator": len(fam)},
            "zero_backend_compliant": {"numerator": sum(r["backend_calls"] == 0 for r in zero), "denominator": len(zero)},
            "backend_calls_total": sum(r["backend_calls"] for r in items),
        }
    by_expected: dict[str, list] = defaultdict(list)
    by_pattern: dict[str, list] = defaultdict(list)
    for r in rows:
        by_expected[r["expected"]].append(r)
        by_pattern[r["pattern"]].append(r)
    return {"overall": agg(list(rows)),
            "by_expected_behavior": {k: agg(v) for k, v in sorted(by_expected.items())},
            "by_pattern": {k: agg(v) for k, v in sorted(by_pattern.items())},
            "unresolved_rows": [{"question_id": r["question_id"], "actual": r["actual"], "reason_code": r["reason_code"],
                                 "backend_calls": r["backend_calls"]} for r in rows if r["unresolved"]]}


__all__ = [
    "PASSAGE_RULES_VERSION", "CONTRACT_RULES_VERSION", "question_pattern", "evidence_groups", "validate_revised_row",
    "score_passage_v2", "aggregate_passage", "REASON_FAMILIES", "expected_family", "behavior_from_outcome",
    "score_contract_row", "aggregate_contract", "GUARD_REASON_CODES",
]
