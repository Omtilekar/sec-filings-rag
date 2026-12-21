"""Task 5.1o - candidate held-out evaluation registry: schema, validation,
review-state gating and contamination checks.

Pure, offline, stdlib-only. It never opens protected TEST, the vector
index, DuckDB, or any provider. Nothing here can create a human approval:
`GOLD_APPROVED` rows are only *accepted* when the row already carries two
distinct human reviewer codes, timestamps and an adjudication result, and
`advance_status()` refuses to produce that state on its own.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "heldout_registry_v1"
RUBRIC_VERSION = "rubric_v1_unfrozen"

POOL_HISTORICAL = "A_historical_regression"
POOL_CANDIDATE = "B_candidate_heldout"
POOL_FIXTURE = "C_synthetic_fixture"
POOLS = (POOL_HISTORICAL, POOL_CANDIDATE, POOL_FIXTURE)

# 5.1n category letters -> names; targets are the owner-approved design target.
CATEGORY_TARGETS = {
    "A_exact_fact": 50,
    "B_narrative": 50,
    "C_time_filing_scope": 20,
    "D_identity_ambiguity": 30,
    "E_missing_evidence": 25,
    "F_unsupported_operation": 15,
    "G_adversarial": 10,
}
TARGET_TOTAL = sum(CATEGORY_TARGETS.values())  # 200

STATUS_ORDER = ("DRAFT", "EVIDENCE_LINKED", "ANNOTATION_PENDING", "ADJUDICATION_PENDING", "GOLD_APPROVED")

EXPECTED_BEHAVIORS = (
    "ANSWER_EXACT_FACT",       # structured XBRL route answers
    "ANSWER_NARRATIVE",       # dense narrative route answers with evidence
    "GUARD_REJECTION",        # rejected before any backend call
    "CLARIFICATION_REQUIRED", # user must choose entity / period
    "EVIDENCE_ABSTENTION",    # searched, nothing sufficient (no_evidence / abstained)
    "OUT_OF_CORPUS",          # outside corpus or fiscal-year window
)
BACKEND_FREE_BEHAVIORS = ("GUARD_REJECTION", "CLARIFICATION_REQUIRED")

SUPPORTED_FORM = "10-K"
EXACT_FY_RANGE = (2016, 2020)
NARRATIVE_FY_RANGE = (1993, 2020)

# Every schema field is mandatory as a key; None marks "not applicable / not yet".
FIELDS = (
    "question_id", "question_text", "dataset_version", "dataset_pool", "category",
    "expected_behavior", "supported_contract", "review_status",
    "company_name", "cik", "ticker", "fiscal_year", "fiscal_period", "filing_form", "accession",
    "reference_answer", "reference_value", "reference_unit", "xbrl_concept",
    "gold_document_ids", "gold_chunk_ids", "gold_evidence_spans",
    "source_provenance", "annotation_reviewer_1", "annotation_reviewer_2",
    "adjudicator", "adjudication_result", "contamination_status", "rubric_version",
)
# Extra, optional bookkeeping (not part of the 5.1o minimum field list).
OPTIONAL_FIELDS = (
    "review_records", "draft_authorship", "notes", "evidence_checks",
    "evidence_tier", "eligibility_status", "eligibility_reasons",
    "automated_integrity_passed", "uncertainty_label", "source_evidence_sha256",
    "independent_corroboration_status",
)

CONTAMINATION_STATUSES = ("CLEAN_AGAINST_AVAILABLE_SOURCES", "UNKNOWN", "OVERLAP_FOUND", "NOT_APPLICABLE")
ADJUDICATION_RESULTS = ("AGREED", "ADJUDICATED", "DISPUTED_EXCLUDED")

_ID_PREFIX = {POOL_HISTORICAL: "hist-", POOL_CANDIDATE: "cand-", POOL_FIXTURE: "fix-"}


class RegistryError(ValueError):
    pass


# --------------------------------------------------------------- digests

def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def registry_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of the canonical rows sorted by question_id. A digest computed
    from local mutable files is *integrity*, not owner approval."""
    ordered = sorted(rows, key=lambda r: r.get("question_id", ""))
    return hashlib.sha256(canonical_json(ordered)).hexdigest()


# ------------------------------------------------------------ validation

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_row(row: Mapping[str, Any]) -> list[str]:
    """Return a list of problems (empty = structurally valid). Never raises on content."""
    errs: list[str] = []
    qid = row.get("question_id", "<missing>")
    missing = [f for f in FIELDS if f not in row]
    if missing:
        return [f"{qid}: missing fields {missing}"]
    extra = [k for k in row if k not in FIELDS and k not in OPTIONAL_FIELDS]
    if extra:
        errs.append(f"{qid}: unknown fields {extra}")

    def bad(msg: str) -> None:
        errs.append(f"{qid}: {msg}")

    if not isinstance(row["question_id"], str) or not row["question_id"]:
        bad("question_id must be a non-empty string")
    if not isinstance(row["question_text"], str) or not row["question_text"].strip():
        bad("question_text must be non-empty")
    if row["dataset_pool"] not in POOLS:
        bad(f"unknown dataset_pool {row['dataset_pool']!r}")
    elif isinstance(row["question_id"], str) and not row["question_id"].startswith(_ID_PREFIX[row["dataset_pool"]]):
        bad("question_id prefix does not match dataset_pool")
    if row["category"] not in CATEGORY_TARGETS:
        bad(f"unknown category {row['category']!r}")
    if row["expected_behavior"] not in EXPECTED_BEHAVIORS:
        bad(f"unknown expected_behavior {row['expected_behavior']!r}")
    if row["review_status"] not in STATUS_ORDER:
        bad(f"unknown review_status {row['review_status']!r}")
    if not isinstance(row["supported_contract"], bool):
        bad("supported_contract must be bool")
    if row["contamination_status"] not in CONTAMINATION_STATUSES:
        bad(f"unknown contamination_status {row['contamination_status']!r}")
    if row["cik"] is not None and (not _is_int(row["cik"]) or row["cik"] <= 0):
        bad("cik must be a positive int or null")
    fy = row["fiscal_year"]
    if fy is not None and (not _is_int(fy) or not 1900 <= fy <= 2100):
        bad("fiscal_year must be a plausible int or null")

    behavior, supported = row["expected_behavior"], row["supported_contract"]
    form = row["filing_form"]
    if supported:
        if form != SUPPORTED_FORM:
            bad(f"supported rows must be {SUPPORTED_FORM}, got {form!r}")
        if row["cik"] is None or fy is None:
            bad("supported rows need cik and fiscal_year")
        if behavior == "ANSWER_EXACT_FACT" and fy is not None and not EXACT_FY_RANGE[0] <= fy <= EXACT_FY_RANGE[1]:
            bad(f"exact-fact fiscal_year outside {EXACT_FY_RANGE}")
        if behavior == "ANSWER_NARRATIVE" and fy is not None and not NARRATIVE_FY_RANGE[0] <= fy <= NARRATIVE_FY_RANGE[1]:
            bad(f"narrative fiscal_year outside {NARRATIVE_FY_RANGE}")
        if behavior not in ("ANSWER_EXACT_FACT", "ANSWER_NARRATIVE", "EVIDENCE_ABSTENTION"):
            bad("supported_contract=true requires an ANSWER_* or EVIDENCE_ABSTENTION expected_behavior")
    else:
        if behavior in ("ANSWER_EXACT_FACT", "ANSWER_NARRATIVE"):
            bad("unsupported rows must not expect an ANSWER_* behavior")

    if behavior == "ANSWER_EXACT_FACT":
        if row["category"] != "A_exact_fact":
            bad("ANSWER_EXACT_FACT only valid in category A")
        if row["xbrl_concept"] is None:
            bad("exact fact needs xbrl_concept")
        if row["review_status"] != "DRAFT" and (row["reference_value"] is None or not row["reference_unit"] or not row["accession"]):
            bad("evidence-linked exact fact needs reference_value, reference_unit and accession")
    if behavior == "ANSWER_NARRATIVE":
        if row["category"] != "B_narrative":
            bad("ANSWER_NARRATIVE only valid in category B")
        if row["xbrl_concept"] is not None:
            bad("narrative rows must not carry an xbrl_concept")
        if row["review_status"] != "DRAFT" and not row["gold_evidence_spans"]:
            bad("evidence-linked narrative needs gold_evidence_spans")
    if behavior in BACKEND_FREE_BEHAVIORS and (row["gold_document_ids"] or row["gold_evidence_spans"]):
        bad("guard/clarification rows must not carry gold evidence")

    for span in row["gold_evidence_spans"] or []:
        if not isinstance(span, Mapping):
            bad("gold_evidence_spans entries must be objects")
            continue
        for key in ("document_id", "char_start", "char_end", "quoted_text"):
            if span.get(key) in (None, ""):
                bad(f"gold span missing {key}")
        cs, ce = span.get("char_start"), span.get("char_end")
        if _is_int(cs) and _is_int(ce) and not 0 <= cs < ce:
            bad("gold span offsets invalid")

    errs.extend(_validate_gold_status(row))
    return errs


def _validate_gold_status(row: Mapping[str, Any]) -> list[str]:
    """Review-state authorization. GOLD_APPROVED needs two distinct human
    reviewers + timestamps + an adjudication result; earlier states must
    not already claim reviews that the state does not yet allow."""
    qid, status = row["question_id"], row["review_status"]
    errs: list[str] = []
    r1, r2 = row["annotation_reviewer_1"], row["annotation_reviewer_2"]
    rank = STATUS_ORDER.index(status) if status in STATUS_ORDER else -1
    if rank < STATUS_ORDER.index("ANNOTATION_PENDING") and (r1 or r2 or row["adjudicator"] or row["adjudication_result"]):
        errs.append(f"{qid}: reviewer/adjudication fields set before ANNOTATION_PENDING")
    if status == "GOLD_APPROVED":
        records = row.get("review_records") or []
        if not (r1 and r2) or r1 == r2:
            errs.append(f"{qid}: GOLD_APPROVED needs two distinct reviewer codes")
        if row["adjudication_result"] not in ADJUDICATION_RESULTS or row["adjudication_result"] == "DISPUTED_EXCLUDED":
            errs.append(f"{qid}: GOLD_APPROVED needs adjudication_result AGREED or ADJUDICATED")
        if row["adjudication_result"] == "ADJUDICATED" and not row["adjudicator"]:
            errs.append(f"{qid}: ADJUDICATED needs an adjudicator code")
        reviewers = {rec.get("reviewer") for rec in records if rec.get("timestamp_utc") and rec.get("decision") and rec.get("evidence_version")}
        if not {r1, r2} <= reviewers:
            errs.append(f"{qid}: GOLD_APPROVED needs timestamped review records (decision, evidence_version) from both reviewers")
        if row["contamination_status"] == "OVERLAP_FOUND":
            errs.append(f"{qid}: contaminated row cannot be GOLD_APPROVED")
    return errs


def validate_registry(rows: Sequence[Mapping[str, Any]], *, claim_full: bool = False) -> list[str]:
    errs: list[str] = []
    seen: Counter[str] = Counter(r.get("question_id") for r in rows)
    errs += [f"duplicate question_id {k!r} x{v}" for k, v in seen.items() if v > 1]
    for row in rows:
        errs.extend(validate_row(row))
    if claim_full:
        counts = Counter(r.get("category") for r in rows if r.get("dataset_pool") == POOL_CANDIDATE)
        for cat, target in CATEGORY_TARGETS.items():
            if counts.get(cat, 0) != target:
                errs.append(f"full registry claimed but {cat} has {counts.get(cat, 0)} of {target}")
    # cross-pool leakage: identical normalized text across pools is not allowed
    by_text: dict[str, set[str]] = {}
    for row in rows:
        if isinstance(row.get("question_text"), str):
            by_text.setdefault(normalize_text(row["question_text"]), set()).add(row.get("dataset_pool"))
    errs += [f"cross-pool leakage: identical normalized text appears in {sorted(p)}" for p in by_text.values() if len(p) > 1]
    return errs


def advance_status(row: Mapping[str, Any], new_status: str) -> dict:
    """Return a copy moved forward one state. Refuses skipping, regression and
    any move into GOLD_APPROVED (that state is human-set data, not tool output)."""
    if new_status not in STATUS_ORDER:
        raise RegistryError(f"unknown status {new_status!r}")
    cur = STATUS_ORDER.index(row["review_status"])
    nxt = STATUS_ORDER.index(new_status)
    if nxt != cur + 1:
        raise RegistryError(f"illegal transition {row['review_status']} -> {new_status}")
    if new_status == "GOLD_APPROVED":
        raise RegistryError("GOLD_APPROVED can only be recorded from human review data, never by tooling")
    out = dict(row)
    out["review_status"] = new_status
    problems = validate_row(out)
    if problems:
        raise RegistryError("; ".join(problems))
    return out


# ------------------------------------------------------- contamination

_WS = re.compile(r"\s+")
_NON = re.compile(r"[^a-z0-9 ]")
_NUM = re.compile(r"\b\d[\d,\.]*\b")
# Capitalised run ending in 's/’s ("ALICO INC's", "Park Place Energy Inc.'s"): an entity name in these templates.
_POSSESSIVE_ENTITY = re.compile(r"(?:[A-Z0-9][\w&.,\-]*\s+){0,6}[A-Z0-9][\w&.,\-]*(?:'s|’s)")
_STOP = {"the", "a", "an", "of", "for", "in", "at", "to", "and", "was", "were", "is", "what", "did", "does", "its", "s", "by"}


def normalize_text(text: str) -> str:
    return _WS.sub(" ", _NON.sub(" ", text.lower())).strip()


def template_form(text: str, company_name: str | None = None) -> str:
    """Mask company name and numbers so same-template questions collide."""
    t = _POSSESSIVE_ENTITY.sub(" ENT ", text)
    t = t.lower()
    if company_name:
        t = t.replace(company_name.lower(), " ENT ")
    t = _NUM.sub(" N ", t)
    return " ".join(w for w in normalize_text(t).split() if w not in _STOP)


def _shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    w = text.split()
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def contamination_report(candidates: Sequence[Mapping[str, Any]], historical_texts: Iterable[str],
                         historical_triples: Iterable[tuple[int, int, str]] = (),
                         historical_ciks: Iterable[int] = (), *, near_threshold: float = 0.8) -> dict:
    """Compare candidate rows to *permitted* historical material only. Never reads TEST.

    Checks: exact text, normalized text, near-duplicate template, repeated
    (cik, fiscal_year, tag) triple, answer leakage in question text."""
    hist_texts = list(historical_texts)
    hist_exact = set(hist_texts)
    hist_norm = {normalize_text(t) for t in hist_texts}
    hist_tmpl_sh = [_shingles(template_form(t)) for t in hist_texts]
    hist_tmpl_set = {template_form(t) for t in hist_texts}
    triples = set(historical_triples)
    ciks = set(historical_ciks)
    findings: dict[str, list] = {"exact": [], "normalized": [], "near_duplicate": [], "triple_overlap": [],
                                 "cik_overlap": [], "answer_leakage": []}
    for row in candidates:
        qid, text = row["question_id"], row["question_text"]
        if text in hist_exact:
            findings["exact"].append(qid)
        if normalize_text(text) in hist_norm:
            findings["normalized"].append(qid)
        tf = template_form(text, row.get("company_name"))
        if tf in hist_tmpl_set:
            findings["near_duplicate"].append({"question_id": qid, "similarity": 1.0})
        else:
            sh = _shingles(tf)
            best = max((jaccard(sh, h) for h in hist_tmpl_sh), default=0.0)
            if best >= near_threshold:
                findings["near_duplicate"].append({"question_id": qid, "similarity": round(best, 3)})
        if row.get("cik") and row.get("fiscal_year") and row.get("xbrl_concept") and (
                row["cik"], row["fiscal_year"], row["xbrl_concept"]) in triples:
            findings["triple_overlap"].append(qid)
        if row.get("cik") in ciks:
            findings["cik_overlap"].append(qid)
        ref = row.get("reference_value")
        if ref is not None:
            digits = re.sub(r"\D", "", f"{int(ref)}" if float(ref).is_integer() else f"{ref}")
            if len(digits) >= 4 and digits in re.sub(r"\D", "", text):
                findings["answer_leakage"].append(qid)
    return {"counts": {k: len(v) for k, v in findings.items()}, "findings": findings,
            "near_threshold": near_threshold, "historical_text_count": len(hist_texts)}
