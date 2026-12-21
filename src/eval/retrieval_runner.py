"""Task 5.1o - retrieval-only evaluation runner (fails closed).

Reuses the production dense retriever (`ProductionDenseRetriever.retrieve`)
and `src.eval.metrics` primitives. It never imports a generation, judge or
cloud-provider module, never writes to the index/DuckDB, never opens
protected TEST, and has no scored mode that can run:

    preparation  validates structure/evidence links, performs NO retrieval
    mechanics    retrieval over synthetic fixtures or historical regression
                 material only (never candidate held-out rows)
    scored       always refused here; `check_scored_gate()` documents and
                 enforces the four prerequisites for a future task

The default invocation is `preparation`, offline, non-scoring.

Metric rules (span-overlap threshold, aggregation) are the 5.1n *proposals*
and are labelled `DEV_PROPOSAL_NOT_FROZEN` in every output until the owner
freezes them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from src.eval import heldout_registry as reg
from src.eval.metrics import (
    aggregate_rate, first_hit_rank, hit_at_k, mean_reciprocal_rank, reciprocal_rank,
)

OUTPUT_SCHEMA_VERSION = "retrieval_run_v1"
METRIC_RULE_STATUS = "DEV_PROPOSAL_NOT_FROZEN"
AUTHORIZATION_SCHEMA_VERSION = "retrieval_run_authorization_5_1q_v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reports" / "rag_quality_preparation_5_1o" / "runs"
SPAN_OVERLAP_FRACTION = 0.5            # 5.1n proposal, unfrozen
KS = (5, 10)

SCORING_SPEC = {
    "version": "retrieval_scoring_5_1q_v1",
    "status": "PROPOSAL_OWNER_ACCEPTANCE_PENDING",
    "arms": {
        "filtered": "cik+fiscal_year; passage metrics primary; filing metrics diagnostic",
        "unfiltered": "separate arm; not run or mixed with filtered results",
    },
    "filing_identity": ["cik", "fiscal_year", "filing_form", "document_id"],
    "passage_matching": {
        "chunk_id": "exact chunk_uid",
        "source_span": "same document_id and exact span or >=0.5 overlap of gold span or returned chunk",
        "alternatives": "spans with the same evidence_group_id are alternatives for one evidence unit",
        "multi_evidence": "distinct evidence groups and chunk IDs are each required coverage units",
        "duplicates": "a gold evidence unit is counted at most once",
        "missing_gold": "UNSCORABLE and disclosed; never converted to zero or silently excluded",
        "semantic_equivalence": "disabled",
    },
    "ranking_metrics": ["passage_recall@5", "passage_recall@10", "passage_mrr", "gold_evidence_coverage"],
    "guard_metrics": ["expected_clarification", "expected_refusal", "expected_abstention", "zero_backend_calls", "correct_routing"],
    "interpretation": {
        "A": "deterministic consistency only when independently corroborated",
        "B": "silver-label estimate",
        "C": "contract conformance; excluded from passage-retrieval metrics",
    },
    "thresholds": {
        "integrity_max_failures": 0,
        "passage_recall@5": None,
        "passage_recall@10": None,
        "latency": None,
        "doc_cik_fy_accuracy_proposed": 0.95,
        "tier_a_deterministic_accuracy_proposed": 0.90,
        "unsupported_answer_rate_proposed_max": 0.05,
        "false_abstention_rate_proposed_max": 0.10,
    },
}

MODES = ("preparation", "mechanics", "scored")

CLASSIFICATIONS = {
    "SYNTHETIC_FIXTURE": {"pool": reg.POOL_FIXTURE, "modes": ("preparation", "mechanics")},
    "DEV_REGRESSION": {"pool": reg.POOL_HISTORICAL, "modes": ("preparation", "mechanics")},
    "CANDIDATE_HELDOUT": {"pool": reg.POOL_CANDIDATE, "modes": ("preparation",)},
}
PROTECTED_CLASSIFICATIONS = {"PROTECTED_TEST", "TEST", "FINAL_TEST", "RESTRICTED"}

# Production data locations a run may never write into.
FORBIDDEN_WRITE_ROOTS = ("data", "artifacts", "results", "configs", "src", "tests")


class RunnerError(RuntimeError):
    """Any refusal. The runner fails closed: it raises rather than degrade."""


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(reg.canonical_json(value)).hexdigest()


SCORING_SPEC_SHA256 = canonical_digest(SCORING_SPEC)


def eligibility_reasons(row: Mapping[str, Any]) -> list[str]:
    """Automated DEV eligibility is separate from human review status."""
    reasons: list[str] = []
    tier = row.get("evidence_tier")
    if row.get("eligibility_status") != "AUTOMATED_DEV_ELIGIBLE":
        reasons.append("eligibility_status is not AUTOMATED_DEV_ELIGIBLE")
    if tier not in ("A", "B", "C"):
        reasons.append("valid evidence_tier is required")
    if row.get("automated_integrity_passed") is not True:
        reasons.append("automated integrity checks did not pass")
    if row.get("contamination_status") not in ("CLEAN_AGAINST_AVAILABLE_SOURCES", "NOT_APPLICABLE"):
        reasons.append("contamination is unresolved")
    if not row.get("uncertainty_label"):
        reasons.append("uncertainty label is required")
    if not row.get("source_provenance"):
        reasons.append("source provenance is required")
    if not row.get("source_evidence_sha256"):
        reasons.append("source evidence hash is required")
    if tier == "A":
        checks = row.get("evidence_checks") or {}
        required = ("cik", "fiscal_year", "reporting_period", "filing_form", "xbrl_concept",
                    "numeric_value", "unit", "scale", "source_identity")
        if any(checks.get(key) is not True for key in required):
            reasons.append("Tier A deterministic evidence checks are incomplete")
        if row.get("independent_corroboration_status") != "INDEPENDENTLY_CORROBORATED":
            reasons.append("Tier A lacks independent corroboration")
    elif tier == "B":
        if not (row.get("gold_chunk_ids") or row.get("gold_evidence_spans")):
            reasons.append("Tier B needs a stable passage identity or source span")
        if "SILVER" not in str(row.get("uncertainty_label", "")).upper():
            reasons.append("Tier B must be labelled as silver evidence")
    elif tier == "C":
        provenance = row.get("source_provenance") or {}
        if not isinstance(provenance, Mapping) or not provenance.get("contract"):
            reasons.append("Tier C needs an implemented contract reference")
        if row.get("expected_behavior") in ("ANSWER_EXACT_FACT", "ANSWER_NARRATIVE"):
            reasons.append("Tier C must define guard, scope, refusal, or abstention behavior")
    return reasons


def eligibility_summary(rows: Sequence[Mapping[str, Any]]) -> dict:
    excluded = [{"question_id": row.get("question_id"), "reasons": eligibility_reasons(row)}
                for row in rows if eligibility_reasons(row)]
    return {
        "total": len(rows),
        "eligible": len(rows) - len(excluded),
        "excluded": len(excluded),
        "quarantined": sum(row.get("eligibility_status") == "QUARANTINED" for row in rows),
        "excluded_rows": excluded,
    }


class Retriever(Protocol):
    def retrieve(self, question: str, k: int = ..., *, cik: int | None = ..., fiscal_year: int | None = ...) -> Sequence[Any]: ...


# ----------------------------------------------------------------- loading

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def protected_test_identity(manifest_path: Path | None = None) -> dict:
    """IDs and file hash of the protected split, from the *split manifest only*
    (never the TEST file). Missing manifest => cannot prove isolation => caller fails closed."""
    path = manifest_path or (REPO_ROOT / "results" / "phase_2_4_split_manifest.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "test_ids": {a["question_id"] for a in data["assignments"] if a.get("split") == "test"},
            "test_sha256": data["header"]["test_sha256"],
            "test_ciks": {int(x) for a in data["assignments"] if a.get("split") == "test"
                          and str(a.get("component_id", "")).startswith("cik-")
                          for x in str(a["component_id"]).split("-")[1:] if x.isdigit()},
        }
    except (OSError, ValueError, KeyError) as exc:
        raise RunnerError(f"cannot establish protected-TEST identity ({type(exc).__name__}); refusing to run") from None


def _protected_test_path() -> Path:
    # Imported lazily: only the *constant* path is needed; TEST is never opened.
    from src.eval.test_access import TEST_PATH
    return TEST_PATH


def load_dataset(path: Path, *, protected: Mapping[str, Any] | None = None) -> dict:
    """Load + gate a dataset file. Refuses protected-TEST inputs by path identity,
    file hash, declared classification and row-id membership (not filename substrings)."""
    path = Path(path)
    protected = protected if protected is not None else protected_test_identity()
    try:
        test_path = _protected_test_path()
        if path.exists() and test_path.exists() and os.path.samefile(path, test_path):
            raise RunnerError("dataset path is the protected TEST file")
    except RunnerError:
        raise
    except Exception:  # noqa: BLE001 - import/stat problems must not weaken the other checks
        pass
    if not path.is_file():
        raise RunnerError("dataset file not found")
    digest = _sha256_file(path)
    if digest == protected["test_sha256"]:
        raise RunnerError("dataset file hash equals the protected TEST hash")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise RunnerError("dataset is not valid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise RunnerError("dataset must be an object with a 'rows' list")
    cls = data.get("classification")
    if cls in PROTECTED_CLASSIFICATIONS:
        raise RunnerError(f"protected classification {cls!r} refused")
    if cls not in CLASSIFICATIONS:
        raise RunnerError(f"unknown dataset classification {cls!r}")
    if data.get("schema_version") != reg.SCHEMA_VERSION:
        raise RunnerError("dataset schema_version mismatch")
    rows = data["rows"]
    for row in rows:
        if not isinstance(row, dict):
            raise RunnerError("row is not an object")
        if row.get("split") == "test" or str(row.get("question_id", "")) in protected["test_ids"]:
            raise RunnerError("a row belongs to the protected TEST split")
        if row.get("dataset_pool") != CLASSIFICATIONS[cls]["pool"]:
            raise RunnerError("row dataset_pool inconsistent with dataset classification")
    problems = reg.validate_registry(rows)
    if problems:
        raise RunnerError(f"dataset failed schema validation ({len(problems)} problems; first: {problems[0]})")
    data["_digest"] = reg.registry_digest(rows)
    data["_file_sha256"] = digest
    return data


def check_scored_gate(dataset: Mapping[str, Any], approvals: Mapping[str, Any] | None, *,
                      trusted_digest: str | None, trusted_authorization_digest: str | None = None,
                      identity: Mapping[str, Any] | None = None) -> list[str]:
    """Return unmet prerequisites for scored mode (empty list = gate open). Scored
    execution still does not exist in this task, so callers must treat even an
    empty list as 'not implemented'."""
    unmet: list[str] = []
    if not approvals:
        return ["no approval record"]
    if approvals.get("authorization_schema_version") != AUTHORIZATION_SCHEMA_VERSION:
        unmet.append("authorization schema version mismatch")
    if trusted_authorization_digest is None or canonical_digest(approvals) != trusted_authorization_digest:
        unmet.append("approval record is not authenticated by the external trust boundary")
    if approvals.get("execution_mode") != "scored":
        unmet.append("approval record does not authorize scored mode")
    if not approvals.get("owner_scored_run_approved"):
        unmet.append("owner approval of scored run not recorded")
    if not approvals.get("owner_accepts_automated_only_policy"):
        unmet.append("automated-only scoring policy not accepted")
    if not approvals.get("thresholds_frozen"):
        unmet.append("acceptance thresholds not frozen")
    if not approvals.get("metric_rules_frozen"):
        unmet.append("metric/matching rules not frozen")
    if trusted_digest is None or approvals.get("dataset_freeze_digest") != trusted_digest:
        unmet.append("dataset freeze digest missing or not equal to an externally supplied trusted digest")
    if dataset.get("_digest") != trusted_digest:
        unmet.append("dataset digest differs from the trusted digest")
    rows = dataset.get("rows", [])
    eligible = [r for r in rows if not eligibility_reasons(r)]
    if not eligible:
        unmet.append("dataset has no AUTOMATED_DEV_ELIGIBLE rows")
    if any(r.get("eligibility_status") == "QUARANTINED" and not r.get("eligibility_reasons") for r in rows):
        unmet.append("quarantined rows need exclusion reasons")
    if dataset.get("classification") != "CANDIDATE_HELDOUT":
        unmet.append("scored mode is only defined for the candidate held-out pool")
    if approvals.get("scoring_specification_version") != SCORING_SPEC["version"]:
        unmet.append("scoring specification version mismatch")
    if approvals.get("scoring_specification_sha256") != SCORING_SPEC_SHA256:
        unmet.append("scoring specification digest mismatch")
    expected_index = dict(identity or retrieval_identity()).get("index_identity_hash")
    if not expected_index or approvals.get("index_identity_hash") != expected_index:
        unmet.append("index identity mismatch")
    return unmet


# -------------------------------------------------------------- output safety

def _is_link(path: Path) -> bool:
    """A symlink, or a Windows junction (Path.is_junction needs Python 3.12; this project runs on 3.11)."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def passes_through_link(root: Path, path: Path) -> bool:
    """True when any component of `path` below `root` is a link. Both are taken as written: resolving first would hide every link."""
    root, path = Path(os.path.abspath(root)), Path(os.path.abspath(path))
    return any(_is_link(p) for p in (path, *path.parents) if root in p.parents)


def safe_output_dir(path: Path, *, allowed_root: Path | None = None) -> Path:
    raw_root, raw_target = (Path(os.path.abspath(p)) for p in (allowed_root or DEFAULT_OUTPUT_ROOT, path))
    root, target = raw_root.resolve(), raw_target.resolve()
    for inner, outer in ((raw_target, raw_root), (target, root)):
        if inner != outer and outer not in inner.parents:
            raise RunnerError("output directory is outside the allowed run-output root")
    # A protected area may itself be a link (data/ and artifacts/ can point at another disk), so compare the path as written
    # and where it really leads.
    for name in FORBIDDEN_WRITE_ROOTS:
        area = REPO_ROOT / name
        if area in (raw_target, *raw_target.parents) or area.resolve() in (target, *target.parents):
            raise RunnerError(f"output directory under protected repository area {name!r}")
    if passes_through_link(raw_root, raw_target):
        raise RunnerError("output path traverses a symlink or junction")
    return target


# --------------------------------------------------------------------- scoring

def _span_hits_chunk(span: Mapping[str, Any], res: Any) -> bool:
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


def gold_documents(row: Mapping[str, Any]) -> set[str]:
    docs = set(row.get("gold_document_ids") or [])
    docs |= {s["document_id"] for s in row.get("gold_evidence_spans") or []}
    return docs


def score_question(row: Mapping[str, Any], results: Sequence[Any], ks: Sequence[int] = KS) -> dict:
    """Score one *positive* row. Missing gold is UNSCORABLE (never a zero)."""
    if row["expected_behavior"] not in ("ANSWER_EXACT_FACT", "ANSWER_NARRATIVE"):
        raise RunnerError("score_question is for positive rows; guard/abstention rows are reported separately")
    out: dict[str, Any] = {"question_id": row["question_id"], "result_count": len(results), "no_result": not results,
                           "doc": {"status": "UNSCORABLE"}, "passage": {"status": "UNSCORABLE"}}
    docs = gold_documents(row)
    ranked_docs = [r.document_id for r in results]
    if docs:
        d: dict[str, Any] = {"status": "SCORED", "gold_documents": len(docs)}
        for k in ks:
            top = set(ranked_docs[:k])
            d[f"recall@{k}"] = len(docs & top) / len(docs)
            d[f"hit@{k}"] = hit_at_k(first_hit_rank(ranked_docs, docs, k), k)
        d["rr"] = reciprocal_rank(first_hit_rank(ranked_docs, docs, max(ks)))
        out["doc"] = d
    spans = row.get("gold_evidence_spans") or []
    gold_chunks = set(row.get("gold_chunk_ids") or [])
    if spans or gold_chunks:
        p: dict[str, Any] = {"status": "SCORED"}
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for i, span in enumerate(spans):
            groups.setdefault(str(span.get("evidence_group_id", f"span-{i}")), []).append(span)
        best: list[int | None] = []
        for alternatives in groups.values():
            ranks = [i for i, result in enumerate(results, 1)
                     if any(_span_hits_chunk(span, result) for span in alternatives)]
            best.append(min(ranks) if ranks else None)
        for cid in gold_chunks:
            ranks = [i for i, r in enumerate(results, 1) if getattr(r, "chunk_uid", None) == cid]
            best.append(min(ranks) if ranks else None)
        p["gold_units"] = len(best)
        for k in ks:
            hit_units = sum(1 for b in best if b is not None and b <= k)
            p[f"recall@{k}"] = hit_units / len(best)
            p[f"full_coverage@{k}"] = hit_units == len(best)
        any_ranks = [b for b in best if b is not None]
        p["rr"] = reciprocal_rank(min(any_ranks) if any_ranks else None)
        out["passage"] = p
    out["metadata"] = _metadata_correctness(row, results)
    return out


def _metadata_correctness(row: Mapping[str, Any], results: Sequence[Any]) -> dict:
    def check(field: str, getter: Callable[[Any], Any], want: Any) -> dict | None:
        if want is None:
            return None
        known = [getter(r) for r in results]
        top = known[0] if known else None
        return {"top1": (top == want) if top is not None else None,
                "all_returned": all(v == want for v in known) if known and None not in known else None}
    return {
        "cik": check("cik", lambda r: getattr(r, "cik", None), row.get("cik")),
        "fiscal_year": check("fiscal_year", lambda r: getattr(r, "fiscal_year", None), row.get("fiscal_year")),
        "filing_form": check("filing_form", lambda r: getattr(r, "form_type", None), row.get("filing_form")),
        # accession is None for pre-XBRL corpus documents: reported as null = not comparable, never a miss
        "accession": check("accession", lambda r: getattr(r, "accession", None), row.get("accession")),
    }


def aggregate(per_question: Sequence[Mapping[str, Any]], ks: Sequence[int] = KS) -> dict:
    agg: dict[str, Any] = {"metric_rule_status": METRIC_RULE_STATUS, "positive_rows": len(per_question)}
    doc = [q["doc"] for q in per_question if q["doc"]["status"] == "SCORED"]
    pas = [q["passage"] for q in per_question if q["passage"]["status"] == "SCORED"]
    agg["unscorable_doc"] = len(per_question) - len(doc)
    agg["unscorable_passage"] = len(per_question) - len(pas)
    for level, items in (("doc", doc), ("passage", pas)):
        if not items:
            agg[level] = {"status": "NO_SCORABLE_ROWS"}
            continue
        block: dict[str, Any] = {"n": len(items), "mrr": mean_reciprocal_rank([i["rr"] for i in items])}
        for k in ks:
            block[f"recall@{k}"] = sum(i[f"recall@{k}"] for i in items) / len(items)
            if level == "passage":
                block[f"full_coverage@{k}"] = aggregate_rate([i[f"full_coverage@{k}"] for i in items])
        agg[level] = block
    for fld in ("cik", "fiscal_year", "filing_form", "accession"):
        flags = [q["metadata"][fld]["top1"] for q in per_question if q["metadata"][fld] and q["metadata"][fld]["top1"] is not None]
        agg[f"{fld}_top1"] = aggregate_rate(flags) if flags else {"status": "NOT_COMPARABLE"}
    return agg


def percentiles(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0}
    s = sorted(values)
    pick = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
    return {"n": len(s), "p50_s": pick(0.5), "p95_s": pick(0.95), "max_s": s[-1]}


def guard_report(rows: Sequence[Mapping[str, Any]], backend_calls_by_id: Mapping[str, int],
                 guard_fn: Callable[[str], str] | None = None) -> dict:
    """Backend-free rows are reported separately and never enter recall denominators."""
    items = []
    for r in rows:
        if r["expected_behavior"] not in reg.BACKEND_FREE_BEHAVIORS:
            continue
        actual = guard_fn(r["question_text"]) if guard_fn else None
        items.append({"question_id": r["question_id"], "expected": r["expected_behavior"],
                      "actual": actual if actual is not None else "NOT_EVALUATED_BY_RETRIEVAL_ONLY_RUNNER",
                      "runner_backend_calls": backend_calls_by_id.get(r["question_id"], 0),
                      "backend_correctly_avoided": backend_calls_by_id.get(r["question_id"], 0) == 0})
    return {"count": len(items), "all_backend_avoided": all(i["backend_correctly_avoided"] for i in items), "items": items}


# ------------------------------------------------------------------ execution

def _git_head(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=20).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _dep_versions(names: Sequence[str]) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = importlib_metadata.version(n)
        except importlib_metadata.PackageNotFoundError:
            out[n] = None
    return out


def retrieval_identity(root: Path = REPO_ROOT) -> dict:
    """Identity read from the frozen config only (no model load, no index open)."""
    cfg = json.loads((root / "configs" / "phase_4_4_full_corpus_vector_index.json").read_text(encoding="utf-8"))
    return {
        "retriever_kind": "production_exact_cosine",
        "embedding_model": cfg["embedding_model"], "embedding_model_revision": cfg["embedding_model_revision"],
        "embedding_dimension": cfg["embedding_dimension"], "distance_metric": cfg["distance_metric"],
        "search_mode": cfg["search_mode"], "table_name": cfg["table_name"],
        "index_identity_hash": cfg["index_identity_hash"], "chunk_config_hash": cfg["chunk_config_hash"],
        "chunk_schema_version": cfg["chunk_schema_version"],
    }


def build_run_manifest(dataset: Mapping[str, Any], mode: str, *, root: Path = REPO_ROOT, live: bool, ks: Sequence[int],
                       identity: Mapping[str, Any] | None = None, trusted_digest: str | None = None) -> dict:
    return {
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "metric_rule_status": METRIC_RULE_STATUS,
        "execution_mode": mode,
        "live_retrieval": live,
        "git_commit": _git_head(root),
        "dataset_version": dataset.get("dataset_version"),
        "dataset_pool": CLASSIFICATIONS[dataset["classification"]]["pool"],
        "dataset_classification": dataset["classification"],
        "dataset_manifest_digest_sha256": dataset["_digest"],
        "dataset_digest_provenance": ("verified against externally supplied trusted digest" if trusted_digest
                                      and trusted_digest == dataset["_digest"] else
                                      "computed locally from mutable files; integrity only, NOT owner approval"),
        "dataset_file_sha256": dataset["_file_sha256"],
        "row_count": len(dataset["rows"]),
        "eligibility": eligibility_summary(dataset["rows"]),
        "scoring_specification": {"version": SCORING_SPEC["version"], "sha256": SCORING_SPEC_SHA256},
        "retrieval_configuration": dict(identity or retrieval_identity(root)),
        "filter_configuration": {"scoped_arm": "cik+fiscal_year pre-filter from the question's validated scope",
                                 "unscoped_arm": "not run"},
        "top_k": {"retrieved_k": max(ks), "reported_ks": list(ks)},
        "timing_method": "time.perf_counter() around ProductionDenseRetriever.retrieve (query encode + exact search)",
        "caches": "not used by this runner",
        "runtime_dependencies": {"python": sys.version.split()[0], **_dep_versions(["lancedb", "pyarrow", "numpy", "torch"])},
        "payload_policy": "question text is not logged; question_id only",
    }


def run(dataset: Mapping[str, Any], mode: str, *, retriever: Retriever | None = None, output_dir: Path | None = None,
        allowed_root: Path | None = None, dry_run: bool = False, ks: Sequence[int] = KS,
        approvals: Mapping[str, Any] | None = None, trusted_digest: str | None = None,
        trusted_authorization_digest: str | None = None,
        identity: Mapping[str, Any] | None = None, guard_fn: Callable[[str], str] | None = None,
        live: bool = False) -> dict:
    if mode not in MODES:
        raise RunnerError(f"unknown mode {mode!r}")
    cls = dataset["classification"]
    if mode == "scored":
        unmet = check_scored_gate(dataset, approvals, trusted_digest=trusted_digest,
                                  trusted_authorization_digest=trusted_authorization_digest, identity=identity)
        raise RunnerError("scored mode blocked: " + ("; ".join(unmet) if unmet else
                          "all gates recorded, but scored execution is not implemented in Task 5.1o"))
    if mode not in CLASSIFICATIONS[cls]["modes"]:
        raise RunnerError(f"mode {mode!r} not permitted for classification {cls!r}")
    manifest = build_run_manifest(dataset, mode, live=live, ks=ks, identity=identity, trusted_digest=trusted_digest)
    validation = {"rows": len(dataset["rows"]), "problems": reg.validate_registry(dataset["rows"])}
    result: dict[str, Any] = {"run_manifest": manifest, "validation": validation}

    if mode == "preparation":
        result["retrieval_performed"] = False
        result["status_counts"] = dict(_count(dataset["rows"], "review_status"))
        result["category_counts"] = dict(_count(dataset["rows"], "category"))
    else:
        if retriever is None:
            raise RunnerError("mechanics mode needs an injected or live retriever")
        backend_calls: dict[str, int] = {}
        per_q, latencies = [], []
        for row in dataset["rows"]:
            if row["expected_behavior"] not in ("ANSWER_EXACT_FACT", "ANSWER_NARRATIVE"):
                backend_calls[row["question_id"]] = 0
                continue
            if dry_run:
                continue
            t0 = time.perf_counter()
            hits = list(retriever.retrieve(row["question_text"], max(ks), cik=row["cik"], fiscal_year=row["fiscal_year"]))
            latencies.append(time.perf_counter() - t0)
            q = score_question(row, hits, ks)
            q["ranked"] = [{"rank": getattr(h, "rank", i), "document_id": h.document_id, "chunk_uid": getattr(h, "chunk_uid", None),
                            "cik": getattr(h, "cik", None), "fiscal_year": getattr(h, "fiscal_year", None)}
                           for i, h in enumerate(hits, 1)]
            q["latency_s"] = latencies[-1]
            per_q.append(q)
        result["retrieval_performed"] = not dry_run
        result["per_question"] = per_q
        result["aggregate"] = aggregate(per_q, ks) if per_q else {"metric_rule_status": METRIC_RULE_STATUS, "positive_rows": 0}
        result["latency"] = percentiles(latencies)
        result["guard_cases"] = guard_report(dataset["rows"], backend_calls, guard_fn)
    if output_dir is not None and not dry_run:
        out = safe_output_dir(output_dir, allowed_root=allowed_root)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"run_{mode}_{dataset['_digest'][:12]}.json"
        path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        result["output_path"] = str(path)
    return result


def _count(rows: Sequence[Mapping[str, Any]], key: str):
    from collections import Counter
    return Counter(r[key] for r in rows).most_common()


# --------------------------------------------------------------------- live

def open_live_production_retriever(root: Path = REPO_ROOT, *, read_only: bool = False) -> Retriever:  # pragma: no cover - needs GPU/index
    """Same construction as `_build_production_dense` (read-only table, frozen contract
    checks, no generation provider). Imported lazily so offline use never loads torch."""
    from src.config import get_settings, resolve_device
    from src.embeddings.model_registry import QWEN3_EMBEDDING, load_model as load_embedding_model
    from src.index.lancedb_index_full import open_chunk_table, open_chunk_table_read_only, open_database
    from src.retrieval.production import (ProductionDenseRetriever, load_production_contract, validate_production_table)
    from src.storage import get_storage
    settings = get_settings()
    contract = load_production_contract(root)
    db_path = get_storage().index_dir_full(contract.phase_4_1_config_hash, contract.chunk_config_hash,
                                           contract.embedding_model, contract.embedding_model_revision)
    db = open_database(db_path)
    table = open_chunk_table_read_only(db) if read_only else open_chunk_table(db)
    validate_production_table(table, contract)
    model = load_embedding_model(QWEN3_EMBEDDING, device=resolve_device(settings.device))
    return ProductionDenseRetriever(QWEN3_EMBEDDING, model, table)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Retrieval-only evaluation runner (offline, non-scoring by default).")
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--mode", choices=MODES, default="preparation")
    ap.add_argument("--dry-run", action="store_true", help="validate and plan; no retrieval, no output file")
    ap.add_argument("--live-retrieval", action="store_true", help="open the production index (mechanics mode only)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N rows (mechanics smoke)")
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        if args.limit is not None:
            dataset["rows"] = dataset["rows"][: args.limit]
            dataset["_digest"] = reg.registry_digest(dataset["rows"])
        retriever = None
        if args.live_retrieval and not args.dry_run:
            if args.mode != "mechanics":
                raise RunnerError("--live-retrieval is only valid with --mode mechanics")
            retriever = open_live_production_retriever()
        elif args.mode == "mechanics" and not args.dry_run:
            raise RunnerError("mechanics mode needs --live-retrieval (or --dry-run)")
        elif args.mode == "mechanics" and args.dry_run:
            retriever = _NoRetrieval()
        res = run(dataset, args.mode, retriever=retriever, output_dir=args.output_dir, dry_run=args.dry_run,
                  live=bool(args.live_retrieval))
    except RunnerError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=2, sort_keys=True, default=str))
    return 0


class _NoRetrieval:
    def retrieve(self, *a, **k):  # pragma: no cover
        raise RunnerError("dry run must not retrieve")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
