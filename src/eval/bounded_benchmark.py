"""Single-use, bounded Task 5.1r execution over an authenticated approval."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.eval import heldout_registry as reg
from src.eval import retrieval_runner as scoring
from src.eval.benchmark_authorization import AuthorizationError, VerifiedApproval, canonical_digest, consume_once


class BenchmarkError(RuntimeError):
    """The bounded benchmark cannot proceed safely."""


def _output_dir(path: Path, allowed_root: Path) -> Path:
    root, target = Path(allowed_root).resolve(), Path(path).resolve()
    if target != root and root not in target.parents:
        raise BenchmarkError("output directory is outside the approved root")
    cur = root
    for part in target.relative_to(root).parts:
        cur /= part
        if cur.exists() and (cur.is_symlink() or getattr(cur, "is_junction", lambda: False)()):
            raise BenchmarkError("output path traverses a symlink or junction")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _invoke(function: Callable, argument: str, timeout_s: float):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bounded-5_1r")
    future = executor.submit(function, argument)
    try:
        result = future.result(timeout=timeout_s)
    except FutureTimeout:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"operation exceeded {timeout_s:g} seconds") from None
    else:
        executor.shutdown(wait=True)
        return result


def _write_new(path: Path, payload: bytes) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise BenchmarkError(f"refusing to overwrite benchmark artifact: {path.name}") from None
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                               allow_nan=False).encode("utf-8") + b"\n" for row in rows)


def _validate_scope(rows: Sequence[Mapping[str, Any]], approval: VerifiedApproval) -> tuple[list[dict], list[dict]]:
    ids = [row.get("question_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise BenchmarkError("dataset contains duplicate question IDs")
    eligible = sorted((dict(row) for row in rows if row.get("eligibility_status") == "AUTOMATED_DEV_ELIGIBLE"),
                      key=lambda row: row["question_id"])
    quarantined = sorted((dict(row) for row in rows if row.get("eligibility_status") == "QUARANTINED"),
                         key=lambda row: row["question_id"])
    payload = approval.payload
    counts = payload["allowed_question_counts"]
    inventory = payload["dataset_inventory_counts"]
    if len(rows) != inventory["parent"] or len(eligible) != inventory["eligible"] or len(quarantined) != inventory["quarantined"]:
        raise BenchmarkError("eligible dataset count differs from approval")
    if canonical_digest([row["question_id"] for row in eligible]) != payload["eligible_question_ids_digest_sha256"]:
        raise BenchmarkError("eligible question-ID set differs from approval")
    if canonical_digest([row["question_id"] for row in quarantined]) != payload["quarantined_question_ids_digest_sha256"]:
        raise BenchmarkError("quarantined question-ID set differs from approval")
    if Counter(row.get("evidence_tier") for row in eligible) != Counter(payload["evidence_tier_counts"]):
        raise BenchmarkError("eligible evidence-tier counts differ from approval")
    retrieval = [row for row in eligible if row.get("evidence_tier") == "B" and row.get("expected_behavior") == "ANSWER_NARRATIVE"]
    contracts = [row for row in eligible if row.get("evidence_tier") == "C"]
    if len(retrieval) != counts["tier_b_retrieval"] or len(contracts) != counts["tier_c_contract"]:
        raise BenchmarkError("approved retrieval/contract arm counts do not match dataset")
    if any(scoring.eligibility_reasons(row) for row in eligible):
        raise BenchmarkError("dataset contains an ineligible row in the approved subset")
    return retrieval, contracts


def _cancelled(cancel_event: Any) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


def _not_executed(row: Mapping[str, Any], arm: str, reason: str) -> dict:
    return {"question_id": row["question_id"], "arm": arm, "status": "NOT_EXECUTED", "reason": reason,
            "backend_calls": 0, "question_text_logged": False}


def run_bounded_benchmark(*, rows: Sequence[Mapping[str, Any]], approval: VerifiedApproval,
                          retriever: Any, contract_fn: Callable[[str], Mapping[str, Any]],
                          ledger_dir: Path, repo_root: Path, output_dir: Path, allowed_output_root: Path,
                          resource_probe: Callable[[], Mapping[str, int]], cancel_event: Any = None,
                          clock: Callable[[], float] = time.monotonic) -> dict:
    if not isinstance(approval, VerifiedApproval):
        raise BenchmarkError("signed execution requires a VerifiedApproval")
    return _run_bounded(
        rows=rows, approval=approval, retriever=retriever, contract_fn=contract_fn,
        output_dir=output_dir, allowed_output_root=allowed_output_root,
        resource_probe=resource_probe, cancel_event=cancel_event, clock=clock,
        consume=lambda: consume_once(approval, ledger_dir, repo_root=repo_root),
        provenance={
            "approval_id": approval.payload["approval_id"],
            "approval_payload_sha256": approval.payload_sha256,
            "approval_envelope_sha256": approval.envelope_sha256,
            "trusted_signer_id": approval.signer.signer_id,
            "trusted_signer_registry_sha256": approval.signer.registry_sha256,
        },
    )


def _run_bounded(*, rows, approval, retriever, contract_fn, output_dir,
                 allowed_output_root, resource_probe, consume, provenance,
                 cancel_event=None, clock=time.monotonic) -> dict:
    """Consume one approval, execute each authorized row once, and write bounded artifacts.

    A timeout stops further issuance. Python cannot kill an already-running native query;
    the approval is consumed first and no retry is possible.
    """
    retrieval_rows, contract_rows = _validate_scope(rows, approval)
    policy = approval.payload["execution_policy"]
    limits = approval.payload["runtime_bounds"]
    if policy != {
        "allowed_execution_count": 1, "runtime_mode": "retrieval_only_scored_dev",
        "providers": "NO_GENERATION_NO_JUDGE_NO_CLOUD", "protected_test_authorized": False,
        "quarantined_questions_authorized": False, "index_access": "READ_ONLY",
        "structured_data_access": "READ_ONLY",
        "timeout_policy": "STOP_ISSUING_NO_RETRY_INFLIGHT_NATIVE_CALL_MAY_FINISH",
    }:
        raise BenchmarkError("approval execution policy is not the bounded retrieval-only policy")
    if len(retrieval_rows) + len(contract_rows) > limits["max_questions"]:
        raise BenchmarkError("approved question count exceeds runtime bound")
    def resource_limit() -> str | None:
        usage = resource_probe()
        if usage.get("process_rss_bytes", 0) > limits["max_process_rss_bytes"]:
            return "PROCESS_RSS_LIMIT"
        if usage.get("gpu_allocated_bytes", 0) > limits["max_gpu_allocated_bytes"]:
            return "GPU_MEMORY_LIMIT"
        return None
    initial_resource_limit = resource_limit()
    if initial_resource_limit:
        raise BenchmarkError(f"resource bound already exceeded: {initial_resource_limit}")
    target = _output_dir(output_dir, allowed_output_root)
    names = ("retrieval_results.jsonl", "contract_results.jsonl", "run_manifest.json")
    if any((target / name).exists() for name in names):
        raise BenchmarkError("benchmark output artifact already exists")

    ledger_path = consume()
    started = clock()
    retrieval_results: list[dict] = []
    contract_results: list[dict] = []
    latencies: list[float] = []
    retrieval_calls = 0
    stop_reason: str | None = None

    for index, row in enumerate(retrieval_rows):
        current_resource_limit = resource_limit()
        elapsed = clock() - started
        if _cancelled(cancel_event) or elapsed >= limits["max_total_seconds"] or current_resource_limit:
            stop_reason = ("CANCELLED" if _cancelled(cancel_event) else
                           "TOTAL_TIMEOUT" if elapsed >= limits["max_total_seconds"] else current_resource_limit)
            retrieval_results.extend(_not_executed(item, "retrieval", stop_reason) for item in retrieval_rows[index:])
            break
        if retrieval_calls >= limits["max_retrieval_backend_calls"]:
            stop_reason = "BACKEND_CALL_LIMIT"
            retrieval_results.extend(_not_executed(item, "retrieval", stop_reason) for item in retrieval_rows[index:])
            break
        t0 = clock()
        retrieval_calls += 1
        try:
            hits = _invoke(lambda question: list(retriever.retrieve(
                question, 10, cik=row.get("cik"), fiscal_year=row.get("fiscal_year"))),
                row["question_text"], limits["max_per_question_seconds"])
            latency = clock() - t0
            latencies.append(latency)
            result = scoring.score_question(row, hits)
            result.update({
                "arm": "retrieval", "status": "EXECUTED", "evidence_tier": row["evidence_tier"],
                "gold_chunk_ids": row.get("gold_chunk_ids") or [],
                "gold_evidence_spans": row.get("gold_evidence_spans") or [],
                "ranked": [{"rank": getattr(hit, "rank", rank), "chunk_uid": getattr(hit, "chunk_uid", None),
                            "document_id": getattr(hit, "document_id", None), "score": getattr(hit, "score", None),
                            **{field: getattr(hit, field, None) for field in
                               ("char_start", "char_end", "cik", "fiscal_year", "form_type", "accession")}}
                           for rank, hit in enumerate(hits, 1)],
                "top_k": 10, "filter": {"cik": row.get("cik"), "fiscal_year": row.get("fiscal_year")},
                "cache_state": ("PROCESS_FIRST_QUERY_NOT_SYSTEM_COLD" if index == 0
                                else "PROCESS_WARM_CACHE_UNCONTROLLED_OS"),
                "latency_s": latency, "backend_calls": 1,
                "error": None, "missing_index": None,
                "missing_index_note": "live chunk-membership probe not authorized; absence from top-10 is not index absence",
                "question_text_logged": False,
            })
        except TimeoutError:
            stop_reason = "PER_QUESTION_TIMEOUT"
            result = {"question_id": row["question_id"], "arm": "retrieval", "status": "ERROR",
                      "error": "PER_QUESTION_TIMEOUT", "backend_calls": 1, "latency_s": clock() - t0,
                      "doc": {"status": "UNSCORABLE"}, "passage": {"status": "UNSCORABLE"},
                      "question_text_logged": False}
            retrieval_results.append(result)
            retrieval_results.extend(_not_executed(item, "retrieval", stop_reason) for item in retrieval_rows[index + 1:])
            break
        except Exception as exc:  # noqa: BLE001 - type only; query text and provider details stay out of reports
            result = {"question_id": row["question_id"], "arm": "retrieval", "status": "ERROR",
                      "error": type(exc).__name__, "backend_calls": 1, "latency_s": clock() - t0,
                      "doc": {"status": "UNSCORABLE"}, "passage": {"status": "UNSCORABLE"},
                      "question_text_logged": False}
        retrieval_results.append(result)
        current_resource_limit = resource_limit()
        elapsed = clock() - started
        if current_resource_limit or elapsed >= limits["max_total_seconds"]:
            stop_reason = current_resource_limit or "TOTAL_TIMEOUT"
            retrieval_results.extend(_not_executed(item, "retrieval", stop_reason) for item in retrieval_rows[index + 1:])
            break

    if stop_reason:
        contract_results.extend(_not_executed(row, "contract", stop_reason) for row in contract_rows)
    else:
        for index, row in enumerate(contract_rows):
            current_resource_limit = resource_limit()
            elapsed = clock() - started
            if _cancelled(cancel_event) or elapsed >= limits["max_total_seconds"] or current_resource_limit:
                stop_reason = ("CANCELLED" if _cancelled(cancel_event) else
                               "TOTAL_TIMEOUT" if elapsed >= limits["max_total_seconds"] else current_resource_limit)
                contract_results.extend(_not_executed(item, "contract", stop_reason) for item in contract_rows[index:])
                break
            t0 = clock()
            try:
                outcome = dict(_invoke(contract_fn, row["question_text"], limits["max_per_question_seconds"]))
                actual = outcome.get("behavior")
                result = {"question_id": row["question_id"], "arm": "contract", "status": "EXECUTED",
                          "expected": row["expected_behavior"], "actual": actual,
                          "correct": actual == row["expected_behavior"], "reason_code": outcome.get("reason_code"),
                          "backend_calls": 0, "latency_s": clock() - t0, "error": None,
                          "question_text_logged": False}
            except TimeoutError:
                stop_reason = "PER_QUESTION_TIMEOUT"
                result = {"question_id": row["question_id"], "arm": "contract", "status": "ERROR",
                          "expected": row["expected_behavior"], "actual": None, "correct": False,
                          "backend_calls": 0, "latency_s": clock() - t0, "error": "PER_QUESTION_TIMEOUT",
                          "question_text_logged": False}
                contract_results.append(result)
                contract_results.extend(_not_executed(item, "contract", stop_reason) for item in contract_rows[index + 1:])
                break
            except Exception as exc:  # noqa: BLE001
                result = {"question_id": row["question_id"], "arm": "contract", "status": "ERROR",
                          "expected": row["expected_behavior"], "actual": None, "correct": False,
                          "backend_calls": 0, "latency_s": clock() - t0, "error": type(exc).__name__,
                          "question_text_logged": False}
            contract_results.append(result)
            current_resource_limit = resource_limit()
            elapsed = clock() - started
            if current_resource_limit or elapsed >= limits["max_total_seconds"]:
                stop_reason = current_resource_limit or "TOTAL_TIMEOUT"
                contract_results.extend(_not_executed(item, "contract", stop_reason) for item in contract_rows[index + 1:])
                break

    executed_retrieval = [row for row in retrieval_results if row["status"] in ("EXECUTED", "ERROR")]
    scored_retrieval = [row for row in retrieval_results if row["status"] == "EXECUTED"]
    executed_contract = [row for row in contract_results if row["status"] in ("EXECUTED", "ERROR")]
    scored_contract = [row for row in contract_results if row["status"] == "EXECUTED"]
    aggregate = scoring.aggregate(scored_retrieval) if scored_retrieval else {"positive_rows": 0}
    by_expected = {}
    for expected in sorted({row["expected_behavior"] for row in contract_rows}):
        items = [row for row in scored_contract if row["expected"] == expected]
        by_expected[expected] = {"n": len(items), "correct": sum(bool(row["correct"]) for row in items),
                                 "rate": (sum(bool(row["correct"]) for row in items) / len(items)) if items else None}
    mandatory_zero = [row for row in contract_results if row.get("expected") in reg.BACKEND_FREE_BEHAVIORS
                      and row["status"] == "EXECUTED"]
    manifest = {
        "status": "COMPLETE" if not stop_reason else "PARTIAL_STOPPED",
        "stop_reason": stop_reason,
        **provenance,
        "git_commit": approval.payload["authorized_git_checkpoint"],
        "dataset_digest": approval.payload["parent_dataset_digest_sha256"],
        "freeze_digest": approval.payload["freeze_subset_digest_sha256"],
        "scoring_digest": approval.payload["scoring_specification_sha256"],
        "index_identity": approval.payload["production_index_identity_sha256"],
        "ledger_receipt_name": ledger_path.name,
        "question_counts": {"retrieval_authorized": len(retrieval_rows), "retrieval_executed": len(executed_retrieval),
                            "contract_authorized": len(contract_rows), "contract_executed": len(executed_contract)},
        "retrieval_backend_calls": retrieval_calls,
        "retrieval_metrics": aggregate,
        "latency": scoring.percentiles(latencies),
        "latency_by_condition": {
            "process_first_query": scoring.percentiles(latencies[:1]),
            "process_warm": scoring.percentiles(latencies[1:]),
        },
        "no_result_count": sum(bool(row.get("no_result")) for row in scored_retrieval),
        "unscorable_passage_count": sum(row.get("passage", {}).get("status") != "SCORED"
                                         for row in executed_retrieval),
        "missing_index": {"confirmed_count": 0, "unknown_count": len(executed_retrieval),
                          "note": "no separately authorized live chunk-membership probe; top-k miss is not index absence"},
        "contract_metrics": by_expected,
        "mandatory_zero_backend": {"n": len(mandatory_zero),
                                   "compliant": sum(row["backend_calls"] == 0 for row in mandatory_zero)},
        "unexpected_backend_calls": sum(row.get("backend_calls", 0) for row in contract_results),
        "runtime_bounds": dict(limits),
        "provider_calls": 0,
        "protected_test_opened": False,
        "output_files": list(names),
    }
    if provenance.get("evaluation_label"):
        for row in retrieval_results + contract_results:
            row["evaluation_label"] = provenance["evaluation_label"]
    artifacts = {
        "retrieval_results.jsonl": _jsonl(retrieval_results),
        "contract_results.jsonl": _jsonl(contract_results),
    }
    if provenance.get("execution_mode") == "local-dev-scored":
        import hashlib
        manifest["output_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()}
    artifacts.update({
        "run_manifest.json": json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False,
                                         allow_nan=False).encode("utf-8") + b"\n",
    })
    if sum(len(value) for value in artifacts.values()) > limits["max_output_bytes"]:
        raise BenchmarkError("benchmark output exceeds approved byte limit")
    for name in names:
        _write_new(target / name, artifacts[name])
    return manifest
