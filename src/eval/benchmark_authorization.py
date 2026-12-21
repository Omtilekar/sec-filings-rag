"""Externally authenticated, single-use authorization for Task 5.1r."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

APPROVAL_SCHEMA_VERSION = "rag_quality_owner_approval_5_1r_v1"
ENVELOPE_SCHEMA_VERSION = "signed_owner_approval_envelope_v1"
TRUST_REGISTRY_SCHEMA_VERSION = "owner_trust_registry_v1"
PROJECT_ID = "production-rag"
EVALUATION_PURPOSE = "rag_quality_5_1r_retrieval_only_dev"
DYNAMIC_FIELDS = {"approval_id", "owner_signer_id", "issued_at_utc", "not_before_utc", "expires_at_utc"}
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")


class AuthorizationError(RuntimeError):
    """The approval or its external trust binding is invalid."""


def canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AuthorizationError(f"value is not canonical JSON: {exc}") from None


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def loads_strict(raw: str) -> Any:
    def pairs(values):
        out = {}
        for key, value in values:
            if key in out:
                raise AuthorizationError(f"duplicate JSON key: {key}")
            out[key] = value
        return out
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda value: (_ for _ in ()).throw(
            AuthorizationError(f"non-finite JSON value: {value}")))
    except AuthorizationError:
        raise
    except (TypeError, ValueError) as exc:
        raise AuthorizationError(f"invalid JSON: {exc}") from None


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise AuthorizationError(f"{field} must be an RFC3339 UTC string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise AuthorizationError(f"{field} is not a valid timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise AuthorizationError(f"{field} must use UTC")
    return parsed


def build_static_claims(freeze_manifest: Mapping[str, Any], *, git_commit: str,
                        passage_rules_sha256: str, contract_rules_sha256: str,
                        implementation_identities: Mapping[str, str]) -> dict:
    manifest = dict(freeze_manifest)
    local_digest = manifest.pop("locally_computed_digest_sha256", None)
    if canonical_digest(manifest) != local_digest:
        raise AuthorizationError("freeze manifest canonical digest mismatch")
    eligible = freeze_manifest.get("eligible_subset", {})
    quarantined = freeze_manifest.get("quarantined_subset", {})
    eligible_ids = eligible.get("question_ids", [])
    quarantined_ids = quarantined.get("question_ids", [])
    if len(eligible_ids) != 120 or len(quarantined_ids) != 80:
        raise AuthorizationError("freeze manifest does not contain the required 120/80 split")
    return {
        "approval_schema_version": APPROVAL_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "evaluation_purpose": EVALUATION_PURPOSE,
        "authorized_git_checkpoint": git_commit,
        "parent_dataset_digest_sha256": freeze_manifest["parent_dataset"]["manifest_locally_computed_digest_sha256"],
        "parent_registry_digest_sha256": freeze_manifest["parent_dataset"]["registry_digest_sha256"],
        "freeze_subset_digest_sha256": freeze_manifest["locally_computed_digest_sha256"],
        "scoring_specification_sha256": freeze_manifest["scoring_specification"]["canonical_sha256"],
        "production_index_identity_sha256": freeze_manifest["retrieval_settings"]["index_identity_hash"],
        "eligible_question_ids_digest_sha256": eligible["question_ids_digest_sha256"],
        "quarantined_question_ids_digest_sha256": canonical_digest(quarantined_ids),
        "dataset_inventory_counts": {"parent": 200, "eligible": 120, "quarantined": 80},
        "allowed_question_counts": {"total": 120, "tier_b_retrieval": 50, "tier_c_contract": 70, "quarantined": 0},
        "evidence_tier_counts": {"B": 50, "C": 70},
        "matching_rule_identities": {
            "scoring_specification": freeze_manifest["scoring_specification"]["canonical_sha256"],
            "passage_rules_file_sha256": passage_rules_sha256,
            "contract_rules_file_sha256": contract_rules_sha256,
        },
        "implementation_identities": dict(sorted(implementation_identities.items())),
        "metric_denominators": {
            "passage_max": 50, "clarification": 38, "guard_rejection": 29,
            "out_of_corpus": 3, "mandatory_zero_backend": 67,
        },
        "evidence_policy": {
            "missing_or_malformed_reference": "UNSCORABLE_DISCLOSED_NOT_SILENTLY_DROPPED",
            "missing_index": "CLASSIFY_SEPARATELY_NEVER_INFER_FROM_TOP_K_MISS",
            "duplicate_retrievals": "ONE_HIT_PER_GOLD_EVIDENCE_UNIT",
        },
        "threshold_policy": "DESCRIPTIVE_ONLY_NO_QUALITY_GATE",
        "limitations_accepted": {
            "automated_silver_labels": True,
            "no_human_gold": True,
            "narrative_topic_selection_bias": True,
            "missing_accession_and_section_metadata": True,
            "cik_year_filter_saturation": True,
        },
        "execution_policy": {
            "allowed_execution_count": 1,
            "runtime_mode": "retrieval_only_scored_dev",
            "providers": "NO_GENERATION_NO_JUDGE_NO_CLOUD",
            "protected_test_authorized": False,
            "quarantined_questions_authorized": False,
            "index_access": "READ_ONLY",
            "structured_data_access": "READ_ONLY",
            "timeout_policy": "STOP_ISSUING_NO_RETRY_INFLIGHT_NATIVE_CALL_MAY_FINISH",
        },
        "runtime_bounds": {
            "max_questions": 120,
            "max_retrieval_backend_calls": 50,
            "max_retries_per_question": 0,
            "max_concurrency": 1,
            "max_per_question_seconds": 120,
            "max_total_seconds": 7200,
            "max_output_bytes": 52_428_800,
            "max_process_rss_bytes": 30_064_771_072,
            "max_gpu_allocated_bytes": 8_053_063_680,
        },
    }


def unsigned_payload(static_claims: Mapping[str, Any]) -> dict:
    return {
        **dict(static_claims),
        "approval_id": "REPLACE_WITH_OWNER_ASSIGNED_UNIQUE_ID",
        "owner_signer_id": "REPLACE_WITH_EXTERNALLY_TRUSTED_SIGNER_ID",
        "issued_at_utc": "REPLACE_WITH_RFC3339_UTC",
        "not_before_utc": "REPLACE_WITH_RFC3339_UTC",
        "expires_at_utc": "REPLACE_WITH_RFC3339_UTC",
    }


@dataclass(frozen=True)
class TrustedSigner:
    signer_id: str
    owner_identity: str
    public_key_pem: bytes
    registry_sha256: str


@dataclass(frozen=True)
class VerifiedApproval:
    payload: Mapping[str, Any]
    payload_sha256: str
    envelope_sha256: str
    signer: TrustedSigner


def load_trusted_signer(registry_path: Path, *, expected_registry_sha256: str,
                        signer_id: str, repo_root: Path) -> TrustedSigner:
    path = Path(registry_path).resolve(strict=True)
    root = Path(repo_root).resolve()
    if path == root or root in path.parents:
        raise AuthorizationError("trusted signer registry must be outside the repository")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_registry_sha256 or ""):
        raise AuthorizationError("external trusted-registry SHA-256 is required")
    actual = file_sha256(path)
    if actual != expected_registry_sha256:
        raise AuthorizationError("trusted signer registry digest mismatch")
    registry = loads_strict(path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or registry.get("schema_version") != TRUST_REGISTRY_SCHEMA_VERSION:
        raise AuthorizationError("trusted signer registry schema mismatch")
    entry = (registry.get("signers") or {}).get(signer_id)
    if not isinstance(entry, dict) or entry.get("status") != "ACTIVE" or entry.get("algorithm") != "Ed25519":
        raise AuthorizationError("unknown or inactive trusted owner signer")
    if not isinstance(entry.get("owner_identity"), str) or not entry["owner_identity"].strip():
        raise AuthorizationError("trusted signer has no independently recorded owner identity")
    if not isinstance(entry.get("public_key_pem"), str):
        raise AuthorizationError("trusted signer public key is missing")
    return TrustedSigner(signer_id, entry["owner_identity"], entry["public_key_pem"].encode("ascii"), actual)


def verify_signed_approval(envelope: Mapping[str, Any], *, signer: TrustedSigner,
                           expected_static_claims: Mapping[str, Any], now: datetime | None = None) -> VerifiedApproval:
    if not isinstance(envelope, Mapping) or set(envelope) != {
        "envelope_schema_version", "algorithm", "signer_id", "payload", "signature_base64"
    }:
        raise AuthorizationError("signed approval envelope fields are incomplete or ambiguous")
    if envelope["envelope_schema_version"] != ENVELOPE_SCHEMA_VERSION or envelope["algorithm"] != "Ed25519":
        raise AuthorizationError("signed approval envelope schema or algorithm mismatch")
    if envelope["signer_id"] != signer.signer_id:
        raise AuthorizationError("approval signer is not the externally trusted signer")
    payload = envelope["payload"]
    required = set(expected_static_claims) | DYNAMIC_FIELDS
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise AuthorizationError("approval payload fields are incomplete or ambiguous")
    for key, value in expected_static_claims.items():
        if payload.get(key) != value:
            raise AuthorizationError(f"approval payload mismatch: {key}")
    if payload.get("owner_signer_id") != signer.signer_id:
        raise AuthorizationError("payload owner_signer_id mismatch")
    approval_id = payload.get("approval_id")
    if not isinstance(approval_id, str) or not _ID.fullmatch(approval_id):
        raise AuthorizationError("approval_id is missing or invalid")
    issued = _utc(payload.get("issued_at_utc"), "issued_at_utc")
    not_before = _utc(payload.get("not_before_utc"), "not_before_utc")
    expires = _utc(payload.get("expires_at_utc"), "expires_at_utc")
    current = now or datetime.now(timezone.utc)
    if issued > current or not_before > current:
        raise AuthorizationError("approval is not yet valid")
    if current >= expires:
        raise AuthorizationError("approval has expired")
    if not (issued <= not_before < expires):
        raise AuthorizationError("approval validity interval is inconsistent")
    if (expires - not_before).days > 30:
        raise AuthorizationError("approval validity exceeds the 30-day maximum")
    try:
        signature = base64.b64decode(envelope["signature_base64"], validate=True)
    except (TypeError, ValueError, binascii.Error):
        raise AuthorizationError("approval signature is not valid base64") from None
    try:
        key = load_pem_public_key(signer.public_key_pem)
        if not isinstance(key, Ed25519PublicKey):
            raise AuthorizationError("trusted owner key is not Ed25519")
        key.verify(signature, canonical_bytes(payload))
    except AuthorizationError:
        raise
    except (InvalidSignature, TypeError, ValueError):
        raise AuthorizationError("approval signature verification failed") from None
    return VerifiedApproval(dict(payload), canonical_digest(payload), canonical_digest(envelope), signer)


def consume_once(approval: VerifiedApproval, ledger_dir: Path, *, repo_root: Path,
                 consumed_at: datetime | None = None) -> Path:
    directory = Path(ledger_dir).resolve(strict=True)
    root = Path(repo_root).resolve()
    if directory == root or root in directory.parents:
        raise AuthorizationError("approval ledger must be outside the repository")
    if not directory.is_dir() or directory.is_symlink() or getattr(directory, "is_junction", lambda: False)():
        raise AuthorizationError("approval ledger must be a real externally controlled directory")
    name = hashlib.sha256(str(approval.payload["approval_id"]).encode("utf-8")).hexdigest() + ".json"
    target = directory / name
    receipt = canonical_bytes({
        "approval_id": approval.payload["approval_id"],
        "approval_payload_sha256": approval.payload_sha256,
        "approval_envelope_sha256": approval.envelope_sha256,
        "consumed_at_utc": (consumed_at or datetime.now(timezone.utc)).isoformat(),
        "policy": "CONSUMED_BEFORE_BACKEND_CALLS_NO_RETRY_ON_FAILURE",
    }) + b"\n"
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise AuthorizationError("approval replay detected") from None
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(receipt)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        # Fail closed: leave any partial ledger entry in place so the approval cannot replay.
        raise
    return target
