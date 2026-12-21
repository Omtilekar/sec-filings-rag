"""Task 5.1q synthetic-only freeze and authorization checks."""

from __future__ import annotations

import copy

from src.eval import heldout_registry as reg
from src.eval import retrieval_runner as rr


def eligible(tier="B", **changes):
    row = {field: None for field in reg.FIELDS}
    row.update(
        question_id="cand-B-001", question_text="synthetic question", dataset_version="v",
        dataset_pool=reg.POOL_CANDIDATE, category="B_narrative", expected_behavior="ANSWER_NARRATIVE",
        supported_contract=True, review_status="EVIDENCE_LINKED", cik=1, fiscal_year=2018,
        fiscal_period="FY", filing_form="10-K", gold_document_ids=["d"],
        gold_evidence_spans=[{"document_id": "d", "char_start": 10, "char_end": 20, "quoted_text": "x"}],
        source_provenance={"source": "synthetic", "contract": "contract.md"},
        contamination_status="NOT_APPLICABLE", rubric_version=reg.RUBRIC_VERSION, evidence_tier=tier,
        eligibility_status="AUTOMATED_DEV_ELIGIBLE", automated_integrity_passed=True,
        uncertainty_label="SILVER_LABEL" if tier == "B" else "DETERMINISTIC_AUTOMATED",
        source_evidence_sha256="a" * 64,
    )
    if tier == "A":
        row.update(category="A_exact_fact", expected_behavior="ANSWER_EXACT_FACT", xbrl_concept="Assets",
                   reference_value=1, reference_unit="USD", accession="0001",
                   independent_corroboration_status="INDEPENDENTLY_CORROBORATED",
                   evidence_checks={key: True for key in ("cik", "fiscal_year", "reporting_period", "filing_form",
                                                          "xbrl_concept", "numeric_value", "unit", "scale", "source_identity")})
    if tier == "C":
        row.update(question_id="cand-G-001", category="G_adversarial", expected_behavior="GUARD_REJECTION",
                   supported_contract=False, cik=None, fiscal_year=None, fiscal_period=None, filing_form=None,
                   gold_document_ids=None, gold_evidence_spans=None)
    row.update(changes)
    return row


def dataset(rows):
    return {"classification": "CANDIDATE_HELDOUT", "rows": rows, "_digest": reg.registry_digest(rows)}


def approval(ds, index="index-1"):
    return {
        "authorization_schema_version": rr.AUTHORIZATION_SCHEMA_VERSION,
        "execution_mode": "scored",
        "owner_scored_run_approved": True,
        "owner_accepts_automated_only_policy": True,
        "thresholds_frozen": True,
        "metric_rules_frozen": True,
        "dataset_freeze_digest": ds["_digest"],
        "scoring_specification_version": rr.SCORING_SPEC["version"],
        "scoring_specification_sha256": rr.SCORING_SPEC_SHA256,
        "index_identity_hash": index,
    }


def gate(ds, auth, *, trusted_dataset=None, trusted_auth=None, index="index-1"):
    return rr.check_scored_gate(
        ds, auth, trusted_digest=trusted_dataset or ds["_digest"],
        trusted_authorization_digest=trusted_auth or rr.canonical_digest(auth),
        identity={"index_identity_hash": index},
    )


def test_scoring_spec_is_canonical_and_threshold_tamper_changes_digest():
    assert rr.SCORING_SPEC_SHA256 == rr.canonical_digest(rr.SCORING_SPEC)
    changed = copy.deepcopy(rr.SCORING_SPEC)
    changed["thresholds"]["passage_recall@5"] = 0.9
    assert rr.canonical_digest(changed) != rr.SCORING_SPEC_SHA256
    assert rr.SCORING_SPEC["passage_matching"]["semantic_equivalence"] == "disabled"


def test_tier_eligibility_and_invalid_promotions():
    assert rr.eligibility_reasons(eligible("A")) == []
    assert rr.eligibility_reasons(eligible("B")) == []
    assert rr.eligibility_reasons(eligible("C")) == []
    assert "independent corroboration" in " ".join(rr.eligibility_reasons(
        eligible("A", independent_corroboration_status="SAME_PRODUCT_STORE")))
    assert "silver" in " ".join(rr.eligibility_reasons(eligible("B", uncertainty_label="VERIFIED"))).lower()
    assert "contract" in " ".join(rr.eligibility_reasons(eligible("C", source_provenance={"source": "x"}))).lower()


def test_alternative_spans_are_one_unit_but_multi_evidence_is_not():
    spans = [
        {"document_id": "d", "char_start": 10, "char_end": 20, "quoted_text": "a", "evidence_group_id": "g1"},
        {"document_id": "d", "char_start": 30, "char_end": 40, "quoted_text": "b", "evidence_group_id": "g1"},
        {"document_id": "d", "char_start": 50, "char_end": 60, "quoted_text": "c", "evidence_group_id": "g2"},
    ]
    hit = type("Hit", (), {"document_id": "d", "char_start": 30, "char_end": 40, "chunk_uid": "x",
                           "cik": 1, "fiscal_year": 2018, "form_type": "10-K", "accession": None})
    scored = rr.score_question(eligible("B", gold_evidence_spans=spans), [hit()])
    assert scored["passage"]["gold_units"] == 2
    assert scored["passage"]["recall@5"] == 0.5


def test_external_authorization_binds_dataset_spec_and_index():
    ds = dataset([eligible()])
    auth = approval(ds)
    assert gate(ds, auth) == []
    assert "external trust boundary" in " ".join(gate(ds, auth, trusted_auth="0" * 64))
    assert "index identity" in " ".join(gate(ds, auth, index="other"))
    changed_spec = {**auth, "scoring_specification_sha256": "0" * 64}
    assert "scoring specification digest" in " ".join(gate(ds, changed_spec))


def test_dataset_tampering_and_quarantine_fail_closed():
    ds = dataset([eligible()])
    auth = approval(ds)
    trusted_dataset = ds["_digest"]
    trusted_auth = rr.canonical_digest(auth)
    for change in (
        {"question_text": "replaced"}, {"source_evidence_sha256": "b" * 64},
        {"expected_behavior": "EVIDENCE_ABSTENTION"}, {"dataset_pool": reg.POOL_HISTORICAL},
    ):
        tampered = dataset([{**eligible(), **change}])
        assert "dataset digest differs" in " ".join(gate(tampered, auth, trusted_dataset=trusted_dataset,
                                                           trusted_auth=trusted_auth))
    extra = dataset([eligible(), eligible(question_id="cand-B-002", question_text="second")])
    assert "dataset digest differs" in " ".join(gate(extra, auth, trusted_dataset=trusted_dataset,
                                                       trusted_auth=trusted_auth))
    quarantined = dataset([eligible(eligibility_status="QUARANTINED", eligibility_reasons=None)])
    quarantined_auth = approval(quarantined)
    problems = gate(quarantined, quarantined_auth)
    assert "no AUTOMATED_DEV_ELIGIBLE" in " ".join(problems)
    assert "quarantined rows need exclusion reasons" in problems
