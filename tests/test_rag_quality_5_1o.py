"""Task 5.1o - registry schema, review gating, contamination checks and the
retrieval-only runner. Offline; synthetic fixtures only; never opens protected
TEST, the index, DuckDB or any provider."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.eval import heldout_registry as reg
from src.eval import retrieval_runner as rr
from src.eval.bounded_benchmark import BenchmarkError, _output_dir

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "eval_datasets" / "rag_quality_5_1o"
PROTECTED = {"test_ids": {"phase2-eval-999999"}, "test_sha256": "f" * 64, "test_ciks": set()}


def row(**kw):
    base = {f: None for f in reg.FIELDS}
    base.update(question_id="fix-001", question_text="[synthetic] widget?", dataset_version="v", dataset_pool=reg.POOL_FIXTURE,
                category="B_narrative", expected_behavior="ANSWER_NARRATIVE", supported_contract=True, review_status="EVIDENCE_LINKED",
                company_name="SYNTH", cik=9000001, fiscal_year=2018, fiscal_period="FY", filing_form="10-K",
                gold_document_ids=["d1"], gold_evidence_spans=[{"document_id": "d1", "char_start": 100, "char_end": 200, "quoted_text": "x"}],
                contamination_status="NOT_APPLICABLE", rubric_version=reg.RUBRIC_VERSION, review_records=[])
    base.update(kw)
    return base


def hit(rank, doc, cs=0, ce=50, uid=None, cik=9000001, fy=2018, form="10-K", acc=None):
    return SimpleNamespace(rank=rank, document_id=doc, char_start=cs, char_end=ce, chunk_uid=uid or f"u{rank}", cik=cik,
                           fiscal_year=fy, form_type=form, accession=acc)


def gold_ready(**kw):
    r = row(review_status="GOLD_APPROVED", annotation_reviewer_1="R1", annotation_reviewer_2="R2", adjudication_result="AGREED",
            review_records=[{"reviewer": c, "timestamp_utc": "2026-11-04T00:00:00Z", "decision": "approve", "evidence_version": "e1"} for c in ("R1", "R2")])
    r.update(kw)
    return r


def automated_ready(**kw):
    r = row(source_provenance={"source": "synthetic"}, evidence_tier="B",
            eligibility_status="AUTOMATED_DEV_ELIGIBLE", automated_integrity_passed=True,
            uncertainty_label="SILVER_LABEL", source_evidence_sha256="a" * 64)
    r.update(kw)
    return r


# ------------------------------------------------------------------ schema

def test_valid_row_and_missing_field():
    assert reg.validate_row(row()) == []
    bad = row(); del bad["cik"]
    assert "missing fields" in reg.validate_row(bad)[0]


@pytest.mark.parametrize("kw,needle", [
    (dict(fiscal_year=1850), "fiscal_year"),
    (dict(filing_form="10-Q"), "supported rows must be 10-K"),
    (dict(category="Z"), "unknown category"),
    (dict(review_status="APPROVED"), "unknown review_status"),
    (dict(question_id="cand-001"), "prefix"),
    (dict(cik=-4), "cik"),
    (dict(expected_behavior="ANSWER_NARRATIVE", fiscal_year=1990), "outside"),
    (dict(supported_contract=False), "unsupported rows must not expect"),
    (dict(gold_evidence_spans=[{"document_id": "d1", "char_start": 9, "char_end": 3, "quoted_text": "x"}]), "offsets"),
    (dict(gold_evidence_spans=None), "needs gold_evidence_spans"),
])
def test_invalid_rows_rejected(kw, needle):
    assert any(needle in e for e in reg.validate_row(row(**kw)))


def test_exact_fact_scope_and_inconsistency():
    ok = row(category="A_exact_fact", expected_behavior="ANSWER_EXACT_FACT", xbrl_concept="Assets", reference_value=5.0,
             reference_unit="USD", accession="0001-16-1", gold_evidence_spans=None, fiscal_year=2018)
    assert reg.validate_row(ok) == []
    assert any("outside" in e for e in reg.validate_row({**ok, "fiscal_year": 2015}))
    assert any("xbrl_concept" in e for e in reg.validate_row({**ok, "xbrl_concept": None}))
    assert any("narrative rows must not carry" in e for e in reg.validate_row(row(xbrl_concept="Assets")))


def test_guard_rows_cannot_carry_gold_evidence():
    g = row(category="G_adversarial", expected_behavior="GUARD_REJECTION", supported_contract=False, filing_form=None,
            cik=None, fiscal_year=None, gold_evidence_spans=None, gold_document_ids=None)
    assert reg.validate_row(g) == []
    assert any("must not carry gold" in e for e in reg.validate_row({**g, "gold_document_ids": ["d"]}))


def test_unique_ids_and_cross_pool_leakage():
    a, b = row(), row()
    assert any("duplicate" in e for e in reg.validate_registry([a, b]))
    h = row(question_id="hist-1", dataset_pool=reg.POOL_HISTORICAL, question_text="[Synthetic]  WIDGET??")
    assert any("cross-pool" in e for e in reg.validate_registry([row(), h]))


def test_full_registry_claim_requires_exact_category_counts():
    rows = [row(question_id=f"cand-{i}", dataset_pool=reg.POOL_CANDIDATE, question_text=f"q{i}") for i in range(3)]
    errs = reg.validate_registry(rows, claim_full=True)
    assert any("B_narrative has 3 of 50" in e for e in errs) and any("A_exact_fact has 0 of 50" in e for e in errs)
    assert reg.TARGET_TOTAL == 200


# ------------------------------------------------------------- gold gating

def test_gold_status_requires_two_distinct_timestamped_reviewers():
    assert reg.validate_row(gold_ready()) == []
    assert any("two distinct" in e for e in reg.validate_row(gold_ready(annotation_reviewer_2="R1")))
    assert any("two distinct" in e for e in reg.validate_row(gold_ready(annotation_reviewer_2=None)))
    assert any("timestamped review records" in e for e in reg.validate_row(gold_ready(review_records=[])))
    assert any("adjudication_result" in e for e in reg.validate_row(gold_ready(adjudication_result=None)))
    assert any("adjudicator" in e for e in reg.validate_row(gold_ready(adjudication_result="ADJUDICATED")))
    assert any("contaminated" in e for e in reg.validate_row(gold_ready(contamination_status="OVERLAP_FOUND")))


def test_reviews_before_annotation_stage_rejected():
    assert any("before ANNOTATION_PENDING" in e for e in reg.validate_row(row(annotation_reviewer_1="R1")))


def test_tooling_never_creates_gold_and_cannot_skip():
    r = row()
    assert reg.advance_status(r, "ANNOTATION_PENDING")["review_status"] == "ANNOTATION_PENDING"
    with pytest.raises(reg.RegistryError):
        reg.advance_status(r, "ADJUDICATION_PENDING")
    with pytest.raises(reg.RegistryError):
        reg.advance_status(row(review_status="ADJUDICATION_PENDING", annotation_reviewer_1="R1", annotation_reviewer_2="R2"), "GOLD_APPROVED")
    with pytest.raises(reg.RegistryError):
        reg.advance_status(row(review_status="ANNOTATION_PENDING"), "EVIDENCE_LINKED")


# ------------------------------------------------------------ contamination

def test_contamination_detects_all_kinds():
    hist = ["What was the amount of ALICO INC's total assets at the end of fiscal year 2016?"]
    cands = [
        row(question_id="cand-1", question_text=hist[0], dataset_pool=reg.POOL_CANDIDATE),
        row(question_id="cand-2", question_text="what was the amount of alico inc's  total assets at the end of fiscal year 2016", dataset_pool=reg.POOL_CANDIDATE),
        row(question_id="cand-3", question_text="What was the amount of ACME CORP's total assets at the end of fiscal year 2019?", company_name="ACME CORP", dataset_pool=reg.POOL_CANDIDATE),
        row(question_id="cand-4", question_text="Who runs the board?", cik=1, fiscal_year=2017, xbrl_concept="Assets", dataset_pool=reg.POOL_CANDIDATE),
        row(question_id="cand-5", question_text="Was total assets 1234567 in 2018?", reference_value=1234567.0, dataset_pool=reg.POOL_CANDIDATE),
        row(question_id="cand-6", question_text="Describe the dividend policy.", cik=77, dataset_pool=reg.POOL_CANDIDATE),
    ]
    rep = reg.contamination_report(cands, hist, {(1, 2017, "Assets")}, {77})
    c = rep["findings"]
    assert c["exact"] == ["cand-1"] and "cand-2" in c["normalized"]
    assert {f["question_id"] for f in c["near_duplicate"]} >= {"cand-3"}
    assert c["triple_overlap"] == ["cand-4"] and c["answer_leakage"] == ["cand-5"] and c["cik_overlap"] == ["cand-6"]


# -------------------------------------------------------------------- metrics

def test_filing_level_metrics_and_mrr():
    r = row(gold_document_ids=["d1"], gold_evidence_spans=None)
    q = rr.score_question(r, [hit(1, "x"), hit(2, "x"), hit(3, "d1")])
    assert q["doc"]["recall@5"] == 1.0 and q["doc"]["hit@5"] and q["doc"]["rr"] == pytest.approx(1 / 3)
    late = rr.score_question(r, [hit(i, "x") for i in range(1, 8)] + [hit(8, "d1")])
    assert late["doc"]["recall@5"] == 0.0 and late["doc"]["recall@10"] == 1.0 and late["doc"]["rr"] == pytest.approx(1 / 8)
    assert q["passage"]["status"] == "UNSCORABLE"


def test_passage_overlap_rule_and_multi_evidence():
    spans = [{"document_id": "d1", "char_start": 100, "char_end": 200, "quoted_text": "a"},
             {"document_id": "d1", "char_start": 1000, "char_end": 1100, "quoted_text": "b"}]
    r = row(gold_evidence_spans=spans)
    results = [hit(1, "d1", 0, 90), hit(2, "d1", 60, 160), hit(3, "d1", 150, 190), hit(4, "d1", 1050, 1090)]
    q = rr.score_question(r, results)
    assert q["passage"]["gold_units"] == 2 and q["passage"]["recall@5"] == 1.0 and q["passage"]["full_coverage@5"]
    assert q["passage"]["rr"] == pytest.approx(1 / 2)          # rank 2 overlaps 60/100 of span 1
    assert q["passage"]["recall@5"] == 1.0
    one = rr.score_question(r, results[:2])
    assert one["passage"]["recall@5"] == 0.5 and not one["passage"]["full_coverage@5"]
    miss = rr.score_question(r, [hit(1, "other", 100, 200)])
    assert miss["passage"]["recall@5"] == 0.0 and miss["passage"]["rr"] == 0.0
    dup = rr.score_question(row(gold_evidence_spans=spans[:1]), [hit(1, "d1", 100, 150), hit(2, "d1", 140, 200)])
    assert dup["passage"]["recall@5"] == 1.0 and dup["passage"]["gold_units"] == 1   # duplicates count once


def test_missing_gold_is_unscorable_not_zero():
    r = row(gold_document_ids=None, gold_evidence_spans=None)
    q = rr.score_question(r, [hit(1, "d1")])
    assert q["doc"]["status"] == "UNSCORABLE" and q["passage"]["status"] == "UNSCORABLE"
    agg = rr.aggregate([q])
    assert agg["doc"] == {"status": "NO_SCORABLE_ROWS"} and agg["unscorable_doc"] == 1


def test_guard_cases_excluded_from_recall_and_reported_separately():
    with pytest.raises(rr.RunnerError):
        rr.score_question(row(category="G_adversarial", expected_behavior="GUARD_REJECTION", supported_contract=False,
                              filing_form=None, gold_document_ids=None, gold_evidence_spans=None), [])
    rows = [row(question_id="fix-010", category="G_adversarial", expected_behavior="GUARD_REJECTION", supported_contract=False,
                filing_form=None, gold_document_ids=None, gold_evidence_spans=None),
            row(question_id="fix-011", category="D_identity_ambiguity", expected_behavior="CLARIFICATION_REQUIRED", supported_contract=False,
                filing_form=None, gold_document_ids=None, gold_evidence_spans=None)]
    rep = rr.guard_report(rows, {"fix-010": 0, "fix-011": 2}, guard_fn=lambda t: "GUARD_REJECTION")
    assert rep["count"] == 2 and not rep["all_backend_avoided"]
    assert rep["items"][0]["actual"] == "GUARD_REJECTION"
    assert rr.guard_report(rows, {})["items"][0]["actual"].startswith("NOT_EVALUATED")


def test_metadata_correctness_and_null_accession():
    r = row(accession="0001-18-000001")
    q = rr.score_question(r, [hit(1, "d1", acc=None), hit(2, "d1", cik=5, acc=None)])
    m = q["metadata"]
    assert m["cik"] == {"top1": True, "all_returned": False}
    assert m["accession"]["top1"] is None                        # index carries no accession: not comparable, not a miss
    assert rr.aggregate([q])["accession_top1"] == {"status": "NOT_COMPARABLE"}


# ------------------------------------------------------------------- runner

def write_ds(tmp_path, rows, cls="SYNTHETIC_FIXTURE", **extra):
    ds = {"schema_version": reg.SCHEMA_VERSION, "dataset_version": "t", "classification": cls, "rows": rows, **extra}
    p = tmp_path / "ds.json"
    p.write_text(json.dumps(ds), encoding="utf-8")
    return p


class SpyRetriever:
    def __init__(self, results):
        self.calls, self.results = [], results

    def retrieve(self, question, k=5, *, cik=None, fiscal_year=None):
        self.calls.append((question, k, cik, fiscal_year))
        return self.results


def load(path):
    return rr.load_dataset(path, protected=PROTECTED)


def test_default_cli_is_offline_preparation_and_does_no_retrieval(tmp_path):
    ds = load(write_ds(tmp_path, [row()]))
    spy = SpyRetriever([hit(1, "d1")])
    res = rr.run(ds, "preparation", retriever=spy)
    assert spy.calls == [] and res["retrieval_performed"] is False and "per_question" not in res
    assert rr.MODES[0] == "preparation"


def test_mechanics_with_fixture_scores_and_isolates_guards(tmp_path):
    guard = row(question_id="fix-002", category="G_adversarial", expected_behavior="GUARD_REJECTION", supported_contract=False,
                filing_form=None, cik=None, fiscal_year=None, gold_document_ids=None, gold_evidence_spans=None)
    ds = load(write_ds(tmp_path, [row(), guard]))
    spy = SpyRetriever([hit(1, "d1", 90, 190)])
    out = rr.run(ds, "mechanics", retriever=spy, output_dir=tmp_path / "runs", allowed_root=tmp_path / "runs")
    assert len(spy.calls) == 1 and spy.calls[0][1:] == (10, 9000001, 2018)      # filters from the validated task, k = max(ks)
    assert out["aggregate"]["positive_rows"] == 1 and out["aggregate"]["doc"]["recall@5"] == 1.0
    assert out["guard_cases"]["count"] == 1 and out["guard_cases"]["all_backend_avoided"]
    assert out["latency"]["n"] == 1
    saved = json.loads(Path(out["output_path"]).read_text(encoding="utf-8"))
    assert "widget" not in json.dumps(saved)                                      # question text is never logged


def test_dry_run_mechanics_makes_no_calls_and_writes_nothing(tmp_path):
    ds = load(write_ds(tmp_path, [row()]))
    spy = SpyRetriever([])
    out = rr.run(ds, "mechanics", retriever=spy, output_dir=tmp_path / "runs", allowed_root=tmp_path / "runs", dry_run=True)
    assert spy.calls == [] and "output_path" not in out and not (tmp_path / "runs").exists()


def test_candidate_heldout_cannot_be_retrieved_even_unscored(tmp_path):
    r = row(question_id="cand-001", dataset_pool=reg.POOL_CANDIDATE)
    ds = load(write_ds(tmp_path, [r], cls="CANDIDATE_HELDOUT"))
    with pytest.raises(rr.RunnerError, match="not permitted"):
        rr.run(ds, "mechanics", retriever=SpyRetriever([]))
    assert rr.run(ds, "preparation")["retrieval_performed"] is False


def test_scored_mode_is_always_blocked(tmp_path):
    r = automated_ready(question_id="cand-001", dataset_pool=reg.POOL_CANDIDATE)
    ds = load(write_ds(tmp_path, [r], cls="CANDIDATE_HELDOUT"))
    with pytest.raises(rr.RunnerError, match="no approval record"):
        rr.run(ds, "scored", retriever=SpyRetriever([]))
    approvals = {"authorization_schema_version": rr.AUTHORIZATION_SCHEMA_VERSION, "execution_mode": "scored",
                 "owner_scored_run_approved": True, "owner_accepts_automated_only_policy": True,
                 "thresholds_frozen": True, "metric_rules_frozen": True, "dataset_freeze_digest": ds["_digest"],
                 "scoring_specification_version": rr.SCORING_SPEC["version"],
                 "scoring_specification_sha256": rr.SCORING_SPEC_SHA256,
                 "index_identity_hash": rr.retrieval_identity()["index_identity_hash"]}
    with pytest.raises(rr.RunnerError, match="trusted digest"):                # digest computed locally is not trusted
        rr.run(ds, "scored", approvals=approvals)
    auth_digest = rr.canonical_digest(approvals)
    assert rr.check_scored_gate(ds, approvals, trusted_digest=ds["_digest"],
                                trusted_authorization_digest=auth_digest) == []
    with pytest.raises(rr.RunnerError, match="not implemented"):              # even with every gate recorded
        rr.run(ds, "scored", approvals=approvals, trusted_digest=ds["_digest"],
               trusted_authorization_digest=auth_digest)
    draft = load(write_ds(tmp_path, [row(question_id="cand-002", dataset_pool=reg.POOL_CANDIDATE)], cls="CANDIDATE_HELDOUT"))
    unmet = rr.check_scored_gate(draft, {**approvals, "dataset_freeze_digest": draft["_digest"]}, trusted_digest=draft["_digest"])
    assert "dataset has no AUTOMATED_DEV_ELIGIBLE rows" in unmet
    with pytest.raises(SystemExit):
        rr.main(["--dataset", str(tmp_path / "ds.json"), "--mode", "bogus"])


def test_protected_test_inputs_are_rejected(tmp_path):
    with pytest.raises(rr.RunnerError, match="protected classification"):
        load(write_ds(tmp_path, [row()], cls="PROTECTED_TEST"))
    with pytest.raises(rr.RunnerError, match="unknown dataset classification"):
        load(write_ds(tmp_path, [row()], cls="MYSTERY"))
    with pytest.raises(rr.RunnerError, match="protected TEST split"):
        load(write_ds(tmp_path, [{**row(), "split": "test"}]))
    path = write_ds(tmp_path, [row(question_id="hist-x", dataset_pool=reg.POOL_HISTORICAL)], cls="DEV_REGRESSION")
    with pytest.raises(rr.RunnerError, match="protected TEST split"):
        rr.load_dataset(path, protected={**PROTECTED, "test_ids": {"hist-x"}})
    with pytest.raises(rr.RunnerError, match="hash equals"):
        rr.load_dataset(path, protected={**PROTECTED, "test_sha256": rr._sha256_file(path)})
    with pytest.raises(rr.RunnerError, match="inconsistent"):
        load(write_ds(tmp_path, [row(question_id="hist-x", dataset_pool=reg.POOL_HISTORICAL)], cls="SYNTHETIC_FIXTURE"))


def test_protected_path_identity_not_filename(tmp_path, monkeypatch):
    sneaky = write_ds(tmp_path, [row()])                       # innocuous name
    monkeypatch.setattr(rr, "_protected_test_path", lambda: sneaky)
    with pytest.raises(rr.RunnerError, match="protected TEST file"):
        load(sneaky)
    other = tmp_path / "phase_2_4_test_lookalike.json"          # alarming name, different file: judged by content/classification, not name
    other.write_text(sneaky.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(rr, "_protected_test_path", lambda: tmp_path / "not_there.json")
    assert load(other)["classification"] == "SYNTHETIC_FIXTURE"


def test_missing_split_manifest_fails_closed(tmp_path):
    with pytest.raises(rr.RunnerError, match="cannot establish protected-TEST identity"):
        rr.protected_test_identity(tmp_path / "missing.json")
    real = REPO / "results" / "phase_2_4_split_manifest.json"
    if real.exists():
        ident = rr.protected_test_identity(real)
        assert ident["test_ids"] and len(ident["test_sha256"]) == 64          # IDs and hash only; TEST file never opened


def test_invalid_dataset_rejected(tmp_path):
    bad = row(); del bad["cik"]
    with pytest.raises(rr.RunnerError, match="schema validation"):
        load(write_ds(tmp_path, [bad]))
    with pytest.raises(rr.RunnerError, match="dataset_pool"):
        load(write_ds(tmp_path, [row(dataset_pool=reg.POOL_CANDIDATE, question_id="cand-1")]))


def test_output_directory_safety(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    assert rr.safe_output_dir(root / "a", allowed_root=root) == (root / "a").resolve()
    with pytest.raises(rr.RunnerError, match="outside"):
        rr.safe_output_dir(tmp_path / "elsewhere", allowed_root=root)
    with pytest.raises(rr.RunnerError, match="outside"):
        rr.safe_output_dir(root / ".." / "x", allowed_root=root)
    for forbidden in ("data", "artifacts", "results", "configs"):
        with pytest.raises(rr.RunnerError):
            rr.safe_output_dir(REPO / forbidden / "x", allowed_root=REPO / forbidden)
    with pytest.raises(rr.RunnerError, match="outside"):
        rr.safe_output_dir(REPO / "reports" / "other", allowed_root=None)


def link_dir(link, target):
    """A directory link that needs no special rights: a junction on Windows, a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_output_directory_safety_sees_through_links(tmp_path, monkeypatch):
    repo, elsewhere, root = tmp_path / "repo", tmp_path / "other_disk", tmp_path / "runs"
    for path in (repo, elsewhere / "sub", root / "real"):
        path.mkdir(parents=True)
    link_dir(repo / "data", elsewhere)
    monkeypatch.setattr(rr, "REPO_ROOT", repo)
    # the protected area is a link: refused by its own name, and by the place it leads to
    for path, allowed in ((repo / "data" / "x", repo / "data"), (elsewhere / "x", elsewhere), (elsewhere / "sub", tmp_path)):
        with pytest.raises(rr.RunnerError, match="protected repository area 'data'"):
            rr.safe_output_dir(path, allowed_root=allowed)
    with pytest.raises(rr.RunnerError):
        rr.safe_output_dir(repo / "data", allowed_root=repo)
    # a link below the allowed root is refused even when it leads back inside it
    link_dir(root / "link", root / "real")
    for path in (root / "link", root / "link" / "x"):
        with pytest.raises(rr.RunnerError, match="symlink or junction"):
            rr.safe_output_dir(path, allowed_root=root)
        with pytest.raises(BenchmarkError, match="symlink or junction"):
            _output_dir(path, root)
    assert not (root / "real" / "x").exists()
    assert rr.safe_output_dir(root / "real" / "x", allowed_root=root) == (root / "real" / "x").resolve()


def test_run_manifest_identity_and_trust_labelling(tmp_path):
    ds = load(write_ds(tmp_path, [row()]))
    m = rr.run(ds, "preparation")["run_manifest"]
    for key in ("git_commit", "dataset_manifest_digest_sha256", "dataset_pool", "retrieval_configuration", "filter_configuration",
                "top_k", "execution_mode", "runtime_dependencies", "timing_method", "output_schema_version", "metric_rule_status"):
        assert key in m, key
    rc = m["retrieval_configuration"]
    assert rc["embedding_model"].startswith("Qwen/Qwen3") and rc["index_identity_hash"] == "158e6b0605ad483e882bef8611e7c3a3ecafc65100f246ab99e91578048d5501"
    assert m["metric_rule_status"] == "DEV_PROPOSAL_NOT_FROZEN"
    assert "NOT owner approval" in m["dataset_digest_provenance"]
    trusted = rr.run(ds, "preparation", trusted_digest=ds["_digest"])["run_manifest"]
    assert "externally supplied" in trusted["dataset_digest_provenance"]
    assert "sk-" not in json.dumps(m) and "api_key" not in json.dumps(m).lower()


def test_runner_has_no_provider_or_write_dependencies():
    banned_imports = ("src.generation", "ollama", "openai", "anthropic", "requests", "httpx", "src.api")
    tree = ast.parse((REPO / "src/eval/retrieval_runner.py").read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not [m for m in imported if m.startswith(banned_imports)], imported
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"add", "delete", "merge_insert", "create_table", "drop_table", "optimize", "cleanup_old_versions", "create_index"}
    code = subprocess.run([sys.executable, "-c",
                           "import sys; import src.eval.retrieval_runner, src.eval.heldout_registry; "
                           "bad=[m for m in sys.modules if m.split('.')[0] in ('ollama','openai','anthropic','torch','lancedb','duckdb') or m.startswith('src.generation')]; "
                           "print(','.join(sorted(bad)))"], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert code.returncode == 0 and code.stdout.strip() == "", code.stdout + code.stderr


def test_live_retriever_is_lazy_and_read_only_by_construction():
    src = (REPO / "src/eval/retrieval_runner.py").read_text(encoding="utf-8")
    fn = src[src.index("def open_live_production_retriever"):src.index("def main(")]
    assert "open_chunk_table" in fn and "validate_production_table" in fn
    assert not any(w in fn for w in (".add(", ".delete(", "merge_insert", "create_table", "overwrite", "mode=\"w"))


# ------------------------------------------------------ generated datasets

@pytest.mark.skipif(not (DATA / "pool_b_candidate_heldout.json").exists(), reason="local candidate dataset not generated")
def test_generated_registry_is_valid_and_never_gold():
    for name, cls in (("pool_b_candidate_heldout", "CANDIDATE_HELDOUT"), ("pool_a_regression_sample", "DEV_REGRESSION"),
                      ("pool_c_synthetic_fixtures", "SYNTHETIC_FIXTURE")):
        ds = rr.load_dataset(DATA / f"{name}.json")
        assert ds["classification"] == cls and ds["approvals"] is None
        assert all(r["review_status"] != "GOLD_APPROVED" for r in ds["rows"])
        assert all(not (r["annotation_reviewer_1"] or r["annotation_reviewer_2"] or r["adjudicator"]) for r in ds["rows"])
    pool_b = rr.load_dataset(DATA / "pool_b_candidate_heldout.json")["rows"]
    assert all(r["contamination_status"] in ("UNKNOWN", "OVERLAP_FOUND") for r in pool_b)   # never claimed clean
    texts = {}
    for name in ("pool_a_regression_sample", "pool_c_synthetic_fixtures"):
        for r in rr.load_dataset(DATA / f"{name}.json")["rows"]:
            texts[reg.normalize_text(r["question_text"])] = name
    assert not [r for r in pool_b if reg.normalize_text(r["question_text"]) in texts]          # no cross-pool leakage
    for r in pool_b:                                                                           # no placeholder look-alike labels
        if r["category"] == "A_exact_fact":
            assert r["reference_value"] is not None and r["accession"] and r["xbrl_concept"]
        if r["expected_behavior"] in reg.BACKEND_FREE_BEHAVIORS:
            assert not r["gold_document_ids"] and not r["gold_evidence_spans"]
