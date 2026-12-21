"""Task 5.1w - read-only retrieval diagnosis on the 50 DEV narrative rows.

  probe   : verifies, for every row, that its filtered (CIK, FY) slice is fully retrievable and whether the
            gold chunk / every gold span is present in the production index; exports the slice inventory
            (chunk ids and offsets only, no text) used to attach chunk ids to revised evidence spans.
  ablate  : compares retrieval variants under a decision rule that must already exist on disk
            (preregistration.json, hash recorded in the output). Never changes production code or data.

DEV rows only (eval_datasets/rag_quality_5_1p and the revised 5.1w copy). No provider, no network, no
protected TEST, no writes under protected roots (audit-hook boundary). Experiment evidence, not a benchmark run.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports/rag_quality_retrieval_ablation_5_1w"
ORIGINAL = ROOT / "eval_datasets/rag_quality_5_1p/candidate_registry.json"
REVISED = ROOT / "eval_datasets/rag_quality_5_1w/candidate_registry.json"
PREREG = OUT / "preregistration.json"
ALT_INSTRUCTION = ("Instruct: Given a question about one company's SEC Form 10-K annual report, retrieve the passage "
                   "of that filing that states the answer\nQuery:")
RERANK_POOL = 50


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return [r for r in rows if r["expected_behavior"] == "ANSWER_NARRATIVE" and r["eligibility_status"] == "AUTOMATED_DEV_ELIGIBLE"]


def company_names_by_cik() -> dict[int, set[str]]:
    import duckdb
    from src.storage import get_storage
    con = duckdb.connect(str(get_storage().xbrl_db), read_only=True)
    try:
        out: dict[int, set[str]] = collections.defaultdict(set)
        for cik, name in con.execute("SELECT DISTINCT cik, name FROM submissions WHERE name IS NOT NULL").fetchall():
            if name and name.strip():
                out[int(cik)].add(name)
        return out
    finally:
        con.close()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- probe

def probe(session) -> dict:
    rows = positive_rows(ORIGINAL)
    inventory, report = {}, []
    for r in rows:
        cik, fy = r["cik"], r["fiscal_year"]
        sl = session.filtered_slice(session.encode(r["question_text"]), cik=cik, fiscal_year=fy)
        by_uid = {x.chunk_uid: x for x in sl}
        docs = {x.document_id for x in sl}
        spans = []
        for s in r["gold_evidence_spans"]:
            containing = [x.chunk_uid for x in sl if x.document_id == s["document_id"] and x.char_start is not None
                          and x.char_start <= s["char_start"] and s["char_end"] <= x.char_end]
            spans.append({"char_start": s["char_start"], "char_end": s["char_end"], "containing_chunks": containing})
        report.append({"question_id": r["question_id"], "cik": cik, "fiscal_year": fy, "slice_size": len(sl),
                       "slice_documents": sorted(docs),
                       "gold_chunks_present": {c: c in by_uid for c in r["gold_chunk_ids"]},
                       "gold_chunk_offsets_match": {c: (by_uid[c].char_start, by_uid[c].char_end) for c in r["gold_chunk_ids"] if c in by_uid},
                       "gold_spans": spans})
        key = f"{cik}_{fy}"
        inventory[key] = sorted(({"chunk_uid": x.chunk_uid, "chunk_local_id": x.chunk_id.split("::")[-1], "document_id": x.document_id,
                                  "char_start": x.char_start, "char_end": x.char_end, "section_id": x.section_id} for x in sl),
                                key=lambda d: (d["document_id"], d["char_start"] or 0))
    present = sum(all(v.values()) for v in (x["gold_chunks_present"] for x in report))
    covered = sum(all(s["containing_chunks"] for s in x["gold_spans"]) for x in report)
    return {"rows": report, "inventory": inventory,
            "summary": {"rows": len(report), "rows_all_gold_chunks_present": present, "rows_all_gold_spans_inside_an_indexed_chunk": covered,
                        "slice_size_min": min(x["slice_size"] for x in report), "slice_size_max": max(x["slice_size"] for x in report),
                        "slice_size_median": sorted(x["slice_size"] for x in report)[len(report) // 2]}}


# --------------------------------------------------------------------------- ablate

VARIANTS = ("dense_raw", "dense_clean", "dense_clean_dates", "bm25_clean", "hybrid_clean", "hybrid_raw",
            "rerank_hybrid_clean", "rerank_dense_clean", "dense_clean_alt_instruction")


def ablate(session) -> dict:
    from src.eval import retrieval_runner as v1
    from src.eval import scoring_5_1w as v2
    from src.rerank.cross_encoder import CROSS_ENCODER_MINILM_L6, load_model, score_pairs, validate_scores
    from src.retrieval.lexical import bm25_scores, rank_order, rrf_order
    from src.retrieval.query_scope import company_name_variants, scope_cleaned_query
    import numpy as np

    prereg_sha = sha256(PREREG)
    original = {r["question_id"]: r for r in positive_rows(ORIGINAL)}
    revised = {r["question_id"]: r for r in positive_rows(REVISED)}
    if set(original) != set(revised):
        raise SystemExit("original/revised narrative row sets differ")
    names = company_names_by_cik()
    reranker = load_model(CROSS_ENCODER_MINILM_L6, device="cuda")
    per_row, latency = [], collections.defaultdict(list)
    for qid, row in sorted(original.items()):
        cik, fy, q = row["cik"], row["fiscal_year"], row["question_text"]
        keys = company_name_variants(names.get(cik, ()))
        clean = scope_cleaned_query(q, company_name_keys=keys, cik_filtered=True, fiscal_year_filtered=True)
        clean_d = scope_cleaned_query(q, company_name_keys=keys, cik_filtered=True, fiscal_year_filtered=True, strip_period_dates=True)
        ranked: dict[str, list] = {}

        t = time.perf_counter(); top10 = session.retriever.retrieve(q, k=10, cik=cik, fiscal_year=fy); latency["dense_raw"].append(time.perf_counter() - t)
        ranked["dense_raw"] = top10
        t = time.perf_counter(); raw_slice = session.filtered_slice(session.encode(q), cik=cik, fiscal_year=fy); t_raw_slice = time.perf_counter() - t
        if [x.chunk_uid for x in raw_slice[:10]] != [x.chunk_uid for x in top10]:
            raise SystemExit(f"{qid}: full-slice ranking disagrees with production top-10")
        t = time.perf_counter(); cl_slice = session.filtered_slice(session.encode(clean), cik=cik, fiscal_year=fy); t_clean = time.perf_counter() - t
        ranked["dense_clean"] = cl_slice; latency["dense_clean"].append(t_clean)
        t = time.perf_counter(); ranked["dense_clean_dates"] = session.filtered_slice(session.encode(clean_d), cik=cik, fiscal_year=fy)
        latency["dense_clean_dates"].append(time.perf_counter() - t)

        texts = [x.text for x in cl_slice]                  # candidate list = the full filtered slice (scope never widened)
        t = time.perf_counter(); bm = rank_order(bm25_scores(clean, texts)); t_bm = time.perf_counter() - t
        ranked["bm25_clean"] = [cl_slice[i] for i in bm]; latency["bm25_clean"].append(t_clean + t_bm)
        hyb = rrf_order(list(range(len(cl_slice))), bm)
        ranked["hybrid_clean"] = [cl_slice[i] for i in hyb]; latency["hybrid_clean"].append(t_clean + t_bm)

        pos_raw = {x.chunk_uid: i for i, x in enumerate(raw_slice)}
        raw_texts = [x.text for x in raw_slice]
        t = time.perf_counter(); bm_raw = rank_order(bm25_scores(q, raw_texts))
        hyb_raw = rrf_order(list(range(len(raw_slice))), bm_raw); latency["hybrid_raw"].append(t_raw_slice + time.perf_counter() - t)
        ranked["hybrid_raw"] = [raw_slice[i] for i in hyb_raw]

        for name, base, base_t in (("rerank_hybrid_clean", ranked["hybrid_clean"], t_clean + t_bm), ("rerank_dense_clean", cl_slice, t_clean)):
            pool = base[:RERANK_POOL]
            t = time.perf_counter(); scores = score_pairs(reranker, clean, [x.text for x in pool]); validate_scores(scores, expected_count=len(pool))
            order = np.argsort(-scores, kind="stable"); latency[name].append(base_t + time.perf_counter() - t)
            ranked[name] = [pool[i] for i in order] + list(base[RERANK_POOL:])

        t = time.perf_counter(); ranked["dense_clean_alt_instruction"] = session.filtered_slice(session.encode(clean, prefix=ALT_INSTRUCTION), cik=cik, fiscal_year=fy)
        latency["dense_clean_alt_instruction"].append(time.perf_counter() - t)

        rec = {"question_id": qid, "pattern": v2.question_pattern(row), "clean_query": clean, "clean_query_dates": clean_d,
               "slice_size": len(raw_slice), "variants": {}}
        for name in VARIANTS:
            top = ranked[name][:10]
            if any(x.cik != cik or x.fiscal_year != fy for x in top):
                raise SystemExit(f"{qid}/{name}: scope filter not preserved")
            s1 = v1.score_question(row, top)["passage"]
            s2 = v2.score_passage_v2(revised[qid], top)
            gold_pos = {}
            for gid, alts in v2.evidence_groups(revised[qid]).items():
                uids = {a.get("chunk_uid") for a in alts}
                full = ranked[name]
                gold_pos[gid] = next((i + 1 for i, x in enumerate(full) if x.chunk_uid in uids), None)
            rec["variants"][name] = {"top10": [x.chunk_uid for x in top],
                                     "v1": {k: s1[k] for k in ("recall@5", "recall@10", "rr", "full_coverage@10")},
                                     "v2": {k: s2[k] for k in ("recall@5", "recall@10", "rr", "full_coverage@10")},
                                     "best_gold_rank_in_slice": min((p for p in gold_pos.values() if p), default=None)}
        per_row.append(rec)

    def summarize(rows, label):
        out = {}
        for name in VARIANTS:
            vals = [r["variants"][name][label] for r in rows]
            out[name] = {"n": len(vals), "recall@5": sum(v["recall@5"] for v in vals) / len(vals),
                         "recall@10": sum(v["recall@10"] for v in vals) / len(vals), "mrr": sum(v["rr"] for v in vals) / len(vals),
                         "hits@10": sum(v["recall@10"] > 0 for v in vals)}
        return out

    by_pattern = collections.defaultdict(list)
    for r in per_row:
        by_pattern[r["pattern"]].append(r)
    lat = {k: {"n": len(v), "p50_s": float(np.percentile(v, 50)), "p95_s": float(np.percentile(v, 95)), "max_s": max(v)} for k, v in latency.items()}
    paired = {}
    for name in VARIANTS[1:]:
        w = sum(r["variants"][name]["v2"]["recall@10"] > r["variants"]["dense_raw"]["v2"]["recall@10"] for r in per_row)
        l = sum(r["variants"][name]["v2"]["recall@10"] < r["variants"]["dense_raw"]["v2"]["recall@10"] for r in per_row)
        paired[name] = {"wins_vs_dense_raw": w, "losses_vs_dense_raw": l, "sign_test_two_sided_p": _sign_p(w, l)}
    return {"preregistration_sha256": prereg_sha, "variants": VARIANTS, "rows": per_row,
            "summary": {"original_labels_v1_rules": {"overall": summarize(per_row, "v1"),
                                                     "by_pattern": {p: summarize(v, "v1") for p, v in sorted(by_pattern.items())}},
                        "revised_labels_v2_rules": {"overall": summarize(per_row, "v2"),
                                                    "by_pattern": {p: summarize(v, "v2") for p, v in sorted(by_pattern.items())}},
                        "paired_v2_recall10_vs_dense_raw": paired, "latency": lat}}


PARAPHRASES = OUT / "paraphrase_probe_questions.json"
ADDENDUM = OUT / "preregistration_addendum_paraphrase_veto.json"
PROBE_VARIANTS = ("dense_raw", "dense_clean", "bm25_clean", "hybrid_clean", "rerank_hybrid_clean", "rerank_dense_clean")


def paraphrase_probe(session) -> dict:
    from src.eval import scoring_5_1w as v2
    from src.rerank.cross_encoder import CROSS_ENCODER_MINILM_L6, load_model, score_pairs
    from src.retrieval.lexical import bm25_scores, rank_order, rrf_order
    from src.retrieval.query_scope import company_name_variants, scope_cleaned_query
    import numpy as np
    revised = {r["question_id"]: r for r in positive_rows(REVISED)}
    names = company_names_by_cik()
    reranker = load_model(CROSS_ENCODER_MINILM_L6, device="cuda")
    probes = json.loads(PARAPHRASES.read_text(encoding="utf-8"))["rows"]
    out = []
    for p in probes:
        row = revised[p["source"]]
        cik, fy, q = row["cik"], row["fiscal_year"], p["question"]
        clean = scope_cleaned_query(q, company_name_keys=company_name_variants(names.get(cik, ())), cik_filtered=True, fiscal_year_filtered=True)
        ranked = {"dense_raw": session.retriever.retrieve(q, k=10, cik=cik, fiscal_year=fy)}
        cl = session.filtered_slice(session.encode(clean), cik=cik, fiscal_year=fy)
        ranked["dense_clean"] = cl
        bm = rank_order(bm25_scores(clean, [x.text for x in cl]))
        ranked["bm25_clean"] = [cl[i] for i in bm]
        ranked["hybrid_clean"] = [cl[i] for i in rrf_order(list(range(len(cl))), bm)]
        for name, base in (("rerank_hybrid_clean", ranked["hybrid_clean"]), ("rerank_dense_clean", cl)):
            pool = base[:RERANK_POOL]
            order = np.argsort(-score_pairs(reranker, clean, [x.text for x in pool]), kind="stable")
            ranked[name] = [pool[i] for i in order]
        rec = {"source": p["source"], "pattern": v2.question_pattern(row), "question": q, "clean_query": clean, "variants": {}}
        for name in PROBE_VARIANTS:
            top = ranked[name][:10]
            if any(x.cik != cik or x.fiscal_year != fy for x in top):
                raise SystemExit("scope filter not preserved")
            s = v2.score_passage_v2(row, top)
            rec["variants"][name] = {"recall@10": s["recall@10"], "rr": s["rr"], "first_rank": s["first_ranks"][0]}
        out.append(rec)
    summary = {}
    for name in PROBE_VARIANTS:
        hits = [r["variants"][name]["recall@10"] > 0 for r in out]
        lost = sum(1 for r in out if r["variants"]["dense_raw"]["recall@10"] > 0 and r["variants"][name]["recall@10"] == 0)
        summary[name] = {"n": len(out), "recall@10": sum(r["variants"][name]["recall@10"] for r in out) / len(out),
                         "hits@10": sum(hits), "mrr": sum(r["variants"][name]["rr"] for r in out) / len(out),
                         "rows_lost_vs_dense_raw": lost}
    return {"addendum_sha256": sha256(ADDENDUM), "questions_sha256": sha256(PARAPHRASES), "rows": out, "summary": summary}


def _sign_p(wins: int, losses: int) -> float:
    from math import comb
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["probe", "ablate", "paraphrase"])
    args = ap.parse_args(argv)
    from src.eval.local_session_5_1w import open_read_only_session, store_inventory
    if args.command == "ablate" and not PREREG.is_file():
        raise SystemExit("preregistration.json must exist before ablation")
    if args.command == "paraphrase" and not (ADDENDUM.is_file() and PARAPHRASES.is_file()):
        raise SystemExit("veto addendum and paraphrase questions must exist before the probe")
    session = open_read_only_session(ROOT)
    started = time.time()
    result = {"probe": probe, "ablate": ablate, "paraphrase": paraphrase_probe}[args.command](session)
    after = store_inventory(ROOT)
    meta = {"command": args.command, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": platform.python_version(), "index_row_count": session.row_count,
            "index_identity": session.contract.index_identity_hash, "store_inventory_unchanged": after == session.inventory_before,
            "elapsed_s": round(time.time() - started, 1), "original_registry_sha256": sha256(ORIGINAL),
            "revised_registry_sha256": sha256(REVISED) if REVISED.is_file() else None,
            "protected_test_opened": False, "provider_calls": 0, "label": "LOCAL DEV - AUTOMATED SILVER - EXPERIMENT"}
    if args.command == "probe":
        write_json(OUT / "index_membership.json", {"meta": meta, "summary": result["summary"], "rows": result["rows"]})
        write_json(OUT / "slice_inventory.json", result["inventory"])
        print(json.dumps(result["summary"], indent=1))
    elif args.command == "ablate":
        write_json(OUT / "ablation_results.json", {"meta": meta, **result})
        print(json.dumps(result["summary"], indent=1))
    else:
        write_json(OUT / "paraphrase_probe_results.json", {"meta": meta, **result})
        print(json.dumps(result["summary"], indent=1))
    if not meta["store_inventory_unchanged"]:
        print("STORE INVENTORY CHANGED", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
