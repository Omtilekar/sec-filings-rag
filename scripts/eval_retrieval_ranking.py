"""Passage-search scores for the shipped ranking options, company and year given (local index and GPU needed; read-only).

    python scripts/eval_retrieval_ranking.py --split final --rankings bm25_rerank,rerank_full

Splits: tune / final (eval_datasets/retrieval_reworded_v1.jsonl), dev / reworded (the 50 and 20 development questions).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
K = 10


def load_rows(split: str) -> list[tuple[str, int, int, object]]:
    from scripts.experiment_5_1w_retrieval import PARAPHRASES, REVISED, positive_rows
    if split in ("tune", "final"):
        path = ROOT / "eval_datasets/retrieval_reworded_v1.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return [(r["question_text"], r["cik"], r["fiscal_year"], r["gold_chunk_uid"]) for r in rows if r["split"] == split]
    gold = {r["question_id"]: r for r in positive_rows(REVISED)}
    if split == "dev":
        return [(r["question_text"], r["cik"], r["fiscal_year"], r) for r in gold.values()]
    asked = json.loads(PARAPHRASES.read_text(encoding="utf-8"))["rows"]
    return [(p["question"], gold[p["source"]]["cik"], gold[p["source"]]["fiscal_year"], gold[p["source"]]) for p in asked]


def first_hit(results, gold) -> int | None:
    from src.eval.scoring_5_1w import score_passage_v2
    for n, r in enumerate(results, 1):
        if r.chunk_uid == gold if isinstance(gold, str) else score_passage_v2(gold, [r])["recall@10"] > 0:
            return n
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("tune", "final", "dev", "reworded"), required=True)
    parser.add_argument("--rankings", default="bm25_rerank,rerank_full")
    args = parser.parse_args()
    from scripts.experiment_5_1w_retrieval import company_names_by_cik
    from src.eval.local_session_5_1w import open_read_only_session
    from src.rerank.cross_encoder import BGE_RERANKER_V2_M3
    from src.retrieval.scoped_lexical import InFilterLexicalRetriever, lazy_cross_encoder

    rows, names = load_rows(args.split), company_names_by_cik()
    base = open_read_only_session(ROOT).retriever
    options = {"bm25_clean": {}, "bm25_rerank": {"rerank": lazy_cross_encoder("cuda")},
               "rerank_full": {"rerank": lazy_cross_encoder("cuda", BGE_RERANKER_V2_M3), "full_rerank": True}}
    for name in args.rankings.split(","):
        retriever = InFilterLexicalRetriever(base, names_for_cik=lambda cik: names.get(cik, ()), **options[name])
        retriever.retrieve(rows[0][0], K, cik=rows[0][1], fiscal_year=rows[0][2])  # load the model before timing
        ranks, start = [], time.perf_counter()
        for question, cik, year, gold in rows:
            ranks.append(first_hit(retriever.retrieve(question, K, cik=cik, fiscal_year=year), gold))
        n, hits = len(ranks), [r for r in ranks if r]
        print(f"{args.split} n={n} {name}: recall@10 {len(hits) / n:.3f}  first {sum(r == 1 for r in hits) / n:.3f}  "
              f"MRR {sum(1 / r for r in hits) / n:.3f}  nDCG@10 {sum(1 / math.log2(r + 1) for r in hits) / n:.3f}  "
              f"{(time.perf_counter() - start) / n:.2f} s/question", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
