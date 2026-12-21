# P1-07: better passage ranking

**Change:** new opt-in `FILTERED_RANKING=rerank_full`: every passage of the (company, year) slice is ordered by `BAAI/bge-reranker-v2-m3` (pinned revision, half precision on GPU). Slices over 512 passages are first cut to the BM25 and dense top 256. The demo uses it; code defaults are unchanged.

**Questions:** `eval_datasets/retrieval_reworded_v1.jsonl`, 141 questions from 141 companies absent from earlier sets. qwen3.5:9b wrote them from random passages (197 asked, 56 dropped by its own usability check). Split alternately before any scoring: 71 tune, 70 final.

**Selection:** on DEV 50, reworded 20 and tune 71 only. MRR:

| Ranking | DEV | Reworded | Tune |
|---|---|---|---|
| bm25_rerank (previous) | 0.738 | 0.174 | 0.709 |
| BM25 / dense / RRF of both | 0.732 / 0.377 / 0.553 | 0.161 / 0.372 / 0.296 | 0.703 / 0.617 / 0.704 |
| BM25 + LLM query terms | 0.708 | 0.397 | 0.637 |
| Dense on a hypothetical answer | 0.570 | 0.498 | 0.602 |
| MiniLM alone | 0.755 | 0.365 | 0.736 |
| gte-reranker-modernbert-base alone | 0.990 | 0.779 | 0.778 |
| Qwen3-Reranker-0.6B alone | 0.967 | 0.665 | 0.808 |
| **bge-reranker-v2-m3, whole filing** | **0.990** | **0.842** | **0.868** |
| bge, BM25 40 + dense 40 candidates | 0.990 | 0.733 | 0.869 |
| gte + bge + qwen scores | 1.000 | 0.920 | 0.810 |

The three-model mix was best on the 20 reworded questions, but worse on tune and about 5 times slower.

**Final 70, one comparison after the choice:** Recall@10 0.986 -> 0.986, first 0.600 -> 0.857, MRR 0.732 -> 0.915, nDCG@10 0.794 -> 0.934. MRR gain 0.183, 95% bootstrap range 0.111 to 0.259. `scripts/eval_retrieval_ranking.py` then gave the same numbers through the production retriever.

**End to end (company matching, guards and qwen3.5:9b on):** no status changes on 96 questions. DEV narrative 50: same facts, two answers now add a needless caveat about a renamed company (B-014, B-018). The 30 earlier questions: X-17 changed from wrong to right; that set is no longer unseen, so 17/22 stays the reported score. X-20 is still wrong.

**Cost:** about 2 s per question (0.15 s before). GPU use peaked at 7.8 of 8.2 GB with the generator loaded; 12% of the generator ran on the CPU.

**Limits:** questions are model-written with one labelled passage each; company and year are given; questions with no recognised company still use the unfiltered search, which this does not change. Not independently reviewed.

**Tests:** portable suite 6,746 passed, 2 skipped, 7 xfailed, plus the local resolver test.
