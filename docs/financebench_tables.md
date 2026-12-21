# Answering from financial tables: FinanceBench experiment (2026-12-19)

Correct filing given. All 150 questions scored by evidence page (the benchmark supplies it). Split by company before tuning: 77 tune, 73 final. A question counts as a table question when over 20% of its evidence characters are digits: 36 tune, 33 final. Experiment only; the app is unchanged.

## Finding the table (every evidence page in the top 10 passages)

| Method, 36 tuning questions | All pages found |
|---|---|
| Reranker on the question (current) | 0.50 |
| BM25 on row names planned by qwen3.5:9b | 0.75 |
| Reranker on planned row names | 0.61 |
| Both reranker orders fused | 0.72 |
| Statement pages chosen by the AI plan, then the question order | 0.81 |
| Statement pages chosen by keyword rules, then the question order (no AI call) | 0.86 |
| **Rules + 2 row-name passages + the question order (chosen)** | **0.92** |

| Final half, scored once | Current | Chosen |
|---|---|---|
| Table questions (33) | 0.24 | **0.91** |
| Text questions (40) | 0.73 | **0.88** |
| MRR, all 73 | 0.33 | **0.72** |

## Answering (qwen3.5:9b, table questions only)

| | Tune 36: correct | Final 33: correct | wrong | declined |
|---|---|---|---|---|
| Current search | 17 | 14 | 7 | 12 |
| New search | 18 | 17 | 9 | 7 |
| New search + model picks figures, Python calculates | 28 | **20** | **11** | 2 |

Gain on the final half, current to calculator: +18 points, 95% bootstrap range -3 to +39, so not conclusive. The calculator setup takes about 21 s a question against 7 s.

Wrong answers rose from 7 to 11: mostly wrong inputs or formula (for example Netflix content amortization counted as ordinary D&A), and wrong conclusions from correct figures. It is not ready for the app as it is.

## Structured figures instead of tables

The XBRL database holds 10-K figures filed 2016-2024. Days payable outstanding worked by hand from it gives 42.69 (Walmart FY2018) and 93.86 (Amazon FY2017), both equal to the reference answers. The current search setup failed both. Two examples only, not a measured score.

## Limits

- One AI assistant graded every answer. Final answers were shuffled with the setup hidden; tuning answers were not. A self-contradicting answer counts as wrong; a different but stated definition of working capital counts as right.
- FinanceBench was used earlier in development and 12 missed questions had been read, some in the final half. The split is by company, so it is not a fully unseen test.
- Statement rules were written for this experiment and only tested on these 84 filings.
- The main index has no tables (EDGAR-CORPUS removes them), so this search cannot be switched on for it.

The experiment scripts are not part of this repository; the app does not use them.
