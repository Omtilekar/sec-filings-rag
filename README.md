# SEC RAG: cited answers from company annual reports

Ask a plain-English question about a US public company's annual report (10-K). The system finds the right filing, answers from it with a source, and is built to refuse when it can't support an answer.

```
Q: How much of Quidel's revenue came from its three biggest distributors in 2019?
A: Approximately 46% ... [353569_2019.htm::chunk000031]

Q: What were Quidel's total assets in fiscal 2023?
Refused: the filings here end in 2020
```

**Try it in a few minutes:** `docker compose up --build`, then open http://127.0.0.1:8000. It uses a [small sample](#try-the-sample) of real filings and figures from 22 companies.

Everything runs locally on one laptop (8 GB GPU, 32 GB RAM), including the language model. An optional cloud answer model (via OpenRouter) is about 2.5 times faster at about $0.0005 a question, with the same accuracy on the tests here ([comparison](docs/answer_models.md)).

## How it works

```mermaid
flowchart LR
    Q[Question] --> G1[Input checks<br/>injection, advice]
    G1 --> R[Find the company<br/>and fiscal year]
    R --> S{Reported figure<br/>or standard ratio?}
    S -- yes --> X[(XBRL facts<br/>SQL lookup,<br/>fixed ratio formulas)] --> A[Answer + source]
    S -- no --> C{Filing in<br/>the index?}
    C -- no --> N[Refuse]
    C -- yes --> V[(Passage index)] --> K[Cross-encoder ranks<br/>the filing, keeps 10]
    K --> L[Local LLM<br/>Qwen 3.5 9B] --> G2[Citation and<br/>output checks] --> A
    G1 -- blocked --> N
    R -- unsupported --> N
```

- **Numbers come from a database, not the language model.** Reported figures are looked up in the SEC's structured XBRL data, and 18 common ratios are calculated from them with fixed formulas.
- **Search is narrowed to one company and year first** when both can be identified. Most wrong answers in financial search come from the right company but the wrong year.
- **No citation, no answer.** A model reply that cites no passage is shown as a refusal. Of 89 replies in a check on 196 questions, 6 cited nothing; all 6 were the model saying the filing did not contain the answer.
- **Every guard can be switched on or off by name**, so its cost in wrongly blocked questions can be measured.

**Data:** 10.5 million passages from 90,239 company-years of 10-K filings (1993–2020, EDGAR-CORPUS), and 90.7 million XBRL facts.
**Stack:** Python, FastAPI, LanceDB, DuckDB, Qwen3-Embedding-0.6B, BGE reranker v2-m3 cross-encoder, Ollama.

## Results

**Blind test** ([170 questions](eval_datasets/blind_questions_v3.jsonl), [every answer](results/blind_test_v3.jsonl)). The 105 companies were drawn at random from those not used in earlier question sets. Code, questions, answers and grading rules were fixed before the system's only run.

| | Latest test | [First test](results/blind_test_v2.jsonl) |
|---|---|---|
| Answerable questions answered correctly | **102 of 136 (75%)** | 87 of 123 (71%) |
| – facts from filing text | 70 of 104 (67%) | 66 of 91 (73%) |
| – reported figures | 20 of 20 | 12 of 20 |
| – ratios | 12 of 12 | 9 of 12 |
| Refused, or said it could not tell, although the answer exists | 29 of 136 | 29 of 123 |
| Wrong answers | 5 of 136 | 7 of 123 |
| Questions it should not answer: made-up answers | 1 of 34 | 0 of 34 |

- **The two tests are not directly comparable.** The first drew only companies the XBRL data names. The latest draws from all filings, and most of its companies are older ones that data does not name; [their names are read from the filings](docs/filer_names.md) where possible. On facts from text, companies with an XBRL name scored 24 of 34 and the others 46 of 70.
- **What improved:** figures and ratios. Facts from filing text did not measurably improve.
- **It misses more often than it misleads:** 29 of the 34 failures gave no answer. In 16 cases it refused before searching, mostly over a company or year it did not match; in nearly all the others the search did not find the right passage.
- **The made-up answer:** asked what America Online paid for Time Warner "according to its fiscal 1997 10-K", it gave a price from later filings instead of saying that filing cannot mention it.
- **Range:** with this many questions, the true rate is plausibly between 67% and 82%.
- **Limits:** the questions were written and graded with an AI assistant. They ask about specific facts, so passages without one were skipped. Expected figures come from the same XBRL data the system uses, and figure questions are only possible for recent filings.
- **Changed since, not counted in the score:** the failures were then used to improve the system. On a rerun, 25 of the 34 missed questions were answered correctly, the made-up answer was gone, and no question that was right before was answered wrongly. The questions are no longer new to the system, so this is not an accuracy figure; that needs another fresh test.

An earlier, smaller test ([30 questions](eval_datasets/fresh_heldout_30_v1.jsonl)) gave 17 of 22 correct and no made-up answers on the other 8.

**Development set (200 questions, used for tuning, so not an accuracy claim):** all 100 answerable questions correct; of 100 it should not answer, 97 refused, 2 declined by the model in a reply that still cites passages, and 1 answered. Since the blind-test fixes, 3 of those refusals have changed: two questions now get an answer, because they name a company whose name two registrants share and only one of them filed for the year asked about (the set expects the system to ask which one is meant), and one is declined.

## How it was evaluated

Each part was tested separately, so a wrong answer can be traced to the step that caused it.

| Step | Question asked | Measure | Result |
|---|---|---|---|
| Test code | Do the search metrics compute correctly? | nDCG@10 on MS MARCO, a public search benchmark, against the model's published score | 0.408 vs about 0.408 |
| Search | Does the right passage reach the model? | Share of questions where it is among the 10 passages supplied | 69 of 70 new questions; see the table below |
| Exact figures | Is the number the reported one? | Exact match with the XBRL value | 50 of 50 |
| Exact figures | Does it invent figures that do not exist? | 139 questions with no valid answer | 0 answered |
| Final answer | Is the answer right? | Compared with a reference answer from the filing | 102 of 136 blind-test questions |
| Refusals | Does it decline when it should, and only then? | Good questions blocked and bad questions answered, counted for each guard rule | see Results |

**Search scores, before and after a stronger ranking model.** The company and year are given, and the test is whether the labelled passage is found and how high it is ranked.

| Question set | Ranking | Recall@10 | Ranked first | MRR | nDCG@10 |
|---|---|---|---|---|---|
| **70 new questions, scored once after the choice was made** | before | 0.99 | 0.60 | 0.73 | 0.79 |
| | **after** | **0.99** | **0.86** | **0.92** | **0.93** |
| 20 reworded development questions (used for tuning) | before | 0.60 | 0.05 | 0.18 | 0.27 |
| | after | 1.00 | 0.75 | 0.84 | 0.88 |
| 50 development questions (used for tuning) | before | 1.00 | 0.62 | 0.74 | 0.80 |
| | after | 1.00 | 0.98 | 0.99 | 0.99 |

About 40 variations were compared on tuning questions: keyword, vector and combined search, query rewriting, hypothetical answers, four ranking models and mixes of them. The [new questions](eval_datasets/retrieval_reworded_v1.jsonl) were written by a local language model from random passages of companies not used before, so they may be easier than real users' questions. Each has one labelled passage, so Recall@10 equals hit rate here. The new ranking adds about 2 seconds per question. Reproduce it with `python scripts/eval_retrieval_ranking.py --split final`. [Details](docs/retrieval_ranking.md).

**Keeping it honest**
- Scores on questions used for tuning are reported separately from scores on new ones.
- The 30 new questions and their answers were fixed before a single scored run. Later fixes are not counted in that score.
- Summaries of earlier experiments, including failed ones, are in `results/` and `docs/`.

**Not measured yet**
- Answers were graded by an AI assistant against the filing text, not by independent people.
- There is no formal score for whether every sentence is supported by its source. An automatic judge was built but has not been checked against human ratings, so its scores are not used.
- 38 of the 50 development questions about filing text ask for an employee count, so that set is narrow.

**FinanceBench: a search test only.** This is the best-known public benchmark for this task. Only 11 of its 150 questions have a likely match in the main index (75 concern annual reports after 2020 and 38 are about other documents), so its 84 PDFs were searched separately, with the correct filing given. 77 questions have labelled passages to score against.

| 77 FinanceBench questions | BM25 | BGE reranker |
|---|---|---|
| Recall@10 | 0.35 | **0.45** |
| A right passage in the top 10 | 0.42 | **0.55** |
| MRR | 0.23 | **0.32** |

Where the evidence is mostly text (48 questions), a right passage is in the top 10 for 79%. Where it is a table of figures (29 questions), that is 14%, with no improvement. That split was made after seeing the results. Finding financial tables is the clearest weakness of this passage search. This is not a FinanceBench accuracy figure.

**Table experiment (not in the app).** Keyword rules that recognise the balance sheet, income statement and cash flow pages raised the share of table questions with every needed page found from 24% to 91% (33 questions kept for a final test). Answers improved less: 14 to 20 of 33 correct when the model picked the figures and Python did the arithmetic, but wrong answers also rose from 7 to 11. [Details and limits](docs/financebench_tables.md).

**Ratio calculator (in the demo).** Questions such as "What was Costco's inventory turnover in fiscal 2020?" are answered by a fixed formula over figures from one filing. The answer shows the formula, the figures and the source. If a figure is missing or the wording asks for something else, such as an adjusted or segment figure, the calculator does not answer.

- Compared with ratios stated in companies' own reports, 224 of about 230 like-for-like values agree (97%). A further 31 were set aside after reading them, because the text described something else. Most of these were tax rates, gross margins and working capital.
- All 8 FinanceBench answers that use the same formulas and years match. This checks the arithmetic, not question reading: FinanceBench's longer wording is not recognised yet.

The same route answers plain figure questions ("What was Nike's net income in fiscal 2018?") with the reported amount.

[Details and limits](docs/ratio_calculator.md).

## The main lesson: measure your guardrails

Early versions refused nearly everything. On 16 realistic questions, 4 were answered correctly.

1. Each guard layer was made switchable, recording what it *would* have blocked.
2. That showed two causes: strict scope rules, and company matching that needed exact legal names ("Costco Wholesale Corp /New").
3. A new company and year matcher, then better passage ranking, took the score from 4 to 10 to 13 of 16.
4. Guards were turned back on one rule at a time, keeping those that caught bad questions without blocking good ones.

The same method fixed the guard that screens filing text for hidden instructions. In about 50,000 sampled passages, all 51 of its invisible-character alerts were false alarms caused by leftover web formatting. It now flags such characters only inside a word, where they can disguise an instruction, and the false alarms fell to 0.

One idea failed, then worked. Letting a small cross-encoder (MiniLM) decide the whole order lost passages that keyword search had found. A larger one (BGE reranker v2-m3) ranking every passage in the filing beat both. Simple rank fusion of keyword and vector search gave little or no gain.

## Known limits

- Filings end in 2020. Quarterly reports and comparisons between companies are not supported.
- Ratios cover 18 formulas, and plain figures 15 items, for one company and one fiscal year (2015–2020), in plain wording. Fiscal years ending January to March, such as Walmart's, are not covered.
- Some short names are refused as ambiguous (for example "Reed's"), and phrases such as "per month" can be misread as a request for part of a year.
- If a company is not recognised, the search covers every filing. That takes about 35 seconds instead of roughly 10 to 25, and is less accurate.
- A question naming one known and one unknown company may get a figure for the known one only. The answer states which company it is for.
- It runs on one machine for one user. It has not been deployed or load-tested.

## Try the sample

The repository includes 8 MB of real data cut from the full build: XBRL figures for 22 companies (2016-2020), and 23 filings from 19 of them (4,410 passages with their embeddings). Apple, Microsoft and Alphabet have figures but no filing passages in the sample.

```bash
docker compose up --build        # web page at http://127.0.0.1:8000
```

| Works with | Example |
|---|---|
| No model at all | "What were Apple's total assets in fiscal 2019?", "What was Costco's inventory turnover in fiscal 2020?", and refusals |
| An answer model | "How many warehouses did Costco operate at the end of fiscal 2020?" |

For the second kind, run [Ollama](https://ollama.com) with `bonsai-2:4b` on the same machine, or set `GENERATION_PROVIDER=openrouter`, `GENERATION_MODEL` and `OPENROUTER_API_KEY` in `.env`. The first such question also downloads the 1.2 GB question encoder.

Without Docker, after installing the requirements below: `python scripts/demo.py --sample` (add `--serve` for the web page).

The sample ranks passages by keyword so that it needs no GPU, and it refuses companies outside the 20. **The results above come from the full data, not from the sample.** The companies and years are listed in [`scripts/sample_data.py`](scripts/sample_data.py).

## Workbench views

The web app also includes an evidence-and-evaluation workbench:

- Answer cards expose each citation and let you inspect its provenance shape; claim verification checks citation structure mechanically and never claims entailment.
- The evaluation lab compares the committed model and engine benchmark artifacts without making paid model calls.
- The SEC-native workflow compares exact `(CIK, fiscal year, concept)` XBRL tuples and leaves missing facts missing; it does not interpolate values.
- Coverage, freshness, cost and security panels show the indexed artifact identity, runtime telemetry and configured pricing. Local Ollama cost is reported as excluding electricity and hardware depreciation.

The full SEC comparison requires the read-only `data/xbrl.duckdb` used by the full deployment. The sample container still renders the workflow and reports when an exact tuple is unavailable.

## Run the full version

The full data and index (about 100 GB once built) are not in this repository. A fresh clone can run the tests straight away; the full demo needs the data built first.

```bash
python -m pip install -r requirements-gpu.txt     # or requirements-cpu.txt
python -m pip install -r requirements.txt -r requirements-dev.txt
python scripts/dev.py test --portable            # tests that need no data or GPU
```

With the data built and [Ollama](https://ollama.com) running `bonsai-2:4b`:

```bash
python scripts/demo.py           # 9 example questions in the terminal
python scripts/demo.py --serve   # web page at http://127.0.0.1:8000
```

To use a cloud answer model instead, set `GENERATION_PROVIDER=openrouter`, `GENERATION_MODEL=openai/gpt-6-luna` and `OPENROUTER_API_KEY` in `.env` (see `.env.example`).

## Build the data

Set `SEC_USER_AGENT` in `.env` first (the SEC asks for a name and email). Each step is resumable.

| Step | Command | Output |
|---|---|---|
| 1. Filing text (EDGAR-CORPUS, 1993-2020) | `python -m src.ingest.fetch_edgar_corpus` | `data/edgar_corpus/` |
| 2. XBRL figures (SEC Financial Statement Data Sets) | `python -m src.ingest.fetch_xbrl --start 2016q1 --end 2024q4` | `data/xbrl.duckdb` |
| 3. Clean the text | `python scripts/normalize_full_corpus.py --run` | `artifacts/normalized_full/` |
| 4. Split into passages | `python scripts/chunk_full_corpus.py --run` | `artifacts/chunks_full/` |
| 5. Embed 10.5 million passages (Qwen3-Embedding-0.6B) | run on a cloud GPU; the notebook is not included yet | `artifacts/embeddings_full/` |
| 6. Build the vector index | `python scripts/build_vector_index_full.py` | `artifacts/indexes_full/` |

## Where things are

| Path | What it holds |
|---|---|
| `src/router/` | company, year and topic matching |
| `src/api/` | guards, request flow, web page |
| `src/retrieval/`, `src/rerank/` | passage search and ranking |
| `src/sql/` | exact-figure lookup and ratio calculator |
| `src/generation/` | answer models (Ollama, OpenRouter) and citation checks |
| `src/security/`, `src/guards/` | input, retrieved-text and output checks |
| `src/ingest/`, `src/normalize/`, `src/chunk/`, `src/index/` | building the data |
| `sample/`, `scripts/sample_data.py` | the small sample dataset and the script that cuts and builds it |
| `.github/workflows/ci.yml` | tests, Docker build and a check of the running container on every push |
| `scripts/run_guard_ablation.py` | end-to-end evaluation and the guard on/off experiment |
| `eval_datasets/` | development, handwritten and new question sets |
| `docs/` | result details and design notes; [how to read the code comments](docs/code_comments.md) |
| `tests/` | about 4,800 automated tests |

Built with AI coding assistants (Claude Code and Codex).

## License and data

The code is under the [MIT License](LICENSE). The data in `sample/` is not covered by it:

- Filing text comes from [EDGAR-CORPUS](https://huggingface.co/datasets/eloukas/edgar-corpus) (Apache 2.0; Loukas et al., [2021](https://aclanthology.org/2021.econlp-1.2)), split into passages with embeddings added.
- Figures come from the SEC's public Financial Statement Data Sets.

This is a research project, not investment advice, and it is not affiliated with the SEC or any company named here.
