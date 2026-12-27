# P1-10: ratio calculator

**Change:** new opt-in `RATIO_CALCULATOR=true` (on in the demo, off in code defaults). 18 fixed formulas in `src/sql/ratio_calculator.py` work on reported XBRL figures from one 10-K, without the language model. The answer states the result, formula, figures used and filing number. Only the "calculation" refusal is bypassed; every other check still applies.

**When it steps aside** (the app then behaves as before): more than one company, year or ratio; part of a year; any word it does not know, such as "adjusted", "segment", "why" or a definition; a missing, conflicting or meaningless figure; years outside 2015-2020 (2016-2020 until the change below); fiscal years ending January to March (for example Walmart), whose year naming is ambiguous.

**Against companies' own text** (`scripts/check_ratio_calculator.py --filings 9000 --seed 3`, run after the last code change; 1,748 filings found): 340 stated values, of which 79 were declined, 224 agreed and 37 differed. I read the 37 excerpts: 31 looked like a different thing (segment, adjusted figure, other year, rounding, or a negative written in words) and 6 had no explanation. So about 224 of 230 like-for-like values agree (97%); the 31 are one reader's judgement. An earlier sample (seed 2) led to one fix: gross margin is no longer worked out from a cost tag, because that tag can cover only part of the costs. Samples can share filings.
This check covers mainly effective tax rate, gross margin and working capital, with a few operating margins, current ratios and free cash flows. The other formulas rest on unit tests and the check below.

**Against FinanceBench:** 8 questions use the same formula within 2016-2020. All 8 calculated values match the published answers (5 different ratios and revenue growth). These were run on the calculator directly: asked as written, the app answers none of the 112 10-K questions with it, because their wording includes definitions or instructions it does not accept.

**Question reading** (`eval_datasets/ratio_questions_v1.jsonl`, 40 questions written for this, not independent): 16 of 20 plain ratio questions answered; the other 4 stepped aside (Nike and Chevron lack a needed figure, Johnson & Johnson reports equity under another tag, "in 2016" has no clear fiscal year). None of 20 trap questions reached the calculator. On 246 older questions it answered 2, both plain ratio questions.

**Not checked:** answers to the trap questions that go on to text search were not graded. Free cash flow follows the standard formula and can differ from a company's own version (Netflix 2019: -$3,140 million here).

**Tests:** 52 new. Portable suite 6,798 passed, 2 skipped, 7 xfailed, 0 failed, plus the local resolver test. Demo run: 9 of 9 as expected; the ratio took 0.3 s. Not independently reviewed.

## Later change: single figures and fiscal 2015

The blind test showed that plain wording such as "net income", "total sales" or "cash" went to text search instead of the exact figures. The same strict question reader now also accepts 15 single figures (`BALANCES` and `FLOWS`) and returns the amount as reported. Dividends are answered only when the question means the total ("how large a dividend"), not the amount per share. Fiscal 2015 was added, because the figures are there and one filing is enough.

**Check on other companies** (400 generated questions, 80 for each of five figures, companies not in the blind test, no model): 251 answered, all equal to the stored value, compared with 99 before; 148 went on to text search and 1 was refused. The questions follow one template and the expected values come from the same data, so this tests question reading and lookup, not the data itself. None of the 20 trap questions is answered.
