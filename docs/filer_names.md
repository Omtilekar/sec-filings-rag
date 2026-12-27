# Company names taken from the filings

The XBRL data names only recent filers. Of the 25,785 companies with filing text, 18,914 (73%) had no name in the system, so a question about them searched every filing. `scripts/build_filer_names.py` reads the names from the filings and writes `src/router/filer_names.tsv`.

| | Before | With names from filings |
|---|---|---|
| Companies with a name | 6,871 of 25,785 | 21,259 of 25,785 |
| Filings (company-years) whose company has a name | 34% | 92% |

Of the 4,526 companies still without a name, 978 have a filing with 25 or more passages. The others are mostly trusts and shells whose sections say "Omitted" or "Not applicable".

## Places read, and how reliable they are

Accuracy is measured on filings from 2014 on of companies whose name is known from XBRL. "Exact" means the same name after normalizing; "first word" means at least the first word agrees, which also accepts small differences in form. The known name is often a later one, so some mismatches are renamed companies.

| Place | Exact | First word |
|---|---|---|
| Line printed on top of page after page | 96% | 98% |
| Auditor's report: "balance sheets of X as of" | 96% | 98% |
| Item 1: `X, Inc. (the "Company")` | 95% | 98% |
| Item 1: "we" and "us" "refer to X, Inc." | 94% | 98% |
| Line above the financial statements | 94% | 96% |
| Auditor's report: "To the Stockholders of X, Inc." | 94% | 96% |
| Item 1: "X, Inc. is a ..." or "was incorporated" | 91% | 95% |
| Item 1: `X, Inc. ("XYZ")`, when XYZ recurs | 88% | 94% |
| First note to the financial statements | 87% | 90% |
| "changed its name to X" | 57% | 68% |
| Item 1: "Xyz is a ..." with no legal ending, when it recurs | 34% | 67% |
| Item 1: `X, Inc., a Delaware corporation (the "Company")`, anywhere in the text | 34% | 42% |

A name is kept when it is seen twice, in two places or two filings. A name seen once is kept if it comes from one of the first four places, or, when no name was seen twice, from one of the first eight. A name with no legal ending is used only when nothing else gives a name, and only if it is seen twice.

## Limits

- Some entries carry a heading word in front ("Background Xenetic Biosciences, Inc."). They do no harm but match nothing.
- Names shared by several companies are still ambiguous. In 800 generated questions about newly named companies, 16 went to the wrong company, mostly related ones such as Ameren and its subsidiaries. Another 32 went to a different copy of the same joint report: a parent and its subsidiaries often file one document, which is stored once for each of them.
- The SEC publishes a full name list, but it refuses automated downloads that do not state a contact address, so it is not used here.
