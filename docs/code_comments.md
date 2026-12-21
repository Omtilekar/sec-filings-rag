# Reading the code comments

The project was built in small, numbered steps, and many comments and test names still carry those numbers.

| You will see | It means |
|---|---|
| "Task 3.9", "Phase 4", "5.1w" | a step in the original build plan |
| "B6", "B7u3", "Gate A", "Group 5" | later rounds of fixes; test files such as `test_b7u3_...` are named after them |
| "P1-07", "P1-10" | later improvements, such as passage ranking and the ratio calculator |
| "internal plan", "internal spec", "internal note NAME" | the author's working notes, which are not in this repository |
| "frozen" | fixed before a measurement, and not changed afterwards |

The comments are meant to make sense without those notes. The design documents that are published are in [`docs/design/`](design/), and results are in [`docs/`](.) and `results/`.

Files in `results/`, `configs/` and `eval_datasets/` are kept exactly as they were recorded, so some of them name notes, scripts or folders (`project_plan/`, `reports/`) that are not here.
