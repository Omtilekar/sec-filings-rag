# Answer model: local vs cloud (2026-12-20)

The same passages were given to three answer models. Only the model that writes the answer changed. Search, ranking, figures and guards were the same.

| | Local Qwen 3.5 9B (Ollama) | GPT-6 Luna (OpenRouter) | GPT-5.6 Luna (OpenRouter) |
|---|---|---|---|
| 50 development passage questions | 50 right | 50 right | 50 right |
| 7 comparison questions with missing figures | all declined | all declined | all declined |
| Question whose figure is not in the filing | gave related facts, no figure | said it is not there | answered "$0" (not stated in the filing) |
| 30 new questions: answerable ones correct | 18 of 22 | 17 of 22 | 17 of 22 |
| Its miss on the OnCure question (37 centers) | "6" | said it could not tell | "14" |
| Median time per answered question | 9.7 s | 3.9 s | 3.8 s |
| Median model time | 6.3 s | 0.9 s | 1.1 s |
| Cost per question | none | about $0.0005 | about $0.001 |

- No accuracy gain on these sets; a one-question difference is noise.
- GPT-6 Luna was the more cautious cloud model: twice it said a figure was missing where the other two gave a wrong number. Two cases are thin evidence.
- The cloud models are about 2.5 times faster end to end and free the GPU.
- The 30 new questions had already been seen before this run (the first scored run gave 17 of 22 with the local model), so this compares models, not a fresh accuracy estimate.
- One AI assistant graded the answers against the filing text.
- Both cloud models were called with a 2,000-token answer cap; the app does not send one yet.

Total cost of the test: $0.14 for 178 cloud calls.
