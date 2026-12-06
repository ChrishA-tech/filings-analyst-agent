# agent-trace-eval

Turns the saved traces of a LangGraph filings-analyst agent ([filings-analyst-agent](https://github.com/ChrishA-tech/filings-analyst-agent)) into a labelled failure-mode dataset, so agent errors can be counted and compared instead of eyeballed.

- `data/v1`: 80 tuning questions, verifier on and off. `data/v2`: 95 questions (the same 80 plus 15 new, held-out numeric questions).
- `trace_eval/build_dataset.py` labels every trace: `correct_answer`, `correct_refusal`, `false_abstain`, `wrong_answer_verified`, `wrong_answer_unverified`, `failed_refusal`; it also checks whether the number in a "supported" answer actually appears in the evidence the verifier was shown.
- Output: `dataset.jsonl` (350 rows) and `REPORT.md`, both generated; nothing is hand-edited.

Run: `python trace_eval/build_dataset.py data .` then `pytest`.

## What the traces show (see REPORT.md)
- On the 80 tuning questions the verifier run scored 73/80 (91.2%) and the no-verifier run 76/80 (95.0%).
- On the 15 new held-out numeric questions the verifier did not help: 13 correct vs 14 without it.
- The verifier changed the outcome on 2 of 95 questions: it turned one correct answer into a false abstain, and turned one unverified wrong answer into a "verified" wrong answer.
- In 5 of 34 answers the verifier marked supported, the number in the answer is not in the evidence text the verifier was shown (a heuristic string check; it can miss rounding or unit changes).

## Limits
One model (qwen2.5:7b via Ollama), four companies, one filing year, a single run per question. No confidence intervals: 95 questions is too few to call a 1-question gap significant.
