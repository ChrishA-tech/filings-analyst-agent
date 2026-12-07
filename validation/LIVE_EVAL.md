# Fresh SEC structured-fact evaluation

This run benchmarks a numeric retrieval-to-answer path backed by public SEC Company Facts. It calls Qwen2.5-0.5B-Instruct (Q4_K_M) for fresh answers, then compares the same generated outputs with and without a deterministic numeric citation gate. The experiment covers the structured-fact path. The existing LangGraph agent's HTML retrieval and qualitative claims require their own fresh end-to-end evaluation.

## Frozen design

- Freeze 30 answerable company/metric/year questions and 15 evidence-unavailable questions across JPMorgan Chase, PepsiCo, IBM, Disney and Oracle, using fiscal years 2022–2024. These issuers were outside the agent's default corpus and the prior 150-case controlled benchmark.
- Build the index from SEC filing-level assets and net income facts. Operating income questions are intentionally unsupported in this restricted corpus. A company may publish the metric elsewhere.
- Retrieve the top three evidence rows with lexical ranking within issuer. Compare the top row as a retrieval-only answer, fresh LLM generation, and the same generation after verification.
- Score the numeric value and cited fact against the frozen accession-backed reference. The gate itself sees the retrieved facts and the expected issuer, metric and year from the benchmark's structured query metadata. It receives neither the reference value nor the expected document ID. A deployment would need to validate how it parses arbitrary queries into that metadata.
- Track correct cited answers, correct abstentions, unsupported answers and false abstentions separately. The generator is quantised and small. Results apply to this model, prompt and corpus.

## Reproduce

Use an OpenAI-compatible endpoint serving Qwen2.5-0.5B-Instruct. The checked-in run used llama.cpp b13054 with this model SHA-256:

`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`

Run `python validation/live_eval.py --endpoint http://127.0.0.1:18459/v1`. It writes case-level traces and the summary in this folder. To regenerate the frozen corpus, download the [SEC Company Facts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) files listed by ticker and CIK in the runner, then run `python validation/live_eval.py --freeze-from <facts-folder>`. Revisions can change rebuilt files.

## Results and recommendation

| Variant | Correct cited answers (30 answerable) | Correct abstentions (15 unsupported) | Unsupported answers | False abstentions |
|---|---:|---:|---:|---:|
| Retrieval only (top row) | 30 | 0 | 15 | 0 |
| Fresh Qwen, ungated | 30 | 0 | 15 | 0 |
| Same Qwen outputs, gated | 30 | 15 | 0 | 0 |

Retrieval found the gold fact in all 30 answerable cases. Without the gate, the model returned a different metric on all 15 unsupported questions. The gate blocked all 15 and preserved all 30 correct cited answers. [Case traces](live_traces.jsonl) · [Machine-readable results](live_results.json)

Use exact structured lookup with abstention for this narrow task. A post-run lookup check using issuer, metric and year also matched the expected disposition of all 45 cases. The evaluation establishes the value of checking the evidence and identifies no observed incremental accuracy from generation here. Broader use requires fresh evidence from raw filings, independently labelled qualitative answers and genuinely ambiguous or conflicting evidence.
