# Expanded fresh SEC structured-fact validation

The expanded run evaluates **300 questions across 15 issuers and 75 issuer-years**, all outside the 45-question live pilot. Five issuers also appeared in the earlier deterministic fixture exercise. Each issuer contributes five years and 20 questions. The 225 answerable questions cover total assets, current assets and net income, with operating income in place of net income for Caterpillar because the expected net income tag lacked usable fiscal rows. The 75 intentionally unavailable questions ask for an operating income or cash-dividend fact outside the indexed fields. Years refer to the calendar year of the fiscal period end. Johnson & Johnson uses 2021–2025 because its fiscal-year-end dates supply no matching 2020 row under that convention.

Freeze the accession-backed SEC facts and the evaluation cases before inference. Compare lexical top-row retrieval, fresh Qwen2.5-0.5B-Instruct responses, the same responses after numeric citation checks, and a deterministic exact lookup. Report counts for correct citations, correct abstentions, unsupported answers and false abstentions. Resample the **15 issuers** in paired bootstrap draws to reflect grouped observations; the 300 questions share report dates and metric templates. The interval describes variability across these issuers under this design. It does not capture the effect of changing models, query types or underlying filings.

The index contains structured company facts from SEC EDGAR. Structured issuer, metric and period are passed to the gate and exact-lookup comparator. They do not receive the reference amount or expected citation. The task isolates numeric evidence checking. Qualitative claims, raw filing retrieval, and extraction of metadata from free-form questions require separate validation. The 75 unsupported questions refer to the intentionally restricted index.

## Reproduce

Use the same [model and llama.cpp configuration](LIVE_EVAL.md) with `--expanded`. Run:

```sh
python validation/live_eval.py --expanded --workers 4
python validation/summarise_expanded.py
```

The frozen fixture, model traces and summaries live under [validation/expanded](expanded/). To rebuild the fixture, fetch SEC Company Facts for the issuers named in the runner, save each under its ticker, and run `python validation/live_eval.py --expanded --freeze-from <facts-folder>`.

## Measured results

| Method | Correct cited answers (225 answerable) | Correct abstentions (75 unsupported) | Unsupported answers | False abstentions |
|---|---:|---:|---:|---:|
| Lexical retrieval (top row) | 225 | 0 | 75 | 0 |
| Fresh Qwen, ungated | 225 | 0 | 75 | 0 |
| Same Qwen outputs, gated | 225 | 75 | 0 | 0 |
| Exact lookup with abstention | 225 | 75 | 0 | 0 |

Retrieval found the reference fact in all 225 answerable cases. The gate improved the mean issuer-level accuracy by 25 percentage points across all 15 issuers. The issuer-cluster bootstrap interval is degenerate at +25 pp because each issuer has the same fixed mix of unsupported questions and the same outcomes. This design gives no evidence of variability across harder query types. Recommend exact lookup for the structured task, since it matches the gated result without calling a generative model.
