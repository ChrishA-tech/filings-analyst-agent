# SEC filings numeric validation

## Decision

Keep the structured gate as a candidate control for numeric claims. Require a fresh model run with reviewer-labelled citations before deploying it in the agent. The current work measures a deterministic gate on controlled inputs and replays archived LLM outcomes.

## Controlled challenge

The frozen fixture contains 30 distinct fiscal-year facts drawn from 10-K accessions for Costco, Walmart, Coca-Cola, Procter & Gamble and Home Depot. These issuers are outside the agent's default development corpus. Each fact gives one valid claim and four controlled failures covering wrong units, wrong period, wrong accession and missing current-period evidence. The 150 cases share facts, so case counts do not represent independent observations.

| Policy | Valid accepted | Invalid accepted |
|---|---:|---:|
| Pass through | 30 / 30 | 120 / 120 |
| Amount-only evidence match | 30 / 30 | 60 / 120 |
| Structured gate | 30 / 30 | 0 / 120 |

The amount-only control accepted all wrong-period and wrong-accession cases. The structured gate requires agreement on issuer, metric, period, currency, normalised amount and SEC accession. It rejects conflicting amounts within the cited fact identity. This is a unit and evidence-control benchmark with labelled claims. Extraction and generation require separate evaluation.

## Saved-model evidence

Replaying 95 paired Qwen2.5 traces from the repository produces 93 correct with verification and 94 without. On 15 held-out metric questions, the verifier produced 13 correct answers versus 14 without the verifier. The trace replay preserves the existing eval labels and does not independently adjudicate them. The live LLM path must demonstrate that the structured gate can receive correctly extracted claims and evidence without increasing false abstention unacceptably.

Before integrating the gate into the production path, freeze an end-to-end holdout on new filings, label the exact supporting passage, and use the same retrieval context for the unverified and verified runs. Compare coverage and numeric citation accuracy by issuer, report period and error type. Include conflicting figures, restatements and qualitative claims in the reviewer-led evaluation. Use zero unsupported accepts on material numeric cases as a gate and review each false abstention against the intended use. The appropriate model decision requires that evidence.

## Reproduce

Run `python validation/run.py` from the repository root. It reads the frozen fixtures and existing trace files and writes `validation/results.json`. To regenerate the fixture, download Company Facts JSON for the CIKs named in `build_cases.py` from the SEC and run `python validation/build_cases.py <facts-folder> validation/cases.jsonl`. SEC revisions may change a regenerated fixture. The checked-in fixture preserves the accessions and numeric values used for the results above.

[SEC EDGAR Company Facts API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
