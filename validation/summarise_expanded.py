"""Verify expanded run artifacts and measure paired differences by issuer."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "expanded"
CORRECT = {"correct_cited_answer", "correct_abstention"}


def issuer_interval(differences, replicates=2000):
    issuer_scores = [sum(values) / len(values) for values in differences.values()]
    rng = random.Random(42)
    samples = sorted(
        sum(rng.choices(issuer_scores, k=len(issuer_scores))) / len(issuer_scores) for _ in range(replicates)
    )
    return [samples[int(fraction * (replicates - 1))] for fraction in (0.025, 0.975)]


def main():
    raw = (ROOT / "live_cases.json").read_bytes()
    data = json.loads(raw)
    results = json.loads((ROOT / "live_results.json").read_text())
    traces = [json.loads(line) for line in (ROOT / "live_traces.jsonl").read_text().splitlines()]
    cases = data["cases"]
    if (
        len(traces) != len(cases)
        or results["cases"] != len(cases)
        or hashlib.sha256(raw).hexdigest() != results["fixture_sha256"]
    ):
        raise ValueError("Trace count or frozen fixture checksum mismatch")
    case_groups = {(case["issuer"], case["year"]) for case in cases}
    index = defaultdict(list)
    for fact in data["corpus"]:
        index[fact["issuer"], fact["year"], fact["metric"]].append(fact)
    lookup = Counter()
    differences = defaultdict(list)
    for case, trace in zip(cases, traces, strict=True):
        if (case["question"], case["expected_doc"]) != (trace["question"], trace["expected_doc"]):
            raise ValueError("Trace does not align with fixture")
        facts = index[case["issuer"], case["year"], case["metric"]]
        actual = facts[0]["doc"] if len(facts) == 1 else None
        lookup["correct_disposition" if actual == case["expected_doc"] else "incorrect_disposition"] += 1
        gated, ungated = (trace["results"][name] in CORRECT for name in ("gated_llm", "ungated_llm"))
        differences[case["issuer"]].append(int(gated) - int(ungated))
    for name, counts in results["results"].items():
        if Counter(t["results"][name] for t in traces) != counts:
            raise ValueError(f"Inconsistent trace summary for {name}")
    mean_effect = sum(sum(v) / len(v) for v in differences.values()) / len(differences)
    summary = {
        "question_count": len(cases),
        "issuers": len(differences),
        "issuer_year_groups": len(case_groups),
        "answerable": sum(c["expected_doc"] is not None for c in cases),
        "exact_lookup": lookup,
        "gated_minus_ungated_issuer_mean_accuracy": mean_effect,
        "issuer_cluster_bootstrap_ci95": issuer_interval(differences),
        "per_issuer_accuracy_gain": {k: sum(v) / len(v) for k, v in differences.items()},
    }
    (ROOT / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
